#include "omnilocus/backend_factory.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <sstream>

namespace omnilocus {

namespace {

static std::string trim_lower(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    std::string out = s.substr(a, b - a + 1);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

} // namespace

bool parse_backend_name(const std::string& s, ComputeBackend& out) {
    std::string low = trim_lower(s);
    if (low == "cpu") {
        out = ComputeBackend::CPU;
        return true;
    }
    if (low == "cuda") {
        out = ComputeBackend::CUDA;
        return true;
    }
    if (low == "auto") {
        out = ComputeBackend::AUTO;
        return true;
    }
    return false;
}

const char* backend_name(ComputeBackend b) {
    switch (b) {
        case ComputeBackend::CPU:  return "cpu";
        case ComputeBackend::CUDA: return "cuda";
        case ComputeBackend::AUTO: return "auto";
    }
    return "unknown";
}

bool is_cuda_compiled() {
#ifdef OMNILOCUS_ENABLE_CUDA
    return true;
#else
    return false;
#endif
}

bool validate_backend_config(const BackendConfig& cfg, std::string& out_err) {
    out_err.clear();
    if (cfg.gpu_id < 0) {
        out_err = "Invalid GPU device ID (" + std::to_string(cfg.gpu_id)
                + "): must be a non-negative integer (>= 0).";
        return false;
    }
    if (cfg.gpu_mem_mb < 64 || cfg.gpu_mem_mb > 262144) {
        out_err = "Invalid GPU memory budget (" + std::to_string(cfg.gpu_mem_mb)
                + " MB): must be between 64 and 262144 MB.";
        return false;
    }
    if (!std::isfinite(cfg.msv_f1) || cfg.msv_f1 <= 0.0 || cfg.msv_f1 > 1.0) {
        out_err = "Invalid MSV F1 threshold: must be finite and in (0.0, 1.0].";
        return false;
    }
    if (!std::isfinite(cfg.vit_f2) || cfg.vit_f2 <= 0.0 || cfg.vit_f2 > 1.0) {
        out_err = "Invalid Viterbi F2 threshold: must be finite and in (0.0, 1.0].";
        return false;
    }
    if (cfg.vit_f2 > cfg.msv_f1) {
        out_err = "Invalid prefilter thresholds: Viterbi F2 cannot exceed MSV F1.";
        return false;
    }
    return true;
}

// ---------------- CpuBatchPrefilterBackend ----------------

CpuBatchPrefilterBackend::CpuBatchPrefilterBackend(SimdBackend requested_simd)
    : requested_simd_(requested_simd),
      cpu_backend_(create_cpu_prefilter_backend(requested_simd)) {}

const char* CpuBatchPrefilterBackend::name() const {
    return cpu_backend_ ? cpu_backend_->name() : "CPU-SIMD(uninitialized)";
}

bool CpuBatchPrefilterBackend::initialize(const BackendConfig& cfg, std::string& out_err) {
    out_err.clear();
    if (!validate_backend_config(cfg, out_err)) {
        initialized_ = false;
        return false;
    }
    if (!cpu_backend_ || cfg.simd != requested_simd_) {
        requested_simd_ = cfg.simd;
        cpu_backend_ = create_cpu_prefilter_backend(requested_simd_);
    }
    if (!cpu_backend_) {
        out_err = "Failed to instantiate CPU SIMD prefilter backend.";
        initialized_ = false;
        return false;
    }
    initialized_ = true;
    return true;
}

bool CpuBatchPrefilterBackend::filter_batch(
    const std::vector<const P7_OPROFILE*>& oprofiles,
    const std::vector<const PreparedProfile*>& prepped,
    const std::vector<const ESL_DSQ*>& dsqs,
    const std::vector<int>& seq_lens,
    const BackendConfig& cfg,
    std::vector<BatchCandidatePair>& out_candidates,
    std::string& out_err) const
{
    out_candidates.clear();
    out_err.clear();

    if (!initialized_ || !cpu_backend_) {
        out_err = "CpuBatchPrefilterBackend::filter_batch called before initialize().";
        return false;
    }
    if (!validate_backend_config(cfg, out_err)) {
        return false;
    }
    if (oprofiles.size() != prepped.size()) {
        out_err = "Mismatched profile arrays: oprofiles.size()=" + std::to_string(oprofiles.size())
                + " != prepped.size()=" + std::to_string(prepped.size()) + ".";
        return false;
    }
    if (dsqs.size() != seq_lens.size()) {
        out_err = "Mismatched sequence arrays: dsqs.size()=" + std::to_string(dsqs.size())
                + " != seq_lens.size()=" + std::to_string(seq_lens.size()) + ".";
        return false;
    }
    if (prepped.empty() || dsqs.empty()) {
        return true;
    }

    size_t max_ws = 64;
    for (size_t p = 0; p < prepped.size(); ++p) {
        if (!prepped[p]) {
            out_err = "Null PreparedProfile pointer at index " + std::to_string(p) + ".";
            return false;
        }
        max_ws = std::max(max_ws, prepped[p]->workspace_bytes());
    }
    for (size_t s = 0; s < dsqs.size(); ++s) {
        if (seq_lens[s] < 0) {
            out_err = "Negative sequence length (" + std::to_string(seq_lens[s])
                    + ") at sequence index " + std::to_string(s) + ".";
            return false;
        }
        if (seq_lens[s] > 0 && !dsqs[s]) {
            out_err = "Null sequence pointer at index " + std::to_string(s)
                    + " with positive length " + std::to_string(seq_lens[s]) + ".";
            return false;
        }
    }

    // 64-byte aligned workspace for SSE2/AVX2/AVX-512 MSV DP rows
    std::vector<uint8_t> raw_ws(max_ws + 64, 0);
    uintptr_t addr = reinterpret_cast<uintptr_t>(raw_ws.data());
    void* aligned_ws = reinterpret_cast<void*>((addr + 63u) & ~uintptr_t(63u));

    for (size_t p = 0; p < prepped.size(); ++p) {
        const PreparedProfile* prof = prepped[p];
        for (size_t s = 0; s < dsqs.size(); ++s) {
            if (seq_lens[s] == 0) continue;
            bool passed = false;
            cpu_backend_->score_and_filter(*prof, dsqs[s], seq_lens[s], cfg.msv_f1, aligned_ws, passed);
            if (passed) {
                out_candidates.push_back({static_cast<int>(p), static_cast<int>(s)});
            }
        }
    }
    return true;
}

// ---------------- CudaStubBatchBackend ----------------

bool CudaStubBatchBackend::initialize(const BackendConfig& cfg, std::string& out_err) {
    out_err.clear();
    if (!validate_backend_config(cfg, out_err)) {
        return false;
    }
    out_err = "CUDA backend requested (--backend cuda, --gpu-id " + std::to_string(cfg.gpu_id)
            + "), but this OmniLocus binary was compiled without CUDA support (ENABLE_CUDA=OFF). "
            + "Rebuild with -DENABLE_CUDA=ON on a CUDA-capable host, or rerun with --backend cpu or --backend auto.";
    return false;
}

bool CudaStubBatchBackend::filter_batch(
    const std::vector<const P7_OPROFILE*>&,
    const std::vector<const PreparedProfile*>&,
    const std::vector<const ESL_DSQ*>&,
    const std::vector<int>&,
    const BackendConfig&,
    std::vector<BatchCandidatePair>& out_candidates,
    std::string& out_err) const
{
    out_candidates.clear();
    out_err = "CUDA backend is not available in this build (ENABLE_CUDA=OFF).";
    return false;
}

// ---------------- resolve_compute_backend ----------------

std::unique_ptr<IBatchPrefilterBackend> resolve_compute_backend(
    const BackendConfig& cfg,
    uint64_t total_cds,
    std::string& out_notice,
    std::string& out_err)
{
    out_notice.clear();
    out_err.clear();

    if (!validate_backend_config(cfg, out_err)) {
        return nullptr;
    }

    auto make_cpu = [&]() -> std::unique_ptr<IBatchPrefilterBackend> {
        auto cpu = std::make_unique<CpuBatchPrefilterBackend>(cfg.simd);
        if (!cpu->initialize(cfg, out_err)) {
            return nullptr;
        }
        return cpu;
    };

    auto make_cuda = [&]() -> std::unique_ptr<IBatchPrefilterBackend> {
#ifdef OMNILOCUS_ENABLE_CUDA
        return create_cuda_batch_backend();
#else
        return std::make_unique<CudaStubBatchBackend>();
#endif
    };

    if (cfg.backend == ComputeBackend::CPU) {
        return make_cpu();
    }

    if (cfg.backend == ComputeBackend::CUDA) {
        auto cuda = make_cuda();
        if (!cuda->initialize(cfg, out_err)) {
            return nullptr;
        }
        return cuda;
    }

    // ComputeBackend::AUTO: zero-overhead CPU path for small workloads,
    // graceful CPU fallback when CUDA is not compiled or device init fails.
    if (total_cds < cfg.auto_min_cds) {
        auto cpu = make_cpu();
        if (!cpu) return nullptr;
        std::ostringstream oss;
        oss << "[INFO] --backend auto: workload has " << total_cds
            << " CDS (< auto threshold " << cfg.auto_min_cds
            << "); using CPU SIMD backend (" << cpu->name()
            << ") to avoid GPU transfer overhead.";
        out_notice = oss.str();
        return cpu;
    }

    if (!is_cuda_compiled()) {
        auto cpu = make_cpu();
        if (!cpu) return nullptr;
        std::ostringstream oss;
        oss << "[INFO] --backend auto: CUDA support is not enabled in this build (ENABLE_CUDA=OFF); "
            << "falling back to CPU SIMD backend (" << cpu->name() << ").";
        out_notice = oss.str();
        return cpu;
    }

    std::string cuda_err;
    auto cuda = make_cuda();
    if (cuda->initialize(cfg, cuda_err)) {
        std::ostringstream oss;
        oss << "[INFO] --backend auto: workload has " << total_cds
            << " CDS (>= auto threshold " << cfg.auto_min_cds
            << "); using GPU backend (" << cuda->name() << ").";
        out_notice = oss.str();
        return cuda;
    }
    auto cpu = make_cpu();
    if (!cpu) return nullptr;
    std::ostringstream oss;
    oss << "[INFO] --backend auto: CUDA initialization failed (" << cuda_err
        << "); falling back to CPU SIMD backend (" << cpu->name() << ").";
    out_notice = oss.str();
    return cpu;
}

} // namespace omnilocus

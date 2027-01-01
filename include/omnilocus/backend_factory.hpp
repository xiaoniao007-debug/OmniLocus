#pragma once
#include "omnilocus/prefilter_backend.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace omnilocus {

enum class ComputeBackend {
    CPU  = 0,
    CUDA = 1,
    AUTO = 2
};

struct BackendConfig {
    ComputeBackend backend = ComputeBackend::CPU;
    SimdBackend simd = SimdBackend::AUTO;
    int gpu_id = 0;
    int gpu_mem_mb = 2048;
    size_t auto_min_cds = 20000;
    bool enable_gpu_viterbi = true;
    double msv_f1 = 0.025;
    double vit_f2 = 0.002;
};

struct BatchCandidatePair {
    int profile_idx = 0;
    int seq_idx = 0;
};

// Parse compute backend name ("cpu", "cuda", "auto", case-insensitive).
// Returns false if invalid.
bool parse_backend_name(const std::string& s, ComputeBackend& out);

// Canonical lowercase name for ComputeBackend.
const char* backend_name(ComputeBackend b);

// True if binary was compiled with -DOMNILOCUS_ENABLE_CUDA=1.
bool is_cuda_compiled();

// Validate all numeric and logical invariants of BackendConfig.
// Returns false and populates out_err with a user-friendly message on error.
bool validate_backend_config(const BackendConfig& cfg, std::string& out_err);

// Abstract batch prefilter backend (CPU SIMD reference implementation;
// future CUDA implementation will run MSV + optional Viterbi dual-stage prefilter).
class IBatchPrefilterBackend {
public:
    virtual ~IBatchPrefilterBackend() = default;

    virtual const char* name() const = 0;
    virtual bool is_gpu() const = 0;
    virtual bool supports_viterbi_stage() const = 0;

    // Initialize backend resources. Must be idempotent or cleanly report failure in out_err.
    virtual bool initialize(const BackendConfig& cfg, std::string& out_err) = 0;

    // Execute batch prefiltering across (oprofiles/prepped) x (dsqs/seq_lens).
    // Returns false and sets out_err on invalid inputs or runtime failure.
    virtual bool filter_batch(
        const std::vector<const P7_OPROFILE*>& oprofiles,
        const std::vector<const PreparedProfile*>& prepped,
        const std::vector<const ESL_DSQ*>& dsqs,
        const std::vector<int>& seq_lens,
        const BackendConfig& cfg,
        std::vector<BatchCandidatePair>& out_candidates,
        std::string& out_err) const = 0;

    // Optional access to underlying CPU SIMD prefilter backend (non-null for CPU backend).
    virtual const IHmmPrefilterBackend* cpu_prefilter() const { return nullptr; }
};

// CPU SIMD reference implementation of IBatchPrefilterBackend.
class CpuBatchPrefilterBackend final : public IBatchPrefilterBackend {
public:
    explicit CpuBatchPrefilterBackend(SimdBackend requested_simd = SimdBackend::AUTO);

    const char* name() const override;
    bool is_gpu() const override { return false; }
    bool supports_viterbi_stage() const override { return false; }

    bool initialize(const BackendConfig& cfg, std::string& out_err) override;

    bool filter_batch(
        const std::vector<const P7_OPROFILE*>& oprofiles,
        const std::vector<const PreparedProfile*>& prepped,
        const std::vector<const ESL_DSQ*>& dsqs,
        const std::vector<int>& seq_lens,
        const BackendConfig& cfg,
        std::vector<BatchCandidatePair>& out_candidates,
        std::string& out_err) const override;

    const IHmmPrefilterBackend* cpu_prefilter() const override { return cpu_backend_.get(); }

private:
    SimdBackend requested_simd_ = SimdBackend::AUTO;
    std::unique_ptr<IHmmPrefilterBackend> cpu_backend_;
    bool initialized_ = false;
};

// CUDA stub backend compiled when OMNILOCUS_ENABLE_CUDA is not defined.
// Guarantees zero CUDA runtime dependency and provides actionable error messages.
class CudaStubBatchBackend final : public IBatchPrefilterBackend {
public:
    const char* name() const override { return "CUDA-Stub(disabled)"; }
    bool is_gpu() const override { return true; }
    bool supports_viterbi_stage() const override { return true; }

    bool initialize(const BackendConfig& cfg, std::string& out_err) override;

    bool filter_batch(
        const std::vector<const P7_OPROFILE*>& oprofiles,
        const std::vector<const PreparedProfile*>& prepped,
        const std::vector<const ESL_DSQ*>& dsqs,
        const std::vector<int>& seq_lens,
        const BackendConfig& cfg,
        std::vector<BatchCandidatePair>& out_candidates,
        std::string& out_err) const override;
};

// Factory for real CUDA backend (defined in src/prefilter_cuda.cu when OMNILOCUS_ENABLE_CUDA is set)
#ifdef OMNILOCUS_ENABLE_CUDA
std::unique_ptr<IBatchPrefilterBackend> create_cuda_batch_backend();
#endif

// Resolve and initialize the active compute backend according to BackendConfig and workload size:
//  - CPU:  always returns initialized CpuBatchPrefilterBackend (zero GPU probing).
//  - CUDA: attempts CUDA backend; if unavailable/uncompiled, returns nullptr with actionable out_err
//          (never silently falls back to CPU).
//  - AUTO: uses CPU SIMD when total_cds < cfg.auto_min_cds or CUDA is unavailable, setting a
//          user-friendly informational message in out_notice.
std::unique_ptr<IBatchPrefilterBackend> resolve_compute_backend(
    const BackendConfig& cfg,
    uint64_t total_cds,
    std::string& out_notice,
    std::string& out_err);

} // namespace omnilocus

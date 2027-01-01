#ifdef OMNILOCUS_ENABLE_CUDA

#include "omnilocus/backend_factory.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

extern "C" {
#include "esl_alphabet.h"
}

namespace omnilocus {

namespace {

struct CudaProfileMeta {
    int orig_idx;
    int M;
    int Q;          // ceil(M / 32)
    int Kp;
    uint8_t unknown_sym;
    uint8_t base_b;
    uint8_t bias_b;
    uint8_t tbm_b;
    uint8_t tec_b;
    double scale_b;
    double msv_mu;
    double msv_lambda;
    uint64_t cost_offset; // byte offset into d_costs
};

__device__ __forceinline__ bool gpu_eval_msv_pval(
    const CudaProfileMeta& prof, int L, uint8_t xJ, uint8_t tjb_b, double F1)
{
    if (L <= 0) return false;
    if (prof.scale_b <= 0.0 || !isfinite(prof.scale_b) ||
        !isfinite(prof.msv_lambda) || !isfinite(prof.msv_mu)) {
        return true;
    }
    double dL = static_cast<double>(L);
    double nullsc = dL * log(dL / (dL + 1.0)) + log(1.0 / (dL + 1.0));
    double raw_nats = (static_cast<double>(static_cast<int>(xJ) - static_cast<int>(prof.base_b))
                       - static_cast<double>(tjb_b)) / prof.scale_b
                      + dL * log(dL / (dL + 3.0))
                      + log(3.0 / (dL + 3.0));
    double sc_bits = (raw_nats - nullsc) / 0.6931471805599453;
    double arg = -prof.msv_lambda * (sc_bits - prof.msv_mu);
    double pval;
    if (!isfinite(arg)) {
        pval = (arg > 0.0) ? 1.0 : 0.0;
    } else if (arg > 700.0) {
        pval = 1.0;
    } else if (arg < -700.0) {
        pval = 0.0;
    } else {
        pval = -expm1(-exp(arg));
    }
    return pval <= F1;
}

// Fast register-resident 32-lane warp-cooperative MSV kernel for profiles with Q <= 16 (M <= 512).
// 1 warp (32 threads) processes 1 (profile, sequence) pair with 100% coalesced 32-byte loads
// and exact bit-for-bit equivalence to CPU Scalar / SSE2 / AVX2 / AVX-512 MSV.
constexpr int kMaxRegQ = 16;
constexpr int kWarpsPerBlock = 4;

__global__ void msv_warp_reg_kernel(
    const CudaProfileMeta* __restrict__ profiles,
    const int* __restrict__ prof_indices,
    int n_profs,
    const uint8_t* __restrict__ costs,
    const uint8_t* __restrict__ seqs,
    const uint64_t* __restrict__ seq_offsets,
    const int* __restrict__ seq_lens,
    int n_seqs,
    double F1,
    BatchCandidatePair* __restrict__ out_pairs,
    unsigned int* __restrict__ out_count,
    unsigned int max_out)
{
    int warp_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int s_idx = blockIdx.x * kWarpsPerBlock + warp_in_block;
    int p_list_idx = blockIdx.y;
    if (s_idx >= n_seqs || p_list_idx >= n_profs) return;

    int L = seq_lens[s_idx];
    if (L <= 0) return;

    int p_idx = prof_indices[p_list_idx];
    CudaProfileMeta prof = profiles[p_idx];
    const int Q = prof.Q;
    const uint8_t kp = static_cast<uint8_t>(prof.Kp);
    const uint8_t unk = prof.unknown_sym;
    const uint8_t base_b = prof.base_b;
    const uint8_t bias_b = prof.bias_b;
    const uint8_t tbm_b = prof.tbm_b;
    const uint8_t tec_b = prof.tec_b;

    float tjb = logf(3.0f / (static_cast<float>(L) + 3.0f));
    int tjb_i = static_cast<int>(llround(-prof.scale_b * static_cast<double>(tjb)));
    uint8_t tjb_b = static_cast<uint8_t>(tjb_i < 0 ? 0 : (tjb_i > 255 ? 255 : tjb_i));

    uint8_t xJ = base_b;
    uint8_t xB = (base_b > tbm_b) ? static_cast<uint8_t>(base_b - tbm_b) : 0;

    uint8_t dp[kMaxRegQ];
    #pragma unroll
    for (int q = 0; q < kMaxRegQ; ++q) dp[q] = 0;

    const uint8_t* rsc_base = costs + prof.cost_offset;
    const size_t stride = static_cast<size_t>(Q) * 32u;
    const uint8_t* seq_ptr = seqs + seq_offsets[s_idx];

    bool overflowed = false;
    for (int i = 0; i < L; ++i) {
        uint8_t sym = seq_ptr[i];
        if (sym >= kp) sym = unk;
        const uint8_t* rsc = rsc_base + static_cast<size_t>(sym) * stride;

        unsigned int last_u = static_cast<unsigned int>(dp[Q - 1]);
        unsigned int shfl_u = __shfl_up_sync(0xffffffffu, last_u, 1);
        uint8_t sv = (lane == 0) ? xB : static_cast<uint8_t>(shfl_u);

        unsigned int xE_u = 0;
        for (int q = 0; q < Q; ++q) {
            uint8_t v = (sv > xB) ? sv : xB;
            unsigned int sum = static_cast<unsigned int>(v) + static_cast<unsigned int>(bias_b);
            uint8_t sat = (sum > 255u) ? 255u : static_cast<uint8_t>(sum);
            uint8_t c = rsc[q * 32 + lane];
            uint8_t res = (sat > c) ? static_cast<uint8_t>(sat - c) : 0;
            if (res > xE_u) xE_u = res;
            uint8_t next_sv = dp[q];
            dp[q] = res;
            sv = next_sv;
        }

        // Warp-wide max reduction (5 shuffles, zero shared memory)
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            unsigned int other = __shfl_xor_sync(0xffffffffu, xE_u, off);
            if (other > xE_u) xE_u = other;
        }
        uint8_t xE = static_cast<uint8_t>(xE_u);
        if (xE == 255) {
            overflowed = true;
            break;
        }
        uint8_t xE_dec = (xE > tec_b) ? static_cast<uint8_t>(xE - tec_b) : 0;
        if (xE_dec > xJ) {
            xJ = xE_dec;
            uint8_t xJ_loop = (xJ > tjb_b) ? static_cast<uint8_t>(xJ - tjb_b) : 0;
            uint8_t xB_cand = (base_b > xJ_loop) ? base_b : xJ_loop;
            xB = (xB_cand > tbm_b) ? static_cast<uint8_t>(xB_cand - tbm_b) : 0;
        }
    }

    if (lane == 0) {
        bool passed = overflowed ? true : gpu_eval_msv_pval(prof, L, xJ, tjb_b, F1);
        if (passed) {
            unsigned int slot = atomicAdd(out_count, 1u);
            if (slot < max_out) {
                out_pairs[slot] = {p_idx, s_idx};
            }
        }
    }
}

// General warp-cooperative MSV kernel for large profiles (Q > 16, i.e., M > 512),
// using a per-warp slice in global workspace memory with the exact same 32-way recurrence.
__global__ void msv_warp_large_kernel(
    const CudaProfileMeta* __restrict__ profiles,
    const int* __restrict__ prof_indices,
    int n_profs,
    const uint8_t* __restrict__ costs,
    const uint8_t* __restrict__ seqs,
    const uint64_t* __restrict__ seq_offsets,
    const int* __restrict__ seq_lens,
    int n_seqs,
    double F1,
    uint8_t* __restrict__ dp_workspace,
    size_t max_dp_bytes_per_warp,
    BatchCandidatePair* __restrict__ out_pairs,
    unsigned int* __restrict__ out_count,
    unsigned int max_out)
{
    int warp_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int global_warp = blockIdx.x * kWarpsPerBlock + warp_in_block;
    int total_warps = gridDim.x * kWarpsPerBlock;

    uint8_t* dp = dp_workspace + static_cast<size_t>(global_warp) * max_dp_bytes_per_warp;

    for (int p_list_idx = 0; p_list_idx < n_profs; ++p_list_idx) {
        int p_idx = prof_indices[p_list_idx];
        CudaProfileMeta prof = profiles[p_idx];
        const int Q = prof.Q;
        const uint8_t kp = static_cast<uint8_t>(prof.Kp);
        const uint8_t unk = prof.unknown_sym;
        const uint8_t base_b = prof.base_b;
        const uint8_t bias_b = prof.bias_b;
        const uint8_t tbm_b = prof.tbm_b;
        const uint8_t tec_b = prof.tec_b;
        const uint8_t* rsc_base = costs + prof.cost_offset;
        const size_t stride = static_cast<size_t>(Q) * 32u;

        for (int s_idx = global_warp; s_idx < n_seqs; s_idx += total_warps) {
            int L = seq_lens[s_idx];
            if (L <= 0) continue;

            float tjb = logf(3.0f / (static_cast<float>(L) + 3.0f));
            int tjb_i = static_cast<int>(llround(-prof.scale_b * static_cast<double>(tjb)));
            uint8_t tjb_b = static_cast<uint8_t>(tjb_i < 0 ? 0 : (tjb_i > 255 ? 255 : tjb_i));

            uint8_t xJ = base_b;
            uint8_t xB = (base_b > tbm_b) ? static_cast<uint8_t>(base_b - tbm_b) : 0;

            for (int q = 0; q < Q; ++q) dp[q * 32 + lane] = 0;

            const uint8_t* seq_ptr = seqs + seq_offsets[s_idx];
            bool overflowed = false;

            for (int i = 0; i < L; ++i) {
                uint8_t sym = seq_ptr[i];
                if (sym >= kp) sym = unk;
                const uint8_t* rsc = rsc_base + static_cast<size_t>(sym) * stride;

                unsigned int last_u = static_cast<unsigned int>(dp[(Q - 1) * 32 + lane]);
                unsigned int shfl_u = __shfl_up_sync(0xffffffffu, last_u, 1);
                uint8_t sv = (lane == 0) ? xB : static_cast<uint8_t>(shfl_u);

                unsigned int xE_u = 0;
                for (int q = 0; q < Q; ++q) {
                    uint8_t v = (sv > xB) ? sv : xB;
                    unsigned int sum = static_cast<unsigned int>(v) + static_cast<unsigned int>(bias_b);
                    uint8_t sat = (sum > 255u) ? 255u : static_cast<uint8_t>(sum);
                    uint8_t c = rsc[q * 32 + lane];
                    uint8_t res = (sat > c) ? static_cast<uint8_t>(sat - c) : 0;
                    if (res > xE_u) xE_u = res;
                    uint8_t next_sv = dp[q * 32 + lane];
                    dp[q * 32 + lane] = res;
                    sv = next_sv;
                }

                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    unsigned int other = __shfl_xor_sync(0xffffffffu, xE_u, off);
                    if (other > xE_u) xE_u = other;
                }
                uint8_t xE = static_cast<uint8_t>(xE_u);
                if (xE == 255) {
                    overflowed = true;
                    break;
                }
                uint8_t xE_dec = (xE > tec_b) ? static_cast<uint8_t>(xE - tec_b) : 0;
                if (xE_dec > xJ) {
                    xJ = xE_dec;
                    uint8_t xJ_loop = (xJ > tjb_b) ? static_cast<uint8_t>(xJ - tjb_b) : 0;
                    uint8_t xB_cand = (base_b > xJ_loop) ? base_b : xJ_loop;
                    xB = (xB_cand > tbm_b) ? static_cast<uint8_t>(xB_cand - tbm_b) : 0;
                }
            }

            if (lane == 0) {
                bool passed = overflowed ? true : gpu_eval_msv_pval(prof, L, xJ, tjb_b, F1);
                if (passed) {
                    unsigned int slot = atomicAdd(out_count, 1u);
                    if (slot < max_out) {
                        out_pairs[slot] = {p_idx, s_idx};
                    }
                }
            }
        }
    }
}

static bool cuda_ok(cudaError_t err, const char* what, std::string& out_err) {
    if (err == cudaSuccess) return true;
    out_err = std::string("CUDA error during ") + what + ": " + cudaGetErrorString(err);
    return false;
}

class CudaBatchPrefilterBackend final : public IBatchPrefilterBackend {
public:
    ~CudaBatchPrefilterBackend() override { free_profile_cache(); }

    const char* name() const override { return name_.c_str(); }
    bool is_gpu() const override { return true; }
    bool supports_viterbi_stage() const override { return false; } // MSV stage on GPU; exact Forward/Viterbi on CPU libhmmer
    const IHmmPrefilterBackend* cpu_prefilter() const override { return cpu_fallback_.get(); }

    bool initialize(const BackendConfig& cfg, std::string& out_err) override {
        out_err.clear();
        if (!validate_backend_config(cfg, out_err)) return false;

        int dev_count = 0;
        cudaError_t ec = cudaGetDeviceCount(&dev_count);
        if (ec != cudaSuccess || dev_count <= 0) {
            out_err = "No CUDA-capable GPU detected (" + std::string(cudaGetErrorString(ec)) + ").";
            return false;
        }
        if (cfg.gpu_id >= dev_count) {
            out_err = "Requested --gpu-id " + std::to_string(cfg.gpu_id) +
                      " out of range (detected " + std::to_string(dev_count) + " CUDA device(s)).";
            return false;
        }
        if (!cuda_ok(cudaSetDevice(cfg.gpu_id), "cudaSetDevice", out_err)) return false;

        cudaDeviceProp prop{};
        if (!cuda_ok(cudaGetDeviceProperties(&prop, cfg.gpu_id), "cudaGetDeviceProperties", out_err)) {
            return false;
        }
        gpu_id_ = cfg.gpu_id;
        sm_count_ = prop.multiProcessorCount;
        std::ostringstream oss;
        oss << "CUDA(" << prop.name << ", GPU " << gpu_id_ << ")";
        name_ = oss.str();

        cpu_fallback_ = create_cpu_prefilter_backend(cfg.simd);
        if (!cpu_fallback_) {
            out_err = "Failed to initialize companion CPU SIMD backend for Tier-2 / profile prep.";
            return false;
        }
        initialized_ = true;
        return true;
    }

    bool filter_batch(
        const std::vector<const P7_OPROFILE*>& oprofiles,
        const std::vector<const PreparedProfile*>& prepped,
        const std::vector<const ESL_DSQ*>& dsqs,
        const std::vector<int>& seq_lens,
        const BackendConfig& cfg,
        std::vector<BatchCandidatePair>& out_candidates,
        std::string& out_err) const override
    {
        out_candidates.clear();
        out_err.clear();

        if (!initialized_) {
            out_err = "CudaBatchPrefilterBackend::filter_batch called before initialize().";
            return false;
        }
        if (!validate_backend_config(cfg, out_err)) return false;
        if (oprofiles.size() != prepped.size()) {
            out_err = "Mismatched profile arrays in CUDA filter_batch.";
            return false;
        }
        if (dsqs.size() != seq_lens.size()) {
            out_err = "Mismatched sequence arrays in CUDA filter_batch.";
            return false;
        }
        if (oprofiles.empty() || dsqs.empty()) return true;

        std::lock_guard<std::mutex> lk(mu_);
        if (!cuda_ok(cudaSetDevice(gpu_id_), "cudaSetDevice", out_err)) return false;

        // 1. Upload or reuse cached striped 32-way HMM profile tables on GPU
        if (!ensure_profiles_uploaded(oprofiles, out_err)) return false;

        // 2. Pack sequences contiguously (1-based dsq[1..L] -> 0-based flat buffer)
        const int n_seqs = static_cast<int>(dsqs.size());
        std::vector<uint64_t> h_seq_off(n_seqs, 0);
        uint64_t total_aa = 0;
        for (int s = 0; s < n_seqs; ++s) {
            if (seq_lens[s] < 0) {
                out_err = "Negative sequence length at index " + std::to_string(s);
                return false;
            }
            if (seq_lens[s] > 0 && !dsqs[s]) {
                out_err = "Null sequence pointer at index " + std::to_string(s);
                return false;
            }
            h_seq_off[s] = total_aa;
            total_aa += static_cast<uint64_t>(seq_lens[s]);
        }
        if (total_aa == 0) return true;

        std::vector<uint8_t> h_seqs(total_aa);
        for (int s = 0; s < n_seqs; ++s) {
            if (seq_lens[s] > 0) {
                std::memcpy(h_seqs.data() + h_seq_off[s], dsqs[s] + 1, static_cast<size_t>(seq_lens[s]));
            }
        }

        uint8_t* d_seqs = nullptr;
        uint64_t* d_seq_off = nullptr;
        int* d_seq_len = nullptr;
        BatchCandidatePair* d_out_pairs = nullptr;
        unsigned int* d_out_count = nullptr;
        uint8_t* d_large_ws = nullptr;

        auto cleanup = [&]() {
            if (d_seqs) cudaFree(d_seqs);
            if (d_seq_off) cudaFree(d_seq_off);
            if (d_seq_len) cudaFree(d_seq_len);
            if (d_out_pairs) cudaFree(d_out_pairs);
            if (d_out_count) cudaFree(d_out_count);
            if (d_large_ws) cudaFree(d_large_ws);
        };

        // Initial output buffer capacity: 5% of total pairs (min 65,536, capped by gpu_mem_mb)
        uint64_t total_pairs = static_cast<uint64_t>(oprofiles.size()) * static_cast<uint64_t>(n_seqs);
        uint64_t max_pairs_budget = (static_cast<uint64_t>(cfg.gpu_mem_mb) * 1024ull * 1024ull) / (2ull * sizeof(BatchCandidatePair));
        unsigned int cap = static_cast<unsigned int>(std::min<uint64_t>(
            std::max<uint64_t>(65536ull, total_pairs / 16ull + 4096ull),
            std::min<uint64_t>(total_pairs, std::max<uint64_t>(65536ull, max_pairs_budget))));

        if (!cuda_ok(cudaMalloc(&d_seqs, total_aa), "cudaMalloc(d_seqs)", out_err) ||
            !cuda_ok(cudaMalloc(&d_seq_off, static_cast<size_t>(n_seqs) * sizeof(uint64_t)), "cudaMalloc(d_seq_off)", out_err) ||
            !cuda_ok(cudaMalloc(&d_seq_len, static_cast<size_t>(n_seqs) * sizeof(int)), "cudaMalloc(d_seq_len)", out_err) ||
            !cuda_ok(cudaMalloc(&d_out_count, sizeof(unsigned int)), "cudaMalloc(d_out_count)", out_err) ||
            !cuda_ok(cudaMemcpy(d_seqs, h_seqs.data(), total_aa, cudaMemcpyHostToDevice), "H2D(seqs)", out_err) ||
            !cuda_ok(cudaMemcpy(d_seq_off, h_seq_off.data(), static_cast<size_t>(n_seqs) * sizeof(uint64_t), cudaMemcpyHostToDevice), "H2D(seq_off)", out_err) ||
            !cuda_ok(cudaMemcpy(d_seq_len, seq_lens.data(), static_cast<size_t>(n_seqs) * sizeof(int), cudaMemcpyHostToDevice), "H2D(seq_len)", out_err)) {
            cleanup();
            return false;
        }

        // Launch helper (re-runs once with exact count if initial output buffer overflows)
        auto run_kernels = [&](unsigned int cur_cap, unsigned int& actual_count) -> bool {
            if (d_out_pairs) { cudaFree(d_out_pairs); d_out_pairs = nullptr; }
            if (!cuda_ok(cudaMalloc(&d_out_pairs, static_cast<size_t>(cur_cap) * sizeof(BatchCandidatePair)), "cudaMalloc(d_out_pairs)", out_err)) {
                return false;
            }
            if (!cuda_ok(cudaMemset(d_out_count, 0, sizeof(unsigned int)), "cudaMemset(d_out_count)", out_err)) {
                return false;
            }

            if (n_reg_profs_ > 0) {
                dim3 block(kWarpsPerBlock * 32);
                dim3 grid((n_seqs + kWarpsPerBlock - 1) / kWarpsPerBlock, n_reg_profs_);
                msv_warp_reg_kernel<<<grid, block>>>(
                    d_profiles_, d_reg_indices_, n_reg_profs_, d_costs_,
                    d_seqs, d_seq_off, d_seq_len, n_seqs,
                    cfg.msv_f1, d_out_pairs, d_out_count, cur_cap);
                if (!cuda_ok(cudaGetLastError(), "msv_warp_reg_kernel launch", out_err)) return false;
            }

            if (n_large_profs_ > 0) {
                int blocks = std::min<int>(std::max(1, sm_count_ * 4), (n_seqs + kWarpsPerBlock - 1) / kWarpsPerBlock);
                size_t total_warps = static_cast<size_t>(blocks) * kWarpsPerBlock;
                size_t ws_bytes = total_warps * max_large_dp_bytes_;
                if (!d_large_ws) {
                    if (!cuda_ok(cudaMalloc(&d_large_ws, ws_bytes), "cudaMalloc(d_large_ws)", out_err)) return false;
                }
                dim3 block(kWarpsPerBlock * 32);
                dim3 grid(blocks);
                msv_warp_large_kernel<<<grid, block>>>(
                    d_profiles_, d_large_indices_, n_large_profs_, d_costs_,
                    d_seqs, d_seq_off, d_seq_len, n_seqs,
                    cfg.msv_f1, d_large_ws, max_large_dp_bytes_,
                    d_out_pairs, d_out_count, cur_cap);
                if (!cuda_ok(cudaGetLastError(), "msv_warp_large_kernel launch", out_err)) return false;
            }

            if (!cuda_ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize", out_err)) return false;
            if (!cuda_ok(cudaMemcpy(&actual_count, d_out_count, sizeof(unsigned int), cudaMemcpyDeviceToHost), "D2H(out_count)", out_err)) {
                return false;
            }
            return true;
        };

        unsigned int actual_count = 0;
        if (!run_kernels(cap, actual_count)) {
            cleanup();
            return false;
        }
        if (actual_count > cap) {
            // Buffer overflowed: allocate exact capacity and re-run once cleanly
            cap = actual_count;
            if (!run_kernels(cap, actual_count)) {
                cleanup();
                return false;
            }
        }

        if (actual_count > 0) {
            out_candidates.resize(actual_count);
            if (!cuda_ok(cudaMemcpy(out_candidates.data(), d_out_pairs,
                                    static_cast<size_t>(actual_count) * sizeof(BatchCandidatePair),
                                    cudaMemcpyDeviceToHost), "D2H(out_pairs)", out_err)) {
                cleanup();
                return false;
            }
        }

        cleanup();
        return true;
    }

private:
    void free_profile_cache() const {
        if (d_profiles_) { cudaFree(d_profiles_); d_profiles_ = nullptr; }
        if (d_costs_) { cudaFree(d_costs_); d_costs_ = nullptr; }
        if (d_reg_indices_) { cudaFree(d_reg_indices_); d_reg_indices_ = nullptr; }
        if (d_large_indices_) { cudaFree(d_large_indices_); d_large_indices_ = nullptr; }
        n_reg_profs_ = 0;
        n_large_profs_ = 0;
        max_large_dp_bytes_ = 0;
        cached_count_ = 0;
        cached_first_ = nullptr;
        cached_last_ = nullptr;
    }

    bool ensure_profiles_uploaded(const std::vector<const P7_OPROFILE*>& oprofiles, std::string& out_err) const {
        const size_t n = oprofiles.size();
        if (d_profiles_ && cached_count_ == n && cached_first_ == oprofiles.front() && cached_last_ == oprofiles.back()) {
            return true;
        }
        free_profile_cache();

        std::vector<CudaProfileMeta> h_meta(n);
        std::vector<int> h_reg, h_large;
        uint64_t total_cost_bytes = 0;

        for (size_t p = 0; p < n; ++p) {
            const P7_OPROFILE* om = oprofiles[p];
            if (!om || om->M <= 0 || !om->abc || om->abc->Kp <= 0 || !om->rbv) {
                out_err = "Invalid P7_OPROFILE at index " + std::to_string(p);
                return false;
            }
            int Q = (om->M + 31) / 32;
            int Kp = om->abc->Kp;
            int unk = static_cast<int>(esl_abc_XGetUnknown(om->abc));

            CudaProfileMeta m{};
            m.orig_idx = static_cast<int>(p);
            m.M = om->M;
            m.Q = Q;
            m.Kp = Kp;
            m.unknown_sym = static_cast<uint8_t>(std::clamp(unk, 0, Kp - 1));
            m.base_b = om->base_b;
            m.bias_b = om->bias_b;
            m.tbm_b = om->tbm_b;
            m.tec_b = om->tec_b;
            m.scale_b = om->scale_b;
            m.msv_mu = om->evparam[p7_MMU];
            m.msv_lambda = om->evparam[p7_MLAMBDA];
            m.cost_offset = total_cost_bytes;
            h_meta[p] = m;

            total_cost_bytes += static_cast<uint64_t>(Kp) * static_cast<uint64_t>(Q) * 32ull;
            if (Q <= kMaxRegQ) {
                h_reg.push_back(static_cast<int>(p));
            } else {
                h_large.push_back(static_cast<int>(p));
                max_large_dp_bytes_ = std::max<size_t>(max_large_dp_bytes_, static_cast<size_t>(Q) * 32u);
            }
        }

        std::vector<uint8_t> h_costs(total_cost_bytes, 255);
        for (size_t p = 0; p < n; ++p) {
            const P7_OPROFILE* om = oprofiles[p];
            const auto& m = h_meta[p];
            int Q_sse = std::max(2, (om->M + 15) / 16);
            for (int x = 0; x < m.Kp; ++x) {
                const uint8_t* src_sse = reinterpret_cast<const uint8_t*>(om->rbv[x]);
                if (!src_sse) continue;
                uint8_t* dst = h_costs.data() + m.cost_offset + static_cast<size_t>(x) * static_cast<size_t>(m.Q) * 32u;
                for (int k = 0; k < om->M; ++k) {
                    uint8_t cost = src_sse[(k % Q_sse) * 16 + (k / Q_sse)];
                    dst[(k % m.Q) * 32 + (k / m.Q)] = cost;
                }
            }
        }

        if (!cuda_ok(cudaMalloc(&d_profiles_, n * sizeof(CudaProfileMeta)), "cudaMalloc(d_profiles)", out_err) ||
            !cuda_ok(cudaMalloc(&d_costs_, total_cost_bytes), "cudaMalloc(d_costs)", out_err) ||
            !cuda_ok(cudaMemcpy(d_profiles_, h_meta.data(), n * sizeof(CudaProfileMeta), cudaMemcpyHostToDevice), "H2D(profiles)", out_err) ||
            !cuda_ok(cudaMemcpy(d_costs_, h_costs.data(), total_cost_bytes, cudaMemcpyHostToDevice), "H2D(costs)", out_err)) {
            free_profile_cache();
            return false;
        }

        n_reg_profs_ = static_cast<int>(h_reg.size());
        n_large_profs_ = static_cast<int>(h_large.size());
        if (n_reg_profs_ > 0) {
            if (!cuda_ok(cudaMalloc(&d_reg_indices_, h_reg.size() * sizeof(int)), "cudaMalloc(d_reg_indices)", out_err) ||
                !cuda_ok(cudaMemcpy(d_reg_indices_, h_reg.data(), h_reg.size() * sizeof(int), cudaMemcpyHostToDevice), "H2D(reg_indices)", out_err)) {
                free_profile_cache();
                return false;
            }
        }
        if (n_large_profs_ > 0) {
            if (!cuda_ok(cudaMalloc(&d_large_indices_, h_large.size() * sizeof(int)), "cudaMalloc(d_large_indices)", out_err) ||
                !cuda_ok(cudaMemcpy(d_large_indices_, h_large.data(), h_large.size() * sizeof(int), cudaMemcpyHostToDevice), "H2D(large_indices)", out_err)) {
                free_profile_cache();
                return false;
            }
        }

        cached_count_ = n;
        cached_first_ = oprofiles.front();
        cached_last_ = oprofiles.back();
        return true;
    }

    int gpu_id_ = 0;
    int sm_count_ = 1;
    bool initialized_ = false;
    std::string name_ = "CUDA(uninitialized)";
    std::unique_ptr<IHmmPrefilterBackend> cpu_fallback_;

    mutable std::mutex mu_;
    mutable CudaProfileMeta* d_profiles_ = nullptr;
    mutable uint8_t* d_costs_ = nullptr;
    mutable int* d_reg_indices_ = nullptr;
    mutable int* d_large_indices_ = nullptr;
    mutable int n_reg_profs_ = 0;
    mutable int n_large_profs_ = 0;
    mutable size_t max_large_dp_bytes_ = 0;
    mutable size_t cached_count_ = 0;
    mutable const P7_OPROFILE* cached_first_ = nullptr;
    mutable const P7_OPROFILE* cached_last_ = nullptr;
};

} // namespace

std::unique_ptr<IBatchPrefilterBackend> create_cuda_batch_backend() {
    return std::make_unique<CudaBatchPrefilterBackend>();
}

} // namespace omnilocus

#endif // OMNILOCUS_ENABLE_CUDA

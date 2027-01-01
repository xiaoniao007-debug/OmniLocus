#pragma once
#include <cstdint>
#include <memory>
#include <string>

extern "C" {
#include "easel.h"
#include "hmmer.h"
}

namespace omnilocus {

enum class SimdBackend {
    AUTO   = 0,
    SCALAR = 1,
    NEON   = 2,
    SSE2   = 3,
    AVX2   = 4,
    AVX512 = 5
};

SimdBackend detect_best_simd();
SimdBackend parse_simd_name(const std::string& s);
const char* simd_backend_name(SimdBackend b);
int simd_lane_width(SimdBackend b);
bool is_simd_supported(SimdBackend b);

// Opaque prepared profile handle owned by a prefilter backend
struct PreparedProfile {
    virtual ~PreparedProfile() = default;
    int orig_idx = 0;
    std::string name;
    std::string acc;
    double bit_cutoff = 0.0;
    bool is_tier1 = false;
    int M = 0;
    virtual size_t workspace_bytes() const = 0;
};

// Abstract prefilter backend (CPU Scalar / ARM64 NEON / x86 SSE2 / AVX2 / AVX-512)
class IHmmPrefilterBackend {
public:
    virtual ~IHmmPrefilterBackend() = default;
    virtual const char* name() const = 0;
    virtual int lane_width() const = 0;

    virtual std::unique_ptr<PreparedProfile> prepare_profile(
        const P7_OPROFILE* om, int orig_idx, double cutoff, bool is_tier1) const = 0;

    virtual uint8_t score_and_filter(
        const PreparedProfile& prof,
        const ESL_DSQ* dsq,
        int L,
        double F1,
        void* thread_workspace,
        bool& passed) const = 0;
};

std::unique_ptr<IHmmPrefilterBackend> create_cpu_prefilter_backend(SimdBackend requested = SimdBackend::AUTO);

} // namespace omnilocus

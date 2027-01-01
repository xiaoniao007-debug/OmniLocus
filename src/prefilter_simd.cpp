#include "omnilocus/prefilter_backend.hpp"
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>

extern "C" {
#include "esl_alphabet.h"
}

namespace omnilocus {

bool is_simd_supported(SimdBackend b) {
    if (b == SimdBackend::SCALAR || b == SimdBackend::AUTO) return true;
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
    if (b == SimdBackend::AVX512) {
        return __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl");
    }
    if (b == SimdBackend::AVX2) {
        return __builtin_cpu_supports("avx2");
    }
    if (b == SimdBackend::SSE2) {
        return true;
    }
    return false;
#elif defined(__aarch64__) || defined(__ARM_NEON)
    return b == SimdBackend::NEON;
#else
    return false;
#endif
}

SimdBackend detect_best_simd() {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl")) {
        return SimdBackend::AVX512;
    }
    if (__builtin_cpu_supports("avx2")) {
        return SimdBackend::AVX2;
    }
    return SimdBackend::SSE2;
#elif defined(__aarch64__) || defined(__ARM_NEON)
    return SimdBackend::NEON;
#else
    return SimdBackend::SCALAR;
#endif
}

SimdBackend parse_simd_name(const std::string& s) {
    std::string low = s;
    for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (low == "avx512") return SimdBackend::AVX512;
    if (low == "avx2")   return SimdBackend::AVX2;
    if (low == "sse2")   return SimdBackend::SSE2;
    if (low == "neon")   return SimdBackend::NEON;
    if (low == "scalar") return SimdBackend::SCALAR;
    return SimdBackend::AUTO;
}

const char* simd_backend_name(SimdBackend b) {
    switch (b) {
        case SimdBackend::AVX512: return "AVX-512 (64-way uint8)";
        case SimdBackend::AVX2:   return "AVX2 (32-way uint8)";
        case SimdBackend::SSE2:   return "SSE2 (16-way uint8)";
        case SimdBackend::NEON:   return "ARM64 NEON (16-way uint8)";
        case SimdBackend::SCALAR: return "Scalar (portable 1-way uint8)";
        default:                  return "AUTO";
    }
}

int simd_lane_width(SimdBackend b) {
    if (b == SimdBackend::AVX512) return 64;
    if (b == SimdBackend::AVX2)   return 32;
    if (b == SimdBackend::SSE2 || b == SimdBackend::NEON) return 16;
    return 1;
}

namespace {

struct CpuPreparedProfile : public PreparedProfile {
    int Q = 0;
    int W = 16;
    int Kp = 0;
    uint8_t unknown_sym = 0;
    double msv_mu = 0.0;
    double msv_lambda = 0.693147;
    double scale_b = 3.0 / 0.6931471805599453;
    uint8_t base_b = 190;
    uint8_t bias_b = 0;
    uint8_t tbm_b = 0;
    uint8_t tec_b = 3;
    uint8_t* rsc_aligned = nullptr;

    ~CpuPreparedProfile() override { if (rsc_aligned) free(rsc_aligned); }
    size_t workspace_bytes() const override { return static_cast<size_t>(Q) * static_cast<size_t>(W); }
};

inline bool eval_msv_pval(const CpuPreparedProfile& prof, int L, uint8_t xJ, uint8_t tjb_b, double F1) {
    if (L <= 0) return false;
    if (prof.scale_b <= 0.0 || !std::isfinite(prof.scale_b) ||
        !std::isfinite(prof.msv_lambda) || !std::isfinite(prof.msv_mu)) {
        return true;
    }
    double dL = static_cast<double>(L);
    double nullsc = dL * std::log(dL / (dL + 1.0)) + std::log(1.0 / (dL + 1.0));
    double raw_nats = (static_cast<double>(static_cast<int>(xJ) - static_cast<int>(prof.base_b)) - static_cast<double>(tjb_b)) / prof.scale_b
                      + dL * std::log(dL / (dL + 3.0))
                      + std::log(3.0 / (dL + 3.0));
    double sc_bits = (raw_nats - nullsc) / 0.6931471805599453;
    double arg = -prof.msv_lambda * (sc_bits - prof.msv_mu);
    double pval;
    if (!std::isfinite(arg)) {
        pval = (arg > 0.0) ? 1.0 : 0.0;
    } else if (arg > 700.0) {
        pval = 1.0;
    } else if (arg < -700.0) {
        pval = 0.0;
    } else {
        pval = -std::expm1(-std::exp(arg));
    }
    return pval <= F1;
}

// Portable 1-way uint8 saturating MSV DP (bit-exact reference across all CPU architectures)
uint8_t msv_scalar(const CpuPreparedProfile& prof, const ESL_DSQ* dsq, int L, double F1, void* dp_buf, bool& passed) {
    if (L <= 0 || !dsq || !dp_buf || prof.Q <= 0 || prof.Kp <= 0 || !prof.rsc_aligned) {
        passed = false;
        return prof.base_b;
    }
    const int Q = prof.Q;
    const uint8_t kp = static_cast<uint8_t>(prof.Kp);
    const uint8_t unk = prof.unknown_sym;
    const uint8_t base_b = prof.base_b, bias_b = prof.bias_b, tbm_b = prof.tbm_b, tec_b = prof.tec_b;
    float tjb = static_cast<float>(std::log(3.0 / (static_cast<double>(L) + 3.0)));
    uint8_t tjb_b = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(-prof.scale_b * tjb)), 0, 255));
    uint8_t xJ = base_b;
    uint8_t xB = (base_b > tbm_b) ? static_cast<uint8_t>(base_b - tbm_b) : 0;

    uint8_t* dp = static_cast<uint8_t*>(dp_buf);
    std::memset(dp, 0, static_cast<size_t>(Q));

    const size_t stride = static_cast<size_t>(Q);
    const uint8_t* rsc_base = prof.rsc_aligned;

    for (int i = 1; i <= L; ++i) {
        uint8_t sym = dsq[i];
        if (__builtin_expect(sym >= kp, 0)) sym = unk;
        const uint8_t* rsc = rsc_base + static_cast<size_t>(sym) * stride;
        uint8_t sv = xB;
        uint8_t xE = 0;
        for (int q = 0; q < Q; ++q) {
            uint8_t v = (sv > xB) ? sv : xB;
            unsigned sum = static_cast<unsigned>(v) + static_cast<unsigned>(bias_b);
            uint8_t sat = (sum > 255u) ? 255u : static_cast<uint8_t>(sum);
            uint8_t c = rsc[q];
            uint8_t res = (sat > c) ? static_cast<uint8_t>(sat - c) : 0;
            if (res > xE) xE = res;
            uint8_t next_sv = dp[q];
            dp[q] = res;
            sv = next_sv;
        }
        if (xE == 255) { passed = true; return 255; }
        uint8_t xE_dec = (xE > tec_b) ? static_cast<uint8_t>(xE - tec_b) : 0;
        if (xE_dec > xJ) {
            xJ = xE_dec;
            uint8_t xJ_loop = (xJ > tjb_b) ? static_cast<uint8_t>(xJ - tjb_b) : 0;
            uint8_t xB_cand = std::max(base_b, xJ_loop);
            xB = (xB_cand > tbm_b) ? static_cast<uint8_t>(xB_cand - tbm_b) : 0;
        }
    }
    passed = eval_msv_pval(prof, L, xJ, tjb_b, F1);
    return xJ;
}

#if defined(__aarch64__) || defined(__ARM_NEON)
uint8_t msv_neon(const CpuPreparedProfile& prof, const ESL_DSQ* dsq, int L, double F1, void* dp_buf, bool& passed) {
    if (L <= 0 || !dsq || !dp_buf || prof.Q <= 0 || prof.Kp <= 0 || !prof.rsc_aligned) {
        passed = false;
        return prof.base_b;
    }
    const int Q = prof.Q;
    const uint8_t kp = static_cast<uint8_t>(prof.Kp);
    const uint8_t unk = prof.unknown_sym;
    const uint8_t base_b = prof.base_b, tbm_b = prof.tbm_b, tec_b = prof.tec_b;
    float tjb = static_cast<float>(std::log(3.0 / (static_cast<double>(L) + 3.0)));
    uint8_t tjb_b = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(-prof.scale_b * tjb)), 0, 255));
    uint8_t xJ = base_b;
    uint8_t xB = (base_b > tbm_b) ? static_cast<uint8_t>(base_b - tbm_b) : 0;

    uint8x16_t* dp = static_cast<uint8x16_t*>(dp_buf);
    const uint8x16_t zero = vdupq_n_u8(0);
    const uint8x16_t biasv = vdupq_n_u8(prof.bias_b);
    uint8x16_t xBv = vdupq_n_u8(xB);
    for (int q = 0; q < Q; ++q) dp[q] = zero;

    const size_t stride = static_cast<size_t>(Q) * 16;
    const uint8_t* rsc_base = prof.rsc_aligned;

    for (int i = 1; i <= L; ++i) {
        uint8_t sym = dsq[i];
        if (__builtin_expect(sym >= kp, 0)) sym = unk;
        const uint8_t* rsc = rsc_base + static_cast<size_t>(sym) * stride;
        uint8x16_t sv = vextq_u8(zero, dp[Q - 1], 15);
        sv = vsetq_lane_u8(xB, sv, 0);
        uint8x16_t xEv = zero;
        for (int q = 0; q < Q; ++q) {
            sv = vmaxq_u8(sv, xBv);
            sv = vqaddq_u8(sv, biasv);
            uint8x16_t cv = vld1q_u8(rsc + static_cast<size_t>(q) * 16);
            sv = vqsubq_u8(sv, cv);
            xEv = vmaxq_u8(xEv, sv);
            uint8x16_t next_sv = dp[q];
            dp[q] = sv;
            sv = next_sv;
        }
        uint8_t xE = vmaxvq_u8(xEv);
        if (xE == 255) { passed = true; return 255; }
        uint8_t xE_dec = (xE > tec_b) ? static_cast<uint8_t>(xE - tec_b) : 0;
        if (xE_dec > xJ) {
            xJ = xE_dec;
            uint8_t xJ_loop = (xJ > tjb_b) ? static_cast<uint8_t>(xJ - tjb_b) : 0;
            uint8_t xB_cand = std::max(base_b, xJ_loop);
            xB = (xB_cand > tbm_b) ? static_cast<uint8_t>(xB_cand - tbm_b) : 0;
            xBv = vdupq_n_u8(xB);
        }
    }
    passed = eval_msv_pval(prof, L, xJ, tjb_b, F1);
    return xJ;
}
#endif

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("sse2")))
uint8_t msv_sse2(const CpuPreparedProfile& prof, const ESL_DSQ* dsq, int L, double F1, void* dp_buf, bool& passed) {
    if (L <= 0 || !dsq || !dp_buf || prof.Q <= 0 || prof.Kp <= 0 || !prof.rsc_aligned) {
        passed = false;
        return prof.base_b;
    }
    const int Q = prof.Q;
    const uint8_t kp = static_cast<uint8_t>(prof.Kp);
    const uint8_t unk = prof.unknown_sym;
    const uint8_t base_b = prof.base_b, tbm_b = prof.tbm_b, tec_b = prof.tec_b;
    float tjb = static_cast<float>(std::log(3.0 / (static_cast<double>(L) + 3.0)));
    uint8_t tjb_b = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(-prof.scale_b * tjb)), 0, 255));
    uint8_t xJ = base_b;
    uint8_t xB = (base_b > tbm_b) ? static_cast<uint8_t>(base_b - tbm_b) : 0;

    __m128i* dp = static_cast<__m128i*>(dp_buf);
    const __m128i zero = _mm_setzero_si128();
    const __m128i biasv = _mm_set1_epi8(static_cast<char>(prof.bias_b));
    __m128i xBv = _mm_set1_epi8(static_cast<char>(xB));
    for (int q = 0; q < Q; ++q) dp[q] = zero;

    const size_t stride = static_cast<size_t>(Q) * 16;
    const uint8_t* rsc_base = prof.rsc_aligned;

    for (int i = 1; i <= L; ++i) {
        uint8_t sym = dsq[i];
        if (__builtin_expect(sym >= kp, 0)) sym = unk;
        const uint8_t* rsc = rsc_base + static_cast<size_t>(sym) * stride;
        __m128i sv = _mm_slli_si128(dp[Q - 1], 1);
        sv = _mm_or_si128(sv, _mm_cvtsi32_si128(static_cast<int>(xB)));
        __m128i xEv = zero;
        for (int q = 0; q < Q; ++q) {
            sv = _mm_max_epu8(sv, xBv);
            sv = _mm_adds_epu8(sv, biasv);
            __m128i cv = _mm_load_si128(reinterpret_cast<const __m128i*>(rsc + static_cast<size_t>(q) * 16));
            sv = _mm_subs_epu8(sv, cv);
            xEv = _mm_max_epu8(xEv, sv);
            __m128i next_sv = dp[q];
            dp[q] = sv;
            sv = next_sv;
        }
        __m128i m = _mm_max_epu8(xEv, _mm_srli_si128(xEv, 8));
        m = _mm_max_epu8(m, _mm_srli_si128(m, 4));
        m = _mm_max_epu8(m, _mm_srli_si128(m, 2));
        m = _mm_max_epu8(m, _mm_srli_si128(m, 1));
        uint8_t xE = static_cast<uint8_t>(_mm_cvtsi128_si32(m));
        if (xE == 255) { passed = true; return 255; }
        uint8_t xE_dec = (xE > tec_b) ? static_cast<uint8_t>(xE - tec_b) : 0;
        if (xE_dec > xJ) {
            xJ = xE_dec;
            uint8_t xJ_loop = (xJ > tjb_b) ? static_cast<uint8_t>(xJ - tjb_b) : 0;
            uint8_t xB_cand = std::max(base_b, xJ_loop);
            xB = (xB_cand > tbm_b) ? static_cast<uint8_t>(xB_cand - tbm_b) : 0;
            xBv = _mm_set1_epi8(static_cast<char>(xB));
        }
    }
    passed = eval_msv_pval(prof, L, xJ, tjb_b, F1);
    return xJ;
}

__attribute__((target("avx2")))
uint8_t msv_avx2(const CpuPreparedProfile& prof, const ESL_DSQ* dsq, int L, double F1, void* dp_buf, bool& passed) {
    if (L <= 0 || !dsq || !dp_buf || prof.Q <= 0 || prof.Kp <= 0 || !prof.rsc_aligned) {
        passed = false;
        return prof.base_b;
    }
    const int Q = prof.Q;
    const uint8_t kp = static_cast<uint8_t>(prof.Kp);
    const uint8_t unk = prof.unknown_sym;
    const uint8_t base_b = prof.base_b, tbm_b = prof.tbm_b, tec_b = prof.tec_b;
    float tjb = static_cast<float>(std::log(3.0 / (static_cast<double>(L) + 3.0)));
    uint8_t tjb_b = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(-prof.scale_b * tjb)), 0, 255));
    uint8_t xJ = base_b;
    uint8_t xB = (base_b > tbm_b) ? static_cast<uint8_t>(base_b - tbm_b) : 0;

    __m256i* dp = static_cast<__m256i*>(dp_buf);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i biasv = _mm256_set1_epi8(static_cast<char>(prof.bias_b));
    __m256i xBv = _mm256_set1_epi8(static_cast<char>(xB));
    for (int q = 0; q < Q; ++q) dp[q] = zero;

    const size_t stride = static_cast<size_t>(Q) * 32;
    const uint8_t* rsc_base = prof.rsc_aligned;

    for (int i = 1; i <= L; ++i) {
        uint8_t sym = dsq[i];
        if (__builtin_expect(sym >= kp, 0)) sym = unk;
        const uint8_t* rsc = rsc_base + static_cast<size_t>(sym) * stride;
        __m256i last = dp[Q - 1];
        __m256i carry = _mm256_permute2x128_si256(last, zero, 0x08);
        __m256i sv = _mm256_alignr_epi8(last, carry, 15);
        sv = _mm256_or_si256(sv, _mm256_castsi128_si256(_mm_cvtsi32_si128(static_cast<int>(xB))));

        __m256i xEv = zero;
        for (int q = 0; q < Q; ++q) {
            sv = _mm256_max_epu8(sv, xBv);
            sv = _mm256_adds_epu8(sv, biasv);
            __m256i cv = _mm256_load_si256(reinterpret_cast<const __m256i*>(rsc + static_cast<size_t>(q) * 32));
            sv = _mm256_subs_epu8(sv, cv);
            xEv = _mm256_max_epu8(xEv, sv);
            __m256i next_sv = dp[q];
            dp[q] = sv;
            sv = next_sv;
        }
        __m128i m = _mm_max_epu8(_mm256_castsi256_si128(xEv), _mm256_extracti128_si256(xEv, 1));
        m = _mm_max_epu8(m, _mm_srli_si128(m, 8));
        m = _mm_max_epu8(m, _mm_srli_si128(m, 4));
        m = _mm_max_epu8(m, _mm_srli_si128(m, 2));
        m = _mm_max_epu8(m, _mm_srli_si128(m, 1));
        uint8_t xE = static_cast<uint8_t>(_mm_cvtsi128_si32(m));
        if (xE == 255) { passed = true; return 255; }
        uint8_t xE_dec = (xE > tec_b) ? static_cast<uint8_t>(xE - tec_b) : 0;
        if (xE_dec > xJ) {
            xJ = xE_dec;
            uint8_t xJ_loop = (xJ > tjb_b) ? static_cast<uint8_t>(xJ - tjb_b) : 0;
            uint8_t xB_cand = std::max(base_b, xJ_loop);
            xB = (xB_cand > tbm_b) ? static_cast<uint8_t>(xB_cand - tbm_b) : 0;
            xBv = _mm256_set1_epi8(static_cast<char>(xB));
        }
    }
    passed = eval_msv_pval(prof, L, xJ, tjb_b, F1);
    return xJ;
}

__attribute__((target("avx512bw,avx512vl")))
uint8_t msv_avx512(const CpuPreparedProfile& prof, const ESL_DSQ* dsq, int L, double F1, void* dp_buf, bool& passed) {
    if (L <= 0 || !dsq || !dp_buf || prof.Q <= 0 || prof.Kp <= 0 || !prof.rsc_aligned) {
        passed = false;
        return prof.base_b;
    }
    const int Q = prof.Q;
    const uint8_t kp = static_cast<uint8_t>(prof.Kp);
    const uint8_t unk = prof.unknown_sym;
    const uint8_t base_b = prof.base_b, tbm_b = prof.tbm_b, tec_b = prof.tec_b;
    float tjb = static_cast<float>(std::log(3.0 / (static_cast<double>(L) + 3.0)));
    uint8_t tjb_b = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(-prof.scale_b * tjb)), 0, 255));
    uint8_t xJ = base_b;
    uint8_t xB = (base_b > tbm_b) ? static_cast<uint8_t>(base_b - tbm_b) : 0;

    __m512i* dp = static_cast<__m512i*>(dp_buf);
    const __m512i zero = _mm512_setzero_si512();
    const __m512i biasv = _mm512_set1_epi8(static_cast<char>(prof.bias_b));
    const __m512i tecv = _mm512_set1_epi8(static_cast<char>(tec_b));
    const __m512i max_threshv = _mm512_set1_epi8(static_cast<char>(254));
    __m512i xBv = _mm512_set1_epi8(static_cast<char>(xB));
    __m512i threshv = _mm512_min_epu8(_mm512_adds_epu8(_mm512_set1_epi8(static_cast<char>(xJ)), tecv), max_threshv);
    for (int q = 0; q < Q; ++q) dp[q] = zero;

    const size_t stride = static_cast<size_t>(Q) * 64;
    const uint8_t* rsc_base = prof.rsc_aligned;

    for (int i = 1; i <= L; ++i) {
        uint8_t sym = dsq[i];
        if (__builtin_expect(sym >= kp, 0)) sym = unk;
        const uint8_t* rsc = rsc_base + static_cast<size_t>(sym) * stride;
        __m512i last = dp[Q - 1];
        __m512i prev128 = _mm512_alignr_epi32(last, zero, 12);
        __m512i sv = _mm512_alignr_epi8(last, prev128, 15);
        sv = _mm512_mask_mov_epi8(sv, 1ULL, xBv);

        __m512i xEv = zero;
        for (int q = 0; q < Q; ++q) {
            sv = _mm512_max_epu8(sv, xBv);
            sv = _mm512_adds_epu8(sv, biasv);
            __m512i cv = _mm512_load_si512(reinterpret_cast<const __m512i*>(rsc + static_cast<size_t>(q) * 64));
            sv = _mm512_subs_epu8(sv, cv);
            xEv = _mm512_max_epu8(xEv, sv);
            __m512i next_sv = dp[q];
            dp[q] = sv;
            sv = next_sv;
        }
        if (__builtin_expect(_mm512_cmpgt_epu8_mask(xEv, threshv) != 0, 0)) {
            __m256i m256 = _mm256_max_epu8(_mm512_castsi512_si256(xEv), _mm512_extracti64x4_epi64(xEv, 1));
            __m128i m = _mm_max_epu8(_mm256_castsi256_si128(m256), _mm256_extracti128_si256(m256, 1));
            m = _mm_max_epu8(m, _mm_srli_si128(m, 8));
            m = _mm_max_epu8(m, _mm_srli_si128(m, 4));
            m = _mm_max_epu8(m, _mm_srli_si128(m, 2));
            m = _mm_max_epu8(m, _mm_srli_si128(m, 1));
            uint8_t xE = static_cast<uint8_t>(_mm_cvtsi128_si32(m));
            if (xE == 255) { passed = true; return 255; }
            uint8_t xE_dec = (xE > tec_b) ? static_cast<uint8_t>(xE - tec_b) : 0;
            if (xE_dec > xJ) {
                xJ = xE_dec;
                threshv = _mm512_min_epu8(_mm512_adds_epu8(_mm512_set1_epi8(static_cast<char>(xJ)), tecv), max_threshv);
                uint8_t xJ_loop = (xJ > tjb_b) ? static_cast<uint8_t>(xJ - tjb_b) : 0;
                uint8_t xB_cand = std::max(base_b, xJ_loop);
                xB = (xB_cand > tbm_b) ? static_cast<uint8_t>(xB_cand - tbm_b) : 0;
                xBv = _mm512_set1_epi8(static_cast<char>(xB));
            }
        }
    }
    passed = eval_msv_pval(prof, L, xJ, tjb_b, F1);
    return xJ;
}
#endif

class CpuSimdPrefilterBackend : public IHmmPrefilterBackend {
public:
    explicit CpuSimdPrefilterBackend(SimdBackend b) : backend_(b) {}
    const char* name() const override { return simd_backend_name(backend_); }
    int lane_width() const override { return simd_lane_width(backend_); }

    std::unique_ptr<PreparedProfile> prepare_profile(
        const P7_OPROFILE* om, int orig_idx, double cutoff, bool is_tier1) const override {
        if (!om || om->M <= 0 || !om->abc || om->abc->Kp <= 0 || !om->rbv) {
            std::cerr << "[omnilocus] WARNING: invalid P7_OPROFILE passed to prepare_profile\n";
            return nullptr;
        }
        auto p = std::make_unique<CpuPreparedProfile>();
        p->orig_idx = orig_idx;
        p->name = om->name ? om->name : "";
        p->acc = om->acc ? om->acc : "";
        p->bit_cutoff = cutoff;
        p->is_tier1 = is_tier1;
        p->M = om->M;
        p->W = lane_width();
        p->Q = (om->M + p->W - 1) / p->W;
        p->msv_mu = om->evparam[p7_MMU];
        p->msv_lambda = om->evparam[p7_MLAMBDA];
        p->scale_b = om->scale_b;
        p->base_b = om->base_b;
        p->bias_b = om->bias_b;
        p->tbm_b = om->tbm_b;
        p->tec_b = om->tec_b;

        int Kp = om->abc->Kp;
        p->Kp = Kp;
        int unk = static_cast<int>(esl_abc_XGetUnknown(om->abc));
        p->unknown_sym = static_cast<uint8_t>(std::clamp(unk, 0, Kp - 1));

        size_t bytes = static_cast<size_t>(Kp) * static_cast<size_t>(p->Q) * static_cast<size_t>(p->W);
        if (posix_memalign(reinterpret_cast<void**>(&p->rsc_aligned), 64, std::max<size_t>(64, bytes)) != 0) {
            p->rsc_aligned = nullptr;
            std::cerr << "[omnilocus] ERROR: posix_memalign(" << bytes << ") failed in prepare_profile\n";
            return nullptr;
        }
        std::memset(p->rsc_aligned, 255, bytes);

        // libhmmer's SSE/NEON striped layout uses p7O_NQB(M) = max(2, (M + 15) / 16)
        int Q_sse = std::max(2, (om->M + 15) / 16);
        for (int x = 0; x < Kp; ++x) {
            const uint8_t* src_sse = reinterpret_cast<const uint8_t*>(om->rbv[x]);
            if (!src_sse) continue;
            uint8_t* dst = p->rsc_aligned + static_cast<size_t>(x) * static_cast<size_t>(p->Q) * static_cast<size_t>(p->W);
            for (int k = 0; k < om->M; ++k) {
                uint8_t cost = src_sse[(k % Q_sse) * 16 + (k / Q_sse)];
                dst[(k % p->Q) * p->W + (k / p->Q)] = cost;
            }
        }
        return p;
    }

    uint8_t score_and_filter(
        const PreparedProfile& prof, const ESL_DSQ* dsq, int L, double F1,
        void* thread_workspace, bool& passed) const override {
        const auto& cp = static_cast<const CpuPreparedProfile&>(prof);
#if defined(__x86_64__) || defined(_M_X64)
        if (backend_ == SimdBackend::AVX512) return msv_avx512(cp, dsq, L, F1, thread_workspace, passed);
        if (backend_ == SimdBackend::AVX2)   return msv_avx2(cp, dsq, L, F1, thread_workspace, passed);
        if (backend_ == SimdBackend::SSE2)   return msv_sse2(cp, dsq, L, F1, thread_workspace, passed);
#elif defined(__aarch64__) || defined(__ARM_NEON)
        if (backend_ == SimdBackend::NEON)   return msv_neon(cp, dsq, L, F1, thread_workspace, passed);
#endif
        return msv_scalar(cp, dsq, L, F1, thread_workspace, passed);
    }

private:
    SimdBackend backend_;
};

} // namespace

std::unique_ptr<IHmmPrefilterBackend> create_cpu_prefilter_backend(SimdBackend requested) {
    SimdBackend resolved = (requested == SimdBackend::AUTO) ? detect_best_simd() : requested;
    if (!is_simd_supported(resolved)) {
        SimdBackend fb = detect_best_simd();
        std::cerr << "[omnilocus] WARNING: requested SIMD backend '" << simd_backend_name(resolved)
                  << "' is not supported on this CPU; falling back to '" << simd_backend_name(fb) << "'.\n";
        resolved = fb;
    }
    return std::make_unique<CpuSimdPrefilterBackend>(resolved);
}

} // namespace omnilocus

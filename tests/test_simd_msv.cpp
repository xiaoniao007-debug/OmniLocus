#include "omnilocus/prefilter_backend.hpp"
#include <omp.h>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

extern "C" {
#include "esl_alphabet.h"
#include "esl_sq.h"
#include "esl_sqio.h"
}

using namespace omnilocus;

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    auto b_auto   = create_cpu_prefilter_backend(SimdBackend::AUTO);
    auto b_scalar = create_cpu_prefilter_backend(SimdBackend::SCALAR);
    auto b_sse    = create_cpu_prefilter_backend(SimdBackend::SSE2);
    auto b_avx2   = create_cpu_prefilter_backend(SimdBackend::AVX2);
    auto b_512    = create_cpu_prefilter_backend(SimdBackend::AVX512);
    auto b_neon   = create_cpu_prefilter_backend(SimdBackend::NEON);
    printf("[SIMD TEST 1] Auto-detected backend: %s (lanes=%d)\n", b_auto->name(), b_auto->lane_width());
    assert(b_scalar->lane_width() == 1);
#if defined(__x86_64__) || defined(_M_X64)
    assert(b_sse->lane_width() == 16);
    if (is_simd_supported(SimdBackend::AVX2)) assert(b_avx2->lane_width() == 32);
    if (is_simd_supported(SimdBackend::AVX512)) assert(b_512->lane_width() == 64);
#elif defined(__aarch64__) || defined(__ARM_NEON)
    assert(b_auto->lane_width() == 16 && b_neon->lane_width() == 16);
    (void)b_sse; (void)b_avx2; (void)b_512;
#else
    (void)b_sse; (void)b_avx2; (void)b_512; (void)b_neon;
#endif

    const char* env_as = std::getenv("OMNILOCUS_DB");
    const char* env_td = std::getenv("OMNILOCUS_TEST_DATA");
    std::string hmm_path_s = env_as ? (std::string(env_as) + "/data/bgc_seeds.hmm") : "";
    std::string faa_path_s = env_td ? (std::string(env_td) + "/scoelicolor_A32.faa") : "";
    if (hmm_path_s.empty() || !std::filesystem::exists(hmm_path_s) ||
        faa_path_s.empty() || !std::filesystem::exists(faa_path_s)) {
        printf("[SKIP] External HMM/FASTA MSV parity test (set OMNILOCUS_DB and OMNILOCUS_TEST_DATA)\n");
        printf("ALL SIMD MSV UNIT TESTS PASSED!\n");
        return 0;
    }
    const char* hmm_path = hmm_path_s.c_str();
    const char* faa_path = faa_path_s.c_str();

    ESL_ALPHABET* abc = esl_alphabet_Create(eslAMINO);
    P7_BG* bg = p7_bg_Create(abc);
    P7_HMMFILE* hfp = nullptr;
    assert(p7_hmmfile_Open(hmm_path, nullptr, &hfp, nullptr) == eslOK);

    std::vector<P7_OPROFILE*> oms;
    P7_HMM* hmm = nullptr;
    int idx = 0;
    while (p7_hmmfile_Read(hfp, &abc, &hmm) == eslOK) {
        if (idx % 10 == 0 || hmm->M < 35 || hmm->M > 1000) {
            P7_PROFILE* gm = p7_profile_Create(hmm->M, abc);
            p7_ProfileConfig(hmm, bg, gm, 400, p7_LOCAL);
            P7_OPROFILE* om = p7_oprofile_Create(gm->M, abc);
            p7_oprofile_Convert(gm, om);
            oms.push_back(om);
            p7_profile_Destroy(gm);
        }
        p7_hmm_Destroy(hmm);
        idx++;
    }
    p7_hmmfile_Close(hfp);

    ESL_SQFILE* sqfp = nullptr;
    assert(esl_sqfile_OpenDigital(abc, faa_path, eslSQFILE_FASTA, nullptr, &sqfp) == eslOK);
    std::vector<ESL_SQ*> seqs;
    while (seqs.size() < 500) {
        ESL_SQ* sq = esl_sq_CreateDigital(abc);
        if (esl_sqio_Read(sqfp, sq) == eslEOF) { esl_sq_Destroy(sq); break; }
        seqs.push_back(sq);
    }
    esl_sqfile_Close(sqfp);

    std::vector<std::unique_ptr<PreparedProfile>> p_sse, p_avx2, p_512;
    size_t max_ws = 64;
    for (size_t i = 0; i < oms.size(); ++i) {
        p_sse.push_back(b_sse->prepare_profile(oms[i], i, 20.0, true));
        p_avx2.push_back(b_avx2->prepare_profile(oms[i], i, 20.0, true));
        p_512.push_back(b_512->prepare_profile(oms[i], i, 20.0, true));
        max_ws = std::max({max_ws, p_sse.back()->workspace_bytes(), p_avx2.back()->workspace_bytes(), p_512.back()->workspace_bytes()});
    }

    void* ws = nullptr;
    assert(posix_memalign(&ws, 64, max_ws + 64) == 0);
    uint64_t checked = 0, mismatches = 0, passed_cnt = 0;
    for (size_t pi = 0; pi < oms.size(); ++pi) {
        for (size_t si = 0; si < seqs.size(); ++si) {
            bool ok1 = false, ok2 = false, ok3 = false;
            uint8_t s1 = b_sse->score_and_filter(*p_sse[pi], seqs[si]->dsq, (int)seqs[si]->n, 0.025, ws, ok1);
            uint8_t s2 = b_avx2->score_and_filter(*p_avx2[pi], seqs[si]->dsq, (int)seqs[si]->n, 0.025, ws, ok2);
            uint8_t s3 = b_512->score_and_filter(*p_512[pi], seqs[si]->dsq, (int)seqs[si]->n, 0.025, ws, ok3);
            if (s1 != s2 || s1 != s3 || ok1 != ok2 || ok1 != ok3) mismatches++;
            if (ok1) passed_cnt++;
            checked++;
        }
    }
    free(ws);
    printf("[SIMD TEST 2] Bit-exact IHmmPrefilterBackend (SSE2 == AVX2 == AVX-512) across %llu pairs: mismatches=%llu, passed=%llu\n",
           (unsigned long long)checked, (unsigned long long)mismatches, (unsigned long long)passed_cnt);
    assert(mismatches == 0);

    for (auto* om : oms) p7_oprofile_Destroy(om);
    for (auto* sq : seqs) esl_sq_Destroy(sq);
    p7_bg_Destroy(bg);
    esl_alphabet_Destroy(abc);
    printf("ALL SIMD BACKEND TESTS PASSED!\n");
    return 0;
}

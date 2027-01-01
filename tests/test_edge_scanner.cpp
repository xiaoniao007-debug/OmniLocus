#include "omnilocus/hmm_scanner.hpp"
#include "omnilocus/prefilter_backend.hpp"
#include <sys/stat.h>
#include <unistd.h>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>

extern "C" {
#include "easel.h"
#include "esl_alphabet.h"
#include "esl_sq.h"
#include "hmmer.h"
}

namespace fs = std::filesystem;
using namespace omnilocus;

namespace {

// Build a synthetic valid P7_HMM of arbitrary length M >= 1 (with E-value calibration params)
static P7_HMM* make_synthetic_hmm(ESL_ALPHABET* abc, int M, const char* name, uint32_t seed) {
    P7_HMM* hmm = p7_hmm_Create(M, abc);
    assert(hmm != nullptr);
    p7_hmm_SetName(hmm, const_cast<char*>(name));
    p7_hmm_SetAccession(hmm, const_cast<char*>(name));

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> udist(0.05f, 1.0f);

    // Initialize node 0 (begin) transitions
    hmm->t[0][p7H_MM] = 0.90f; hmm->t[0][p7H_MI] = 0.05f; hmm->t[0][p7H_MD] = 0.05f;
    hmm->t[0][p7H_IM] = 0.50f; hmm->t[0][p7H_II] = 0.50f;
    hmm->t[0][p7H_DM] = 0.50f; hmm->t[0][p7H_DD] = 0.50f;
    for (int x = 0; x < abc->K; ++x) hmm->ins[0][x] = 1.0f / (float)abc->K;

    for (int k = 1; k <= M; ++k) {
        float sum = 0.0f;
        int peak = (int)(rng() % abc->K);
        for (int x = 0; x < abc->K; ++x) {
            float v = (x == peak) ? 8.0f : udist(rng);
            hmm->mat[k][x] = v;
            sum += v;
        }
        for (int x = 0; x < abc->K; ++x) hmm->mat[k][x] /= sum;
        for (int x = 0; x < abc->K; ++x) hmm->ins[k][x] = 1.0f / (float)abc->K;

        if (k < M) {
            hmm->t[k][p7H_MM] = 0.90f; hmm->t[k][p7H_MI] = 0.05f; hmm->t[k][p7H_MD] = 0.05f;
            hmm->t[k][p7H_IM] = 0.50f; hmm->t[k][p7H_II] = 0.50f;
            hmm->t[k][p7H_DM] = 0.50f; hmm->t[k][p7H_DD] = 0.50f;
        } else {
            hmm->t[k][p7H_MM] = 0.95f; hmm->t[k][p7H_MI] = 0.05f; hmm->t[k][p7H_MD] = 0.0f;
            hmm->t[k][p7H_IM] = 0.50f; hmm->t[k][p7H_II] = 0.50f;
            hmm->t[k][p7H_DM] = 1.00f; hmm->t[k][p7H_DD] = 0.0f;
        }
    }

    hmm->evparam[p7_MMU]     = -5.0f;
    hmm->evparam[p7_MLAMBDA] =  0.693147f;
    hmm->evparam[p7_VMU]     = -5.0f;
    hmm->evparam[p7_VLAMBDA] =  0.693147f;
    hmm->evparam[p7_FTAU]    = -5.0f;
    hmm->evparam[p7_FLAMBDA] =  0.693147f;
    hmm->flags |= p7H_STATS;

    P7_BG* bg = p7_bg_Create(abc);
    p7_hmm_SetComposition(hmm);
    p7_hmm_SetConsensus(hmm, nullptr);
    p7_bg_Destroy(bg);
    return hmm;
}

// Build a consensus-like sequence from a P7_HMM so it generates real hits & high scores
static std::string consensus_seq(const P7_HMM* hmm, const ESL_ALPHABET* abc) {
    std::string s;
    s.reserve(hmm->M);
    for (int k = 1; k <= hmm->M; ++k) {
        int best_x = 0;
        float best_p = -1.0f;
        for (int x = 0; x < abc->K; ++x) {
            if (hmm->mat[k][x] > best_p) { best_p = hmm->mat[k][x]; best_x = x; }
        }
        s.push_back(abc->sym[best_x]);
    }
    return s;
}

static void write_text_file(const std::string& path, const std::string& data) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    assert(f.good());
    f.write(data.data(), (std::streamsize)data.size());
    f.close();
}

static std::string read_file_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    assert(f.good());
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static void write_hmms_ascii(const std::string& path, const std::vector<P7_HMM*>& hmms) {
    FILE* fp = std::fopen(path.c_str(), "wb");
    assert(fp != nullptr);
    for (auto* h : hmms) {
        assert(p7_hmmfile_WriteASCII(fp, -1, h) == eslOK);
    }
    assert(std::fclose(fp) == 0);
}

static void test_simd_boundaries(ESL_ALPHABET* abc) {
    auto b_sse  = create_cpu_prefilter_backend(SimdBackend::SSE2);
    auto b_avx2 = create_cpu_prefilter_backend(SimdBackend::AVX2);
    auto b_512  = create_cpu_prefilter_backend(SimdBackend::AVX512);

    // Null profile must return nullptr without crashing
    assert(b_sse->prepare_profile(nullptr, 0, 10.0, true) == nullptr);
    assert(b_avx2->prepare_profile(nullptr, 0, 10.0, true) == nullptr);
    assert(b_512->prepare_profile(nullptr, 0, 10.0, true) == nullptr);

    P7_BG* bg = p7_bg_Create(abc);
    const std::vector<int> hmm_lengths = {
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
        17, 31, 32, 33, 63, 64, 65, 6316
    };
    const std::vector<int> seq_lengths = {0, 1, 3, 15, 16, 63, 64, 65, 50000};

    // Build test sequences of each target length
    std::mt19937 rng(42);
    std::vector<ESL_SQ*> seqs;
    for (int L : seq_lengths) {
        ESL_SQ* sq = esl_sq_CreateDigital(abc);
        assert(esl_sq_GrowTo(sq, L) == eslOK);
        sq->dsq[0] = eslDSQ_SENTINEL;
        for (int i = 1; i <= L; ++i) sq->dsq[i] = (ESL_DSQ)(rng() % abc->K);
        sq->dsq[L + 1] = eslDSQ_SENTINEL;
        sq->n = L;
        seqs.push_back(sq);
    }

    // Also build a sequence with out-of-range / illegal dsq bytes to test OOB defense
    ESL_SQ* bad_sq = esl_sq_CreateDigital(abc);
    assert(esl_sq_GrowTo(bad_sq, 32) == eslOK);
    bad_sq->dsq[0] = eslDSQ_SENTINEL;
    for (int i = 1; i <= 32; ++i) bad_sq->dsq[i] = (i % 2 == 0) ? eslDSQ_ILLEGAL : eslDSQ_SENTINEL;
    bad_sq->dsq[33] = eslDSQ_SENTINEL;
    bad_sq->n = 32;

    uint64_t checked = 0;
    for (int M : hmm_lengths) {
        std::string nm = "syn_M" + std::to_string(M);
        P7_HMM* hmm = make_synthetic_hmm(abc, M, nm.c_str(), 1000u + (uint32_t)M);
        P7_PROFILE* gm = p7_profile_Create(M, abc);
        assert(p7_ProfileConfig(hmm, bg, gm, 400, p7_LOCAL) == eslOK);
        P7_OPROFILE* om = p7_oprofile_Create(M, abc);
        assert(p7_oprofile_Convert(gm, om) == eslOK);

        auto p_sse  = b_sse->prepare_profile(om, 0, 10.0, true);
        auto p_avx2 = b_avx2->prepare_profile(om, 0, 10.0, true);
        auto p_512  = b_512->prepare_profile(om, 0, 10.0, true);
        assert(p_sse && p_avx2 && p_512);

        size_t max_ws = std::max({p_sse->workspace_bytes(), p_avx2->workspace_bytes(), p_512->workspace_bytes()});
        void* ws = nullptr;
        assert(posix_memalign(&ws, 64, max_ws + 64) == 0);

        // 1) Test all extreme lengths L (including L=0 and L=50,000)
        for (size_t si = 0; si < seqs.size(); ++si) {
            int L = (int)seqs[si]->n;
            // Skip giant M=6316 x L=50000? No, test it! It's ~315M ops -> ~50ms!
            bool ok1 = false, ok2 = false, ok3 = false;
            uint8_t s1 = b_sse->score_and_filter(*p_sse, seqs[si]->dsq, L, 0.025, ws, ok1);
            uint8_t s2 = b_avx2->score_and_filter(*p_avx2, seqs[si]->dsq, L, 0.025, ws, ok2);
            uint8_t s3 = b_512->score_and_filter(*p_512, seqs[si]->dsq, L, 0.025, ws, ok3);
            assert(s1 == s2 && s1 == s3);
            assert(ok1 == ok2 && ok1 == ok3);
            if (L == 0) assert(!ok1);
            checked++;
        }

        // 2) Test consensus self-hit (exercises high scores & xE == 255 overflow path!)
        {
            std::string cons = consensus_seq(hmm, abc);
            // Repeat consensus for short M to push xE toward 255
            std::string rep = cons;
            while (rep.size() < 200 && M <= 65) rep += cons;
            ESL_SQ* csq = esl_sq_CreateDigital(abc);
            assert(esl_sq_GrowTo(csq, (int64_t)rep.size()) == eslOK);
            assert(esl_abc_Digitize(abc, rep.c_str(), csq->dsq) == eslOK);
            csq->n = (int64_t)rep.size();

            bool ok1 = false, ok2 = false, ok3 = false;
            uint8_t s1 = b_sse->score_and_filter(*p_sse, csq->dsq, (int)csq->n, 0.025, ws, ok1);
            uint8_t s2 = b_avx2->score_and_filter(*p_avx2, csq->dsq, (int)csq->n, 0.025, ws, ok2);
            uint8_t s3 = b_512->score_and_filter(*p_512, csq->dsq, (int)csq->n, 0.025, ws, ok3);
            assert(s1 == s2 && s1 == s3);
            assert(ok1 == ok2 && ok1 == ok3);

            // Cross-check M <= 16 against libhmmer's own p7_MSVFilter to prove Q_sse = max(2, (M+15)/16) fix!
            if (M <= 16) {
                P7_OMX* ox = p7_omx_Create(M, 0, 0);
                p7_oprofile_ReconfigLength(om, csq->n);
                float lib_sc = 0.0f;
                int st = p7_MSVFilter(csq->dsq, csq->n, om, ox, &lib_sc);
                // If libhmmer overflows (eslERANGE), our backend must also hit 255 & pass
                if (st == eslERANGE) {
                    assert(ok1 == true);
                } else {
                    assert(st == eslOK);
                    float nullsc = 0.0f;
                    p7_bg_SetLength(bg, csq->n);
                    p7_bg_NullOne(bg, csq->dsq, csq->n, &nullsc);
                    double lib_bits = ((double)lib_sc - (double)nullsc) / 0.6931471805599453;
                    double lib_pval = -std::expm1(-std::exp(-om->evparam[p7_MLAMBDA] * (lib_bits - om->evparam[p7_MMU])));
                    bool lib_ok = (lib_pval <= 0.025);
                    assert(ok1 == lib_ok);
                }
                p7_omx_Destroy(ox);
            }
            esl_sq_Destroy(csq);
            checked++;
        }

        // 3) Test out-of-range dsq bytes and nullptr safety (zero OOB reads!)
        {
            bool ok1 = false, ok2 = false, ok3 = false;
            uint8_t s1 = b_sse->score_and_filter(*p_sse, bad_sq->dsq, (int)bad_sq->n, 0.025, ws, ok1);
            uint8_t s2 = b_avx2->score_and_filter(*p_avx2, bad_sq->dsq, (int)bad_sq->n, 0.025, ws, ok2);
            uint8_t s3 = b_512->score_and_filter(*p_512, bad_sq->dsq, (int)bad_sq->n, 0.025, ws, ok3);
            assert(s1 == s2 && s1 == s3 && ok1 == ok2 && ok1 == ok3);

            bool n1 = true, n2 = true, n3 = true;
            uint8_t sn1 = b_sse->score_and_filter(*p_sse, nullptr, 10, 0.025, ws, n1);
            uint8_t sn2 = b_avx2->score_and_filter(*p_avx2, nullptr, 10, 0.025, ws, n2);
            uint8_t sn3 = b_512->score_and_filter(*p_512, nullptr, 10, 0.025, ws, n3);
            assert(!n1 && !n2 && !n3 && sn1 == sn2 && sn1 == sn3);
            checked += 2;
        }

        free(ws);
        p7_oprofile_Destroy(om);
        p7_profile_Destroy(gm);
        p7_hmm_Destroy(hmm);
    }

    esl_sq_Destroy(bad_sq);
    for (auto* sq : seqs) esl_sq_Destroy(sq);
    p7_bg_Destroy(bg);
    printf("[EDGE TEST 1] SIMD boundary & bit-exactness (M=1..16,17,31..33,63..65,6316 x L=0..50000 + OOB/overflow): %llu checks PASSED\n",
           (unsigned long long)checked);
}

static void test_missing_and_unreadable_db() {
    auto backend = create_cpu_prefilter_backend(SimdBackend::AUTO);
    TwoStageHmmScanner scanner(*backend, 0.025);

    TierPlan plan;
    plan.tier1_hmms.insert("H1");
    plan.hmm_cutoffs["H1"] = 10.0;

    std::vector<ContigSeq> contigs = {{"ctg1", "", "ATGATGATG", false}};
    std::vector<std::vector<CDSInfo>> cds = {{{"cds1", "ctg1", 0, 9, 1, "ACDEFGHIKLMNPQRSTVWY"}}};

    // 1) Missing file
    {
        auto idx = scanner.prepare_index("/tmp/omnilocus_definitely_missing_hmm_db_99999.hmm", plan, 2);
        assert(idx.num_tier1_hmms() == 0 && idx.num_total_hmms() == 0);
        ScanStats st;
        auto hits = scanner.scan_with_index(idx, contigs, cds, 2, st);
        assert(hits.size() == 1 && hits[0].empty());
    }

    // 2) Empty path
    {
        auto idx = scanner.prepare_index("", plan, 2);
        assert(idx.num_tier1_hmms() == 0 && idx.num_total_hmms() == 0);
    }

    // 3) Unreadable file (skip chmod assertion if running as root)
    std::string tmp_dir = "/tmp/omnilocus_edge_unreadable_" + std::to_string(::getpid());
    fs::create_directories(tmp_dir);
    std::string bad_file = tmp_dir + "/no_read.hmm";
    write_text_file(bad_file, "HMMER3/f [3.3.2]\n");
    if (::geteuid() != 0) {
        assert(::chmod(bad_file.c_str(), 0000) == 0);
        auto idx = scanner.prepare_index(bad_file, plan, 2);
        assert(idx.num_tier1_hmms() == 0 && idx.num_total_hmms() == 0);
        ::chmod(bad_file.c_str(), 0644);

        std::string bad_dir = tmp_dir + "/no_read_dir";
        fs::create_directories(bad_dir);
        assert(::chmod(bad_dir.c_str(), 0000) == 0);
        auto idx2 = scanner.prepare_index(bad_dir, plan, 2);
        assert(idx2.num_tier1_hmms() == 0 && idx2.num_total_hmms() == 0);
        ::chmod(bad_dir.c_str(), 0755);
    }
    fs::remove_all(tmp_dir);
    printf("[EDGE TEST 2] Missing/empty/unreadable HMM DB (no std::exit(1), clean empty return): PASSED\n");
}

static void test_cache_and_malformed_hmm_resilience(ESL_ALPHABET* abc) {
    std::string work = "/tmp/omnilocus_edge_cache_" + std::to_string(::getpid());
    fs::remove_all(work);
    fs::create_directories(work);

    P7_HMM* h1 = make_synthetic_hmm(abc, 60, "T1_A", 101);
    P7_HMM* h2 = make_synthetic_hmm(abc, 55, "T1_B", 202);
    P7_HMM* h3 = make_synthetic_hmm(abc, 50, "T2_C", 303);

    std::string seq1 = consensus_seq(h1, abc);
    std::string seq3 = consensus_seq(h3, abc);

    // Single-file HMM DB
    std::string db_file = work + "/mini.hmm";
    write_hmms_ascii(db_file, {h1, h2, h3});

    TierPlan plan;
    plan.tier1_hmms = {"T1_A", "T1_B"};
    plan.hmm_cutoffs = {{"T1_A", 15.0}, {"T1_B", 15.0}, {"T2_C", 15.0}};
    plan.triggers.push_back({"trig1", 5000, {"T1_A"}, {"T2_C"}, -1});

    std::vector<ContigSeq> contigs = {{"ctg1", "", std::string(2000, 'A'), false}};
    std::vector<std::vector<CDSInfo>> cds = {{
        {"g1", "ctg1", 0, 180, 1, seq1},
        {"g2", "ctg1", 300, 450, 1, seq3}
    }};

    auto backend = create_cpu_prefilter_backend(SimdBackend::AUTO);
    TwoStageHmmScanner scanner(*backend, 0.025);

    std::string cache_dir = work + "/cache";
    // Cold load -> writes cache
    auto idx_cold = scanner.prepare_index(db_file, plan, 2, cache_dir, "test");
    assert(!idx_cold.loaded_from_cache());
    assert(idx_cold.num_tier1_hmms() == 2 && idx_cold.num_total_hmms() == 3);
    ScanStats st_cold;
    auto hits_cold = scanner.scan_with_index(idx_cold, contigs, cds, 2, st_cold);
    assert(hits_cold.size() == 1 && hits_cold[0].size() >= 2); // T1_A on g1 and T2_C on g2

    // Warm load -> hits cache
    auto idx_warm = scanner.prepare_index(db_file, plan, 2, cache_dir, "test");
    assert(idx_warm.loaded_from_cache());
    assert(idx_warm.num_tier1_hmms() == 2 && idx_warm.num_total_hmms() == 3);
    ScanStats st_warm;
    auto hits_warm = scanner.scan_with_index(idx_warm, contigs, cds, 2, st_warm);
    assert(hits_warm[0].size() == hits_cold[0].size());

    // Locate cache files
    std::string olhmm_path, keys_path;
    for (const auto& e : fs::directory_iterator(cache_dir)) {
        if (e.path().extension() == ".olhmm") olhmm_path = e.path().string();
        if (e.path().extension() == ".keys")  keys_path  = e.path().string();
    }
    assert(!olhmm_path.empty() && !keys_path.empty());
    std::string orig_olhmm = read_file_bytes(olhmm_path);
    std::string orig_keys  = read_file_bytes(keys_path);

    auto verify_fallback = [&](const char* label) {
        auto idx = scanner.prepare_index(db_file, plan, 2, cache_dir, "test");
        assert(!idx.loaded_from_cache());
        assert(idx.num_tier1_hmms() == 2 && idx.num_total_hmms() == 3);
        ScanStats st;
        auto hits = scanner.scan_with_index(idx, contigs, cds, 2, st);
        assert(hits[0].size() == hits_cold[0].size());
        (void)label;
    };

    // Case 1: Zero-byte .olhmm
    write_text_file(olhmm_path, "");
    write_text_file(keys_path, orig_keys);
    verify_fallback("zero-byte .olhmm");

    // Case 2: Truncated .olhmm (half length)
    write_text_file(olhmm_path, orig_olhmm.substr(0, orig_olhmm.size() / 2));
    write_text_file(keys_path, orig_keys);
    verify_fallback("truncated .olhmm");

    // Case 3: Garbage .olhmm
    write_text_file(olhmm_path, "GARBAGE_BINARY_CACHE_DATA_0123456789");
    write_text_file(keys_path, orig_keys);
    verify_fallback("garbage .olhmm");

    // Case 4: Zero-byte .keys
    write_text_file(olhmm_path, orig_olhmm);
    write_text_file(keys_path, "");
    verify_fallback("zero-byte .keys");

    // Case 5: Garbage .keys (no tab / invalid flag)
    write_text_file(olhmm_path, orig_olhmm);
    write_text_file(keys_path, "not_valid_keys_line\n9\tbad_flag\n");
    verify_fallback("garbage .keys");

    // Case 6: Mismatched count in .keys (extra key)
    write_text_file(olhmm_path, orig_olhmm);
    write_text_file(keys_path, orig_keys + "1\tEXTRA_FAKE_HMM\n");
    verify_fallback("mismatched .keys");

    // Case 7: Orphaned .olhmm (missing .keys)
    write_text_file(olhmm_path, orig_olhmm);
    fs::remove(keys_path);
    verify_fallback("orphaned .olhmm");

    // Case 8: Unwritable cache_dir (regular file passed as cache_dir, and read-only dir)
    std::string file_as_dir = work + "/not_a_dir";
    write_text_file(file_as_dir, "block");
    {
        auto idx = scanner.prepare_index(db_file, plan, 2, file_as_dir, "test");
        assert(!idx.loaded_from_cache());
        assert(idx.num_tier1_hmms() == 2 && idx.num_total_hmms() == 3);
    }
    if (::geteuid() != 0) {
        std::string ro_dir = work + "/ro_cache";
        fs::create_directories(ro_dir);
        assert(::chmod(ro_dir.c_str(), 0555) == 0);
        auto idx = scanner.prepare_index(db_file, plan, 2, ro_dir + "/sub", "test");
        assert(!idx.loaded_from_cache());
        assert(idx.num_tier1_hmms() == 2 && idx.num_total_hmms() == 3);
        ::chmod(ro_dir.c_str(), 0755);
    }

    // Case 9: Directory-mode HMM DB with malformed, truncated, and zero-byte .hmm files (both T1 and lazy T2)
    std::string dir_db = work + "/dir_db";
    fs::create_directories(dir_db);
    write_hmms_ascii(dir_db + "/T1_A.hmm", {h1});
    write_text_file(dir_db + "/T1_EMPTY.hmm", "");
    write_text_file(dir_db + "/T1_GARBAGE.hmm", "THIS IS NOT AN HMM\n");
    {
        // Truncated valid HMM
        std::string full_h2 = read_file_bytes(db_file);
        write_text_file(dir_db + "/T1_TRUNC.hmm", full_h2.substr(0, 120));
    }
    write_hmms_ascii(dir_db + "/T2_C.hmm", {h3});
    write_text_file(dir_db + "/T2_BAD.hmm", "CORRUPT_T2");

    TierPlan dir_plan;
    dir_plan.tier1_hmms = {"T1_A", "T1_EMPTY", "T1_GARBAGE", "T1_TRUNC"};
    dir_plan.hmm_cutoffs = {{"T1_A", 15.0}, {"T2_C", 15.0}, {"T2_BAD", 15.0}};
    dir_plan.triggers.push_back({"trig_dir", 5000, {"T1_A"}, {"T2_C", "T2_BAD"}, -1});

    {
        auto idx = scanner.prepare_index(dir_db, dir_plan, 2);
        assert(idx.num_tier1_hmms() == 1); // Only T1_A succeeded; 3 malformed skipped cleanly
        ScanStats st;
        auto hits = scanner.scan_with_index(idx, contigs, cds, 2, st);
        assert(hits.size() == 1 && hits[0].size() >= 2); // T1_A + lazy-loaded T2_C; T2_BAD skipped cleanly
    }

    // Case 10: Single-file DB with trailing truncated HMM
    std::string trunc_db = work + "/trunc.hmm";
    write_text_file(trunc_db, read_file_bytes(db_file) + "HMMER3/f [3.3.2]\nNAME TRUNCATED_LAST\nLENG 50\n");
    {
        auto idx = scanner.prepare_index(trunc_db, plan, 2);
        assert(idx.num_tier1_hmms() == 2 && idx.num_total_hmms() == 3);
    }

    p7_hmm_Destroy(h1);
    p7_hmm_Destroy(h2);
    p7_hmm_Destroy(h3);
    fs::remove_all(work);
    printf("[EDGE TEST 3] .olhmm binary cache resilience + unwritable cache-dir + malformed dir/file .hmm: PASSED\n");
}

static void test_degenerate_sequences_and_concurrency(ESL_ALPHABET* abc) {
    std::string work = "/tmp/omnilocus_edge_degen_" + std::to_string(::getpid());
    fs::remove_all(work);
    fs::create_directories(work);

    P7_HMM* h1 = make_synthetic_hmm(abc, 40, "H_DEGEN", 777);
    std::string db_file = work + "/degen.hmm";
    write_hmms_ascii(db_file, {h1});
    std::string cons = consensus_seq(h1, abc);

    TierPlan plan;
    plan.tier1_hmms = {"H_DEGEN"};
    plan.hmm_cutoffs = {{"H_DEGEN", 15.0}};

    auto backend = create_cpu_prefilter_backend(SimdBackend::AUTO);
    TwoStageHmmScanner scanner(*backend, 0.025);
    auto idx = scanner.prepare_index(db_file, plan, 2);
    assert(idx.num_tier1_hmms() == 1);

    // 1) Degenerate translations: empty, L=1, all-X, all-U, lowercase, illegal/non-ASCII symbols, giant 50k NRPS/PKS
    std::string lower_cons = cons;
    for (char& c : lower_cons) c = (char)std::tolower((unsigned char)c);
    std::string weird = "ACDE?!123 *-~\xff\x80" + cons;
    std::string giant(50000, 'A');
    giant.replace(25000, cons.size(), cons);

    std::vector<ContigSeq> contigs = {{"ctg1", "", std::string(1000, 'A'), false}};
    std::vector<std::vector<CDSInfo>> cds = {{
        {"empty",   "ctg1", 0,   0,   1, ""},
        {"len1",    "ctg1", 1,   4,   1, "M"},
        {"all_X",   "ctg1", 10,  110, 1, std::string(100, 'X')},
        {"all_U",   "ctg1", 120, 220, 1, std::string(100, 'U')},
        {"lower",   "ctg1", 230, 350, 1, lower_cons},
        {"weird",   "ctg1", 360, 500, 1, weird},
        {"giant50k","ctg1", 510, 999, 1, giant}
    }};

    ScanStats st;
    auto hits = scanner.scan_with_index(idx, contigs, cds, 4, st);
    assert(hits.size() == 1 && st.total_cds == 7);
    bool found_lower = false, found_weird = false, found_giant = false;
    for (const auto& h : hits[0]) {
        assert(std::isfinite(h.bitscore) && std::isfinite(h.evalue));
        if (h.cds_id == "lower") found_lower = true;
        if (h.cds_id == "weird") found_weird = true;
        if (h.cds_id == "giant50k") found_giant = true;
    }
    assert(found_lower && found_weird && found_giant);

    // 2) Empty contigs, 0 CDSs, mismatched per_contig_cds size, 0 Tier-1 HMMs, 0 triggers, threads <= 0
    {
        ScanStats st0;
        auto h_empty = scanner.scan_with_index(idx, {}, {}, 2, st0);
        assert(h_empty.empty() && st0.total_cds == 0);

        std::vector<std::vector<CDSInfo>> zero_cds(1);
        auto h_zero = scanner.scan_with_index(idx, contigs, zero_cds, 0, st0);
        assert(h_zero.size() == 1 && h_zero[0].empty() && st0.total_cds == 0);

        // Mismatched per_contig_cds (smaller than contigs)
        std::vector<ContigSeq> two_ctgs = {{"c1", "", "AAA", false}, {"c2", "", "AAA", false}};
        auto h_mis = scanner.scan_with_index(idx, two_ctgs, zero_cds, -2, st0);
        assert(h_mis.size() == 2 && h_mis[0].empty() && h_mis[1].empty());

        // 0 Tier-1 HMMs & 0 triggers
        TierPlan empty_plan;
        auto idx_empty = scanner.prepare_index(db_file, empty_plan, 0);
        assert(idx_empty.num_tier1_hmms() == 0 && idx_empty.num_total_hmms() == 0);
        auto h_not1 = scanner.scan_with_index(idx_empty, contigs, cds, 2, st0);
        assert(h_not1.size() == 1 && h_not1[0].empty());
    }

    // 3) Thread-safe idempotent p7_FLogsumInit() & concurrent prepare_index/scan_with_index (4 threads)
    {
        std::vector<std::thread> workers;
        for (int t = 0; t < 4; ++t) {
            workers.emplace_back([&]() {
                auto loc_idx = scanner.prepare_index(db_file, plan, 1);
                assert(loc_idx.num_tier1_hmms() == 1);
                ScanStats lst;
                auto lh = scanner.scan_with_index(loc_idx, contigs, cds, 1, lst);
                assert(lh.size() == 1 && lh[0].size() == hits[0].size());
            });
        }
        for (auto& w : workers) w.join();
    }

    p7_hmm_Destroy(h1);
    fs::remove_all(work);
    printf("[EDGE TEST 4] Degenerate sequences (all-X/U/lowercase/illegal/50k) + empty/0-CDS/0-T1 + 4T concurrency: PASSED\n");
}

} // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    ESL_ALPHABET* abc = esl_alphabet_Create(eslAMINO);
    assert(abc != nullptr);

    test_simd_boundaries(abc);
    test_missing_and_unreadable_db();
    test_cache_and_malformed_hmm_resilience(abc);
    test_degenerate_sequences_and_concurrency(abc);

    esl_alphabet_Destroy(abc);
    printf("ALL EDGE SCANNER TESTS PASSED!\n");
    return 0;
}

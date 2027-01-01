#include "omnilocus/backend_factory.hpp"
#include "omnilocus/system_registry.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace omnilocus;

static bool run_parse(const std::vector<std::string>& args, RunConfig& cfg, std::string& err) {
    SystemRegistry reg;
    std::vector<char*> argv;
    argv.reserve(args.size());
    for (const auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
    return parse_cli_args(static_cast<int>(argv.size()), argv.data(), reg, cfg, err);
}

static void test_backend_name_parsing() {
    ComputeBackend b = ComputeBackend::CPU;
    assert(parse_backend_name("cpu", b) && b == ComputeBackend::CPU);
    assert(parse_backend_name("CPU", b) && b == ComputeBackend::CPU);
    assert(parse_backend_name("  cuda  ", b) && b == ComputeBackend::CUDA);
    assert(parse_backend_name("AuTo", b) && b == ComputeBackend::AUTO);
    assert(!parse_backend_name("", b));
    assert(!parse_backend_name("   ", b));
    assert(!parse_backend_name("gpu", b));
    assert(!parse_backend_name("rocm", b));
    assert(!parse_backend_name("cuda0", b));

    assert(std::string(backend_name(ComputeBackend::CPU)) == "cpu");
    assert(std::string(backend_name(ComputeBackend::CUDA)) == "cuda");
    assert(std::string(backend_name(ComputeBackend::AUTO)) == "auto");
#ifndef OMNILOCUS_ENABLE_CUDA
    assert(!is_cuda_compiled());
#endif
    std::printf("[PASS] test_backend_name_parsing\n");
}

static void test_cli_backend_flags() {
    RunConfig cfg;
    std::string err;

    // 1. Defaults
    assert(run_parse({"omnilocus", "-i", "g.fna", "-o", "out"}, cfg, err));
    assert(cfg.backend_str == "cpu");
    assert(cfg.gpu_id == 0);
    assert(cfg.gpu_mem_mb == 2048);
    assert(cfg.enable_gpu_viterbi == true);

    // 2. Valid explicit flags (case-insensitive backend, boundary values)
    assert(run_parse({"omnilocus", "-i", "g.fna", "-o", "out",
                      "--backend", "AUTO", "--gpu-id", "3", "--gpu-mem-mb", "64", "--no-gpu-viterbi"}, cfg, err));
    assert(cfg.backend_str == "auto");
    assert(cfg.gpu_id == 3);
    assert(cfg.gpu_mem_mb == 64);
    assert(cfg.enable_gpu_viterbi == false);

    assert(run_parse({"omnilocus", "-i", "g.fna", "-o", "out",
                      "--backend", "CUDA", "--gpu-id", "0", "--gpu-mem-mb", "262144"}, cfg, err));
    assert(cfg.backend_str == "cuda");
    assert(cfg.gpu_id == 0);
    assert(cfg.gpu_mem_mb == 262144);
    assert(cfg.enable_gpu_viterbi == true);

    // 3. Invalid --backend values
    assert(!run_parse({"omnilocus", "-i", "g.fna", "-o", "out", "--backend", "gpu"}, cfg, err));
    assert(err.find("--backend") != std::string::npos);

    assert(!run_parse({"omnilocus", "-i", "g.fna", "-o", "out", "--backend", ""}, cfg, err));
    assert(err.find("--backend") != std::string::npos);

    assert(!run_parse({"omnilocus", "-i", "g.fna", "-o", "out", "--backend"}, cfg, err));
    assert(err.find("--backend") != std::string::npos);

    // 4. Invalid --gpu-id values
    assert(!run_parse({"omnilocus", "-i", "g.fna", "-o", "out", "--gpu-id", "-1"}, cfg, err));
    assert(err.find("--gpu-id") != std::string::npos);

    assert(!run_parse({"omnilocus", "-i", "g.fna", "-o", "out", "--gpu-id", "abc"}, cfg, err));
    assert(err.find("--gpu-id") != std::string::npos);

    assert(!run_parse({"omnilocus", "-i", "g.fna", "-o", "out", "--gpu-id", "1abc"}, cfg, err));
    assert(err.find("--gpu-id") != std::string::npos);

    assert(!run_parse({"omnilocus", "-i", "g.fna", "-o", "out", "--gpu-id", "9999999999999"}, cfg, err));
    assert(err.find("--gpu-id") != std::string::npos);

    assert(!run_parse({"omnilocus", "-i", "g.fna", "-o", "out", "--gpu-id"}, cfg, err));
    assert(err.find("--gpu-id") != std::string::npos);

    // 5. Invalid --gpu-mem-mb values
    assert(!run_parse({"omnilocus", "-i", "g.fna", "-o", "out", "--gpu-mem-mb", "0"}, cfg, err));
    assert(err.find("--gpu-mem-mb") != std::string::npos);

    assert(!run_parse({"omnilocus", "-i", "g.fna", "-o", "out", "--gpu-mem-mb", "63"}, cfg, err));
    assert(err.find("--gpu-mem-mb") != std::string::npos);

    assert(!run_parse({"omnilocus", "-i", "g.fna", "-o", "out", "--gpu-mem-mb", "262145"}, cfg, err));
    assert(err.find("--gpu-mem-mb") != std::string::npos);

    assert(!run_parse({"omnilocus", "-i", "g.fna", "-o", "out", "--gpu-mem-mb", "-512"}, cfg, err));
    assert(err.find("--gpu-mem-mb") != std::string::npos);

    assert(!run_parse({"omnilocus", "-i", "g.fna", "-o", "out", "--gpu-mem-mb", "1024mb"}, cfg, err));
    assert(err.find("--gpu-mem-mb") != std::string::npos);

    assert(!run_parse({"omnilocus", "-i", "g.fna", "-o", "out", "--gpu-mem-mb"}, cfg, err));
    assert(err.find("--gpu-mem-mb") != std::string::npos);

    std::printf("[PASS] test_cli_backend_flags\n");
}

static void test_validate_backend_config() {
    std::string err;
    BackendConfig ok;
    assert(validate_backend_config(ok, err) && err.empty());

    {
        BackendConfig bad = ok;
        bad.gpu_id = -1;
        assert(!validate_backend_config(bad, err) && err.find("GPU device ID") != std::string::npos);
    }
    {
        BackendConfig bad = ok;
        bad.gpu_mem_mb = 32;
        assert(!validate_backend_config(bad, err) && err.find("memory budget") != std::string::npos);
    }
    {
        BackendConfig bad = ok;
        bad.gpu_mem_mb = 300000;
        assert(!validate_backend_config(bad, err));
    }
    {
        BackendConfig bad = ok;
        bad.msv_f1 = 0.0;
        assert(!validate_backend_config(bad, err));
    }
    {
        BackendConfig bad = ok;
        bad.msv_f1 = std::numeric_limits<double>::quiet_NaN();
        assert(!validate_backend_config(bad, err));
    }
    {
        BackendConfig bad = ok;
        bad.msv_f1 = std::numeric_limits<double>::infinity();
        assert(!validate_backend_config(bad, err));
    }
    {
        BackendConfig bad = ok;
        bad.vit_f2 = -0.01;
        assert(!validate_backend_config(bad, err));
    }
    {
        BackendConfig bad = ok;
        bad.msv_f1 = 0.02;
        bad.vit_f2 = 0.05; // F2 > F1 is invalid
        assert(!validate_backend_config(bad, err) && err.find("Viterbi F2") != std::string::npos);
    }
    std::printf("[PASS] test_validate_backend_config\n");
}

static void test_resolve_compute_backend() {
    std::string notice, err;

    // 1. Explicit CPU: always succeeds, zero GPU probing, empty notice
    {
        BackendConfig cfg;
        cfg.backend = ComputeBackend::CPU;
        cfg.simd = SimdBackend::SSE2;
        auto b = resolve_compute_backend(cfg, 500000, notice, err);
        assert(b != nullptr);
        assert(!b->is_gpu());
        assert(b->cpu_prefilter() != nullptr);
        assert(notice.empty());
        assert(err.empty());
    }

    // 2. Explicit CUDA: fails cleanly when ENABLE_CUDA=OFF, or validates invalid gpu_id when ENABLE_CUDA=ON
    {
        BackendConfig cfg;
        cfg.backend = ComputeBackend::CUDA;
#ifndef OMNILOCUS_ENABLE_CUDA
        cfg.gpu_id = 1;
        auto b = resolve_compute_backend(cfg, 500000, notice, err);
        assert(b == nullptr);
        assert(err.find("ENABLE_CUDA=OFF") != std::string::npos);
        assert(err.find("--backend cpu") != std::string::npos);
        assert(err.find("--gpu-id 1") != std::string::npos);
#else
        assert(is_cuda_compiled());
        cfg.gpu_id = 63; // out-of-range GPU index on typical hosts -> must fail gracefully without crashing
        auto b_bad = resolve_compute_backend(cfg, 500000, notice, err);
        if (b_bad == nullptr) {
            assert(!err.empty());
        }
#endif
    }

    // 3. AUTO with small workload (< auto_min_cds): selects CPU with friendly CDS notice
    {
        BackendConfig cfg;
        cfg.backend = ComputeBackend::AUTO;
        cfg.auto_min_cds = 20000;
        auto b = resolve_compute_backend(cfg, 4300, notice, err);
        assert(b != nullptr);
        assert(!b->is_gpu());
        assert(b->cpu_prefilter() != nullptr);
        assert(err.empty());
        assert(notice.find("[INFO]") != std::string::npos);
        assert(notice.find("4300") != std::string::npos);
    }

    // 4. AUTO with large workload (>= auto_min_cds): falls back to CPU if CUDA off, or selects CUDA/CPU cleanly if CUDA on
    {
        BackendConfig cfg;
        cfg.backend = ComputeBackend::AUTO;
        cfg.auto_min_cds = 20000;
        auto b = resolve_compute_backend(cfg, 100000, notice, err);
        assert(b != nullptr);
        assert(err.empty());
#ifndef OMNILOCUS_ENABLE_CUDA
        assert(!b->is_gpu());
        assert(b->cpu_prefilter() != nullptr);
        assert(notice.find("[INFO]") != std::string::npos);
        assert(notice.find("ENABLE_CUDA=OFF") != std::string::npos);
#else
        assert(b->cpu_prefilter() != nullptr || b->is_gpu());
#endif
    }

    // 5. Invalid config fails immediately in resolve_compute_backend
    {
        BackendConfig cfg;
        cfg.gpu_mem_mb = 10;
        auto b = resolve_compute_backend(cfg, 100, notice, err);
        assert(b == nullptr);
        assert(!err.empty());
    }

    std::printf("[PASS] test_resolve_compute_backend\n");
}

static void test_stub_and_cpu_batch_edge_cases() {
    std::string err;
    std::vector<BatchCandidatePair> out;
    BackendConfig cfg;

    // 1. CudaStubBatchBackend direct calls
    {
        CudaStubBatchBackend stub;
        assert(stub.is_gpu());
        assert(stub.supports_viterbi_stage());
        assert(!stub.initialize(cfg, err) && err.find("ENABLE_CUDA=OFF") != std::string::npos);
        assert(!stub.filter_batch({}, {}, {}, {}, cfg, out, err) && !err.empty());
    }

    // 2. CpuBatchPrefilterBackend uninitialized guard
    {
        CpuBatchPrefilterBackend cpu(SimdBackend::SSE2);
        assert(!cpu.filter_batch({}, {}, {}, {}, cfg, out, err));
        assert(err.find("initialize") != std::string::npos);
    }

    // 3. Initialized CpuBatchPrefilterBackend edge cases
    {
        CpuBatchPrefilterBackend cpu(SimdBackend::SSE2);
        assert(cpu.initialize(cfg, err));

        // Empty batch -> valid no-op
        assert(cpu.filter_batch({}, {}, {}, {}, cfg, out, err) && out.empty());

        // Mismatched profile arrays
        std::vector<const P7_OPROFILE*> ops = {nullptr};
        std::vector<const PreparedProfile*> preps = {};
        assert(!cpu.filter_batch(ops, preps, {}, {}, cfg, out, err));
        assert(err.find("Mismatched profile") != std::string::npos);

        // Mismatched sequence arrays
        std::vector<const ESL_DSQ*> dsqs = {nullptr};
        std::vector<int> lens = {};
        assert(!cpu.filter_batch({}, {}, dsqs, lens, cfg, out, err));
        assert(err.find("Mismatched sequence") != std::string::npos);

        // Null PreparedProfile pointer
        std::vector<const PreparedProfile*> null_prep = {nullptr};
        std::vector<int> lens1 = {10};
        assert(!cpu.filter_batch(ops, null_prep, dsqs, lens1, cfg, out, err));
        assert(err.find("Null PreparedProfile") != std::string::npos);
    }

    std::printf("[PASS] test_stub_and_cpu_batch_edge_cases\n");
}

static void test_cpu_batch_exact_parity_with_hmm() {
    std::string active_hmm;
    const char* env_as = std::getenv("OMNILOCUS_DB");
    const std::string data_dir = env_as ? (std::string(env_as) + "/data") : "";
    if (!data_dir.empty() && std::filesystem::exists(data_dir)) {
        for (const auto& entry : std::filesystem::directory_iterator(data_dir)) {
            if (entry.path().extension() == ".hmm") {
                active_hmm = entry.path().string();
                break;
            }
        }
    }
    if (active_hmm.empty()) {
        std::printf("[SKIP] test_cpu_batch_exact_parity_with_hmm (OMNILOCUS_DB not set)\n");
        return;
    }

    ESL_ALPHABET* abc = esl_alphabet_Create(eslAMINO);
    P7_HMMFILE* hfp = nullptr;
    assert(p7_hmmfile_Open(active_hmm.c_str(), nullptr, &hfp, nullptr) == eslOK);

    P7_HMM* hmm = nullptr;
    assert(p7_hmmfile_Read(hfp, &abc, &hmm) == eslOK);
    p7_hmmfile_Close(hfp);

    P7_BG* bg = p7_bg_Create(abc);
    P7_PROFILE* gm = p7_profile_Create(hmm->M, abc);
    p7_ProfileConfig(hmm, bg, gm, 400, p7_LOCAL);
    P7_OPROFILE* om = p7_oprofile_Create(gm->M, abc);
    p7_oprofile_Convert(gm, om);

    // Build 3 digital sequences: consensus (should match), random/short, and 0-length
    std::string cons_str(hmm->M, 'A');
    if (hmm->consensus) {
        for (int k = 1; k <= hmm->M; ++k) {
            char c = hmm->consensus[k];
            if (std::isalpha(static_cast<unsigned char>(c))) {
                cons_str[k - 1] = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
            }
        }
    }
    std::string dummy_str = "ACDEFGHIKLMNPQRSTVWY";

    std::vector<ESL_DSQ> dsq1(cons_str.size() + 2, eslDSQ_SENTINEL);
    esl_abc_Digitize(abc, cons_str.c_str(), dsq1.data());
    std::vector<ESL_DSQ> dsq2(dummy_str.size() + 2, eslDSQ_SENTINEL);
    esl_abc_Digitize(abc, dummy_str.c_str(), dsq2.data());

    for (SimdBackend simd : {SimdBackend::SSE2, SimdBackend::AUTO}) {
        BackendConfig cfg;
        cfg.backend = ComputeBackend::CPU;
        cfg.simd = simd;
        cfg.msv_f1 = 0.025;

        CpuBatchPrefilterBackend batch_backend(simd);
        std::string err;
        assert(batch_backend.initialize(cfg, err));

        const IHmmPrefilterBackend* raw = batch_backend.cpu_prefilter();
        assert(raw != nullptr);
        auto prep = raw->prepare_profile(om, 0, 20.0, true);
        assert(prep != nullptr);

        // Negative length and null positive-length checks with valid profile
        std::vector<BatchCandidatePair> bad_out;
        assert(!batch_backend.filter_batch({om}, {prep.get()}, {dsq1.data()}, {-5}, cfg, bad_out, err));
        assert(err.find("Negative sequence length") != std::string::npos);

        assert(!batch_backend.filter_batch({om}, {prep.get()}, {nullptr}, {15}, cfg, bad_out, err));
        assert(err.find("Null sequence pointer") != std::string::npos);

        // Valid batch including a 0-length sequence (nullptr + len 0 must be skipped cleanly)
        std::vector<const P7_OPROFILE*> ops = {om};
        std::vector<const PreparedProfile*> preps = {prep.get()};
        std::vector<const ESL_DSQ*> dsqs = {dsq1.data(), nullptr, dsq2.data()};
        std::vector<int> lens = {static_cast<int>(cons_str.size()), 0, static_cast<int>(dummy_str.size())};

        std::vector<BatchCandidatePair> batch_hits;
        assert(batch_backend.filter_batch(ops, preps, dsqs, lens, cfg, batch_hits, err));

        // Compare 100% against direct IHmmPrefilterBackend::score_and_filter
        std::vector<uint8_t> ws_buf(prep->workspace_bytes() + 64, 0);
        uintptr_t addr = reinterpret_cast<uintptr_t>(ws_buf.data());
        void* aligned_ws = reinterpret_cast<void*>((addr + 63u) & ~uintptr_t(63u));

        std::vector<BatchCandidatePair> direct_hits;
        for (size_t s = 0; s < dsqs.size(); ++s) {
            if (lens[s] == 0) continue;
            bool passed = false;
            raw->score_and_filter(*prep, dsqs[s], lens[s], cfg.msv_f1, aligned_ws, passed);
            if (passed) direct_hits.push_back({0, static_cast<int>(s)});
        }

        assert(batch_hits.size() == direct_hits.size());
        for (size_t i = 0; i < batch_hits.size(); ++i) {
            assert(batch_hits[i].profile_idx == direct_hits[i].profile_idx);
            assert(batch_hits[i].seq_idx == direct_hits[i].seq_idx);
        }
        // Consensus sequence must pass MSV prefilter
        assert(!batch_hits.empty() && batch_hits[0].seq_idx == 0);
    }

    p7_oprofile_Destroy(om);
    p7_profile_Destroy(gm);
    p7_bg_Destroy(bg);
    p7_hmm_Destroy(hmm);
    esl_alphabet_Destroy(abc);

    std::printf("[PASS] test_cpu_batch_exact_parity_with_hmm\n");
}

int main() {
    test_backend_name_parsing();
    test_cli_backend_flags();
    test_validate_backend_config();
    test_resolve_compute_backend();
    test_stub_and_cpu_batch_edge_cases();
    test_cpu_batch_exact_parity_with_hmm();
    std::printf("=== ALL test_backend_config TESTS PASSED ===\n");
    return 0;
}

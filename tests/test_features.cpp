#include "omnilocus/macsyfinder_loader.hpp"
#include "omnilocus/orf_provider.hpp"
#include "omnilocus/output_writer.hpp"
#include "omnilocus/prefilter_backend.hpp"
#include "omnilocus/region_annotator.hpp"
#include "omnilocus/system_registry.hpp"
#include <zlib.h>
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace omnilocus;

static void write_gz_file(const std::string& path, const std::string& content) {
    gzFile gz = gzopen(path.c_str(), "wb");
    assert(gz != nullptr);
    int written = gzwrite(gz, content.data(), static_cast<unsigned int>(content.size()));
    assert(written == static_cast<int>(content.size()));
    assert(gzclose(gz) == Z_OK);
}

static void write_text_file(const std::string& path, const std::string& content) {
    std::ofstream out(path);
    assert(out.is_open());
    out << content;
    out.flush();
    assert(out.good());
}

static bool run_parse(const std::vector<std::string>& args, RunConfig& cfg, std::string& err) {
    SystemRegistry reg;
    std::vector<char*> argv;
    for (const auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
    return parse_cli_args(static_cast<int>(argv.size()), argv.data(), reg, cfg, err);
}

static void test_path_helpers() {
    assert(is_fasta_path("genome.fna"));
    assert(is_fasta_path("genome.FASTA.GZ"));
    assert(!is_fasta_path("genome.gbff.gz"));

    assert(is_genbank_path("BGC0000001.gbk"));
    assert(is_genbank_path("GCF_000005845.2.gbff.gz"));
    assert(!is_genbank_path("proteins.faa.gz"));

    assert(is_faa_path("proteins.faa"));
    assert(is_faa_path("proteins.faa.gz"));
    assert(!is_faa_path("genome.fna.gz"));

    assert(strip_bio_extensions("/tmp/GCF_001.fna.gz") == "GCF_001");
    assert(strip_bio_extensions("/tmp/GCF_002.gbff.gz") == "GCF_002");
    assert(strip_bio_extensions("/tmp/GCF_003.faa.gz") == "GCF_003");
    assert(strip_bio_extensions("BGC0000001.gbk") == "BGC0000001");
    std::printf("[PASS] test_path_helpers\n");
}

static void test_gzip_fasta_and_faa() {
    std::string tmp = "/tmp/omnilocus_test_gz";
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    std::string fna_txt = ">ctg1 test contig\n" + std::string(1200, 'A') + "\n>ctg2\n" + std::string(1500, 'G') + "\n";
    write_text_file(tmp + "/a.fna", fna_txt);
    write_gz_file(tmp + "/a.fna.gz", fna_txt);

    auto c_plain = read_fasta_contigs(tmp + "/a.fna", 1000, false);
    auto c_gz    = read_fasta_contigs(tmp + "/a.fna.gz", 1000, false);
    assert(c_plain.size() == 2 && c_gz.size() == 2);
    for (size_t i = 0; i < 2; ++i) {
        assert(c_plain[i].id == c_gz[i].id);
        assert(c_plain[i].seq == c_gz[i].seq);
    }

    std::string faa_txt =
        ">ctg1_1 # 10 # 309 # 1 # ID=1_1\n"
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK*\n"
        ">ctg2_1 # 50 # 250 # -1 # ID=2_1\n"
        "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n";
    write_text_file(tmp + "/a.faa", faa_txt);
    write_gz_file(tmp + "/a.faa.gz", faa_txt);

    PrecomputedFaaProvider p_plain(tmp + "/a.faa");
    PrecomputedFaaProvider p_gz(tmp + "/a.faa.gz");
    auto o_plain = p_plain.predict_orfs(c_plain, 1);
    auto o_gz    = p_gz.predict_orfs(c_gz, 1);
    assert(o_plain.size() == 2 && o_gz.size() == 2);
    assert(o_plain[0].size() == 1 && o_gz[0].size() == 1);
    assert(o_plain[0][0].translation == o_gz[0][0].translation);
    assert(o_plain[1][0].strand == -1 && o_gz[1][0].strand == -1);

    std::vector<ContigSeq> sc1, sc2;
    std::vector<std::vector<CDSInfo>> sd1, sd2;
    read_standalone_faa(tmp + "/a.faa", false, sc1, sd1);
    read_standalone_faa(tmp + "/a.faa.gz", false, sc2, sd2);
    assert(sc1.size() == sc2.size() && sd1.size() == sd2.size());
    assert(sd1[0][0].translation == sd2[0][0].translation);

    // Corrupted .gz file (valid gzip magic bytes 1f 8b followed by garbage) must throw
    {
        std::ofstream bad(tmp + "/corrupt.fna.gz", std::ios::binary);
        const unsigned char bad_bytes[] = {0x1f, 0x8b, 0x08, 0x00, 0xde, 0xad, 0xbe, 0xef, 0x01, 0x02};
        bad.write(reinterpret_cast<const char*>(bad_bytes), sizeof(bad_bytes));
    }
    bool threw = false;
    try {
        read_fasta_contigs(tmp + "/corrupt.fna.gz", 100, false);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);

    fs::remove_all(tmp);
    std::printf("[PASS] test_gzip_fasta_and_faa\n");
}

static void test_genbank_parser_synthetic_and_mibig() {
    std::string tmp = "/tmp/omnilocus_test_gbk";
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    // Synthetic multi-record GenBank: record 1 circular with /translation, /pseudo, and fallback DNA translation
    std::string gbk =
        "LOCUS       REC1                     120 bp    DNA     circular BCT 01-JAN-2026\n"
        "DEFINITION  Synthetic circular plasmid.\n"
        "VERSION     REC1.1\n"
        "FEATURES             Location/Qualifiers\n"
        "     CDS             1..30\n"
        "                     /locus_tag=\"REC1_0001\"\n"
        "                     /translation=\"MKTAYIAKQR\"\n"
        "     CDS             complement(40..70)\n"
        "                     /protein_id=\"WP_00001.1\"\n"
        "                     /translation=\"ACDEF\n"
        "                     GHIKL\"\n"
        "     CDS             75..95\n"
        "                     /locus_tag=\"REC1_PSEUDO\"\n"
        "                     /pseudo\n"
        "     CDS             1..15\n"
        "                     /gene=\"no_trans_gene\"\n"
        "     CDS             join(115..120,\n"
        "                     1..6)\n"
        "                     /gene=\"wrap_origin_gene\"\n"
        "ORIGIN\n"
        "        1 atgaaaaccg catgattttt tttttttttt tttttttttt tttttttttt tttttttttt\n"
        "       61 tttttttttt tttttttttt tttttttttt tttttttttt tttttttttt ttttatgaaa\n"
        "//\n"
        "LOCUS       REC2                      60 bp    DNA     linear   BCT 01-JAN-2026\n"
        "FEATURES             Location/Qualifiers\n"
        "     CDS             join(1..12,\n"
        "                     20..36)\n"
        "                     /locus_tag=\"REC2_JOIN\"\n"
        "                     /translation=\"MNPQRSTVWY\"\n"
        "ORIGIN\n"
        "        1 aaaaaaaaaa aaaaaaaaaa aaaaaaaaaa aaaaaaaaaa aaaaaaaaaa aaaaaaaaaa\n"
        "//\n";

    write_text_file(tmp + "/multi.gbff", gbk);
    write_gz_file(tmp + "/multi.gbff.gz", gbk);

    for (const std::string& p : {tmp + "/multi.gbff", tmp + "/multi.gbff.gz"}) {
        std::vector<ContigSeq> ctgs;
        std::vector<std::vector<CDSInfo>> cds;
        read_genbank_contigs_and_cds(p, 50, false, ctgs, cds);
        assert(ctgs.size() == 2 && cds.size() == 2);
        assert(ctgs[0].id == "REC1.1" && ctgs[0].is_circular == true && ctgs[0].seq.size() == 120);
        assert(ctgs[1].id == "REC2" && ctgs[1].is_circular == false && ctgs[1].seq.size() == 60);
        // Pseudo skipped -> 4 valid CDS in REC1 (REC1_0001, no_trans_gene, WP_00001.1, wrap_origin_gene)
        assert(cds[0].size() == 4);
        bool found_ml = false, found_fb = false, found_wrap = false;
        for (const auto& c : cds[0]) {
            if (c.id == "WP_00001.1") {
                assert(c.strand == -1 && c.start == 39 && c.end == 70 && c.translation == "ACDEFGHIKL");
                found_ml = true;
            }
            if (c.id == "no_trans_gene") {
                assert(c.translation == "MKTA"); // ATG AAA ACC GCA TGA -> MKTA
                found_fb = true;
            }
            if (c.id == "wrap_origin_gene") {
                // Must NOT span [0..120); must anchor to segment and translate join(115..120,1..6) = ATGAAA+ATGAAA = MKMK
                assert((c.end - c.start) <= 10);
                assert(c.translation == "MKMK");
                found_wrap = true;
            }
        }
        assert(found_ml && found_fb && found_wrap);
        assert(cds[1].size() == 1 && cds[1][0].id == "REC2_JOIN" && cds[1][0].start == 0 && cds[1][0].end == 36);
    }

    // Optional real MIBiG 4.0 .gbk test when OMNILOCUS_MIBIG_DIR is set
    const char* env_mibig = std::getenv("OMNILOCUS_MIBIG_DIR");
    const std::string mibig_dir = env_mibig ? std::string(env_mibig) : "";
    if (!mibig_dir.empty() && fs::exists(mibig_dir)) {
        std::string sample_gbk;
        for (const auto& e : fs::directory_iterator(mibig_dir)) {
            if (e.path().extension() == ".gbk") {
                sample_gbk = e.path().string();
                break;
            }
        }
        if (!sample_gbk.empty()) {
            std::vector<ContigSeq> ctgs;
            std::vector<std::vector<CDSInfo>> cds;
            read_genbank_contigs_and_cds(sample_gbk, 100, false, ctgs, cds);
            assert(!ctgs.empty() && !cds[0].empty());
        }
    }

    fs::remove_all(tmp);
    std::printf("[PASS] test_genbank_parser_synthetic_and_mibig\n");
}

static void test_scalar_vs_simd_bit_exact() {
    const char* env_as = std::getenv("OMNILOCUS_DB");
    const std::string data_dir = env_as ? (std::string(env_as) + "/data") : "";
    std::string active_hmm;
    if (!data_dir.empty() && fs::exists(data_dir)) {
        for (const auto& e : fs::directory_iterator(data_dir)) {
            if (e.path().extension() == ".hmm") {
                active_hmm = e.path().string();
                break;
            }
        }
    }
    if (active_hmm.empty()) {
        std::printf("[SKIP] test_scalar_vs_simd_bit_exact (no local .hmm)\n");
        return;
    }

    // Unsupported ISA request (NEON on x86_64) must fall back cleanly
    assert(parse_simd_name("SCALAR") == SimdBackend::SCALAR);
    assert(parse_simd_name("neon") == SimdBackend::NEON);
    auto fb = create_cpu_prefilter_backend(SimdBackend::NEON);
    assert(fb != nullptr);

    ESL_ALPHABET* abc = esl_alphabet_Create(eslAMINO);
    P7_HMMFILE* hfp = nullptr;
    assert(p7_hmmfile_Open(active_hmm.c_str(), nullptr, &hfp, nullptr) == eslOK);

    P7_BG* bg = p7_bg_Create(abc);
    auto scalar_b = create_cpu_prefilter_backend(SimdBackend::SCALAR);
    auto auto_b   = create_cpu_prefilter_backend(SimdBackend::AUTO);
    assert(scalar_b->lane_width() == 1);

    std::vector<std::string> seqs = {
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK",
        "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY",
        "GGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGG"
    };

    int tested = 0;
    P7_HMM* hmm = nullptr;
    while (tested < 15 && p7_hmmfile_Read(hfp, &abc, &hmm) == eslOK) {
        P7_PROFILE* gm = p7_profile_Create(hmm->M, abc);
        p7_ProfileConfig(hmm, bg, gm, 400, p7_LOCAL);
        P7_OPROFILE* om = p7_oprofile_Create(gm->M, abc);
        p7_oprofile_Convert(gm, om);

        auto ps = scalar_b->prepare_profile(om, tested, 20.0, true);
        auto pa = auto_b->prepare_profile(om, tested, 20.0, true);
        std::vector<uint8_t> ws_s(ps->workspace_bytes() + 64, 0);
        std::vector<uint8_t> ws_a(pa->workspace_bytes() + 64, 0);
        void* aligned_s = reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(ws_s.data()) + 63u) & ~uintptr_t(63u));
        void* aligned_a = reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(ws_a.data()) + 63u) & ~uintptr_t(63u));

        // Add consensus sequence to guarantee high-scoring hits too
        std::vector<std::string> local_seqs = seqs;
        if (hmm->consensus) {
            std::string cs(hmm->M, 'A');
            for (int k = 1; k <= hmm->M; ++k) {
                char c = hmm->consensus[k];
                if (std::isalpha(static_cast<unsigned char>(c))) cs[k - 1] = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
            }
            local_seqs.push_back(cs);
        }

        for (const auto& s : local_seqs) {
            std::vector<ESL_DSQ> dsq(s.size() + 2, eslDSQ_SENTINEL);
            esl_abc_Digitize(abc, s.c_str(), dsq.data());
            bool pass_s = false, pass_a = false;
            uint8_t xs = scalar_b->score_and_filter(*ps, dsq.data(), static_cast<int>(s.size()), 0.025, aligned_s, pass_s);
            uint8_t xa = auto_b->score_and_filter(*pa, dsq.data(), static_cast<int>(s.size()), 0.025, aligned_a, pass_a);
            assert(xs == xa && pass_s == pass_a);
        }

        p7_oprofile_Destroy(om);
        p7_profile_Destroy(gm);
        p7_hmm_Destroy(hmm);
        hmm = nullptr;
        ++tested;
    }
    assert(tested > 0);
    p7_bg_Destroy(bg);
    p7_hmmfile_Close(hfp);
    esl_alphabet_Destroy(abc);
    std::printf("[PASS] test_scalar_vs_simd_bit_exact (%d HMMs x 4 seqs, 0 mismatches)\n", tested);
}

static void test_cli_flags_and_metadata() {
    RunConfig cfg;
    std::string err;

    assert(run_parse({"omnilocus", "-i", "g.gbff.gz", "-o", "out",
                      "--annotate-smcogs", "--annotate-resfam",
                      "--smcogs-db", "/a/sm.hmm", "--resfam-db", "/a/rf.hmm",
                      "--custom-macsy", "/a/my_macsy", "--custom-macsy-name", "MyMod", "--custom-macsy-subdir", "sub1"},
                     cfg, err));
    assert(cfg.annotate_smcogs && cfg.annotate_resfam);
    assert(cfg.smcogs_db == "/a/sm.hmm" && cfg.resfam_db == "/a/rf.hmm");
    assert(cfg.custom_macsy_dir == "/a/my_macsy" && cfg.custom_macsy_name == "mymod" && cfg.custom_macsy_subdir == "sub1");
    assert(cfg.selected_systems.size() == 1 && cfg.selected_systems[0] == "mymod");

    // Empty paths & built-in name collision & invalid --simd rejected
    assert(!run_parse({"omnilocus", "-i", "g.fna", "-o", "out", "--custom-macsy", ""}, cfg, err));
    assert(!run_parse({"omnilocus", "-i", "g.fna", "-o", "out", "--custom-macsy", "/a/m", "--custom-macsy-name", "antismash"}, cfg, err));
    assert(!run_parse({"omnilocus", "-i", "g.fna", "-o", "out", "--simd", "avx1024"}, cfg, err));
    assert(!run_parse({"omnilocus", "-i", "g.fna", "-o", "out", "--smcogs-db", ""}, cfg, err));
    assert(!run_parse({"omnilocus", "-i", "g.fna", "-o", "out", "--resfam-db", ""}, cfg, err));

    // run_metadata.json test
    std::string tmp = "/tmp/omnilocus_test_meta";
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    RunMetadata m;
    m.mode = "SINGLE";
    m.backend_active = "AVX-512 (64-way uint8)";
    m.simd_active = "AVX-512 (64-way uint8)";
    m.threads = 4;
    m.num_genomes = 1;
    m.total_cds = 4319;
    m.total_detected = 50;
    SystemRunMetrics sm;
    sm.id = "antismash";
    sm.rules = 97;
    sm.total_hmms = 363;
    sm.tier1_hmms = 224;
    sm.detected = 3;
    m.systems.push_back(sm);
    write_run_metadata_json(tmp, m);
    assert(fs::exists(tmp + "/run_metadata.json"));
    std::ifstream in(tmp + "/run_metadata.json");
    std::string txt((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    assert(txt.find("\"version\": \"1.0.0\"") != std::string::npos);
    assert(txt.find("\"id\": \"antismash\"") != std::string::npos);
    fs::remove_all(tmp);

    // DefenseFinder & MacSyFinder compatible writers + --formats parsing
    assert(run_parse({"omnilocus", "-i", "g.fna", "-o", "out", "--formats", "tsv,defensefinder,macsyfinder"}, cfg, err));
    assert(cfg.write_tsv && cfg.write_defensefinder && cfg.write_macsyfinder && !cfg.write_gff3);

    {
        std::string tmp_compat = "/tmp/omnilocus_compat_writers";
        fs::remove_all(tmp_compat);
        fs::create_directories(tmp_compat);
        std::vector<ContigSeq> ctgs = {{"ctg1", "desc", std::string(2000, 'A'), false}};
        std::vector<std::vector<CDSInfo>> cds = {{
            {"ctg1_1", "ctg1", 100, 400, 1, "MKTAYIAK"},
            {"ctg1_2", "ctg1", 500, 900, 1, "ACDEFGHI"}
        }};
        Region reg;
        reg.contig = "ctg1";
        reg.start = 100;
        reg.end = 900;
        reg.products = {"RM_Type_I"};
        std::vector<std::vector<Region>> regs = {{reg}};

        DefenseFinderTsvWriter df_w;
        MacSyFinderTsvWriter ms_w;
        df_w.write(tmp_compat, ctgs, cds, regs);
        ms_w.write(tmp_compat, ctgs, cds, regs);

        std::ifstream df_in(tmp_compat + "/defense_finder_systems.tsv");
        std::string df_txt((std::istreambuf_iterator<char>(df_in)), std::istreambuf_iterator<char>());
        assert(df_txt.find("sys_id\ttype\tsubtype") != std::string::npos);
        assert(df_txt.find("ctg1_RM_Type_I_1\tRM\tRM_Type_I\tDefense\tctg1_1\tctg1_2\tctg1_1,ctg1_2\t2\tRM_Type_I") != std::string::npos);

        std::ifstream ms_in(tmp_compat + "/best_solution.tsv");
        std::string ms_txt((std::istreambuf_iterator<char>(ms_in)), std::istreambuf_iterator<char>());
        assert(ms_txt.find("replicon\thit_id\tgene_name") != std::string::npos);
        assert(ms_txt.find("ctg1\tctg1_1\tRM_Type_I\t1\tRM_Type_I\tctg1_RM_Type_I_1") != std::string::npos);
        assert(ms_txt.find("ctg1\tctg1_2\tRM_Type_I\t2\tRM_Type_I\tctg1_RM_Type_I_1") != std::string::npos);
        fs::remove_all(tmp_compat);
    }

    // RegionAnnotator missing DB error handling
    auto cpu = create_cpu_prefilter_backend(SimdBackend::AUTO);
    RegionAnnotator annot(*cpu);
    std::string aerr;
    assert(!annot.load_database("resfam", "/nonexistent/Resfams.hmm", true, 25.0, 1e-5, aerr));
    assert(!aerr.empty());

    std::printf("[PASS] test_cli_flags_and_metadata\n");
}

static void test_quorum_pruning_zero_min_mandatory() {
    std::string tmp = "/tmp/omnilocus_test_quorum_zero_mand";
    fs::remove_all(tmp);
    fs::create_directories(tmp + "/definitions");
    fs::create_directories(tmp + "/profiles");

    // Model with min_mandatory_genes_required="0", min_genes_required="2",
    // 1 mandatory group (gM + exchangeable gM_alt) and 3 accessory groups (gA1, gA2, gA3).
    // Give gM a large HMM length so cost sorting places it among the highest-cost groups;
    // under the old acc_groups-only bug, both gM and the highest-cost accessory gene would
    // be deferred, missing a valid {gM, gA3} locus.
    write_text_file(tmp + "/definitions/ZeroMandQuorum.xml",
        "<model inter_gene_max_space=\"5\" min_mandatory_genes_required=\"0\" "
        "min_genes_required=\"2\" multi_loci=\"0\" vers=\"2.0\">\n"
        "  <gene name=\"gM\" presence=\"mandatory\">\n"
        "    <exchangeables><gene name=\"gM_alt\"/></exchangeables>\n"
        "  </gene>\n"
        "  <gene name=\"gA1\" presence=\"accessory\"/>\n"
        "  <gene name=\"gA2\" presence=\"accessory\"/>\n"
        "  <gene name=\"gA3\" presence=\"accessory\"/>\n"
        "</model>\n");

    auto write_dummy_hmm = [&](const std::string& name, int leng) {
        write_text_file(tmp + "/profiles/" + name + ".hmm",
            "HMMER3/f [3.4]\nNAME  " + name + "\nLENG  " + std::to_string(leng) + "\n//\n");
    };
    write_dummy_hmm("gM", 2000);
    write_dummy_hmm("gM_alt", 2000);
    write_dummy_hmm("gA1", 100);
    write_dummy_hmm("gA2", 150);
    write_dummy_hmm("gA3", 1800);

    RuleEngine eng;
    MacSyFinderRuleLoader loader("", 0.5, 0.001, true, 0.1, 0.8);
    assert(eng.load(loader, tmp, ""));
    TierPlan plan = eng.build_tier_plan();

    // n = 4 total quorum groups (1 mandatory + 3 accessory), k = 2 -> n - k + 1 = 3 anchor groups.
    std::vector<std::vector<std::string>> groups = {
        {"gM", "gM_alt"}, {"gA1"}, {"gA2"}, {"gA3"}
    };
    int covered_groups = 0;
    for (const auto& grp : groups) {
        bool all_in_t1 = true;
        for (const auto& h : grp) {
            if (!plan.tier1_hmms.count(h)) all_in_t1 = false;
        }
        if (all_in_t1) covered_groups++;
    }
    assert(covered_groups >= 3); // strictly >= n - k + 1 = 3, at most k - 1 = 1 deferred

    // Exhaustively verify every 2-group combination (including {gM, deferred_acc}) has >= 1 anchor gene
    for (size_t i = 0; i < groups.size(); ++i) {
        for (size_t j = i + 1; j < groups.size(); ++j) {
            for (const auto& hi : groups[i]) {
                for (const auto& hj : groups[j]) {
                    assert(plan.tier1_hmms.count(hi) || plan.tier1_hmms.count(hj));
                }
            }
        }
    }

    // End-to-end locus detection with gM + gA3 must succeed
    std::vector<CDSInfo> cds = {
        {"c1_1", "c1", 100, 1000, 1, "MAAAA"},
        {"c1_2", "c1", 1100, 2000, 1, "MAAAA"}
    };
    std::vector<ProfileHit> hits = {
        {"gM",  "c1_1", 120.0, 1e-30, 0, 2000, 10, 100, false},
        {"gA3", "c1_2", 110.0, 1e-25, 0, 1800, 10, 100, false}
    };
    auto regs = eng.detect_regions("c1", 5000, false, cds, hits);
    assert(regs.size() == 1);

    fs::remove_all(tmp);
    std::printf("[PASS] test_quorum_pruning_zero_min_mandatory\n");
}

static void test_not_rule_and_eq_group_stage2_losslessness() {
    std::string tmp = "/tmp/omnilocus_test_not_and_eq_s2";
    fs::remove_all(tmp);
    fs::create_directories(tmp + "/data");
    fs::create_directories(tmp + "/cluster_rules");

    // 4 signatures:
    //   ANCHOR (short, LENG 100 -> chosen as Tier-1 anchor)
    //   DEFERRED_POS (long, LENG 1600 -> deferred to Stage 2)
    //   FILTER_NOT (LENG 1600 -> inside NOT clause, deferred to Stage 2)
    //   EQ_MATE (LENG 1600 -> equivalence-group competitor of DEFERRED_POS, in a separate rule)
    write_text_file(tmp + "/data/hmmdetails.txt",
        "ANCHOR\tanchor\t20.0\tANCHOR.hmm\n"
        "DEFERRED_POS\tdefpos\t20.0\tDEFERRED_POS.hmm\n"
        "FILTER_NOT\tfilternot\t20.0\tFILTER_NOT.hmm\n"
        "EQ_MATE\teqmate\t20.0\tEQ_MATE.hmm\n"
        "OTHER_ANCHOR\tother\t20.0\tOTHER_ANCHOR.hmm\n");
    auto write_hmm_hdr = [&](const std::string& name, int leng) {
        write_text_file(tmp + "/data/" + name + ".hmm",
            "HMMER3/f [3.4]\nNAME  " + name + "\nLENG  " + std::to_string(leng) + "\n//\n");
    };
    write_hmm_hdr("ANCHOR", 100);
    write_hmm_hdr("DEFERRED_POS", 1600);
    write_hmm_hdr("FILTER_NOT", 1600);
    write_hmm_hdr("EQ_MATE", 1600);
    write_hmm_hdr("OTHER_ANCHOR", 100);

    // Equivalence group between two deferred signatures (DEFERRED_POS and EQ_MATE)
    write_text_file(tmp + "/filterhmmdetails.txt", "DEFERRED_POS,EQ_MATE\n");

    write_text_file(tmp + "/cluster_rules/strict.txt",
        "RULE not_and_eq_rule\n"
        "    CATEGORY test\n"
        "    CUTOFF 10\n"
        "    NEIGHBOURHOOD 5\n"
        "    CONDITIONS ANCHOR and DEFERRED_POS and not FILTER_NOT\n"
        "\n"
        "RULE other_rule\n"
        "    CATEGORY test\n"
        "    CUTOFF 10\n"
        "    NEIGHBOURHOOD 5\n"
        "    CONDITIONS OTHER_ANCHOR and EQ_MATE\n");

    RuleEngine eng;
    assert(eng.load_antismash_data(tmp, "strict"));
    TierPlan plan = eng.build_tier_plan();

    // Verify ANCHOR is Tier-1 and DEFERRED_POS, FILTER_NOT, EQ_MATE are deferred
    assert(plan.tier1_hmms.count("ANCHOR") == 1);
    assert(plan.tier1_hmms.count("DEFERRED_POS") == 0);
    assert(plan.tier1_hmms.count("FILTER_NOT") == 0);
    assert(plan.tier1_hmms.count("EQ_MATE") == 0);

    // Verify not_and_eq_rule trigger schedules BOTH FILTER_NOT (NOT-clause) AND EQ_MATE (eq-group closure)
    bool found_trig = false;
    for (const auto& tr : plan.triggers) {
        if (tr.name == "not_and_eq_rule") {
            found_trig = true;
            assert(tr.win_bp >= 2 * 10000 + 10000);
            bool has_def = false, has_not = false, has_eq = false;
            for (const auto& dh : tr.deferred_hmms) {
                if (dh == "DEFERRED_POS") has_def = true;
                if (dh == "FILTER_NOT") has_not = true;
                if (dh == "EQ_MATE") has_eq = true;
            }
            assert(has_def && has_not && has_eq);
        }
    }
    assert(found_trig);

    // End-to-end rule evaluation:
    // (a) ANCHOR + DEFERRED_POS without FILTER_NOT -> 1 region detected
    std::vector<CDSInfo> cds = {
        {"c1_1", "c1", 1000, 2000, 1, "MAAAA"},
        {"c1_2", "c1", 3000, 4000, 1, "MAAAA"},
        {"c1_3", "c1", 5000, 6000, 1, "MAAAA"}
    };
    std::vector<ProfileHit> hits_pos = {
        {"ANCHOR",       "c1_1", 80.0, 1e-20, 0, 100, 10, 90, false},
        {"DEFERRED_POS", "c1_2", 80.0, 1e-20, 0, 200, 10, 190, false}
    };
    assert(eng.detect_regions("c1", 20000, false, cds, hits_pos).size() == 1);

    // (b) Adding FILTER_NOT within cutoff_bp suppresses the candidate (0 regions)
    std::vector<ProfileHit> hits_not = hits_pos;
    hits_not.push_back({"FILTER_NOT", "c1_3", 80.0, 1e-20, 0, 200, 10, 190, false});
    assert(eng.detect_regions("c1", 20000, false, cds, hits_not).empty());

    // (c) Adding higher-scoring overlapping EQ_MATE on c1_2 suppresses DEFERRED_POS (0 regions)
    std::vector<ProfileHit> hits_eq = hits_pos;
    hits_eq.push_back({"EQ_MATE", "c1_2", 150.0, 1e-40, 0, 200, 10, 190, false});
    assert(eng.detect_regions("c1", 20000, false, cds, hits_eq).empty());

    fs::remove_all(tmp);
    std::printf("[PASS] test_not_rule_and_eq_group_stage2_losslessness\n");
}

int main() {
    test_path_helpers();
    test_gzip_fasta_and_faa();
    test_genbank_parser_synthetic_and_mibig();
    test_scalar_vs_simd_bit_exact();
    test_cli_flags_and_metadata();
    test_quorum_pruning_zero_min_mandatory();
    test_not_rule_and_eq_group_stage2_losslessness();
    std::printf("=== ALL test_features TESTS PASSED ===\n");
    return 0;
}

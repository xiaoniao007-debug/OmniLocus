#include "omnilocus/dynamic_profile.hpp"
#include "omnilocus/macsyfinder_loader.hpp"
#include "omnilocus/rule_engine.hpp"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace omnilocus;

static fs::path make_temp_dir(const std::string& tag) {
    fs::path p = fs::temp_directory_path() / ("omnilocus_edge_test_" + tag);
    std::error_code ec;
    fs::remove_all(p, ec);
    fs::create_directories(p, ec);
    return p;
}

static void write_text(const fs::path& p, const std::string& content) {
    fs::create_directories(p.parent_path());
    std::ofstream out(p);
    assert(out.good());
    out << content;
}

// ---------------------------------------------------------------------------
// 1. AST parser edge cases
// ---------------------------------------------------------------------------
static void test_ast_parser_edge_cases() {
    // Empty / whitespace
    assert(AntiSmashRuleLoader::parse_condition_expr("") == nullptr);
    assert(AntiSmashRuleLoader::parse_condition_expr("   \t\n  ") == nullptr);

    // Unbalanced parens & brackets
    assert(AntiSmashRuleLoader::parse_condition_expr("(A and B") == nullptr);
    assert(AntiSmashRuleLoader::parse_condition_expr("A and B)") == nullptr);
    assert(AntiSmashRuleLoader::parse_condition_expr("((A)") == nullptr);
    assert(AntiSmashRuleLoader::parse_condition_expr("cds(A and B") == nullptr);
    assert(AntiSmashRuleLoader::parse_condition_expr("minimum(1, [A, B)") == nullptr);
    assert(AntiSmashRuleLoader::parse_condition_expr("minimum(1, [A, B]") == nullptr);
    assert(AntiSmashRuleLoader::parse_condition_expr("minscore(A, 50.0") == nullptr);

    // Invalid numbers / args in minimum, repeatable, minscore
    assert(AntiSmashRuleLoader::parse_condition_expr("minimum(abc, [A, B])") == nullptr);
    assert(AntiSmashRuleLoader::parse_condition_expr("minimum(0, [A, B])") == nullptr);
    assert(AntiSmashRuleLoader::parse_condition_expr("minimum(-2, [A, B])") == nullptr);
    assert(AntiSmashRuleLoader::parse_condition_expr("minimum(1, [])") == nullptr);
    assert(AntiSmashRuleLoader::parse_condition_expr("repeatable(xyz, [A])") == nullptr);
    assert(AntiSmashRuleLoader::parse_condition_expr("minscore(A, not_a_num)") == nullptr);
    assert(AntiSmashRuleLoader::parse_condition_expr("minscore(A, inf)") == nullptr);
    assert(AntiSmashRuleLoader::parse_condition_expr("minscore(A, nan)") == nullptr);
    assert(AntiSmashRuleLoader::parse_condition_expr("minscore(123abc, 10") == nullptr);

    // Unexpected tokens / trailing tokens / bare keywords
    assert(AntiSmashRuleLoader::parse_condition_expr(")A") == nullptr);
    assert(AntiSmashRuleLoader::parse_condition_expr("A and") == nullptr);
    assert(AntiSmashRuleLoader::parse_condition_expr("or B") == nullptr);
    assert(AntiSmashRuleLoader::parse_condition_expr("not") == nullptr);
    assert(AntiSmashRuleLoader::parse_condition_expr("cds") == nullptr);
    assert(AntiSmashRuleLoader::parse_condition_expr("A B") == nullptr);

    // Deep nesting (recursion depth cap -> must not stack overflow)
    {
        std::string deep_parens(300, '(');
        deep_parens += "A";
        deep_parens += std::string(300, ')');
        assert(AntiSmashRuleLoader::parse_condition_expr(deep_parens) == nullptr);

        std::string deep_not;
        for (int i = 0; i < 300; ++i) deep_not += "not ";
        deep_not += "A";
        assert(AntiSmashRuleLoader::parse_condition_expr(deep_not) == nullptr);
    }

    // Valid complex expression still parses
    auto ok = AntiSmashRuleLoader::parse_condition_expr(
        "cds(A and minscore(B, 25.5)) or (minimum(2, [C, D, E]) and not F)");
    assert(ok != nullptr);
    std::unordered_set<std::string> profs;
    ok->collect_profiles(profs);
    assert(profs.size() == 6);

    std::printf("[EDGE TEST 1] AST parser (empty, unbalanced, bad numbers, deep recursion): PASSED\n");
}

// ---------------------------------------------------------------------------
// 2. AntiSmashRuleLoader: malformed files, cyclic DEFINEs, missing optional files
// ---------------------------------------------------------------------------
static void test_antismash_loader_edge_cases() {
    fs::path dir = make_temp_dir("antismash");

    // Missing hmmdetails.txt -> returns false cleanly
    {
        RuleEngine re;
        assert(!re.load_antismash_data(dir.string(), "strict"));
    }

    // Write hmmdetails.txt with malformed lines mixed with valid ones
    write_text(dir / "data" / "hmmdetails.txt",
        "# comment\n"
        "bad_too_few_cols\t10\n"
        "bad_cutoff\tdesc\tNOT_A_DOUBLE\tbad.hmm\n"
        "nan_cutoff\tdesc\tnan\tbad.hmm\n"
        "\tdesc\t10.0\tbad.hmm\n"
        "SIG_A\tdescA\t25.0\ta.hmm\n"
        "SIG_B\tdescB\t30.5\tb.hmm\n"
        "SIG_EXT\tdescE\t15.0\te.hmm\n"
    );
    // Write a.hmm with malformed LENG (should fallback to 300 without throwing)
    write_text(dir / "data" / "a.hmm",
        "HMMER3/f\n"
        "NAME HMM_A\n"
        "LENG not_an_int\n"
    );

    // Missing strict.txt -> returns false cleanly
    {
        RuleEngine re;
        assert(!re.load_antismash_data(dir.string(), "strict"));
    }

    // Write strict.txt with:
    // - malformed CUTOFF / NEIGHBOURHOOD
    // - direct self-cyclic DEFINE
    // - mutual cyclic DEFINEs
    // - deep DEFINE chain (>64)
    // - malformed DEFINE (missing AS)
    // - valid rule referencing valid DEFINE + valid EXTENDERS
    // NOTE: intentionally NO filterhmmdetails.txt, NO relaxed.txt, NO loose.txt!
    std::string strict_txt =
        "DEFINE BAD_NO_AS\n"
        "DEFINE SELF_CYC AS SELF_CYC and SIG_A\n"
        "DEFINE MUT_A AS MUT_B or SIG_A\n"
        "DEFINE MUT_B AS MUT_A and SIG_B\n"
        "DEFINE GOOD_MAC AS SIG_A and SIG_B\n";
    for (int i = 0; i < 70; ++i) {
        strict_txt += "DEFINE CHAIN_" + std::to_string(i) + " AS " +
                      (i == 69 ? std::string("SIG_A") : ("CHAIN_" + std::to_string(i + 1))) + "\n";
    }
    strict_txt +=
        "\nRULE bad_nums\n"
        "    CATEGORY test\n"
        "    CUTOFF not_a_number\n"
        "    NEIGHBOURHOOD -99\n"
        "    CONDITIONS SIG_A\n"
        "\nRULE cyc_self\n"
        "    CATEGORY test\n"
        "    CUTOFF 10\n"
        "    NEIGHBOURHOOD 5\n"
        "    CONDITIONS SELF_CYC\n"
        "\nRULE cyc_mut\n"
        "    CATEGORY test\n"
        "    CUTOFF 10\n"
        "    NEIGHBOURHOOD 5\n"
        "    CONDITIONS MUT_A\n"
        "\nRULE deep_chain\n"
        "    CATEGORY test\n"
        "    CUTOFF 10\n"
        "    NEIGHBOURHOOD 5\n"
        "    CONDITIONS CHAIN_0\n"
        "\nRULE good_rule\n"
        "    CATEGORY test\n"
        "    CUTOFF 5\n"
        "    NEIGHBOURHOOD 2\n"
        "    CONDITIONS GOOD_MAC\n"
        "    EXTENDERS SIG_EXT\n";

    write_text(dir / "cluster_rules" / "strict.txt", strict_txt);

    // Load with strictness="loose" even though relaxed.txt, loose.txt, filterhmmdetails.txt are missing!
    RuleEngine re;
    assert(re.load_antismash_data(dir.string(), "loose"));
    assert(re.num_signatures() == 3);
    assert(re.database().sigs.at("SIG_A").hmm_len == 300); // fallback from bad LENG
    assert(re.num_rules() == 5);
    // Cyclic & too-deep rules must have null conditions (safely disabled, no stack overflow)
    assert(re.database().rules[re.database().rule_idx.at("cyc_self")].condition == nullptr);
    assert(re.database().rules[re.database().rule_idx.at("cyc_mut")].condition == nullptr);
    assert(re.database().rules[re.database().rule_idx.at("deep_chain")].condition == nullptr);
    // bad_nums kept defaults (20000 / 10000) and valid condition
    const auto& r_bad = re.database().rules[re.database().rule_idx.at("bad_nums")];
    assert(r_bad.cutoff_bp == 20000 && r_bad.neighbourhood_bp == 10000 && r_bad.condition != nullptr);
    // good_rule expanded GOOD_MAC properly
    const auto& r_good = re.database().rules[re.database().rule_idx.at("good_rule")];
    assert(r_good.condition != nullptr && r_good.extender != nullptr);

    // Coordinate boundary safety tests on this loaded engine
    re.clear_dynamic_profiles();

    // 2a. contig_len <= 0 & zero hits
    {
        std::vector<CDSInfo> cds = {{"c1", "ctg", 100, 500, 1, "MAAAA"}};
        std::vector<ProfileHit> hits = {{"HMM_A", "c1", 100.0, 1e-20, 0, 100, 0, 100, false}};
        assert(re.detect_regions("ctg", 0, false, cds, hits).empty());
        assert(re.detect_regions("ctg", -500, true, cds, hits).empty());
        assert(re.detect_regions("ctg", 10000, false, cds, {}).empty());
    }

    // 2b. Invalid CDS coordinates (start < 0, start >= end, end > contig_len, out-of-range)
    {
        std::vector<CDSInfo> cds = {
            {"neg_start", "ctg", -200, 500, 1, "MAAAA"},      // clamped to [0, 500)
            {"zero_len",  "ctg", 1000, 1000, 1, "MAAAA"},     // invalid (start == end) -> skipped
            {"inverted",  "ctg", 2000, 1500, 1, "MAAAA"},     // invalid on linear -> skipped
            {"past_end",  "ctg", 9500, 12000, 1, "MAAAA"},    // clamped to [9500, 10000)
            {"way_past",  "ctg", 15000, 16000, 1, "MAAAA"}    // out of contig -> skipped
        };
        std::vector<ProfileHit> hits = {
            {"HMM_A", "neg_start", 100.0, 1e-20, 0, 100, 0, 100, false},
            {"HMM_A", "zero_len",  100.0, 1e-20, 0, 100, 0, 100, false},
            {"HMM_A", "inverted",  100.0, 1e-20, 0, 100, 0, 100, false},
            {"HMM_A", "past_end",  100.0, 1e-20, 0, 100, 0, 100, false},
            {"HMM_A", "way_past",  100.0, 1e-20, 0, 100, 0, 100, false},
        };
        auto regs = re.detect_regions("ctg", 10000, false, cds, hits);
        assert(!regs.empty());
        for (const auto& reg : regs) {
            assert(reg.start >= 0 && reg.start <= reg.end && reg.end <= 10000);
        }
    }

    // 2c. Unsorted CDSs with EXTENDERS must match sorted CDSs identically
    {
        std::vector<CDSInfo> sorted_cds = {
            {"c1", "ctg", 10000, 11000, 1, "MAAAA"},
            {"c2", "ctg", 12000, 13000, 1, "MAAAA"},
            {"c3", "ctg", 15000, 16000, 1, "MAAAA"}
        };
        std::vector<CDSInfo> unsorted_cds = {sorted_cds[2], sorted_cds[0], sorted_cds[1]};
        std::vector<ProfileHit> hits = {
            {"HMM_A", "c1", 100.0, 1e-20, 0, 100, 0, 100, false},
            {"SIG_B", "c2", 100.0, 1e-20, 0, 100, 0, 100, false},
            {"SIG_EXT", "c3", 100.0, 1e-20, 0, 100, 0, 100, false}
        };
        auto r_sorted = re.detect_regions("ctg", 50000, false, sorted_cds, hits);
        auto r_unsorted = re.detect_regions("ctg", 50000, false, unsorted_cds, hits);
        assert(r_sorted.size() == 1 && r_unsorted.size() == 1);
        assert(r_sorted[0].start == r_unsorted[0].start);
        assert(r_sorted[0].end == r_unsorted[0].end);
        assert(r_sorted[0].products == r_unsorted[0].products);
    }

    // 2d. Circular contig with 1 CDS, and circular contig with CDS spanning origin
    {
        std::vector<CDSInfo> one_cds = {{"c1", "plasmid", 1000, 2000, 1, "MAAAA"}};
        std::vector<ProfileHit> hits = {{"HMM_A", "c1", 100.0, 1e-20, 0, 100, 0, 100, false}};
        auto regs = re.detect_regions("plasmid", 50000, true, one_cds, hits);
        assert(regs.size() == 1 && !regs[0].crosses_origin);

        // Origin-spanning CDS encoded as start > end on circular contig
        std::vector<CDSInfo> span_cds = {{"c_orig", "plasmid", 49500, 500, 1, "MAAAA"}};
        std::vector<ProfileHit> hits2 = {{"HMM_A", "c_orig", 100.0, 1e-20, 0, 100, 0, 100, false}};
        auto regs2 = re.detect_regions("plasmid", 50000, true, span_cds, hits2);
        assert(regs2.size() == 1 && regs2[0].crosses_origin);
        assert(regs2[0].start >= 0 && regs2[0].end <= 50000 && regs2[0].start <= regs2[0].end);
    }

    std::error_code ec;
    fs::remove_all(dir, ec);
    std::printf("[EDGE TEST 2] AntiSmashRuleLoader & detect_regions (bad nums, cyclic DEFINEs, missing optional files, coords): PASSED\n");
}

// ---------------------------------------------------------------------------
// 3. MacSyFinder XML, Loader, and Combinatorial Guard edge cases
// ---------------------------------------------------------------------------
static void test_macsyfinder_edge_cases() {
    MacSyModelSpec m;

    // Empty / malformed / truncated / unclosed comment / unclosed tag / unclosed quote
    assert(!MacSyFinderRuleLoader::parse_model_xml("", "m0", "fam", m));
    assert(!MacSyFinderRuleLoader::parse_model_xml("<model><gene name=\"A\" presence=\"mandatory\"/>", "m1", "fam", m));
    assert(!MacSyFinderRuleLoader::parse_model_xml("<model><gene name=\"A\" presence=\"mandatory\"/><!-- unclosed", "m2", "fam", m));
    assert(!MacSyFinderRuleLoader::parse_model_xml("<model><gene name=\"A\" presence=\"mandatory\"</model>", "m3", "fam", m));
    assert(!MacSyFinderRuleLoader::parse_model_xml("<model><gene name=\"A presence=\"mandatory\"/></model>", "m4", "fam", m));

    // 0 genes, min_genes_required <= 0, min_mandatory_genes_required > num_mandatory
    assert(!MacSyFinderRuleLoader::parse_model_xml("<model inter_gene_max_space=\"5\"></model>", "m5", "fam", m));
    assert(!MacSyFinderRuleLoader::parse_model_xml(
        "<model min_genes_required=\"0\" min_mandatory_genes_required=\"1\"><gene name=\"A\" presence=\"mandatory\"/></model>",
        "m6", "fam", m));
    assert(!MacSyFinderRuleLoader::parse_model_xml(
        "<model min_genes_required=\"-3\" min_mandatory_genes_required=\"1\"><gene name=\"A\" presence=\"mandatory\"/></model>",
        "m7", "fam", m));
    assert(!MacSyFinderRuleLoader::parse_model_xml(
        "<model min_genes_required=\"2\" min_mandatory_genes_required=\"3\"><gene name=\"A\" presence=\"mandatory\"/></model>",
        "m8", "fam", m));

    // Missing attributes (nameless gene skipped, missing presence defaults to accessory)
    assert(MacSyFinderRuleLoader::parse_model_xml(
        "<model min_mandatory_genes_required=\"0\" min_genes_required=\"1\">"
        "<gene presence=\"mandatory\"/>"
        "<gene name=\"G1\"/>"
        "</model>",
        "m9", "fam", m));
    assert(m.genes.size() == 1 && m.genes[0].name == "G1" && m.genes[0].presence == MacSyPresence::ACCESSORY);

    // Missing definitions/ or profiles/ and XML referencing missing .hmm file
    fs::path mdir = make_temp_dir("macsy");
    {
        RuleDatabase db;
        MacSyFinderRuleLoader loader;
        assert(!loader.load(mdir.string(), "all", 1.0, 1.0, db)); // missing both

        fs::create_directories(mdir / "definitions");
        assert(!loader.load(mdir.string(), "all", 1.0, 1.0, db)); // missing profiles/

        fs::create_directories(mdir / "profiles");
        write_text(mdir / "definitions" / "SysMissingHmm.xml",
            "<model inter_gene_max_space=\"5\" min_mandatory_genes_required=\"1\" min_genes_required=\"1\">"
            "<gene name=\"NONEXISTENT_HMM\" presence=\"mandatory\"/>"
            "</model>");
        assert(loader.load(mdir.string(), "all", 1.0, 1.0, db));
        assert(db.macsy_models.size() == 1);
        assert(db.sigs.count("NONEXISTENT_HMM") == 1);
    }
    std::error_code ec;
    fs::remove_all(mdir, ec);

    // evaluate_macsy_models: invalid hand-crafted models (0 genes, min_genes_required <= 0, min_mand > num_mand)
    {
        std::vector<CDSInfo> cds = {{"c0", "ctg", 0, 500, 1, "MAAAA"}};
        std::vector<ProfileHit> hits = {{"A", "c0", 100.0, 1e-20, 0, 100, 0, 100, false}};
        MacSyModelSpec bad1; bad1.name = "empty"; // 0 genes
        MacSyModelSpec bad2; bad2.name = "zero_min"; bad2.min_genes_required = 0; bad2.genes = {{"A", MacSyPresence::MANDATORY, false, false, false, -1, {}}};
        MacSyModelSpec bad3; bad3.name = "too_many_mand"; bad3.min_mandatory_genes_required = 5; bad3.genes = {{"A", MacSyPresence::MANDATORY, false, false, false, -1, {}}};
        auto regs = evaluate_macsy_models({bad1, bad2, bad3}, "ctg", false, cds, hits);
        assert(regs.empty());
    }

    // Combinatorial explosion guard 1: multi_loci with 16 regular clusters (>12)
    {
        MacSyModelSpec ml;
        ml.name = "HugeMultiLoci";
        ml.inter_gene_max_space = 1;
        ml.min_mandatory_genes_required = 1;
        ml.min_genes_required = 2;
        ml.multi_loci = true;
        ml.genes = {
            {"g1", MacSyPresence::MANDATORY, false, false, false, -1, {}},
            {"g2", MacSyPresence::ACCESSORY, false, false, false, -1, {}}
        };
        std::vector<CDSInfo> cds;
        std::vector<ProfileHit> hits;
        // 16 separated clusters of (g1, g2) spaced by 5 genes each
        for (int c = 0; c < 16; ++c) {
            int base = c * 6;
            for (int k = 0; k < 6; ++k) {
                int idx = base + k;
                cds.push_back({"cds_" + std::to_string(idx), "ctg", idx * 1000, idx * 1000 + 800, 1, "MAAAA"});
            }
            hits.push_back({"g1", "cds_" + std::to_string(base), 100.0, 1e-20, 0, 100, 0, 100, false});
            hits.push_back({"g2", "cds_" + std::to_string(base + 1), 90.0, 1e-18, 0, 100, 0, 100, false});
        }
        auto t0 = std::chrono::steady_clock::now();
        auto regs = evaluate_macsy_models({ml}, "ctg", false, cds, hits);
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        assert(!regs.empty());
        assert(ms < 2000);
        std::printf("[EDGE TEST 3a] multi_loci 16-cluster guard: %zu regions in %lld ms: PASSED\n",
                    regs.size(), (long long)ms);
    }

    // Combinatorial explosion guard 2: conflict graph connected component with K = 35 (>24)
    {
        // Build 35 models that all compete on overlapping CDSs in a chain -> single connected component K=35
        std::vector<CDSInfo> cds;
        std::vector<ProfileHit> hits;
        for (int i = 0; i < 40; ++i) {
            cds.push_back({"p_" + std::to_string(i), "ctg", i * 1000, i * 1000 + 800, 1, "MAAAA"});
            hits.push_back({"G_" + std::to_string(i), "p_" + std::to_string(i), 100.0, 1e-20, 0, 100, 0, 100, false});
        }
        std::vector<MacSyModelSpec> models;
        for (int m_i = 0; m_i < 35; ++m_i) {
            MacSyModelSpec ms;
            ms.name = "M_" + std::to_string(m_i);
            ms.inter_gene_max_space = 2;
            ms.min_mandatory_genes_required = 2;
            ms.min_genes_required = 2;
            ms.genes = {
                {"G_" + std::to_string(m_i), MacSyPresence::MANDATORY, false, false, false, -1, {}},
                {"G_" + std::to_string(m_i + 1), MacSyPresence::MANDATORY, false, false, false, -1, {}}
            };
            models.push_back(std::move(ms));
        }
        auto t0 = std::chrono::steady_clock::now();
        auto regs1 = evaluate_macsy_models(models, "ctg", false, cds, hits);
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        auto regs2 = evaluate_macsy_models(models, "ctg", false, cds, hits);
        assert(!regs1.empty());
        assert(regs1.size() == regs2.size()); // deterministic!
        // Verify chosen systems are pairwise non-conflicting (no shared CDS index)
        std::unordered_set<int> used_cds;
        for (const auto& r : regs1) {
            for (int ci : r.cds_indices) {
                assert(used_cds.insert(ci).second);
            }
        }
        assert(ms < 2000);
        std::printf("[EDGE TEST 3b] Conflict component K=35 greedy MWIS fallback: %zu regions in %lld ms: PASSED\n",
                    regs1.size(), (long long)ms);
    }

    std::printf("[EDGE TEST 3] MacSyFinder XML/loader/combinatorial guards: PASSED\n");
}

// ---------------------------------------------------------------------------
// 4. DynamicProfileRegistry edge cases (all 5 RiPP detectors)
// ---------------------------------------------------------------------------
static void test_dynamic_profile_edge_cases() {
    DynamicProfileRegistry reg;
    reg.register_antismash8_defaults();
    assert(reg.size() == 5);

    // 4a. Empty cds_list and empty hits_by_cds
    {
        std::unordered_map<std::string, std::vector<ProfileHit>> hits;
        reg.apply_all(10000, false, {}, hits);
        assert(hits.empty());
    }

    // 4b. Empty, very short (<5 aa), very long (>50,000 aa), and non-standard AA translations
    {
        std::string huge_seq(60000, 'A');
        huge_seq += "HAASL";
        std::string nonstd_dar = "M***W*W*K***AAAA"; // 16 chars, '*' in wildcard slots -> must NOT match!
        std::string nonstd_tri = "M123A*Y*D*P12345"; // '*' in wildcard slots -> must NOT match!
        std::string with_nul = std::string("MAAA") + '\0' + "W" + '\0' + "W" + '\0' + "KAAAA";

        std::vector<CDSInfo> cds = {
            {"empty",   "ctg", 100,  200,  1, ""},
            {"short3",  "ctg", 300,  310,  1, "WDN"},      // 3 aa < 5
            {"short4",  "ctg", 400,  420,  1, "KSLK"},     // 4 aa < 5
            {"huge",    "ctg", 500,  900,  1, huge_seq},   // > 50,000 aa
            {"bad_dar", "ctg", 1000, 1100, 1, nonstd_dar},
            {"bad_tri", "ctg", 1200, 1300, 1, nonstd_tri},
            {"nul_seq", "ctg", 1400, 1500, 1, with_nul},
            {"rsam",    "ctg", 1550, 2500, 1, "M" + std::string(200, 'A')},
            {"p450_c",  "ctg", 2600, 3500, 1, "M" + std::string(200, 'A')}
        };
        std::unordered_map<std::string, std::vector<ProfileHit>> hits;
        hits["rsam"] = {
            {"PF04055", "rsam", 100.0, 1e-20, 0, 100, 0, 100, false},
            {"SPASM",   "rsam", 100.0, 1e-20, 0, 100, 0, 100, false}
        };
        hits["p450_c"] = {{"p450", "p450_c", 100.0, 1e-20, 0, 100, 0, 100, false}};

        reg.apply_all(50000, false, cds, hits);
        assert(!hits.count("empty"));
        assert(!hits.count("short3"));
        assert(!hits.count("short4"));
        assert(!hits.count("huge"));
        assert(!hits.count("bad_dar"));
        assert(!hits.count("bad_tri"));
        assert(!hits.count("nul_seq"));
        // rsam should NOT get triceptide_rSAM or darobactin_rSAM
        assert(hits["rsam"].size() == 2);
    }

    // 4c. Positive check on all 5 detectors with valid motifs + empty hit map for precursors
    {
        std::vector<CDSInfo> cds = {
            {"tri_p",  "ctg", 1000, 1100, 1, "MAAAAHAASLAAAAA"},         // 15 aa -> triceptide_precursor
            {"dar_p",  "ctg", 1200, 1300, 1, "MAAAAWNWAKAAAAA"},         // 15 aa -> darobactin_precursor (W.W.K..)
            {"atr_p",  "ctg", 1400, 1500, 1, "MAAAAKSLKAAAAAA"},         // 15 aa -> atropopeptide_precursor (near p450)
            {"rsam_c", "ctg", 1600, 2600, 1, "M" + std::string(200, 'A')},
            {"p450_c", "ctg", 2700, 3700, 1, "M" + std::string(200, 'A')}
        };
        // Empty hit map: only precursor profiles (triceptide_precursor, darobactin_precursor) should fire
        std::unordered_map<std::string, std::vector<ProfileHit>> hits_empty;
        reg.apply_all(50000, false, cds, hits_empty);
        assert(hits_empty["tri_p"].size() == 1 && hits_empty["tri_p"][0].query_id == "triceptide_precursor");
        assert(hits_empty["dar_p"].size() == 1 && hits_empty["dar_p"][0].query_id == "darobactin_precursor");
        assert(!hits_empty.count("atr_p"));
        assert(!hits_empty.count("rsam_c"));

        // With rSAM & p450 HMM hits: all 5 profiles fire
        std::unordered_map<std::string, std::vector<ProfileHit>> hits_full;
        hits_full["rsam_c"] = {
            {"PF04055", "rsam_c", 100.0, 1e-20, 0, 100, 0, 100, false},
            {"SPASM",   "rsam_c", 100.0, 1e-20, 0, 100, 0, 100, false}
        };
        hits_full["p450_c"] = {{"p450", "p450_c", 100.0, 1e-20, 0, 100, 0, 100, false}};
        reg.apply_all(50000, false, cds, hits_full);

        auto has_q = [&](const std::string& cid, const std::string& q) {
            for (const auto& h : hits_full[cid]) if (h.query_id == q) return true;
            return false;
        };
        assert(has_q("tri_p",  "triceptide_precursor"));
        assert(has_q("dar_p",  "darobactin_precursor"));
        assert(has_q("rsam_c", "triceptide_rSAM"));
        assert(has_q("rsam_c", "darobactin_rSAM"));
        assert(has_q("atr_p",  "atropopeptide_precursor"));
    }

    std::printf("[EDGE TEST 4] DynamicProfileRegistry (all 5 RiPP detectors, length/non-std/empty guards): PASSED\n");
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    test_ast_parser_edge_cases();
    test_antismash_loader_edge_cases();
    test_macsyfinder_edge_cases();
    test_dynamic_profile_edge_cases();
    std::printf("ALL EDGE-CASE RULE ENGINE TESTS PASSED!\n");
    return 0;
}

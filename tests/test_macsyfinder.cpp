#include "omnilocus/macsyfinder_loader.hpp"
#include "omnilocus/rule_engine.hpp"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;
using namespace omnilocus;

static void test_xml_parsing() {
    const std::string xml = R"(
        <!-- Test MacSyFinder v2 model -->
        <model inter_gene_max_space="5" min_mandatory_genes_required="2" min_genes_required="3" multi_loci="0" vers="2.0">
            <gene name="gA" presence="mandatory"/>
            <gene name="gB" presence="mandatory">
                <exchangeables>
                    <gene name="gB_alt1"/>
                    <gene name="gB_alt2"/>
                </exchangeables>
            </gene>
            <gene name="gC" presence="mandatory" loner="1"/>
            <gene name="gAcc" presence="accessory"/>
            <gene name="gForb" presence="forbidden"/>
        </model>
    )";
    MacSyModelSpec m;
    assert(MacSyFinderRuleLoader::parse_model_xml(xml, "TestSys/Sys1", "TestSys", m));
    assert(m.inter_gene_max_space == 5);
    assert(m.min_mandatory_genes_required == 2);
    assert(m.min_genes_required == 3);
    assert(!m.multi_loci);
    assert(m.genes.size() == 5);
    assert(m.genes[1].name == "gB" && m.genes[1].exchangeables.size() == 2);
    assert(m.genes[2].loner == true);
    assert(m.genes[4].presence == MacSyPresence::FORBIDDEN);
    std::printf("[PASS] XML parser (mandatory, accessory, forbidden, exchangeables, loner, comments)\n");
}

static void test_clustering_and_matchmaker() {
    MacSyModelSpec m;
    m.name = "SysX";
    m.inter_gene_max_space = 2;
    m.min_mandatory_genes_required = 2;
    m.min_genes_required = 3;
    m.genes = {
        {"gA", MacSyPresence::MANDATORY, false, false, false, -1, {}},
        {"gB", MacSyPresence::MANDATORY, false, false, false, -1, {"gB_alt"}},
        {"gAcc", MacSyPresence::ACCESSORY, false, false, false, -1, {}},
        {"gForb", MacSyPresence::FORBIDDEN, false, false, false, -1, {}},
    };
    std::vector<MacSyModelSpec> models = {m};

    std::vector<CDSInfo> cds;
    for (int i = 0; i < 20; ++i) {
        cds.push_back({"cds_" + std::to_string(i), "ctg1", i * 1000, i * 1000 + 800, 1, "MAAAA"});
    }

    // 1. Valid cluster with exchangeable gB_alt within inter_gene_max_space=2
    {
        std::vector<ProfileHit> hits = {
            {"gA", "cds_2", 100.0, 1e-20, 0, 100, 0, 100, false},
            {"gB_alt", "cds_5", 90.0, 1e-18, 0, 100, 0, 100, false}, // dist = 5 - 2 - 1 = 2 <= 2
            {"gAcc", "cds_7", 80.0, 1e-15, 0, 100, 0, 100, false},   // dist = 7 - 5 - 1 = 1 <= 2
        };
        auto regs = evaluate_macsy_models(models, "ctg1", false, cds, hits);
        assert(regs.size() == 1);
        assert(regs[0].products[0] == "SysX");
        assert(regs[0].cds_indices.size() == 3);
    }

    // 2. Broken cluster: dist = 3 > 2 -> fails quorum
    {
        std::vector<ProfileHit> hits = {
            {"gA", "cds_2", 100.0, 1e-20, 0, 100, 0, 100, false},
            {"gB", "cds_6", 90.0, 1e-18, 0, 100, 0, 100, false}, // dist = 6 - 2 - 1 = 3 > 2
            {"gAcc", "cds_7", 80.0, 1e-15, 0, 100, 0, 100, false},
        };
        auto regs = evaluate_macsy_models(models, "ctg1", false, cds, hits);
        assert(regs.empty());
    }

    // 3. Forbidden gene veto inside cluster
    {
        std::vector<ProfileHit> hits = {
            {"gA", "cds_2", 100.0, 1e-20, 0, 100, 0, 100, false},
            {"gB", "cds_4", 90.0, 1e-18, 0, 100, 0, 100, false},
            {"gAcc", "cds_5", 80.0, 1e-15, 0, 100, 0, 100, false},
            {"gForb", "cds_6", 85.0, 1e-16, 0, 100, 0, 100, false},
        };
        auto regs = evaluate_macsy_models(models, "ctg1", false, cds, hits);
        assert(regs.empty());
    }

    // 4. Circular wrap-around cluster (cds_19 -> cds_0 -> cds_1)
    {
        std::vector<ProfileHit> hits = {
            {"gA", "cds_19", 100.0, 1e-20, 0, 100, 0, 100, false},
            {"gB", "cds_0", 90.0, 1e-18, 0, 100, 0, 100, false},
            {"gAcc", "cds_2", 80.0, 1e-15, 0, 100, 0, 100, false},
        };
        auto lin_regs = evaluate_macsy_models(models, "ctg1", false, cds, hits);
        assert(lin_regs.empty());
        auto circ_regs = evaluate_macsy_models(models, "ctg1", true, cds, hits);
        assert(circ_regs.size() == 1);
    }

    // 5. Best-hit per protein: higher-scoring unrelated hit steals protein from gB
    {
        std::vector<ProfileHit> hits = {
            {"gA", "cds_2", 100.0, 1e-20, 0, 100, 0, 100, false},
            {"gB", "cds_4", 50.0, 1e-10, 0, 100, 0, 100, false},
            {"unrelated_other", "cds_4", 200.0, 1e-50, 0, 100, 0, 100, false},
            {"gAcc", "cds_5", 80.0, 1e-15, 0, 100, 0, 100, false},
        };
        auto regs = evaluate_macsy_models(models, "ctg1", false, cds, hits);
        assert(regs.empty());
    }

    std::printf("[PASS] Gene-index clustering, circular wrap-around, exchangeables, forbidden veto, best-hit\n");
}

static void verify_pigeonhole_losslessness(const std::string& label, const std::string& dir, double cov) {
    if (!fs::exists(dir + "/definitions")) {
        std::printf("[SKIP] %s not found at %s\n", label.c_str(), dir.c_str());
        return;
    }
    RuleEngine eng;
    MacSyFinderRuleLoader loader("", cov, 0.001, true, 0.1);
    assert(eng.load(loader, dir, ""));
    TierPlan plan = eng.build_tier_plan();

    // Verify Generalized Pigeonhole Principle invariant on EVERY model:
    // For every model with M mandatory groups requiring K_m, at least (M - K_m + 1) groups
    // must have ALL their HMMs in Tier-1, so ANY K_m-subset MUST hit Tier-1!
    for (const auto& m : eng.database().macsy_models) {
        std::vector<std::vector<std::string>> mand_groups;
        for (const auto& g : m.genes) {
            if (g.presence == MacSyPresence::MANDATORY) {
                std::vector<std::string> grp = {g.name};
                grp.insert(grp.end(), g.exchangeables.begin(), g.exchangeables.end());
                mand_groups.push_back(std::move(grp));
            }
        }
        if (m.min_mandatory_genes_required > 0 && !mand_groups.empty()) {
            int M = (int)mand_groups.size();
            int K = std::min(M, m.min_mandatory_genes_required);
            int covered_groups = 0;
            for (const auto& grp : mand_groups) {
                bool all_in_t1 = true;
                for (const auto& h : grp) {
                    if (!plan.tier1_hmms.count(h)) { all_in_t1 = false; break; }
                }
                if (all_in_t1) covered_groups++;
            }
            assert(covered_groups >= M - K + 1);
        }
    }

    size_t total_hmms = eng.num_signatures();
    size_t t1_hmms = plan.tier1_hmms.size();
    size_t t2_only = total_hmms > t1_hmms ? (total_hmms - t1_hmms) : 0;
    std::printf("[PASS] %s: %zu models, %zu total HMMs -> %zu Tier-1, %zu Tier-2 deferred (%.1f%% pruned, 100%% pigeonhole-lossless)\n",
                label.c_str(), eng.num_macsy_models(), total_hmms, t1_hmms, t2_only,
                total_hmms > 0 ? 100.0 * t2_only / total_hmms : 0.0);
}

int main() {
    test_xml_parsing();
    test_clustering_and_matchmaker();

    const char* env_models = std::getenv("OMNILOCUS_MODELS");
    const char* env_df = std::getenv("OMNILOCUS_DEFENSEFINDER_MODELS");
    std::string models_dir = (env_models && env_models[0]) ? std::string(env_models) : "";
    std::string df_dir = (env_df && env_df[0]) ? std::string(env_df)
        : (!models_dir.empty() ? models_dir + "/defense-finder-models" : "");

    if (!df_dir.empty() && std::filesystem::exists(df_dir)) {
        verify_pigeonhole_losslessness("DefenseFinder", df_dir, 0.4);
    } else {
        std::printf("[SKIP] DefenseFinder pigeonhole test (set OMNILOCUS_DEFENSEFINDER_MODELS or OMNILOCUS_MODELS)\n");
    }
    if (!models_dir.empty()) {
        if (std::filesystem::exists(models_dir + "/macsy/TXSScan"))
            verify_pigeonhole_losslessness("TXSScan", models_dir + "/macsy/TXSScan", 0.5);
        if (std::filesystem::exists(models_dir + "/macsy/CONJScan"))
            verify_pigeonhole_losslessness("CONJScan", models_dir + "/macsy/CONJScan", 0.5);
        if (std::filesystem::exists(models_dir + "/macsy/CasFinder"))
            verify_pigeonhole_losslessness("CasFinder", models_dir + "/macsy/CasFinder", 0.5);
    } else {
        std::printf("[SKIP] MacSyFinder model-pack pigeonhole tests (set OMNILOCUS_MODELS)\n");
    }
    std::printf("ALL MACSYFINDER UNIT TESTS PASSED!\n");
    return 0;
}

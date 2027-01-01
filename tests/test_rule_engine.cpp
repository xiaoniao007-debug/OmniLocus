#include "omnilocus/rule_engine.hpp"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

using namespace omnilocus;

// Custom plugin test to verify IDynamicProfile extensibility
class DummyDynamicProfile : public IDynamicProfile {
public:
    std::string name() const override { return "dummy_test"; }
    std::vector<std::string> required_tier1_sigs() const override { return {"Condensation"}; }
    void find_hits(int, bool, const std::vector<CDSInfo>&,
                   std::unordered_map<std::string, std::vector<ProfileHit>>&) const override {}
};

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const char* env_as = std::getenv("OMNILOCUS_DB");
    const std::string as_dir = env_as ? std::string(env_as) : "";

    // TEST 1: Parse strict (90), relaxed (97), loose (103) when OMNILOCUS_DB is available
    RuleEngine re_relaxed;
    if (as_dir.empty() || !std::filesystem::exists(as_dir)) {
        printf("[SKIP] External antiSMASH rule tests (set OMNILOCUS_DB to enable)\n");
        // Verify plugin extensibility independently of external DB
        size_t prev_dyn = re_relaxed.dynamic_profiles().size();
        re_relaxed.dynamic_profiles().register_profile(std::make_unique<DummyDynamicProfile>());
        assert(re_relaxed.dynamic_profiles().size() == prev_dyn + 1);
        printf("[RULE TEST] IDynamicProfile plugin extensibility: PASSED\n");
        printf("ALL RULE ENGINE UNIT TESTS PASSED!\n");
        return 0;
    }

    RuleEngine re_strict, re_loose;
    assert(re_strict.load_antismash_data(as_dir, "strict"));
    assert(re_relaxed.load_antismash_data(as_dir, "relaxed"));
    assert(re_loose.load_antismash_data(as_dir, "loose"));
    assert(re_strict.num_rules() == 90 && re_relaxed.num_rules() == 97 && re_loose.num_rules() == 103);
    assert(re_relaxed.num_signatures() == 400 && re_relaxed.num_eq_groups() == 5);
    printf("[RULE TEST 1] Rules parsed (90/97/103), 400 sigs, 5 eq_groups: PASSED\n");

    // TEST 2: TierPlan & DynamicProfileRegistry plugin extensibility
    auto plan = re_relaxed.build_tier_plan();
    assert(plan.tier1_hmms.size() == 224 && !plan.tier1_hmms.count("FAAL_cd05931"));
    size_t prev_dyn = re_relaxed.dynamic_profiles().size();
    re_relaxed.dynamic_profiles().register_profile(std::make_unique<DummyDynamicProfile>());
    assert(re_relaxed.dynamic_profiles().size() == prev_dyn + 1);
    printf("[RULE TEST 2] TierPlan (224 Tier-1, FAAL deferred) + IDynamicProfile plugin: PASSED\n");

    // TEST 3: Equivalence group overlap (>20 vs <=20 aa)
    {
        std::unordered_map<std::string, std::vector<ProfileHit>> hm;
        hm["g1"] = {{"PKS_KS", "g1", 100.0, 1e-20, 0, 100, 10, 100, false},
                    {"t2fas",  "g1", 200.0, 1e-50, 0, 100, 79, 180, false}};
        hm["g2"] = {{"PKS_KS", "g2", 100.0, 1e-20, 0, 100, 10, 100, false},
                    {"t2fas",  "g2", 200.0, 1e-50, 0, 100, 80, 180, false}};
        re_relaxed.filter_equivalence_groups(hm);
        assert(hm["g1"].size() == 1 && hm["g1"][0].query_id == "t2fas");
        assert(hm["g2"].size() == 2);
        printf("[RULE TEST 3] Equivalence-group overlap (>20 vs <=20 aa): PASSED\n");
    }

    // TEST 4: Circular wrap-around merging
    {
        std::vector<CDSInfo> cds = {
            {"p_1", "plasmid", 1000, 2000, 1, "MAAAAAAAAA"},
            {"p_2", "plasmid", 98000, 99000, 1, "MAAAAAAAAA"}
        };
        std::vector<ProfileHit> hits = {
            {"PKS_AT", "p_1", 100.0, 1e-20, 0, 100, 10, 100, false},
            {"PKS_KS", "p_1", 100.0, 1e-20, 0, 100, 120, 220, false},
            {"PKS_AT", "p_2", 100.0, 1e-20, 0, 100, 10, 100, false},
            {"PKS_KS", "p_2", 100.0, 1e-20, 0, 100, 120, 220, false}
        };
        auto lin = re_relaxed.detect_regions("plasmid", 100000, false, cds, hits);
        auto cir = re_relaxed.detect_regions("plasmid", 100000, true, cds, hits);
        assert(lin.size() == 2 && cir.size() == 1 && cir[0].crosses_origin);
        printf("[RULE TEST 4] Circular wrap-around merging (lin=2 vs cir=1): PASSED\n");
    }

    // TEST 5: Dynamic RiPP rules (darobactin <=80 vs 81 aa + triceptide intergenic 6-frame small-ORF fallback)
    {
        std::vector<CDSInfo> cds_dar_ok = {
            {"c_1", "ctg", 10000, 11000, 1, "M" + std::string(300, 'A')},
            {"c_2", "ctg", 11200, 11350, 1, "MAAAAWAWAKAAAAA"} // 15 aa <= 80
        };
        std::vector<CDSInfo> cds_dar_long = {
            {"c_1", "ctg", 10000, 11000, 1, "M" + std::string(300, 'A')},
            {"c_2", "ctg", 11200, 11500, 1, "M" + std::string(73, 'A') + "WAWAKAA"} // 81 aa > 80
        };
        std::vector<ProfileHit> dar_hits = {
            {"PF04055", "c_1", 100.0, 1e-20, 0, 100, 10, 200, false},
            {"TIGR04085", "c_1", 100.0, 1e-20, 0, 100, 150, 250, false}
        };
        auto rd1 = re_relaxed.detect_regions("ctg", 50000, false, cds_dar_ok, dar_hits);
        auto rd2 = re_relaxed.detect_regions("ctg", 50000, false, cds_dar_long, dar_hits);
        auto has_prod = [](const std::vector<Region>& regs, const std::string& prod) {
            for (const auto& r : regs)
                for (const auto& pr : r.products)
                    if (pr == prod) return true;
            return false;
        };
        assert(has_prod(rd1, "darobactin"));
        assert(!has_prod(rd2, "darobactin"));

        // Intergenic 6-frame small-ORF fallback: ATG(M) + GCA(A)*4 + CAT(H)GCT(A)GCT(A)TCT(S)CTG(L) + GCA(A)*3 + TAA(*)
        std::string dna(50000, 'C');
        std::string sm_orf = "ATGGCAGCAGCAGCACATGCTGCTTCTCTGGCAGCAGCATAA"; // 13 aa containing HAASL
        dna.replace(11200, sm_orf.size(), sm_orf);
        std::vector<CDSInfo> cds_no_pre = {
            {"c_1", "ctg", 10000, 11000, 1, "M" + std::string(300, 'A')}
        };
        std::vector<ProfileHit> tri_hits = {{"SAM_SPASM_FxsB", "c_1", 400.0, 1e-50, 0, 100, 10, 200, false}};
        auto rt_nodna = re_relaxed.detect_regions("ctg", 50000, false, cds_no_pre, tri_hits);
        auto rt_dna   = re_relaxed.detect_regions("ctg", 50000, false, cds_no_pre, tri_hits, dna);
        assert(rt_nodna.empty());
        assert(rt_dna.size() == 1 && rt_dna[0].products[0] == "triceptide");
        printf("[RULE TEST 5] Dynamic RiPP (darobactin <=80/81 aa + triceptide 6-frame small-ORF fallback): PASSED\n");
    }

    // TEST 6: Optional O(log N) binary-search rule evaluation benchmark when OMNILOCUS_TEST_DATA is set
    const char* env_td = std::getenv("OMNILOCUS_TEST_DATA");
    std::string sc_faa = env_td ? (std::string(env_td) + "/scoelicolor_A32.faa") : "";
    std::string sc_hits = env_td ? (std::string(env_td) + "/sc_twostage_hits.tsv") : "";
    if (!sc_faa.empty() && std::filesystem::exists(sc_faa) && std::filesystem::exists(sc_hits)) {
        std::vector<CDSInfo> cds;
        std::ifstream fin(sc_faa);
        std::string line;
        CDSInfo cur; bool has = false;
        while (std::getline(fin, line)) {
            if (line.empty()) continue;
            if (line[0] == '>') {
                if (has) cds.push_back(std::move(cur));
                cur = CDSInfo(); has = true;
                std::istringstream iss(line.substr(1)); iss >> cur.id;
                cur.contig = "NC_003888.3";
                size_t h1 = line.find(" # "); int s1 = 0, e1 = 0, st = 1;
                if (h1 != std::string::npos) std::sscanf(line.c_str() + h1, " # %d # %d # %d", &s1, &e1, &st);
                cur.start = s1 - 1; cur.end = e1; cur.strand = st;
            } else {
                for (char ch : line) if (ch != '*' && ch != '\r' && ch != '\n') cur.translation.push_back(ch);
            }
        }
        if (has) cds.push_back(std::move(cur));

        std::vector<ProfileHit> hits;
        std::ifstream hin(sc_hits);
        while (std::getline(hin, line)) {
            if (line.empty()) continue;
            std::vector<std::string> p; std::stringstream ss(line); std::string tok;
            while (std::getline(ss, tok, '\t')) p.push_back(tok);
            if (p.size() < 9) continue;
            hits.push_back({p[0], p[2], std::stod(p[3]), std::stod(p[4]),
                            std::stoi(p[5]), std::stoi(p[6]), std::stoi(p[7]), std::stoi(p[8]), false});
        }
        auto t0 = std::chrono::high_resolution_clock::now();
        auto regs = re_relaxed.detect_regions("NC_003888.3", 8667507, false, cds, hits);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        printf("[RULE TEST 6] O(log N) binary-search RuleEngine on S. coelicolor: %zu regions in %.2f ms\n", regs.size(), ms);
        assert(regs.size() == 29);
    } else {
        printf("[SKIP] RULE TEST 6 (set OMNILOCUS_TEST_DATA to enable S. coelicolor benchmark)\n");
    }
    printf("ALL RULE ENGINE UNIT TESTS PASSED!\n");
    return 0;
}

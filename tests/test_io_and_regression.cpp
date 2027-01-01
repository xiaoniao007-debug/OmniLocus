#include "omnilocus/orf_provider.hpp"
#include "omnilocus/output_writer.hpp"
#include "omnilocus/prefilter_backend.hpp"
#include "omnilocus/hmm_scanner.hpp"
#include "omnilocus/rule_engine.hpp"
#include <sys/stat.h>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

using namespace omnilocus;

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const char* env_as = std::getenv("OMNILOCUS_DB");
    const char* env_td = std::getenv("OMNILOCUS_TEST_DATA");
    const std::string as_dir = env_as ? std::string(env_as) : "";
    const std::string fna = env_td ? (std::string(env_td) + "/scoelicolor_A32.fna") : "";
    const std::string faa = env_td ? (std::string(env_td) + "/scoelicolor_A32.faa") : "";
    const std::string out_dir = "/tmp/omnilocus_unit_io_test";
    mkdir(out_dir.c_str(), 0755);

    if (as_dir.empty() || !std::filesystem::exists(as_dir) ||
        fna.empty() || !std::filesystem::exists(fna) ||
        faa.empty() || !std::filesystem::exists(faa)) {
        // Synthetic I/O smoke test when external S. coelicolor regression data is not present
        std::vector<ContigSeq> contigs = {{"ctg_syn", "synthetic", std::string(2000, 'A'), false}};
        std::vector<std::vector<CDSInfo>> per_cds = {{{ "ctg_syn_1", "ctg_syn", 0, 300, 1, std::string(100, 'M') }}};
        std::vector<std::vector<Region>> per_regs = {{{ "ctg_syn", 0, 300, false, {"NRPS"}, {0} }}};
        TsvWriter().write(out_dir, contigs, per_cds, per_regs);
        Gff3Writer().write(out_dir, contigs, per_cds, per_regs);
        JsonlWriter().write(out_dir, contigs, per_cds, per_regs);
        RegionGenBankWriter().write(out_dir, contigs, per_cds, per_regs);
        assert(std::filesystem::exists(out_dir + "/regions.tsv"));
        assert(std::filesystem::exists(out_dir + "/regions.gff3"));
        assert(std::filesystem::exists(out_dir + "/regions.jsonl"));
        assert(std::filesystem::exists(out_dir + "/ctg_syn.region001.gbk"));
        std::filesystem::remove_all(out_dir);
        printf("[SKIP] External S. coelicolor regression (set OMNILOCUS_DB and OMNILOCUS_TEST_DATA); synthetic I/O PASSED\n");
        return 0;
    }

    // TEST 1: PrecomputedFaaProvider (--proteins mode) + TwoStageHmmScanner (4 threads, low impact)
    RuleEngine engine;
    assert(engine.load_antismash_data(as_dir, "relaxed"));
    auto plan = engine.build_tier_plan();
    auto contigs = read_fasta_contigs(fna, 1000, false);
    assert(contigs.size() == 1);

    PrecomputedFaaProvider faa_prov(faa);
    auto per_cds = faa_prov.predict_orfs(contigs, 4);
    assert(per_cds.size() == 1 && per_cds[0].size() == 7738);

    auto backend = create_cpu_prefilter_backend(SimdBackend::AUTO);
    TwoStageHmmScanner scanner(*backend, 0.025);
    ScanStats stats;
    auto hits = scanner.scan(engine.hmm_db_path(), plan, contigs, per_cds, 4, stats);
    std::vector<std::vector<Region>> per_regs(1);
    per_regs[0] = engine.detect_regions(contigs[0].id, (int)contigs[0].seq.size(), false, per_cds[0], hits[0]);
    assert(per_regs[0].size() == 29);
    printf("[IO TEST 1] PrecomputedFaaProvider + TwoStageHmmScanner (4T): 29 regions in %.2fs (T1=%.2fs, T2=%.2fs): PASSED\n",
           stats.hmm_load_s + stats.tier1_s + stats.tier2_s, stats.tier1_s, stats.tier2_s);

    // TEST 2: TsvWriter, Gff3Writer, JsonlWriter, and RegionGenBankWriter (--export-gbk)
    TsvWriter().write(out_dir, contigs, per_cds, per_regs);
    Gff3Writer().write(out_dir, contigs, per_cds, per_regs);
    JsonlWriter().write(out_dir, contigs, per_cds, per_regs);
    RegionGenBankWriter().write(out_dir, contigs, per_cds, per_regs);

    // Verify all 4 output formats are non-empty and structurally valid
    auto count_lines = [](const std::string& p) {
        std::ifstream f(p); std::string l; size_t n = 0;
        while (std::getline(f, l)) n++;
        return n;
    };
    assert(count_lines(out_dir + "/regions.tsv") == 30);   // 1 header + 29 regions
    assert(count_lines(out_dir + "/regions.gff3") == 30);  // 1 header + 29 regions
    assert(count_lines(out_dir + "/regions.jsonl") == 29); // 29 JSON lines
    std::ifstream gbk1(out_dir + "/NC_003888.3.region001.gbk");
    assert(gbk1.good());
    std::string gbk_content((std::istreambuf_iterator<char>(gbk1)), std::istreambuf_iterator<char>());
    assert(gbk_content.find("LOCUS") != std::string::npos);
    assert(gbk_content.find("/product=\"T1PKS\"") != std::string::npos);
    assert(gbk_content.find("ORIGIN") != std::string::npos);
    assert(gbk_content.find("//\n") != std::string::npos);
    printf("[IO TEST 2] TsvWriter + Gff3Writer + JsonlWriter + RegionGenBankWriter (29 .gbk files): PASSED\n");
    printf("ALL IO & INTEGRATION TESTS PASSED!\n");
    return 0;
}

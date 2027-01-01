#include "omnilocus/system_registry.hpp"
#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

using namespace omnilocus;

static bool run_parse(const SystemRegistry& reg, std::vector<std::string> args, RunConfig& cfg, std::string& err) {
    std::vector<char*> argv;
    for (auto& s : args) argv.push_back(s.data());
    return parse_cli_args((int)argv.size(), argv.data(), reg, cfg, err);
}

int main() {
    SystemRegistry reg;

    // 1. Default single system (antismash)
    {
        RunConfig cfg; std::string err;
        assert(run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out"}, cfg, err));
        assert(cfg.selected_systems.size() == 1 && cfg.selected_systems[0] == "antismash");
        assert(!cfg.no_pruning);
        assert(run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out", "--no-pruning"}, cfg, err));
        assert(cfg.no_pruning);
        std::printf("[PASS] Default single system -> antismash + --no-pruning flag\n");
    }

    // 2. User-selected single system (e.g. casfinder only)
    {
        RunConfig cfg; std::string err;
        assert(run_parse(reg, {"omnilocus", "--systems", "casfinder", "--proteins", "a.faa", "-o", "out"}, cfg, err));
        assert(cfg.selected_systems.size() == 1 && cfg.selected_systems[0] == "casfinder");
        std::printf("[PASS] Single system selection (--systems casfinder)\n");
    }

    // 3. User-selected arbitrary subset with deduplication & ordering
    {
        RunConfig cfg; std::string err;
        assert(run_parse(reg, {"omnilocus", "--systems", "defensefinder, casfinder, antismash, casfinder",
                               "-i", "a.fna", "-o", "out",
                               "--strictness-txsscan", "bacteria/monoderm",
                               "--coverage-defensefinder", "0.45",
                               "--formats", "tsv,jsonl"}, cfg, err));
        assert(cfg.selected_systems.size() == 3);
        assert(cfg.selected_systems[0] == "defensefinder");
        assert(cfg.selected_systems[1] == "casfinder");
        assert(cfg.selected_systems[2] == "antismash");
        assert(cfg.strictness_overrides["txsscan"] == "bacteria/monoderm");
        assert(cfg.coverage_overrides["defensefinder"] == 0.45);
        assert(cfg.write_tsv && !cfg.write_gff3 && cfg.write_jsonl);
        std::printf("[PASS] Subset selection, deduplication, per-system overrides, --formats\n");
    }

    // 4. Aliases ('defense', 'metabolism', 'all')
    {
        RunConfig cfg; std::string err;
        assert(run_parse(reg, {"omnilocus", "--systems", "defense", "--proteins", "a.faa", "-o", "out"}, cfg, err));
        assert(cfg.selected_systems.size() == 3);
        assert(cfg.selected_systems[0] == "defensefinder");
        assert(cfg.selected_systems[1] == "defensefinder_rm");
        assert(cfg.selected_systems[2] == "casfinder");

        assert(run_parse(reg, {"omnilocus", "--systems", "all", "-i", "a.fna", "-o", "out"}, cfg, err));
        assert(cfg.selected_systems.size() == 7);
        std::printf("[PASS] Aliases (defense=3, all=7)\n");
    }

    // 5. Unknown system rejected cleanly with informative error
    {
        RunConfig cfg; std::string err;
        assert(!run_parse(reg, {"omnilocus", "--systems", "antismash,nonexistent_sys", "-i", "a.fna", "-o", "out"}, cfg, err));
        assert(err.find("nonexistent_sys") != std::string::npos);
        std::printf("[PASS] Unknown system cleanly rejected (%s)\n", err.c_str());
    }

    // 6. Legacy backward-compatible --system macsyfinder --data <dir>
    {
        RunConfig cfg; std::string err;
        assert(run_parse(reg, {"omnilocus", "--system", "macsyfinder", "--strictness", "Chromosome",
                               "--data", "/tmp/conj", "--proteins", "a.faa", "-o", "out"}, cfg, err));
        assert(cfg.selected_systems.size() == 1);
        assert(cfg.global_data_dir == "/tmp/conj");
        assert(cfg.global_strictness == "Chromosome");
        std::printf("[PASS] Backward-compatible --system macsyfinder\n");
    }

    // 7. --list-systems works without -i/-o
    {
        RunConfig cfg; std::string err;
        assert(run_parse(reg, {"omnilocus", "--list-systems"}, cfg, err));
        assert(cfg.list_systems_only);
        std::printf("[PASS] --list-systems flag\n");
    }

    // 8. Batch mode (--input-dir / --proteins-dir) and conflict detection
    {
        RunConfig cfg; std::string err;
        assert(run_parse(reg, {"omnilocus", "--proteins-dir", "/tmp/faa_dir", "--systems", "defense", "-o", "out"}, cfg, err));
        assert(cfg.proteins_dir == "/tmp/faa_dir" && cfg.selected_systems.size() == 3);
        assert(run_parse(reg, {"omnilocus", "--input-dir", "/tmp/fna_dir", "--proteins-dir", "/tmp/faa_dir",
                               "--systems", "antismash,gutsmash", "-o", "out"}, cfg, err));
        assert(cfg.input_dir == "/tmp/fna_dir" && cfg.proteins_dir == "/tmp/faa_dir");
        // Reject mixing single + batch
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "--input-dir", "/tmp/fna_dir", "-o", "out"}, cfg, err));
        std::printf("[PASS] Batch mode (--input-dir / --proteins-dir) & single/batch conflict check\n");
    }

    std::printf("ALL CLI & SYSTEM REGISTRY TESTS PASSED!\n");
    return 0;
}

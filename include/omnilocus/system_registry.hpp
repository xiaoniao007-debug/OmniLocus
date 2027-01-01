#pragma once
#include "omnilocus/rule_engine.hpp"
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace omnilocus {

enum class LoaderKind {
    ANTISMASH,
    GUTSMASH,
    MACSYFINDER,
    DEFENSEFINDER
};

struct SystemProfile {
    std::string id;                // e.g. "antismash", "gutsmash", "defensefinder", "defensefinder_rm", "txsscan", "conjscan", "casfinder"
    std::string description;
    LoaderKind loader_kind = LoaderKind::ANTISMASH;
    std::string default_data_dir;
    std::string default_strictness; // "relaxed" for antiSMASH/gutSMASH; subdir filter for MacSyFinder
    double default_coverage = 0.5;
    double default_i_evalue = 0.001;
    bool default_use_cut_ga = true;
    double default_exch_weight = 0.8;
    bool enable_dynamic_profiles = false;
};

struct RunConfig {
    std::string input_fna;
    std::string precomp_faa;
    std::string input_dir;        // batch mode: directory of *.fna/*.fa/*.fasta
    std::string proteins_dir;     // batch mode: directory of *.faa (standalone or paired with --input-dir)
    std::string out_dir;
    std::string prodigal_bin = "prodigal";
    std::string simd_str = "auto";
    std::string backend_str = "cpu"; // cpu | cuda | auto
    int gpu_id = 0;
    int gpu_mem_mb = 2048;
    bool enable_gpu_viterbi = true;
    int threads = 8;
    int min_len = 1000;
    int batch_chunk_size = 32; // streaming chunk size in batch mode (0 = load all at once)
    bool force_circular = false;
    bool export_gbk = false;
    bool list_systems_only = false;

    // Output formats configurable via --formats tsv,gff3,jsonl,gbk,defensefinder,macsyfinder
    bool write_tsv = true;
    bool write_gff3 = true;
    bool write_jsonl = true;
    bool write_defensefinder = false;
    bool write_macsyfinder = false;

    // Selected systems (ordered, deduplicated)
    std::vector<std::string> selected_systems;

    // Global & per-system overrides
    std::string global_data_dir;
    std::string global_strictness;
    double global_coverage = -1.0;
    double global_i_evalue = -1.0;
    bool no_cut_ga = false;
    std::string models_root;      // resolved from $OMNILOCUS_MODELS or ~/.local/share/omnilocus/models
    std::string cache_dir;        // binary .olhmm cache dir (default: $OMNILOCUS_CACHE or $HOME/.cache/omnilocus)
    bool no_cache = false;        // --no-cache disables binary .olhmm caching
    bool no_pruning = false;      // --no-pruning disables two-stage anchor pruning (exhaustive Stage-1 scan)

    // Optional post-detection region annotations (default OFF, zero overhead when disabled)
    bool annotate_smcogs = false;
    bool annotate_resfam = false;
    std::string smcogs_db;        // path to smCOGs HMM database (--smcogs-db or $OMNILOCUS_SMCOGS_DB)
    std::string resfam_db;        // path to ResFams HMM database (--resfam-db or $OMNILOCUS_RESFAM_DB)

    // Optional user-supplied custom MacSyFinder model directory (--custom-macsy <dir>)
    std::string custom_macsy_dir;
    std::string custom_macsy_name = "custom_macsy";
    std::string custom_macsy_subdir = "all";

    std::unordered_map<std::string, std::string> data_overrides;       // --data-<sys> <dir>
    std::unordered_map<std::string, std::string> strictness_overrides; // --strictness-<sys> <mode>
    std::unordered_map<std::string, double> coverage_overrides;        // --coverage-<sys> <float>
};

class SystemRegistry {
public:
    SystemRegistry();

    void register_system(SystemProfile profile);
    const SystemProfile* find(const std::string& id) const;
    std::vector<std::string> list_ids() const;
    const std::vector<SystemProfile>& all() const { return profiles_; }

    // Resolve comma-separated --systems spec (supports "all", aliases, deduplication)
    bool resolve_selection(const std::string& spec,
                           std::vector<std::string>& out_ids,
                           std::string& out_error) const;

    // Build configured RuleEngine for a specific system ID given RunConfig overrides
    bool load_engine(const std::string& sys_id,
                     const RunConfig& cfg,
                     RuleEngine& out_engine,
                     std::string& out_resolved_dir,
                     std::string& out_error) const;

    void print_table(const RunConfig& cfg) const;

private:
    std::vector<SystemProfile> profiles_;
    std::unordered_map<std::string, size_t> id_to_idx_;
    std::unordered_map<std::string, std::vector<std::string>> aliases_;
};

// Parse CLI arguments into RunConfig (returns false on error or --help)
bool parse_cli_args(int argc, char** argv, const SystemRegistry& reg, RunConfig& out_cfg, std::string& out_err);

} // namespace omnilocus

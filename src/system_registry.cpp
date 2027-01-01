#include "omnilocus/system_registry.hpp"
#include "omnilocus/macsyfinder_loader.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace fs = std::filesystem;

namespace omnilocus {

namespace {

static std::string to_lower(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

static std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        size_t a = tok.find_first_not_of(" \t");
        size_t b = tok.find_last_not_of(" \t");
        if (a != std::string::npos) out.push_back(to_lower(tok.substr(a, b - a + 1)));
    }
    return out;
}

static bool parse_strict_int(const std::string& s, int& out) {
    if (s.empty() || s.find_first_not_of(" \t\r\n") == std::string::npos) return false;
    try {
        size_t idx = 0;
        long long v = std::stoll(s, &idx, 10);
        while (idx < s.size() && std::isspace((unsigned char)s[idx])) ++idx;
        if (idx != s.size()) return false;
        if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) return false;
        out = static_cast<int>(v);
        return true;
    } catch (const std::invalid_argument&) {
        return false;
    } catch (const std::out_of_range&) {
        return false;
    }
}

static bool parse_strict_double(const std::string& s, double& out) {
    if (s.empty() || s.find_first_not_of(" \t\r\n") == std::string::npos) return false;
    try {
        size_t idx = 0;
        double v = std::stod(s, &idx);
        while (idx < s.size() && std::isspace((unsigned char)s[idx])) ++idx;
        if (idx != s.size()) return false;
        if (!std::isfinite(v)) return false;
        out = v;
        return true;
    } catch (const std::invalid_argument&) {
        return false;
    } catch (const std::out_of_range&) {
        return false;
    }
}

} // namespace

SystemRegistry::SystemRegistry() {
    const char* env_home = std::getenv("HOME");
    std::string default_root = env_home
        ? (std::string(env_home) + "/.local/share/omnilocus/models")
        : "./omnilocus_models";

    const char* env_models = std::getenv("OMNILOCUS_MODELS");
    std::string models_dir = (env_models && env_models[0]) ? std::string(env_models) : default_root;

    const char* env_as = std::getenv("OMNILOCUS_DB");
    std::string as_dir = (env_as && env_as[0]) ? std::string(env_as) : (models_dir + "/antismash/hmm_detection");

    const char* env_df = std::getenv("OMNILOCUS_DEFENSEFINDER_MODELS");
    std::string df_dir = (env_df && env_df[0]) ? std::string(env_df) : (models_dir + "/defense-finder-models");

    register_system({
        "antismash",
        "Secondary metabolite BGCs (antiSMASH 8 rules, 97 rules / 363 HMMs)",
        LoaderKind::ANTISMASH,
        as_dir,
        "relaxed",
        0.0, 0.0, false, 1.0, true
    });
    register_system({
        "gutsmash",
        "Gut primary metabolic gene clusters (gutSMASH, 74 rules / 369 HMMs)",
        LoaderKind::GUTSMASH,
        models_dir + "/gutsmash/gut_hmm_detection",
        "relaxed",
        0.0, 0.0, false, 1.0, false
    });
    register_system({
        "defensefinder",
        "Anti-phage defense systems (DefenseFinder main, 486 models / 1040 HMMs)",
        LoaderKind::DEFENSEFINDER,
        df_dir,
        "DefenseFinder",
        0.4, 0.001, true, 1.0, false
    });
    register_system({
        "defensefinder_rm",
        "Restriction-Modification defense systems (DefenseFinder RM, 24 models / 120 HMMs)",
        LoaderKind::DEFENSEFINDER,
        df_dir,
        "RM",
        0.4, 0.001, true, 1.0, false
    });
    register_system({
        "txsscan",
        "Bacterial secretion systems T1SS-T9SS (TXSScan diderm, 17 models / 181 HMMs)",
        LoaderKind::MACSYFINDER,
        models_dir + "/macsy/TXSScan",
        "bacteria/diderm",
        0.5, 0.001, true, 0.8, false
    });
    register_system({
        "conjscan",
        "Conjugation / T4SS mobilization systems (CONJScan Chromosome, 17 models / 125 HMMs)",
        LoaderKind::MACSYFINDER,
        models_dir + "/macsy/CONJScan",
        "Chromosome",
        0.5, 0.001, true, 0.8, false
    });
    register_system({
        "casfinder",
        "CRISPR-Cas adaptive immunity systems (CasFinder, 44 models / 525 HMMs)",
        LoaderKind::MACSYFINDER,
        models_dir + "/macsy/CasFinder",
        "all",
        0.5, 0.001, true, 0.8, false
    });

    // Convenience aliases
    aliases_["all"] = {"antismash", "gutsmash", "defensefinder", "defensefinder_rm", "txsscan", "conjscan", "casfinder"};
    aliases_["defense"] = {"defensefinder", "defensefinder_rm", "casfinder"};
    aliases_["metabolism"] = {"antismash", "gutsmash"};
    aliases_["macsyfinder"] = {"txsscan"}; // backward-compatible fallback when --system macsyfinder --data <dir> is used
}

void SystemRegistry::register_system(SystemProfile profile) {
    std::string key = to_lower(profile.id);
    profile.id = key;
    if (id_to_idx_.count(key)) {
        profiles_[id_to_idx_[key]] = std::move(profile);
    } else {
        id_to_idx_[key] = profiles_.size();
        profiles_.push_back(std::move(profile));
    }
}

const SystemProfile* SystemRegistry::find(const std::string& id) const {
    auto it = id_to_idx_.find(to_lower(id));
    return (it != id_to_idx_.end()) ? &profiles_[it->second] : nullptr;
}

std::vector<std::string> SystemRegistry::list_ids() const {
    std::vector<std::string> ids;
    ids.reserve(profiles_.size());
    for (const auto& p : profiles_) ids.push_back(p.id);
    return ids;
}

bool SystemRegistry::resolve_selection(const std::string& spec,
                                       std::vector<std::string>& out_ids,
                                       std::string& out_error) const {
    out_ids.clear();
    auto tokens = split_csv(spec);
    if (tokens.empty()) {
        out_error = "Empty --systems specification.";
        return false;
    }
    std::unordered_set<std::string> seen;
    for (const auto& tok : tokens) {
        auto ita = aliases_.find(tok);
        if (ita != aliases_.end()) {
            for (const auto& mapped : ita->second) {
                if (seen.insert(mapped).second) out_ids.push_back(mapped);
            }
            continue;
        }
        if (id_to_idx_.count(tok)) {
            if (seen.insert(tok).second) out_ids.push_back(tok);
            continue;
        }
        out_error = "Unknown system '" + tok + "'. Run --list-systems to see available systems.";
        return false;
    }
    return !out_ids.empty();
}

bool SystemRegistry::load_engine(const std::string& sys_id,
                                 const RunConfig& cfg,
                                 RuleEngine& out_engine,
                                 std::string& out_resolved_dir,
                                 std::string& out_error) const {
    const SystemProfile* prof = find(sys_id);
    if (!prof) {
        out_error = "Unknown system: " + sys_id;
        return false;
    }

    // Resolve data directory: --data-<sys> > --data (when single system) > profile default
    std::string ddir = prof->default_data_dir;
    auto it_d = cfg.data_overrides.find(prof->id);
    if (it_d != cfg.data_overrides.end()) {
        ddir = it_d->second;
    } else if (!cfg.global_data_dir.empty() && cfg.selected_systems.size() == 1) {
        ddir = cfg.global_data_dir;
    }
    out_resolved_dir = ddir;

    // Resolve strictness / subdir: --strictness-<sys> > --strictness (when single system or antiSMASH/gutSMASH) > default
    std::string strict = prof->default_strictness;
    auto it_s = cfg.strictness_overrides.find(prof->id);
    if (it_s != cfg.strictness_overrides.end()) {
        strict = it_s->second;
    } else if (!cfg.global_strictness.empty()) {
        if (cfg.selected_systems.size() == 1 ||
            prof->loader_kind == LoaderKind::ANTISMASH || prof->loader_kind == LoaderKind::GUTSMASH) {
            strict = cfg.global_strictness;
        }
    }

    // Resolve coverage / i-evalue / cut_ga
    double cov = prof->default_coverage;
    auto it_c = cfg.coverage_overrides.find(prof->id);
    if (it_c != cfg.coverage_overrides.end()) cov = it_c->second;
    else if (cfg.global_coverage >= 0.0) cov = cfg.global_coverage;

    double ie = (cfg.global_i_evalue >= 0.0) ? cfg.global_i_evalue : prof->default_i_evalue;
    bool cut_ga = prof->default_use_cut_ga && !cfg.no_cut_ga;

    if (!prof->enable_dynamic_profiles) out_engine.clear_dynamic_profiles();

    if (prof->loader_kind == LoaderKind::ANTISMASH || prof->loader_kind == LoaderKind::GUTSMASH) {
        if (!out_engine.load_antismash_data(ddir, strict)) {
            out_error = "Failed to load rules for '" + prof->id + "' from " + ddir;
            return false;
        }
        return true;
    } else {
        std::string subdir = (strict == "all" || strict == "relaxed") ? "" : strict;
        MacSyFinderRuleLoader loader(subdir, cov, ie, cut_ga, 0.1, prof->default_exch_weight);
        if (!out_engine.load(loader, ddir, subdir)) {
            out_error = "Failed to load MacSyFinder models for '" + prof->id + "' from " + ddir;
            return false;
        }
        return true;
    }
}

void SystemRegistry::print_table(const RunConfig& cfg) const {
    std::printf("Available systems (selectable via --systems <sys1,sys2,...> or aliases: all, defense, metabolism):\n\n");
    std::printf("  %-18s %-8s %-16s %s\n", "SYSTEM ID", "STATUS", "DEFAULT MODE", "DESCRIPTION");
    std::printf("  %-18s %-8s %-16s %s\n", "---------", "------", "------------", "-----------");
    for (const auto& p : profiles_) {
        std::string ddir = p.default_data_dir;
        auto it = cfg.data_overrides.find(p.id);
        if (it != cfg.data_overrides.end()) ddir = it->second;
        std::error_code ec;
        bool ok = fs::exists(ddir, ec);
        std::printf("  %-18s %-8s %-16s %s\n",
                    p.id.c_str(), ok ? "READY" : "MISSING", p.default_strictness.c_str(), p.description.c_str());
    }
    std::printf("\nAliases:\n");
    std::printf("  all         -> antismash,gutsmash,defensefinder,defensefinder_rm,txsscan,conjscan,casfinder\n");
    std::printf("  defense     -> defensefinder,defensefinder_rm,casfinder\n");
    std::printf("  metabolism  -> antismash,gutsmash\n");
}

bool parse_cli_args(int argc, char** argv, const SystemRegistry& reg, RunConfig& out_cfg, std::string& out_err) {
    out_cfg = RunConfig();
    if (const char* ep = std::getenv("OMNILOCUS_PRODIGAL"); ep && ep[0]) {
        out_cfg.prodigal_bin = ep;
    }
    if (const char* em = std::getenv("OMNILOCUS_MODELS"); em && em[0]) {
        out_cfg.models_root = em;
    } else if (const char* eh = std::getenv("HOME"); eh && eh[0]) {
        out_cfg.models_root = std::string(eh) + "/.local/share/omnilocus/models";
    }
    if (const char* es = std::getenv("OMNILOCUS_SMCOGS_DB"); es && es[0]) {
        out_cfg.smcogs_db = es;
    }
    if (const char* er = std::getenv("OMNILOCUS_RESFAM_DB"); er && er[0]) {
        out_cfg.resfam_db = er;
    }
    if (const char* ec = std::getenv("OMNILOCUS_CACHE")) {
        out_cfg.cache_dir = ec;
    } else if (const char* eh = std::getenv("HOME")) {
        out_cfg.cache_dir = std::string(eh) + "/.cache/omnilocus";
    }
    std::string systems_spec;
    bool legacy_macsyfinder = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            out_err = "HELP";
            return false;
        } else if (a == "--list-systems") {
            out_cfg.list_systems_only = true;
        } else if ((a == "-i" || a == "--input") && i + 1 < argc) {
            std::string val = argv[++i];
            if (val.empty()) {
                out_err = "Empty path provided for " + a;
                return false;
            }
            out_cfg.input_fna = val;
        } else if (a == "--input-dir" && i + 1 < argc) {
            std::string val = argv[++i];
            if (val.empty()) {
                out_err = "Empty path provided for " + a;
                return false;
            }
            out_cfg.input_dir = val;
        } else if (a == "--proteins-dir" && i + 1 < argc) {
            std::string val = argv[++i];
            if (val.empty()) {
                out_err = "Empty path provided for " + a;
                return false;
            }
            out_cfg.proteins_dir = val;
        } else if ((a == "-o" || a == "--output-dir") && i + 1 < argc) {
            std::string val = argv[++i];
            if (val.empty()) {
                out_err = "Empty path provided for " + a;
                return false;
            }
            out_cfg.out_dir = val;
        } else if ((a == "-t" || a == "--cpus") && i + 1 < argc) {
            std::string val = argv[++i];
            int parsed = 0;
            if (!parse_strict_int(val, parsed) || parsed <= 0) {
                out_err = "Invalid value for " + a + ": expected positive integer (> 0), got '" + val + "'";
                return false;
            }
            out_cfg.threads = parsed;
        } else if ((a == "--system" || a == "--systems") && i + 1 < argc) {
            std::string val = to_lower(argv[++i]);
            if (val == "macsyfinder") {
                legacy_macsyfinder = true;
                systems_spec = "txsscan"; // overridden by --data & --strictness
            } else {
                systems_spec = val;
            }
        } else if (a == "--strictness" && i + 1 < argc) {
            out_cfg.global_strictness = argv[++i];
        } else if (a == "--data" && i + 1 < argc) {
            out_cfg.global_data_dir = argv[++i];
        } else if (a == "--models-root" && i + 1 < argc) {
            out_cfg.models_root = argv[++i];
        } else if (a == "--simd" && i + 1 < argc) {
            std::string raw = argv[++i];
            std::string val = to_lower(raw);
            if (val != "auto" && val != "avx512" && val != "avx2" &&
                val != "sse2" && val != "neon" && val != "scalar") {
                out_err = "Invalid value for --simd: expected 'auto', 'avx512', 'avx2', 'sse2', 'neon', or 'scalar', got '" + raw + "'";
                return false;
            }
            out_cfg.simd_str = val;
        } else if (a == "--backend" && i + 1 < argc) {
            std::string raw = argv[++i];
            size_t fa = raw.find_first_not_of(" \t\r\n");
            size_t fb = raw.find_last_not_of(" \t\r\n");
            std::string val = (fa == std::string::npos) ? "" : to_lower(raw.substr(fa, fb - fa + 1));
            if (val != "cpu" && val != "cuda" && val != "auto") {
                out_err = "Invalid value for --backend: expected 'cpu', 'cuda', or 'auto', got '" + raw + "'";
                return false;
            }
            out_cfg.backend_str = val;
        } else if (a == "--batch-chunk-size" && i + 1 < argc) {
            std::string val = argv[++i];
            int parsed = 0;
            if (!parse_strict_int(val, parsed) || parsed < 0 || parsed > 1000000) {
                out_err = "Invalid value for --batch-chunk-size: expected integer in [0, 1000000], got '" + val + "'";
                return false;
            }
            out_cfg.batch_chunk_size = parsed;
        } else if (a == "--gpu-id" && i + 1 < argc) {
            std::string val = argv[++i];
            int parsed = 0;
            if (!parse_strict_int(val, parsed) || parsed < 0) {
                out_err = "Invalid value for --gpu-id: expected non-negative integer (>= 0), got '" + val + "'";
                return false;
            }
            out_cfg.gpu_id = parsed;
        } else if (a == "--gpu-mem-mb" && i + 1 < argc) {
            std::string val = argv[++i];
            int parsed = 0;
            if (!parse_strict_int(val, parsed) || parsed < 64 || parsed > 262144) {
                out_err = "Invalid value for --gpu-mem-mb: expected integer in [64, 262144], got '" + val + "'";
                return false;
            }
            out_cfg.gpu_mem_mb = parsed;
        } else if (a == "--no-gpu-viterbi") {
            out_cfg.enable_gpu_viterbi = false;
        } else if (a == "--proteins" && i + 1 < argc) {
            std::string val = argv[++i];
            if (val.empty()) {
                out_err = "Empty path provided for " + a;
                return false;
            }
            out_cfg.precomp_faa = val;
        } else if (a == "--coverage" && i + 1 < argc) {
            std::string val = argv[++i];
            double parsed = 0.0;
            if (!parse_strict_double(val, parsed) || parsed < 0.0 || parsed > 1.0) {
                out_err = "Invalid value for --coverage: expected finite number in [0.0, 1.0], got '" + val + "'";
                return false;
            }
            out_cfg.global_coverage = parsed;
        } else if (a == "--i-evalue" && i + 1 < argc) {
            std::string val = argv[++i];
            double parsed = 0.0;
            if (!parse_strict_double(val, parsed) || parsed < 0.0) {
                out_err = "Invalid value for --i-evalue: expected finite non-negative number (>= 0.0), got '" + val + "'";
                return false;
            }
            out_cfg.global_i_evalue = parsed;
        } else if (a == "--no-cut-ga") {
            out_cfg.no_cut_ga = true;
        } else if (a == "--cache-dir" && i + 1 < argc) {
            out_cfg.cache_dir = argv[++i];
        } else if (a == "--no-cache") {
            out_cfg.no_cache = true;
        } else if (a == "--no-pruning") {
            out_cfg.no_pruning = true;
        } else if (a == "--annotate-smcogs") {
            out_cfg.annotate_smcogs = true;
        } else if (a == "--annotate-resfam") {
            out_cfg.annotate_resfam = true;
        } else if (a == "--smcogs-db" && i + 1 < argc) {
            std::string val = argv[++i];
            if (val.empty()) {
                out_err = "Empty path provided for --smcogs-db";
                return false;
            }
            out_cfg.smcogs_db = val;
        } else if (a == "--resfam-db" && i + 1 < argc) {
            std::string val = argv[++i];
            if (val.empty()) {
                out_err = "Empty path provided for --resfam-db";
                return false;
            }
            out_cfg.resfam_db = val;
        } else if (a == "--custom-macsy" && i + 1 < argc) {
            std::string val = argv[++i];
            if (val.empty()) {
                out_err = "Empty path provided for --custom-macsy";
                return false;
            }
            out_cfg.custom_macsy_dir = val;
        } else if (a == "--custom-macsy-name" && i + 1 < argc) {
            std::string val = to_lower(argv[++i]);
            if (val.empty()) {
                out_err = "Empty name provided for --custom-macsy-name";
                return false;
            }
            out_cfg.custom_macsy_name = val;
        } else if (a == "--custom-macsy-subdir" && i + 1 < argc) {
            out_cfg.custom_macsy_subdir = argv[++i];
        } else if (a == "--prodigal" && i + 1 < argc) {
            std::string val = argv[++i];
            if (val.empty()) {
                out_err = "Empty path provided for --prodigal";
                return false;
            }
            out_cfg.prodigal_bin = val;
        } else if (a == "--minlength" && i + 1 < argc) {
            std::string val = argv[++i];
            int parsed = 0;
            if (!parse_strict_int(val, parsed) || parsed < 0) {
                out_err = "Invalid value for --minlength: expected non-negative integer (>= 0), got '" + val + "'";
                return false;
            }
            out_cfg.min_len = parsed;
        } else if (a == "--circular") {
            out_cfg.force_circular = true;
        } else if (a == "--export-gbk") {
            out_cfg.export_gbk = true;
        } else if (a == "--formats" && i + 1 < argc) {
            out_cfg.write_tsv = out_cfg.write_gff3 = out_cfg.write_jsonl = false;
            out_cfg.write_defensefinder = out_cfg.write_macsyfinder = false;
            auto fmts = split_csv(argv[++i]);
            if (fmts.empty()) {
                out_err = "Empty --formats specification.";
                return false;
            }
            for (const auto& f : fmts) {
                if (f == "tsv") out_cfg.write_tsv = true;
                else if (f == "gff3" || f == "gff") out_cfg.write_gff3 = true;
                else if (f == "jsonl" || f == "json") out_cfg.write_jsonl = true;
                else if (f == "gbk" || f == "genbank") out_cfg.export_gbk = true;
                else if (f == "defensefinder" || f == "df") out_cfg.write_defensefinder = true;
                else if (f == "macsyfinder" || f == "msf") out_cfg.write_macsyfinder = true;
                else {
                    out_err = "Unknown output format: " + f;
                    return false;
                }
            }
        } else if (a.rfind("--data-", 0) == 0 && i + 1 < argc) {
            std::string sys = to_lower(a.substr(7));
            if (sys.empty()) {
                out_err = "Missing system name in flag: " + a;
                return false;
            }
            out_cfg.data_overrides[sys] = argv[++i];
        } else if (a.rfind("--strictness-", 0) == 0 && i + 1 < argc) {
            std::string sys = to_lower(a.substr(13));
            if (sys.empty()) {
                out_err = "Missing system name in flag: " + a;
                return false;
            }
            out_cfg.strictness_overrides[sys] = argv[++i];
        } else if (a.rfind("--coverage-", 0) == 0 && i + 1 < argc) {
            std::string sys = to_lower(a.substr(11));
            std::string val = argv[++i];
            if (sys.empty()) {
                out_err = "Missing system name in flag: " + a;
                return false;
            }
            double parsed = 0.0;
            if (!parse_strict_double(val, parsed) || parsed < 0.0 || parsed > 1.0) {
                out_err = "Invalid value for " + a + ": expected finite number in [0.0, 1.0], got '" + val + "'";
                return false;
            }
            out_cfg.coverage_overrides[sys] = parsed;
        } else {
            out_err = "Unknown or incomplete argument: " + a;
            return false;
        }
    }

    if (out_cfg.list_systems_only) return true;

    if (!out_cfg.custom_macsy_dir.empty() && reg.find(out_cfg.custom_macsy_name) != nullptr) {
        out_err = "Custom MacSyFinder name '" + out_cfg.custom_macsy_name
                + "' conflicts with a built-in system ID; choose a different --custom-macsy-name.";
        return false;
    }

    if (systems_spec.empty()) {
        if (!out_cfg.custom_macsy_dir.empty()) {
            out_cfg.selected_systems = {out_cfg.custom_macsy_name};
        } else {
            systems_spec = "antismash";
        }
    }
    if (!systems_spec.empty()) {
        if (!reg.resolve_selection(systems_spec, out_cfg.selected_systems, out_err)) {
            return false;
        }
        if (!out_cfg.custom_macsy_dir.empty()) {
            if (std::find(out_cfg.selected_systems.begin(), out_cfg.selected_systems.end(),
                          out_cfg.custom_macsy_name) == out_cfg.selected_systems.end()) {
                out_cfg.selected_systems.push_back(out_cfg.custom_macsy_name);
            }
        }
    }
    if (legacy_macsyfinder && out_cfg.global_coverage < 0.0) {
        out_cfg.global_coverage = 0.5;
    }

    bool has_single = (!out_cfg.input_fna.empty() || !out_cfg.precomp_faa.empty());
    bool has_batch  = (!out_cfg.input_dir.empty() || !out_cfg.proteins_dir.empty());
    if (out_cfg.out_dir.empty() || (!has_single && !has_batch)) {
        out_err = "Must specify -o <out_dir> and either -i/--proteins (single) or --input-dir/--proteins-dir (batch).";
        return false;
    }
    if (has_single && has_batch) {
        out_err = "Cannot mix single-genome (-i/--proteins) with batch (--input-dir/--proteins-dir) options.";
        return false;
    }
    return true;
}

} // namespace omnilocus

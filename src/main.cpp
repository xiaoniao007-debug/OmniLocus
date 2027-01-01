#include "omnilocus/backend_factory.hpp"
#include "omnilocus/hmm_scanner.hpp"
#include "omnilocus/orf_provider.hpp"
#include "omnilocus/output_writer.hpp"
#include "omnilocus/prefilter_backend.hpp"
#include "omnilocus/region_annotator.hpp"
#include "omnilocus/rule_engine.hpp"
#include "omnilocus/system_registry.hpp"
#include <omp.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
using namespace omnilocus;

static void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog << " -i <genome.fna> -o <out_dir> [options]\n"
              << "       " << prog << " --input-dir <dir> -o <out_dir> [options]  (batch mode)\n"
              << "       " << prog << " --proteins-dir <dir> -o <out_dir> [options] (protein batch mode)\n"
              << "\nSystem selection (configurable single or multi-system runs):\n"
              << "  --systems <list>          Comma-separated system IDs or aliases (default: antismash)\n"
              << "                            IDs: antismash, gutsmash, defensefinder, defensefinder_rm,\n"
              << "                                 txsscan, conjscan, casfinder\n"
              << "                            Aliases: all, defense, metabolism\n"
              << "  --system <id>             Alias for --systems <id> (also accepts legacy 'macsyfinder')\n"
              << "  --list-systems            List all registered systems, default modes, and readiness\n"
              << "\nInput & execution options:\n"
              << "  -i, --input <file>        Single input genome FASTA (.fna/.fa/.fasta[.gz]) or GenBank (.gbk/.gbff[.gz])\n"
              << "  --proteins <file.faa>     Single precomputed Prodigal/GenBank proteins (.faa[.gz])\n"
              << "  --input-dir <dir>         Batch directory of FASTA/GenBank files (plain or .gz)\n"
              << "  --proteins-dir <dir>      Batch directory of *.faa[.gz] files (standalone or paired with --input-dir)\n"
              << "  -o, --output-dir <dir>    Output directory (writes run_metadata.json + system outputs)\n"
              << "  -t, --cpus <N>            Number of CPU threads (default: 8)\n"
              << "  --simd <level>            auto|avx512|avx2|sse2|neon|scalar (default: auto)\n"
              << "  --backend <mode>          Compute backend: cpu|cuda|auto (default: cpu)\n"
              << "  --gpu-id <N>              CUDA device index when using --backend cuda|auto (default: 0)\n"
              << "  --gpu-mem-mb <M>          GPU memory budget in MB, 64..262144 (default: 2048)\n"
              << "  --no-gpu-viterbi          Disable Stage-2 Viterbi prefilter on GPU (MSV-only)\n"
              << "  --prodigal <path>         Path to prodigal binary\n"
              << "  --minlength <bp>          Minimum contig length (default: 1000)\n"
              << "  --circular                Treat all contigs as circular\n"
              << "\nPer-system, annotation & custom model options:\n"
              << "  --data <dir>              Override model/rule directory (single-system mode)\n"
              << "  --data-<sys> <dir>        Override model/rule directory for a specific system\n"
              << "  --strictness <mode>       relaxed|strict|loose (antiSMASH/gutSMASH) or subdir (MacSyFinder)\n"
              << "  --strictness-<sys> <mode> Override strictness/subdir for a specific system\n"
              << "  --coverage <float>        Override min HMM profile coverage (MacSyFinder/DefenseFinder)\n"
              << "  --coverage-<sys> <float>  Override min profile coverage for a specific system\n"
              << "  --i-evalue <float>        Max domain i-Evalue (default: 0.001)\n"
              << "  --no-cut-ga               Disable --cut_ga in MacSyFinder mode (use -E 0.1)\n"
              << "  --custom-macsy <dir>      Register & run a custom MacSyFinder model directory (definitions/ + profiles/)\n"
              << "  --custom-macsy-name <id>  System ID for --custom-macsy (default: custom_macsy)\n"
              << "  --custom-macsy-subdir <s> Subdirectory filter for --custom-macsy (default: all)\n"
              << "  --annotate-smcogs         Annotate CDSs in detected regions against smCOGs (writes region_annotations.tsv)\n"
              << "  --annotate-resfam         Annotate CDSs in detected regions against ResFams (writes region_annotations.tsv)\n"
              << "  --smcogs-db <file.hmm>    Path to smCOGs HMM database\n"
              << "  --resfam-db <file.hmm>    Path to ResFams HMM database\n"
              << "  --cache-dir <dir>         Binary .olhmm HMM cache directory (default: ~/.cache/omnilocus)\n"
              << "  --no-cache                Disable binary .olhmm HMM caching\n"
              << "  --no-pruning              Disable two-stage anchor pruning (scan all active HMMs in Stage 1)\n"
              << "  --formats <list>          Output formats: tsv,gff3,jsonl,gbk,defensefinder,macsyfinder (default: tsv,gff3,jsonl)\n"
              << "  --export-gbk              Also export antiSMASH-compatible .regionNNN.gbk files\n";
}

static std::string to_lower_ext(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

static void ensure_writable_dir(const std::string& dir_path) {
    std::error_code ec;
    if (fs::exists(dir_path, ec) && !fs::is_directory(dir_path, ec)) {
        throw std::runtime_error("Output path exists and is not a directory: " + dir_path);
    }
    fs::create_directories(dir_path, ec);
    if (ec || !fs::is_directory(dir_path, ec)) {
        throw std::runtime_error("Cannot create output directory '" + dir_path + "'"
                                 + (ec ? (": " + ec.message()) : ""));
    }
    std::string probe = dir_path + "/.omnilocus_write_probe_" + std::to_string(getpid());
    {
        std::ofstream test_out(probe);
        if (!test_out.is_open()) {
            throw std::runtime_error("Output directory is not writable: " + dir_path);
        }
        test_out << "ok\n";
        test_out.flush();
        if (!test_out.good()) {
            std::remove(probe.c_str());
            throw std::runtime_error("Output directory is not writable: " + dir_path);
        }
    }
    std::remove(probe.c_str());
}

struct GenomeItem {
    std::string id;
    std::string fna_path;
    std::string faa_path;
    std::vector<ContigSeq> contigs;
    std::vector<std::vector<CDSInfo>> per_contig_cds;
    const char* orf_name = "PrecomputedFAA";
};

static void check_readable_file(const std::string& path, const char* flag_name) {
    std::error_code ec;
    if (!fs::exists(path, ec)) {
        throw std::runtime_error(std::string("Input file for ") + flag_name + " does not exist: " + path);
    }
    if (fs::is_directory(path, ec)) {
        throw std::runtime_error(std::string("Input path for ") + flag_name + " is a directory, not a file: " + path);
    }
    std::ifstream probe(path, std::ios::binary);
    if (!probe.is_open()) {
        throw std::runtime_error(std::string("Input file for ") + flag_name + " is not readable: " + path);
    }
}

static void check_readable_dir(const std::string& path, const char* flag_name) {
    std::error_code ec;
    if (!fs::exists(path, ec)) {
        throw std::runtime_error(std::string("Input directory for ") + flag_name + " does not exist: " + path);
    }
    if (!fs::is_directory(path, ec)) {
        throw std::runtime_error(std::string("Input path for ") + flag_name + " is not a directory: " + path);
    }
    fs::directory_iterator it(path, ec);
    if (ec) {
        throw std::runtime_error(std::string("Cannot read directory for ") + flag_name + " '" + path + "': " + ec.message());
    }
}

static std::vector<GenomeItem> discover_genomes(const RunConfig& cfg) {
    std::vector<GenomeItem> items;
    const bool batch_mode = (!cfg.input_dir.empty() || !cfg.proteins_dir.empty());
    if (!batch_mode) {
        if (!cfg.input_fna.empty()) check_readable_file(cfg.input_fna, "-i/--input");
        if (!cfg.precomp_faa.empty()) check_readable_file(cfg.precomp_faa, "--proteins");
        std::string src = !cfg.input_fna.empty() ? cfg.input_fna : cfg.precomp_faa;
        items.push_back({strip_bio_extensions(src), cfg.input_fna, cfg.precomp_faa, {}, {}, "PrecomputedFAA"});
        return items;
    }

    if (!cfg.input_dir.empty()) check_readable_dir(cfg.input_dir, "--input-dir");
    if (!cfg.proteins_dir.empty()) check_readable_dir(cfg.proteins_dir, "--proteins-dir");

    std::error_code ec;
    if (!cfg.input_dir.empty()) {
        std::vector<fs::path> inputs;
        for (const auto& entry : fs::directory_iterator(cfg.input_dir, ec)) {
            std::error_code e2;
            std::string pstr = entry.path().string();
            if (entry.is_regular_file(e2) && (is_fasta_path(pstr) || is_genbank_path(pstr))) {
                inputs.push_back(entry.path());
            }
        }
        if (ec) {
            throw std::runtime_error("Error iterating --input-dir '" + cfg.input_dir + "': " + ec.message());
        }
        std::sort(inputs.begin(), inputs.end());
        for (const auto& p : inputs) {
            std::string gid = strip_bio_extensions(p.string());
            std::string faa;
            if (!cfg.proteins_dir.empty()) {
                for (const char* suf : {".faa", ".faa.gz"}) {
                    fs::path cand = fs::path(cfg.proteins_dir) / (gid + suf);
                    std::error_code e2;
                    if (fs::exists(cand, e2) && fs::is_regular_file(cand, e2)) {
                        faa = cand.string();
                        break;
                    }
                }
            }
            items.push_back({gid, p.string(), faa, {}, {}, "PrecomputedFAA"});
        }
    } else {
        std::vector<fs::path> faas;
        for (const auto& entry : fs::directory_iterator(cfg.proteins_dir, ec)) {
            std::error_code e2;
            if (entry.is_regular_file(e2) && is_faa_path(entry.path().string())) {
                faas.push_back(entry.path());
            }
        }
        if (ec) {
            throw std::runtime_error("Error iterating --proteins-dir '" + cfg.proteins_dir + "': " + ec.message());
        }
        std::sort(faas.begin(), faas.end());
        for (const auto& p : faas) {
            items.push_back({strip_bio_extensions(p.string()), "", p.string(), {}, {}, "PrecomputedFAA"});
        }
    }
    return items;
}

int main(int argc, char** argv) {
    try {
        SystemRegistry registry;
        RunConfig cfg;
        std::string parse_err;
        if (!parse_cli_args(argc, argv, registry, cfg, parse_err)) {
            if (parse_err != "HELP") std::cerr << "ERROR: " << parse_err << "\n\n";
            print_usage(argv[0]);
            return (parse_err == "HELP") ? 0 : 1;
        }

        // Register optional user-supplied custom MacSyFinder model pack before --list-systems
        if (!cfg.custom_macsy_dir.empty()) {
            registry.register_system({
                cfg.custom_macsy_name,
                "User-defined custom MacSyFinder models (" + cfg.custom_macsy_dir + ")",
                LoaderKind::MACSYFINDER,
                cfg.custom_macsy_dir,
                cfg.custom_macsy_subdir,
                0.5, 0.001, true, 0.8, false
            });
        }

        if (cfg.list_systems_only) {
            registry.print_table(cfg);
            return 0;
        }

        // Build and pre-validate compute backend configuration (fail fast on explicit --backend cuda if unavailable)
        BackendConfig backend_cfg;
        if (!parse_backend_name(cfg.backend_str, backend_cfg.backend)) {
            std::cerr << "ERROR: Invalid compute backend: " << cfg.backend_str << "\n";
            return 1;
        }
        backend_cfg.simd = parse_simd_name(cfg.simd_str);
        backend_cfg.gpu_id = cfg.gpu_id;
        backend_cfg.gpu_mem_mb = cfg.gpu_mem_mb;
        backend_cfg.enable_gpu_viterbi = cfg.enable_gpu_viterbi;
        {
            std::string cfg_err;
            if (!validate_backend_config(backend_cfg, cfg_err)) {
                std::cerr << "ERROR: " << cfg_err << "\n";
                return 1;
            }
            if (backend_cfg.backend == ComputeBackend::CUDA) {
                std::string probe_notice, probe_err;
                auto probe_backend = resolve_compute_backend(backend_cfg, 0, probe_notice, probe_err);
                if (!probe_backend) {
                    std::cerr << "ERROR: " << probe_err << "\n";
                    return 1;
                }
            }
        }

        const bool batch_mode = (!cfg.input_dir.empty() || !cfg.proteins_dir.empty());
        auto genomes = discover_genomes(cfg);
        if (genomes.empty()) {
            std::cerr << "ERROR: No input genome/protein files found.\n";
            return 1;
        }

        ensure_writable_dir(cfg.out_dir);
        auto t0 = std::chrono::high_resolution_clock::now();

        auto sec = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };

        // 1. Resolve compute backend (estimate CDS count for batch auto-threshold without loading all genomes)
        uint64_t est_cds = batch_mode ? (uint64_t)genomes.size() * 4000ULL : 4000ULL;
        std::string backend_notice, backend_err;
        auto batch_backend = resolve_compute_backend(backend_cfg, est_cds, backend_notice, backend_err);
        if (!batch_backend) {
            std::cerr << "ERROR: " << backend_err << "\n";
            return 1;
        }
        if (!backend_notice.empty()) {
            std::cerr << backend_notice << "\n";
        }
        const IHmmPrefilterBackend* backend = batch_backend->cpu_prefilter();
        if (!backend) {
            std::cerr << "ERROR: Resolved backend '" << batch_backend->name()
                      << "' does not expose a compatible prefilter interface.\n";
            return 1;
        }
        TwoStageHmmScanner scanner(*backend, backend_cfg.msv_f1, batch_backend.get(), backend_cfg);

        // Optional region-level functional annotator (smCOGs / ResFams; 0 overhead when disabled)
        std::unique_ptr<RegionAnnotator> annotator;
        if (cfg.annotate_smcogs || cfg.annotate_resfam) {
            annotator = std::make_unique<RegionAnnotator>(*backend);
            std::string aerr;
            if (cfg.annotate_smcogs) {
                if (!annotator->load_database("smcogs", cfg.smcogs_db, false, 25.0, 1e-5, aerr)) {
                    std::cerr << "ERROR: " << aerr << "\n";
                    return 1;
                }
            }
            if (cfg.annotate_resfam) {
                if (!annotator->load_database("resfam", cfg.resfam_db, true, 25.0, 1e-5, aerr)) {
                    std::cerr << "ERROR: " << aerr << "\n";
                    return 1;
                }
            }
        }

        // 2. Load each selected system's RuleEngine & PreparedHmmIndex ONCE upfront (reused across all chunks)
        struct LoadedSystem {
            std::string id;
            RuleEngine engine;
            PreparedHmmIndex hmm_idx;
            double tier1_s = 0.0, tier2_s = 0.0, rules_s = 0.0, write_s = 0.0, annot_s = 0.0;
            uint64_t t2_pairs = 0, cds = 0;
            size_t regions = 0;
        };
        std::vector<LoadedSystem> loaded_systems;
        loaded_systems.reserve(cfg.selected_systems.size());
        std::string active_cache = cfg.no_cache ? "" : cfg.cache_dir;
        for (const auto& sys_id : cfg.selected_systems) {
            LoadedSystem ls;
            ls.id = sys_id;
            std::string resolved_dir, load_err;
            if (!registry.load_engine(sys_id, cfg, ls.engine, resolved_dir, load_err)) {
                std::cerr << "ERROR: " << load_err << "\n";
                return 1;
            }
            TierPlan plan = ls.engine.build_tier_plan();
            if (cfg.no_pruning) {
                for (const auto& tr : plan.triggers) {
                    for (const auto& h : tr.anchor_hmms) plan.tier1_hmms.insert(h);
                    for (const auto& h : tr.deferred_hmms) plan.tier1_hmms.insert(h);
                }
                plan.triggers.clear();
            }
            ls.hmm_idx = scanner.prepare_index(ls.engine.hmm_db_path(), plan, cfg.threads, active_cache, sys_id);
            loaded_systems.push_back(std::move(ls));
        }

        std::vector<std::unique_ptr<IOutputWriter>> writers;
        if (cfg.write_tsv) writers.push_back(std::make_unique<TsvWriter>());
        if (cfg.write_gff3) writers.push_back(std::make_unique<Gff3Writer>());
        if (cfg.write_jsonl) writers.push_back(std::make_unique<JsonlWriter>());
        if (cfg.export_gbk) writers.push_back(std::make_unique<RegionGenBankWriter>());
        if (cfg.write_defensefinder) writers.push_back(std::make_unique<DefenseFinderTsvWriter>());
        if (cfg.write_macsyfinder) writers.push_back(std::make_unique<MacSyFinderTsvWriter>());

        const bool multi_sys = (cfg.selected_systems.size() > 1);
        std::ofstream summary_out;
        std::string summary_path;
        if (batch_mode) {
            summary_path = cfg.out_dir + "/batch_summary.tsv";
            summary_out.open(summary_path);
            if (!summary_out.is_open()) {
                throw std::runtime_error("Cannot open summary file for writing: " + summary_path);
            }
            summary_out << "genome\tsystem\tcontig\tregion_id\tstart\tend\tlength\tproducts\n";
        } else if (multi_sys) {
            summary_path = cfg.out_dir + "/all_systems_summary.tsv";
            summary_out.open(summary_path);
            if (!summary_out.is_open()) {
                throw std::runtime_error("Cannot open summary file for writing: " + summary_path);
            }
            summary_out << "system\tcontig\tregion_id\tstart\tend\tlength\tproducts\n";
        }

        // 3. Stream genomes in bounded chunks so Peak RSS stays O(1) regardless of total genome count
        const size_t chunk_sz = (batch_mode && cfg.batch_chunk_size > 0)
            ? static_cast<size_t>(cfg.batch_chunk_size) : genomes.size();
        uint64_t grand_total_cds = 0;
        double total_orf_s = 0.0;

        for (size_t c_begin = 0; c_begin < genomes.size(); c_begin += chunk_sz) {
            const size_t c_end = std::min(c_begin + chunk_sz, genomes.size());

            // 3a. Load contigs & obtain ORFs for ONLY this chunk
            auto tc_orf0 = std::chrono::high_resolution_clock::now();
            for (size_t gi = c_begin; gi < c_end; ++gi) {
                auto& g = genomes[gi];
                if (!g.fna_path.empty() && is_genbank_path(g.fna_path)) {
                    read_genbank_contigs_and_cds(g.fna_path, cfg.min_len, cfg.force_circular, g.contigs, g.per_contig_cds);
                    g.orf_name = "GenBankAnnotations";
                    if (g.contigs.empty()) {
                        std::cerr << "WARNING: No GenBank records >= " << cfg.min_len << " bp found in "
                                  << g.fna_path << "; producing 0-region output.\n";
                    }
                } else if (!g.fna_path.empty()) {
                    g.contigs = read_fasta_contigs(g.fna_path, cfg.min_len, cfg.force_circular);
                    if (g.contigs.empty()) {
                        std::cerr << "WARNING: No contigs >= " << cfg.min_len << " bp found in "
                                  << g.fna_path << "; producing 0-region output.\n";
                        g.per_contig_cds.clear();
                        g.orf_name = !g.faa_path.empty() ? "PrecomputedFAA" : "ParallelProdigal";
                        continue;
                    }
                    std::unique_ptr<IOrfProvider> orf_provider;
                    if (!g.faa_path.empty()) {
                        orf_provider = std::make_unique<PrecomputedFaaProvider>(g.faa_path);
                    } else {
                        std::string pdir = batch_mode ? (cfg.out_dir + "/" + g.id) : cfg.out_dir;
                        ensure_writable_dir(pdir);
                        orf_provider = std::make_unique<ParallelProdigalProvider>(cfg.prodigal_bin, pdir);
                    }
                    g.orf_name = orf_provider->name();
                    g.per_contig_cds = orf_provider->predict_orfs(g.contigs, cfg.threads);
                } else {
                    read_standalone_faa(g.faa_path, cfg.force_circular, g.contigs, g.per_contig_cds);
                    g.orf_name = "PrecomputedFAA";
                    if (g.contigs.empty()) {
                        std::cerr << "WARNING: No protein sequences found in " << g.faa_path
                                  << "; producing 0-region output.\n";
                    }
                }
                for (const auto& cv : g.per_contig_cds) grand_total_cds += cv.size();
            }
            auto tc_orf1 = std::chrono::high_resolution_clock::now();
            total_orf_s += sec(tc_orf0, tc_orf1);

            // 3b. Scan all selected systems on this chunk
            for (auto& ls : loaded_systems) {
                for (size_t gi = c_begin; gi < c_end; ++gi) {
                    const auto& g = genomes[gi];
                    ScanStats stats;
                    auto hits_by_contig = scanner.scan_with_index(ls.hmm_idx, g.contigs, g.per_contig_cds, cfg.threads, stats);
                    auto tg_scan = std::chrono::high_resolution_clock::now();

                    std::vector<std::vector<Region>> per_contig_regions(g.contigs.size());
                    if (!g.contigs.empty()) {
                        omp_set_num_threads(cfg.threads);
                        #pragma omp parallel for schedule(dynamic, 1)
                        for (int ci = 0; ci < (int)g.contigs.size(); ++ci) {
                            if (g.per_contig_cds[ci].empty()) continue;
                            per_contig_regions[ci] = ls.engine.detect_regions(
                                g.contigs[ci].id, (int)g.contigs[ci].seq.size(), g.contigs[ci].is_circular,
                                g.per_contig_cds[ci], hits_by_contig[ci], g.contigs[ci].seq
                            );
                        }
                    }
                    auto tg_rules = std::chrono::high_resolution_clock::now();

                    std::string out_sub;
                    if (!batch_mode) {
                        out_sub = multi_sys ? (cfg.out_dir + "/" + ls.id) : cfg.out_dir;
                    } else {
                        out_sub = multi_sys ? (cfg.out_dir + "/" + g.id + "/" + ls.id) : (cfg.out_dir + "/" + g.id);
                    }
                    ensure_writable_dir(out_sub);
                    for (const auto& w : writers) {
                        if (dynamic_cast<const RegionGenBankWriter*>(w.get()) && g.fna_path.empty()) continue;
                        w->write(out_sub, g.contigs, g.per_contig_cds, per_contig_regions);
                    }
                    auto tg_write = std::chrono::high_resolution_clock::now();

                    if (annotator && annotator->has_databases()) {
                        annotator->annotate_and_write(out_sub, g.contigs, g.per_contig_cds, per_contig_regions, cfg.threads);
                    }
                    auto tg_annot = std::chrono::high_resolution_clock::now();

                    size_t g_regs = 0;
                    for (size_t ci = 0; ci < per_contig_regions.size(); ++ci) {
                        int ctg_len = (ci < g.contigs.size()) ? (int)g.contigs[ci].seq.size() : 0;
                        for (const auto& r : per_contig_regions[ci]) {
                            g_regs++;
                            if (batch_mode || multi_sys) {
                                std::string prods;
                                for (size_t pi = 0; pi < r.products.size(); ++pi) {
                                    if (pi) prods += ",";
                                    prods += r.products[pi];
                                }
                                int rlen = (r.crosses_origin && r.end < r.start && ctg_len > 0)
                                    ? (ctg_len - r.start + r.end)
                                    : std::max(0, r.end - r.start);
                                if (batch_mode) summary_out << g.id << "\t";
                                summary_out << ls.id << "\t" << r.contig << "\tregion" << g_regs
                                            << "\t" << r.start << "\t" << r.end << "\t" << rlen
                                            << "\t" << prods << "\n";
                            }
                        }
                    }

                    ls.tier1_s += stats.tier1_s;
                    ls.tier2_s += stats.tier2_s;
                    ls.rules_s += sec(tg_scan, tg_rules);
                    ls.write_s += sec(tg_rules, tg_write);
                    ls.annot_s += sec(tg_write, tg_annot);
                    ls.t2_pairs += stats.tier2_pairs;
                    ls.cds += stats.total_cds;
                    ls.regions += g_regs;
                }
            }

            // 3c. Release chunk genome DNA & protein buffers immediately
            for (size_t gi = c_begin; gi < c_end; ++gi) {
                decltype(genomes[gi].contigs)().swap(genomes[gi].contigs);
                std::vector<std::vector<CDSInfo>>().swap(genomes[gi].per_contig_cds);
            }
        }

        RunMetadata run_meta;
        run_meta.version = "1.0.0";
        run_meta.mode = batch_mode ? "BATCH" : "SINGLE";
        run_meta.backend_requested = cfg.backend_str;
        run_meta.backend_active = batch_backend->name();
        run_meta.simd_active = backend->name();
        run_meta.threads = cfg.threads;
        run_meta.cache_enabled = !cfg.no_cache;
        run_meta.cache_dir = cfg.no_cache ? "" : cfg.cache_dir;
        run_meta.annotate_smcogs = cfg.annotate_smcogs;
        run_meta.annotate_resfam = cfg.annotate_resfam;
        run_meta.num_genomes = genomes.size();
        run_meta.total_cds = grand_total_cds;

        size_t grand_total_regions = 0;
        for (const auto& ls : loaded_systems) {
            grand_total_regions += ls.regions;
            double t2_pct = (ls.cds > 0 && ls.hmm_idx.num_total_hmms() > 0)
                ? (100.0 * (double)ls.t2_pairs / ((double)ls.hmm_idx.num_total_hmms() * (double)ls.cds)) : 0.0;
            double sys_tot = ls.hmm_idx.initial_load_s() + ls.tier1_s + ls.tier2_s + ls.rules_s + ls.write_s + ls.annot_s;

            SystemRunMetrics sm;
            sm.id = ls.id;
            sm.rules = ls.engine.num_rules();
            sm.total_hmms = ls.hmm_idx.num_total_hmms();
            sm.tier1_hmms = ls.hmm_idx.num_tier1_hmms();
            sm.total_cds = ls.cds;
            sm.tier2_pairs = ls.t2_pairs;
            sm.tier2_pct = t2_pct;
            sm.detected = ls.regions;
            sm.cache_hit = ls.hmm_idx.loaded_from_cache();
            sm.hmm_load_s = ls.hmm_idx.initial_load_s();
            sm.tier1_s = ls.tier1_s;
            sm.tier2_s = ls.tier2_s;
            sm.rules_s = ls.rules_s;
            sm.write_s = ls.write_s;
            sm.annot_s = ls.annot_s;
            sm.sys_total_s = sys_tot;
            run_meta.systems.push_back(std::move(sm));

            printf("OmniLocus v1.0.0 [%s] (%s, T=%d) | Genomes=%zu, CDS=%llu | Rules=%zu, HMMs=%zu (T1=%zu) | Detected=%zu\n",
                   ls.id.c_str(), batch_backend->name(), cfg.threads, genomes.size(),
                   (unsigned long long)ls.cds, ls.engine.num_rules(),
                   ls.hmm_idx.num_total_hmms(), ls.hmm_idx.num_tier1_hmms(), ls.regions);
            printf("  Timing[%s]: HMMLoad(%s)=%.3fs | Tier1=%.2fs | Tier2=%.2fs (%.2f%%) | Rules=%.3fs | Write=%.3fs | Annot=%.3fs | SysTotal=%.2fs\n",
                   ls.id.c_str(), ls.hmm_idx.loaded_from_cache() ? "CACHE" : "ASCII",
                   ls.hmm_idx.initial_load_s(), ls.tier1_s, ls.tier2_s, t2_pct,
                   ls.rules_s, ls.write_s, ls.annot_s, sys_tot);
        }

        if (summary_out.is_open()) {
            summary_out.flush();
            if (!summary_out.good()) {
                throw std::runtime_error("Failed writing summary file: " + summary_path);
            }
        }

        auto t_end = std::chrono::high_resolution_clock::now();
        run_meta.total_detected = grand_total_regions;
        run_meta.orf_time_s = total_orf_s;
        run_meta.total_time_s = sec(t0, t_end);
        write_run_metadata_json(cfg.out_dir, run_meta);

        printf("Pipeline Summary: Mode=%s | Genomes=%zu | Systems=%zu | TotalDetected=%zu | ORF=%.2fs | TOTAL=%.2fs\n",
               batch_mode ? "BATCH" : "SINGLE", genomes.size(), cfg.selected_systems.size(),
               grand_total_regions, total_orf_s, sec(t0, t_end));
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "ERROR: " << ex.what() << "\n";
        return 1;
    }
}

#pragma once
#include "omnilocus/types.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace omnilocus {

class IOutputWriter {
public:
    virtual ~IOutputWriter() = default;
    virtual void write(
        const std::string& out_dir,
        const std::vector<ContigSeq>& contigs,
        const std::vector<std::vector<CDSInfo>>& per_contig_cds,
        const std::vector<std::vector<Region>>& per_contig_regions) const = 0;
};

class TsvWriter : public IOutputWriter {
public:
    void write(const std::string& out_dir, const std::vector<ContigSeq>& contigs,
               const std::vector<std::vector<CDSInfo>>& per_contig_cds,
               const std::vector<std::vector<Region>>& per_contig_regions) const override;
};

class Gff3Writer : public IOutputWriter {
public:
    void write(const std::string& out_dir, const std::vector<ContigSeq>& contigs,
               const std::vector<std::vector<CDSInfo>>& per_contig_cds,
               const std::vector<std::vector<Region>>& per_contig_regions) const override;
};

class JsonlWriter : public IOutputWriter {
public:
    void write(const std::string& out_dir, const std::vector<ContigSeq>& contigs,
               const std::vector<std::vector<CDSInfo>>& per_contig_cds,
               const std::vector<std::vector<Region>>& per_contig_regions) const override;
};

// On-demand GenBank exporter for detected BGC regions only (BiG-SCAPE / BiG-SLiCE compatible!)
class RegionGenBankWriter : public IOutputWriter {
public:
    void write(const std::string& out_dir, const std::vector<ContigSeq>& contigs,
               const std::vector<std::vector<CDSInfo>>& per_contig_cds,
               const std::vector<std::vector<Region>>& per_contig_regions) const override;
};

// DefenseFinder-compatible summary table (defense_finder_systems.tsv)
class DefenseFinderTsvWriter : public IOutputWriter {
public:
    void write(const std::string& out_dir, const std::vector<ContigSeq>& contigs,
               const std::vector<std::vector<CDSInfo>>& per_contig_cds,
               const std::vector<std::vector<Region>>& per_contig_regions) const override;
};

// MacSyFinder 2.x-compatible best_solution.tsv table
class MacSyFinderTsvWriter : public IOutputWriter {
public:
    void write(const std::string& out_dir, const std::vector<ContigSeq>& contigs,
               const std::vector<std::vector<CDSInfo>>& per_contig_cds,
               const std::vector<std::vector<Region>>& per_contig_regions) const override;
};

struct SystemRunMetrics {
    std::string id;
    size_t rules = 0;
    size_t total_hmms = 0;
    size_t tier1_hmms = 0;
    uint64_t total_cds = 0;
    uint64_t tier2_pairs = 0;
    double tier2_pct = 0.0;
    size_t detected = 0;
    bool cache_hit = false;
    double hmm_load_s = 0.0;
    double tier1_s = 0.0;
    double tier2_s = 0.0;
    double rules_s = 0.0;
    double write_s = 0.0;
    double annot_s = 0.0;
    double sys_total_s = 0.0;
};

struct RunMetadata {
    std::string version = "1.0.0";
    std::string mode = "SINGLE";
    std::string backend_requested = "cpu";
    std::string backend_active;
    std::string simd_active;
    int threads = 1;
    bool cache_enabled = true;
    std::string cache_dir;
    bool annotate_smcogs = false;
    bool annotate_resfam = false;
    size_t num_genomes = 0;
    uint64_t total_cds = 0;
    size_t total_detected = 0;
    double orf_time_s = 0.0;
    double total_time_s = 0.0;
    std::vector<SystemRunMetrics> systems;
};

void write_run_metadata_json(const std::string& out_dir, const RunMetadata& meta);

} // namespace omnilocus

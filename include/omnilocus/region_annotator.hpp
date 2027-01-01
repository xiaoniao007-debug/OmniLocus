#pragma once
#include "omnilocus/prefilter_backend.hpp"
#include "omnilocus/types.hpp"
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace omnilocus {

struct RegionAnnotationHit {
    std::string contig;
    std::string region_id;
    std::string cds_id;
    int cds_start = 0;
    int cds_end = 0;
    int strand = 1;
    std::string db_name;      // "smcogs" or "resfam"
    std::string hmm_name;
    std::string hmm_acc;
    double bitscore = 0.0;
    double evalue = 1.0;
    std::string description;
};

// Optional post-detection annotator for CDSs inside detected regions (smCOGs / ResFams).
// Loaded once per run and reused across all genomes/systems when enabled.
class RegionAnnotator {
public:
    explicit RegionAnnotator(const IHmmPrefilterBackend& backend);
    ~RegionAnnotator();

    RegionAnnotator(const RegionAnnotator&) = delete;
    RegionAnnotator& operator=(const RegionAnnotator&) = delete;

    // Load an HMM database (e.g. "smcogs" or "resfam").
    // If use_cut_ga is true, profiles with GA cutoffs use GA; otherwise min_bitscore & max_evalue apply.
    bool load_database(const std::string& db_name,
                       const std::string& hmm_path,
                       bool use_cut_ga,
                       double min_bitscore,
                       double max_evalue,
                       std::string& out_err);

    bool has_databases() const;
    size_t num_profiles() const;

    // Annotate CDSs overlapping detected regions and write <out_dir>/region_annotations.tsv.
    // Returns number of annotation hits written.
    size_t annotate_and_write(
        const std::string& out_dir,
        const std::vector<ContigSeq>& contigs,
        const std::vector<std::vector<CDSInfo>>& per_contig_cds,
        const std::vector<std::vector<Region>>& per_contig_regions,
        int threads) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace omnilocus

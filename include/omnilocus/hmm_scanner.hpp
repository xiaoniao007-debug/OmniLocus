#pragma once
#include "omnilocus/backend_factory.hpp"
#include "omnilocus/prefilter_backend.hpp"
#include "omnilocus/types.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace omnilocus {

struct ScanStats {
    double hmm_load_s = 0.0;
    double tier1_s = 0.0;
    double tier2_s = 0.0;
    size_t num_tier1_hmms = 0;
    size_t num_loaded_hmms = 0;
    uint64_t total_cds = 0;
    uint64_t tier2_pairs = 0;
    double tier2_pct() const {
        if (total_cds == 0 || num_loaded_hmms == 0) return 0.0;
        return 100.0 * (double)tier2_pairs / ((double)num_loaded_hmms * (double)total_cds);
    }
};

// Reusable in-memory HMM index (loads Tier-1 HMMs once and caches lazy-loaded Tier-2 HMMs
// across all genomes in a batch without re-parsing .hmm files).
class PreparedHmmIndex {
public:
    PreparedHmmIndex();
    ~PreparedHmmIndex();
    PreparedHmmIndex(PreparedHmmIndex&&) noexcept;
    PreparedHmmIndex& operator=(PreparedHmmIndex&&) noexcept;
    PreparedHmmIndex(const PreparedHmmIndex&) = delete;
    PreparedHmmIndex& operator=(const PreparedHmmIndex&) = delete;

    size_t num_tier1_hmms() const;
    size_t num_total_hmms() const;
    double initial_load_s() const;
    bool loaded_from_cache() const;

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class TwoStageHmmScanner {
public:
    TwoStageHmmScanner(const IHmmPrefilterBackend& backend,
                       double msv_f1 = 0.025,
                       const IBatchPrefilterBackend* batch_backend = nullptr,
                       BackendConfig backend_cfg = {});

    // Load and prepare HMM index once for reuse across 1..N genomes.
    // If cache_dir is non-empty, uses/populates a fingerprinted .olhmm binary cache.
    PreparedHmmIndex prepare_index(
        const std::string& hmm_db_path,
        const TierPlan& plan,
        int threads,
        const std::string& cache_dir = "",
        const std::string& cache_tag = "") const;

    // Scan a single genome using an already-prepared in-memory HMM index (0 disk reload!)
    std::vector<std::vector<ProfileHit>> scan_with_index(
        PreparedHmmIndex& index,
        const std::vector<ContigSeq>& contigs,
        const std::vector<std::vector<CDSInfo>>& per_contig_cds,
        int threads,
        ScanStats& out_stats) const;

    // Convenience one-shot API (backward-compatible)
    std::vector<std::vector<ProfileHit>> scan(
        const std::string& hmm_db_path,
        const TierPlan& plan,
        const std::vector<ContigSeq>& contigs,
        const std::vector<std::vector<CDSInfo>>& per_contig_cds,
        int threads,
        ScanStats& out_stats) const;

private:
    const IHmmPrefilterBackend& backend_;
    double msv_f1_;
    const IBatchPrefilterBackend* batch_backend_ = nullptr;
    BackendConfig backend_cfg_;
};

} // namespace omnilocus

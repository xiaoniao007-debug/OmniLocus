#pragma once
#include "omnilocus/types.hpp"
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace omnilocus {

// Plugin interface for sequence-motif / context-dependent dynamic profiles
class IDynamicProfile {
public:
    virtual ~IDynamicProfile() = default;
    virtual std::string name() const = 0;
    // Implicit HMM signatures required in Tier-1 for this dynamic profile
    virtual std::vector<std::string> required_tier1_sigs() const { return {}; }
    // Optional Tier-2 trigger dependencies (win_bp, anchors, deferred)
    virtual std::vector<TierTrigger> extra_triggers() const { return {}; }

    virtual void find_hits(
        int contig_len,
        bool is_circular,
        const std::vector<CDSInfo>& cds_list,
        std::unordered_map<std::string, std::vector<ProfileHit>>& hits_by_cds) const = 0;

    // Optional DNA-aware overload for 6-frame small-ORF fallback (defaults to find_hits)
    virtual void find_hits_with_dna(
        int contig_len,
        bool is_circular,
        const std::string& contig_seq,
        const std::vector<CDSInfo>& cds_list,
        std::unordered_map<std::string, std::vector<ProfileHit>>& hits_by_cds) const {
        (void)contig_seq;
        find_hits(contig_len, is_circular, cds_list, hits_by_cds);
    }
};

class DynamicProfileRegistry {
public:
    void register_profile(std::unique_ptr<IDynamicProfile> prof);
    void register_antismash8_defaults();

    void apply_all(int contig_len, bool is_circular,
                   const std::vector<CDSInfo>& cds_list,
                   std::unordered_map<std::string, std::vector<ProfileHit>>& hits_by_cds,
                   const std::string& contig_seq = "") const;

    std::unordered_set<std::string> all_required_tier1_sigs() const;
    std::vector<TierTrigger> all_extra_triggers() const;
    size_t size() const { return profiles_.size(); }

private:
    std::vector<std::unique_ptr<IDynamicProfile>> profiles_;
};

} // namespace omnilocus

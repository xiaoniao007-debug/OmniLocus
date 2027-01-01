#pragma once
#include "omnilocus/rule_engine.hpp"
#include "omnilocus/types.hpp"
#include <string>
#include <vector>

namespace omnilocus {

class MacSyFinderRuleLoader : public IRuleLoader {
public:
    explicit MacSyFinderRuleLoader(const std::string& subdir_filter = "",
                                   double min_profile_cov = 0.5,
                                   double i_evalue_sel = 0.001,
                                   bool use_cut_ga = true,
                                   double evalue_search = 0.1,
                                   double exchangeable_weight = 0.8);

    // data_dir: MacSyFinder model root containing definitions/ and profiles/
    // strictness: optional subdir filter override if non-empty and not "all"/"relaxed"
    bool load(const std::string& data_dir,
              const std::string& strictness,
              double cutoff_mult,
              double neigh_mult,
              RuleDatabase& out_db) const override;

    static bool parse_model_xml(const std::string& xml_content,
                                const std::string& model_name,
                                const std::string& family,
                                MacSyModelSpec& out_model);

private:
    std::string subdir_filter_;
    double min_profile_cov_;
    double i_evalue_sel_;
    bool use_cut_ga_;
    double evalue_search_;
    double exchangeable_weight_;
};

// Evaluate all MacSyFinder models on a single contig's CDSs and raw HMM hits
// (with exact macsypy cluster building, System.score, and find_best_solutions).
std::vector<Region> evaluate_macsy_models(
    const std::vector<MacSyModelSpec>& models,
    const std::string& contig_id,
    bool is_circular,
    const std::vector<CDSInfo>& cds_list,
    const std::vector<ProfileHit>& raw_hmm_hits,
    double exchangeable_weight = 0.8);

} // namespace omnilocus

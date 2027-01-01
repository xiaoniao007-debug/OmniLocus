#pragma once
#include "omnilocus/dynamic_profile.hpp"
#include "omnilocus/types.hpp"
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace omnilocus {

enum class CondKind {
    SINGLE,
    AND,
    OR,
    NOT,
    CDS,
    MINIMUM,
    REPEATABLE,
    MINSCORE
};

struct CondNode {
    CondKind kind = CondKind::SINGLE;
    std::string profile;
    double min_score = 0.0;
    int min_count = 1;
    std::vector<std::string> list_profiles;
    std::vector<std::shared_ptr<CondNode>> children;

    void collect_profiles(std::unordered_set<std::string>& out) const;
};

struct DetectionRule {
    std::string name;
    std::string category;
    int cutoff_bp = 20000;
    int neighbourhood_bp = 10000;
    std::vector<std::string> superiors;
    std::shared_ptr<CondNode> condition;
    std::shared_ptr<CondNode> extender;
};

enum class MacSyPresence {
    MANDATORY,
    ACCESSORY,
    NEUTRAL,
    FORBIDDEN
};

struct MacSyGeneSpec {
    std::string name;
    MacSyPresence presence = MacSyPresence::ACCESSORY;
    bool loner = false;
    bool multi_system = false;
    bool multi_model = false;
    int inter_gene_max_space = -1; // -1 = inherit model's inter_gene_max_space
    std::vector<std::string> exchangeables;
};

struct MacSyModelSpec {
    std::string name;
    std::string family;
    int inter_gene_max_space = 5;
    int min_mandatory_genes_required = 1;
    int min_genes_required = 1;
    bool multi_loci = false;
    std::vector<MacSyGeneSpec> genes;
};

struct SigEntry {
    std::string sig_name;
    std::string hmm_name;
    double bit_cutoff = 0.0;
    int hmm_len = 300;
};

struct RuleDatabase {
    std::vector<DetectionRule> rules;
    std::unordered_map<std::string, size_t> rule_idx;
    std::vector<MacSyModelSpec> macsy_models;
    std::unordered_map<std::string, SigEntry> sigs;
    std::unordered_map<std::string, std::vector<SigEntry>> hmm_to_sigs;
    std::vector<std::unordered_set<std::string>> eq_groups;
    std::string hmm_db_path;
    HmmThresholdConfig default_thresholds;
};

// Abstract rule loader (extensible to antiSMASH, gutSMASH, DefenseFinder/MacSyFinder, custom systems)
class IRuleLoader {
public:
    virtual ~IRuleLoader() = default;
    virtual bool load(const std::string& data_dir,
                      const std::string& strictness,
                      double cutoff_mult,
                      double neigh_mult,
                      RuleDatabase& out_db) const = 0;
};

class AntiSmashRuleLoader : public IRuleLoader {
public:
    bool load(const std::string& hmm_detection_dir,
              const std::string& strictness,
              double cutoff_mult,
              double neigh_mult,
              RuleDatabase& out_db) const override;

    static std::shared_ptr<CondNode> parse_condition_expr(const std::string& expr);
};

class RuleEngine {
public:
    RuleEngine();

    bool load(const IRuleLoader& loader,
              const std::string& data_dir,
              const std::string& strictness = "relaxed",
              double cutoff_mult = 1.0,
              double neigh_mult = 1.0);

    bool load_antismash_data(const std::string& hmm_detection_dir,
                             const std::string& strictness = "relaxed",
                             double cutoff_mult = 1.0,
                             double neigh_mult = 1.0);

    DynamicProfileRegistry& dynamic_profiles() { return dyn_registry_; }
    const DynamicProfileRegistry& dynamic_profiles() const { return dyn_registry_; }
    void clear_dynamic_profiles() { dyn_registry_ = DynamicProfileRegistry(); }

    TierPlan build_tier_plan() const;

    std::vector<Region> detect_regions(
        const std::string& contig_id,
        int contig_len,
        bool is_circular,
        const std::vector<CDSInfo>& cds_list,
        const std::vector<ProfileHit>& raw_hmm_hits,
        const std::string& contig_seq = ""
    ) const;

    void filter_equivalence_groups(std::unordered_map<std::string, std::vector<ProfileHit>>& hits_by_cds) const;
    void filter_multiple_per_cds(std::unordered_map<std::string, std::vector<ProfileHit>>& hits_by_cds) const;

    size_t num_rules() const { return db_.rules.size() + db_.macsy_models.size(); }
    size_t num_macsy_models() const { return db_.macsy_models.size(); }
    size_t num_signatures() const { return db_.sigs.size(); }
    size_t num_eq_groups() const { return db_.eq_groups.size(); }
    const std::string& hmm_db_path() const { return db_.hmm_db_path; }
    const RuleDatabase& database() const { return db_; }

private:
    RuleDatabase db_;
    DynamicProfileRegistry dyn_registry_;
};

} // namespace omnilocus

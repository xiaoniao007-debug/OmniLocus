#pragma once
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace omnilocus {

struct ContigSeq {
    std::string id;
    std::string description;
    std::string seq;
    bool is_circular = false;
};

struct CDSInfo {
    std::string id;
    std::string contig;
    int start = 0;   // 0-based half-open [start, end)
    int end = 0;
    int strand = 1;
    std::string translation;
};

struct ProfileHit {
    std::string query_id;
    std::string cds_id;
    double bitscore = 0.0;
    double evalue = 0.0;
    int hmm_from = 0;
    int hmm_to = 0;
    int hit_start = 0;
    int hit_end = 0;
    bool is_dynamic = false;
};

struct Protocluster {
    std::string contig;
    std::string product;
    std::string category;
    int core_start = 0;
    int core_end = 0;
    int start = 0;
    int end = 0;
    bool crosses_origin = false;
    int cutoff_bp = 0;
    int neighbourhood_bp = 0;
    std::vector<int> core_cds_indices;
};

struct Region {
    std::string contig;
    int start = 0;
    int end = 0;
    bool crosses_origin = false;
    std::vector<std::string> products;
    std::vector<int> cds_indices; // CDSs overlapping/belonging to this region
};

struct HmmThresholdConfig {
    bool use_cut_ga = false;       // true for MacSyFinder/DefenseFinder (uses GA1/GA2 if present)
    double evalue_search = 0.1;    // fallback E-value when !use_cut_ga or HMM lacks GA
    double i_evalue_sel = 0.0;     // domain i-Evalue filter (0.0 = disabled; 0.001 for MacSyFinder)
    double min_profile_cov = 0.0;  // (hmm_to - hmm_from) / M filter (0.0 = disabled; 0.4 DF, 0.5 MSF)
    double exchangeable_weight = 0.8; // MacSyFinder default 0.8; DefenseFinder uses 1.0
};

struct TierTrigger {
    std::string name;
    int win_bp = 0;
    std::vector<std::string> anchor_hmms;
    std::vector<std::string> deferred_hmms;
    int win_genes = -1; // >= 0: gene-index window (MacSyFinder); < 0: bp window (antiSMASH/gutSMASH)
};

struct TierPlan {
    std::unordered_map<std::string, double> hmm_cutoffs;
    std::unordered_set<std::string> tier1_hmms;
    std::vector<TierTrigger> triggers;
    HmmThresholdConfig thresholds;
};

inline int interval_distance(int s1, int e1, int s2, int e2, int contig_len, bool is_circular) {
    int lin = (e1 <= s2) ? (s2 - e1) : ((e2 <= s1) ? (s1 - e2) : 0);
    if (!is_circular || lin == 0) return lin;
    int wrap1 = (contig_len - e1) + s2;
    int wrap2 = (contig_len - e2) + s1;
    int m = (lin < wrap1) ? lin : wrap1;
    return (m < wrap2) ? m : wrap2;
}

// Number of intervening genes between CDS indices i1 and i2 (matches macsypy/cluster.py:_colocates)
inline int gene_index_distance(int i1, int i2, int n_genes, bool is_circular) {
    if (i1 == i2) return 0;
    int lo = (i1 < i2) ? i1 : i2;
    int hi = (i1 < i2) ? i2 : i1;
    int lin = hi - lo - 1;
    if (!is_circular || n_genes <= 1) return lin;
    int wrap = (n_genes - 1 - hi) + lo;
    return (lin < wrap) ? lin : wrap;
}

} // namespace omnilocus

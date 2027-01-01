#include "omnilocus/dynamic_profile.hpp"
#include <algorithm>
#include <cctype>
#include <limits>

namespace omnilocus {

namespace {

constexpr size_t MIN_SEQ_LEN = 5;
constexpr size_t MAX_SEQ_LEN = 50000;

inline bool is_upper_aa(char c) {
    unsigned char uc = static_cast<unsigned char>(c);
    return uc >= 'A' && uc <= 'Z';
}

// Match antiSMASH 8 Record.get_cds_features_within_location(extend_location(anchor, max_dist)):
// candidate CDS must be FULLY contained within [anchor.start - max_dist, anchor.end + max_dist].
inline bool is_within_extended_window(const CDSInfo& anchor, const CDSInfo& cand,
                                      int max_dist, int contig_len, bool is_circular) {
    if (anchor.start >= anchor.end || cand.start >= cand.end) return false;
    int ws = anchor.start - max_dist;
    int we = anchor.end + max_dist;
    if (!is_circular || contig_len <= 0) {
        if (contig_len > 0) {
            ws = std::max(0, ws);
            we = std::min(contig_len, we);
        }
        return cand.start >= ws && cand.end <= we;
    }
    if (we - ws >= contig_len) return true;
    if (ws >= 0 && we <= contig_len) return cand.start >= ws && cand.end <= we;
    if (ws < 0) {
        return (cand.start >= ws + contig_len && cand.end <= contig_len) ||
               (cand.start >= 0 && cand.end <= we);
    }
    return (cand.start >= ws && cand.end <= contig_len) ||
           (cand.start >= 0 && cand.end <= we - contig_len);
}

inline int base_to_2bit(char c) {
    switch (std::toupper(static_cast<unsigned char>(c))) {
        case 'T': case 'U': return 0;
        case 'C': return 1;
        case 'A': return 2;
        case 'G': return 3;
        default: return -1;
    }
}

inline char comp_base(char c) {
    switch (std::toupper(static_cast<unsigned char>(c))) {
        case 'A': return 'T';
        case 'T': case 'U': return 'A';
        case 'C': return 'G';
        case 'G': return 'C';
        default: return 'N';
    }
}

// Standard Bacterial/Archaeal Genetic Code (NCBI Table 11), indexed by T=0, C=1, A=2, G=3
static constexpr char CODON_TABLE_11[64] = {
    // Txx
    'F','F','L','L', 'S','S','S','S', 'Y','Y','*','*', 'C','C','*','W',
    // Cxx
    'L','L','L','L', 'P','P','P','P', 'H','H','Q','Q', 'R','R','R','R',
    // Axx
    'I','I','I','M', 'T','T','T','T', 'N','N','K','K', 'S','S','R','R',
    // Gxx
    'V','V','V','V', 'A','A','A','A', 'D','D','E','E', 'G','G','G','G'
};

inline bool is_start_codon_11(int c0, int c1, int c2) {
    // ATG (2,0,3), GTG (3,0,3), TTG (0,0,3)
    return (c1 == 0 && c2 == 3 && (c0 == 2 || c0 == 3 || c0 == 0));
}

inline bool is_stop_codon_11(int c0, int c1, int c2) {
    // TAA (0,2,2), TAG (0,2,3), TGA (0,3,2)
    return (c0 == 0 && ((c1 == 2 && (c2 == 2 || c2 == 3)) || (c1 == 3 && c2 == 2)));
}

template <typename MotifFn>
bool scan_strand_orfs_for_motif(const std::string& dna, size_t min_len_aa, size_t max_len_aa,
                                MotifFn&& motif_fn) {
    const size_t n = dna.size();
    if (n < min_len_aa * 3 + 3) return false;
    std::string aa;
    aa.reserve(256);

    for (size_t frame = 0; frame < 3; ++frame) {
        std::vector<size_t> open_starts;
        for (size_t pos = frame; pos + 3 <= n; pos += 3) {
            int b0 = base_to_2bit(dna[pos]);
            int b1 = base_to_2bit(dna[pos + 1]);
            int b2 = base_to_2bit(dna[pos + 2]);
            if (b0 < 0 || b1 < 0 || b2 < 0) continue;

            if (is_stop_codon_11(b0, b1, b2)) {
                if (!open_starts.empty()) {
                    // antiSMASH get_trimmed_orf: pick the latest in-frame start with length >= min_len_aa
                    size_t chosen = std::string::npos;
                    for (auto it = open_starts.rbegin(); it != open_starts.rend(); ++it) {
                        size_t aa_len = (pos - *it) / 3;
                        if (aa_len >= min_len_aa) {
                            chosen = *it;
                            break;
                        }
                    }
                    if (chosen != std::string::npos) {
                        size_t aa_len = (pos - chosen) / 3;
                        if (max_len_aa == 0 || aa_len <= max_len_aa) {
                            aa.clear();
                            for (size_t p = chosen; p < pos; p += 3) {
                                int c0 = base_to_2bit(dna[p]);
                                int c1 = base_to_2bit(dna[p + 1]);
                                int c2 = base_to_2bit(dna[p + 2]);
                                if (p == chosen) {
                                    aa.push_back('M'); // bacterial start codon translates to Met
                                } else if (c0 < 0 || c1 < 0 || c2 < 0) {
                                    aa.push_back('X');
                                } else {
                                    aa.push_back(CODON_TABLE_11[(c0 << 4) | (c1 << 2) | c2]);
                                }
                            }
                            if (motif_fn(aa)) return true;
                        }
                    }
                    open_starts.clear();
                }
            } else if (is_start_codon_11(b0, b1, b2)) {
                open_starts.push_back(pos);
            }
        }
    }
    return false;
}

inline bool scan_dna_both_strands(const std::string& fwd, size_t min_len_aa, size_t max_len_aa,
                                  const auto& motif_fn) {
    if (fwd.size() < min_len_aa * 3 + 3) return false;
    if (scan_strand_orfs_for_motif(fwd, min_len_aa, max_len_aa, motif_fn)) return true;
    std::string rev(fwd.size(), 'N');
    for (size_t i = 0; i < fwd.size(); ++i) {
        rev[fwd.size() - 1 - i] = comp_base(fwd[i]);
    }
    return scan_strand_orfs_for_motif(rev, min_len_aa, max_len_aa, motif_fn);
}

// Match antiSMASH 8 all_orfs.py::find_intergenic_areas (padding = 10 bp)
inline std::vector<std::pair<int, int>> find_intergenic_intervals(
    int start, int end, const std::vector<const CDSInfo*>& sorted_cds, int min_nt, int padding = 10) {
    std::vector<std::pair<int, int>> areas;
    int last = start;
    for (const CDSInfo* c : sorted_cds) {
        if (c->end <= start || c->start >= end) continue;
        if (c->start + padding > last) {
            int a = std::max(start, last);
            int b = std::min(end, c->start + padding);
            if (b - a >= min_nt) areas.emplace_back(a, b);
            last = c->end - padding;
            continue;
        }
        if (c->start <= last && last <= c->end) {
            last = c->end - padding;
        }
    }
    if (last < end) {
        int a = std::max(start, last);
        if (end - a >= min_nt) areas.emplace_back(a, end);
    }
    return areas;
}

template <typename MotifFn>
bool find_6frame_small_orf_motif(const std::string& contig_seq, const CDSInfo& anchor,
                                 const std::vector<CDSInfo>& cds_list,
                                 bool is_circular, int max_dist,
                                 size_t min_len_aa, size_t max_len_aa,
                                 MotifFn&& motif_fn) {
    const int clen = static_cast<int>(contig_seq.size());
    if (clen <= 0 || anchor.start >= anchor.end) return false;
    int s = std::clamp(anchor.start, 0, clen);
    int e = std::clamp(anchor.end, 0, clen);
    if (s >= e) return false;

    std::vector<const CDSInfo*> sorted_cds;
    sorted_cds.reserve(cds_list.size());
    for (const auto& c : cds_list) {
        if (c.start < c.end) sorted_cds.push_back(&c);
    }
    std::sort(sorted_cds.begin(), sorted_cds.end(),
              [](const CDSInfo* a, const CDSInfo* b) { return a->start < b->start; });

    const int min_nt = static_cast<int>(min_len_aa * 3);
    int ws = s - max_dist;
    int we = e + max_dist;
    std::vector<std::pair<int, int>> ranges;
    if (!is_circular || (ws >= 0 && we <= clen)) {
        ranges.emplace_back(std::max(0, ws), std::min(clen, we));
    } else if (we - ws >= clen) {
        ranges.emplace_back(0, clen);
    } else if (ws < 0) {
        ranges.emplace_back(ws + clen, clen);
        ranges.emplace_back(0, std::min(clen, we));
    } else {
        ranges.emplace_back(std::max(0, ws), clen);
        ranges.emplace_back(0, we - clen);
    }

    for (const auto& [rs, re] : ranges) {
        auto areas = find_intergenic_intervals(rs, re, sorted_cds, min_nt, 10);
        for (const auto& [as, ae] : areas) {
            if (as < 0 || ae > clen || ae <= as) continue;
            std::string sub = contig_seq.substr(static_cast<size_t>(as), static_cast<size_t>(ae - as));
            if (scan_dna_both_strands(sub, min_len_aa, max_len_aa, motif_fn)) return true;
        }
    }
    return false;
}

inline bool match_triceptide(const std::string& t) {
    size_t n = t.size();
    if (n < MIN_SEQ_LEN || n > MAX_SEQ_LEN) return false;
    if (t.find("HAASL") != std::string::npos || t.find("WDN") != std::string::npos) return true;
    for (size_t i = 0; i + 7 <= n; ++i) {
        if (t[i] == 'A' && is_upper_aa(t[i + 1]) &&
            t[i + 2] == 'Y' && is_upper_aa(t[i + 3]) &&
            t[i + 4] == 'D' && is_upper_aa(t[i + 5]) &&
            t[i + 6] == 'P') {
            return true;
        }
    }
    for (size_t i = 0; i + 10 <= n; ++i) {
        if (t[i] == 'Y' && is_upper_aa(t[i + 1]) &&
            t[i + 2] == 'R' && is_upper_aa(t[i + 3]) &&
            t[i + 4] == 'H' && is_upper_aa(t[i + 5]) && is_upper_aa(t[i + 6]) &&
            t[i + 7] == 'H' && is_upper_aa(t[i + 8]) &&
            t[i + 9] == 'R') {
            return true;
        }
    }
    return false;
}

inline bool match_darobactin(const std::string& t) {
    size_t n = t.size();
    if (n < MIN_SEQ_LEN || n > MAX_SEQ_LEN) return false;
    for (size_t i = 0; i + 7 <= n; ++i) {
        if (t[i] == 'W' && is_upper_aa(t[i + 1]) &&
            t[i + 2] == 'W' && is_upper_aa(t[i + 3]) &&
            t[i + 4] == 'K' && is_upper_aa(t[i + 5]) && is_upper_aa(t[i + 6])) {
            return true;
        }
    }
    return false;
}

inline bool match_atropo(const std::string& t) {
    size_t n = t.size();
    if (n < MIN_SEQ_LEN || n > MAX_SEQ_LEN) return false;
    for (size_t i = 0; i + 4 <= n; ++i) {
        if (t[i + 2] == 'L' && t[i + 3] == 'K') {
            if (t[i + 1] == 'S' && (t[i] == 'K' || t[i] == 'R' || t[i] == 'E' || t[i] == 'Q' || t[i] == 'P')) return true;
            if (t[i] == 'K' && t[i + 1] == 'P') return true;
        }
    }
    return false;
}

inline bool has_hit(const std::unordered_map<std::string, std::vector<ProfileHit>>& hits_by_cds,
                    const std::string& cid, const std::string& q) {
    if (hits_by_cds.empty() || cid.empty()) return false;
    auto it = hits_by_cds.find(cid);
    if (it == hits_by_cds.end()) return false;
    for (const auto& h : it->second) if (h.query_id == q) return true;
    return false;
}

class TriceptidePrecursorProfile : public IDynamicProfile {
public:
    std::string name() const override { return "triceptide_precursor"; }
    void find_hits(int, bool, const std::vector<CDSInfo>& cds_list,
                   std::unordered_map<std::string, std::vector<ProfileHit>>& hits_by_cds) const override {
        if (cds_list.empty()) return;
        for (const auto& c : cds_list) {
            if (c.id.empty()) continue;
            size_t len = c.translation.size();
            if (len < MIN_SEQ_LEN || len > MAX_SEQ_LEN) continue;
            if (len >= 10 && len <= 100 && match_triceptide(c.translation)) {
                hits_by_cds[c.id].push_back({"triceptide_precursor", c.id, 10.0, 0.0, 0, 0, 0, 0, true});
            }
        }
    }
};

class DarobactinPrecursorProfile : public IDynamicProfile {
public:
    std::string name() const override { return "darobactin_precursor"; }
    void find_hits(int, bool, const std::vector<CDSInfo>& cds_list,
                   std::unordered_map<std::string, std::vector<ProfileHit>>& hits_by_cds) const override {
        if (cds_list.empty()) return;
        for (const auto& c : cds_list) {
            if (c.id.empty()) continue;
            size_t len = c.translation.size();
            if (len < MIN_SEQ_LEN || len > MAX_SEQ_LEN) continue;
            if (len >= 10 && len <= 80 && match_darobactin(c.translation)) {
                hits_by_cds[c.id].push_back({"darobactin_precursor", c.id, 7.0, 0.0, 0, 0, 0, 0, true});
            }
        }
    }
};

class TriceptideRsamProfile : public IDynamicProfile {
public:
    std::string name() const override { return "triceptide_rSAM"; }
    std::vector<std::string> required_tier1_sigs() const override {
        return {"SAM_SPASM_FxsB", "rSAM_GlyRichRpt", "rSAM_XyeB", "PTHR43273", "TIGR04085", "SPASM"};
    }
    std::vector<TierTrigger> extra_triggers() const override {
        return {{"dyn_triceptide_rsam", 0, {"TIGR04085", "SPASM"}, {"PF04055"}}};
    }
    void find_hits(int contig_len, bool is_circular, const std::vector<CDSInfo>& cds_list,
                   std::unordered_map<std::string, std::vector<ProfileHit>>& hits_by_cds) const override {
        find_hits_with_dna(contig_len, is_circular, "", cds_list, hits_by_cds);
    }
    void find_hits_with_dna(int contig_len, bool is_circular, const std::string& contig_seq,
                            const std::vector<CDSInfo>& cds_list,
                            std::unordered_map<std::string, std::vector<ProfileHit>>& hits_by_cds) const override {
        if (cds_list.empty() || hits_by_cds.empty()) return;
        for (size_t i = 0; i < cds_list.size(); ++i) {
            const auto& c = cds_list[i];
            if (c.id.empty()) continue;
            bool ok = has_hit(hits_by_cds, c.id, "SAM_SPASM_FxsB") ||
                      has_hit(hits_by_cds, c.id, "rSAM_GlyRichRpt") ||
                      has_hit(hits_by_cds, c.id, "rSAM_XyeB") ||
                      has_hit(hits_by_cds, c.id, "PTHR43273") ||
                      (has_hit(hits_by_cds, c.id, "PF04055") &&
                       (has_hit(hits_by_cds, c.id, "TIGR04085") || has_hit(hits_by_cds, c.id, "SPASM")));
            if (!ok) continue;
            bool matched = false;
            // antiSMASH 8 triceptide_rsam.py: max_dist=1000, min_len=10, max_len=0 (no upper cap)
            for (size_t j = 0; j < cds_list.size(); ++j) {
                if (is_within_extended_window(c, cds_list[j], 1000, contig_len, is_circular)) {
                    size_t l2 = cds_list[j].translation.size();
                    if (l2 >= 10 && match_triceptide(cds_list[j].translation)) {
                        matched = true;
                        break;
                    }
                }
            }
            if (!matched && !contig_seq.empty()) {
                matched = find_6frame_small_orf_motif(contig_seq, c, cds_list, is_circular, 1000, 10, 0, match_triceptide);
            }
            if (matched) {
                hits_by_cds[c.id].push_back({"triceptide_rSAM", c.id, 1.0, 0.0, 0, 0, 0, 0, true});
            }
        }
    }
};

class DarobactinRsamProfile : public IDynamicProfile {
public:
    std::string name() const override { return "darobactin_rSAM"; }
    std::vector<std::string> required_tier1_sigs() const override { return {"TIGR04085", "SPASM"}; }
    std::vector<TierTrigger> extra_triggers() const override {
        return {{"dyn_darobactin_rsam", 0, {"TIGR04085", "SPASM"}, {"PF04055"}}};
    }
    void find_hits(int contig_len, bool is_circular, const std::vector<CDSInfo>& cds_list,
                   std::unordered_map<std::string, std::vector<ProfileHit>>& hits_by_cds) const override {
        find_hits_with_dna(contig_len, is_circular, "", cds_list, hits_by_cds);
    }
    void find_hits_with_dna(int contig_len, bool is_circular, const std::string& contig_seq,
                            const std::vector<CDSInfo>& cds_list,
                            std::unordered_map<std::string, std::vector<ProfileHit>>& hits_by_cds) const override {
        if (cds_list.empty() || hits_by_cds.empty()) return;
        for (size_t i = 0; i < cds_list.size(); ++i) {
            const auto& c = cds_list[i];
            if (c.id.empty()) continue;
            if (!(has_hit(hits_by_cds, c.id, "PF04055") &&
                  (has_hit(hits_by_cds, c.id, "TIGR04085") || has_hit(hits_by_cds, c.id, "SPASM")))) continue;
            bool matched = false;
            // antiSMASH 8 darobactin_rsam.py: max_dist=10000, min_len=10, max_len=80
            for (size_t j = 0; j < cds_list.size(); ++j) {
                if (is_within_extended_window(c, cds_list[j], 10000, contig_len, is_circular)) {
                    size_t l2 = cds_list[j].translation.size();
                    if (l2 >= 10 && l2 <= 80 && match_darobactin(cds_list[j].translation)) {
                        matched = true;
                        break;
                    }
                }
            }
            if (!matched && !contig_seq.empty()) {
                matched = find_6frame_small_orf_motif(contig_seq, c, cds_list, is_circular, 10000, 10, 80, match_darobactin);
            }
            if (matched) {
                hits_by_cds[c.id].push_back({"darobactin_rSAM", c.id, 1.0, 0.0, 0, 0, 0, 0, true});
            }
        }
    }
};

class AtropopeptidePrecursorProfile : public IDynamicProfile {
public:
    std::string name() const override { return "atropopeptide_precursor"; }
    std::vector<std::string> required_tier1_sigs() const override { return {"p450", "atropopeptide_p450"}; }
    void find_hits(int contig_len, bool is_circular, const std::vector<CDSInfo>& cds_list,
                   std::unordered_map<std::string, std::vector<ProfileHit>>& hits_by_cds) const override {
        if (cds_list.empty() || hits_by_cds.empty()) return;
        for (size_t i = 0; i < cds_list.size(); ++i) {
            const auto& c = cds_list[i];
            if (c.id.empty()) continue;
            if (!(has_hit(hits_by_cds, c.id, "p450") || has_hit(hits_by_cds, c.id, "atropopeptide_p450"))) continue;
            for (size_t j = 0; j < cds_list.size(); ++j) {
                if (cds_list[j].id.empty()) continue;
                if (is_within_extended_window(c, cds_list[j], 3000, contig_len, is_circular)) {
                    size_t l2 = cds_list[j].translation.size();
                    if (l2 >= 12 && l2 <= 80 && match_atropo(cds_list[j].translation)) {
                        if (!has_hit(hits_by_cds, cds_list[j].id, "atropopeptide_precursor")) {
                            hits_by_cds[cds_list[j].id].push_back({"atropopeptide_precursor", cds_list[j].id, 1.0, 0.0, 0, 0, 0, 0, true});
                        }
                    }
                }
            }
        }
    }
};

} // namespace

void DynamicProfileRegistry::register_profile(std::unique_ptr<IDynamicProfile> prof) {
    if (prof) profiles_.push_back(std::move(prof));
}

void DynamicProfileRegistry::register_antismash8_defaults() {
    profiles_.clear();
    register_profile(std::make_unique<TriceptidePrecursorProfile>());
    register_profile(std::make_unique<DarobactinPrecursorProfile>());
    register_profile(std::make_unique<TriceptideRsamProfile>());
    register_profile(std::make_unique<DarobactinRsamProfile>());
    register_profile(std::make_unique<AtropopeptidePrecursorProfile>());
}

void DynamicProfileRegistry::apply_all(int contig_len, bool is_circular,
                                       const std::vector<CDSInfo>& cds_list,
                                       std::unordered_map<std::string, std::vector<ProfileHit>>& hits_by_cds,
                                       const std::string& contig_seq) const {
    if (cds_list.empty()) return;
    for (const auto& p : profiles_) {
        if (p) p->find_hits_with_dna(contig_len, is_circular, contig_seq, cds_list, hits_by_cds);
    }
}

std::unordered_set<std::string> DynamicProfileRegistry::all_required_tier1_sigs() const {
    std::unordered_set<std::string> res;
    for (const auto& p : profiles_) {
        if (!p) continue;
        for (const auto& s : p->required_tier1_sigs()) res.insert(s);
    }
    return res;
}

std::vector<TierTrigger> DynamicProfileRegistry::all_extra_triggers() const {
    std::vector<TierTrigger> res;
    for (const auto& p : profiles_) {
        if (!p) continue;
        for (auto& t : p->extra_triggers()) res.push_back(std::move(t));
    }
    return res;
}

} // namespace omnilocus

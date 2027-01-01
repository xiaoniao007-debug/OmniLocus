#include "omnilocus/macsyfinder_loader.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace fs = std::filesystem;

namespace omnilocus {

namespace {

constexpr int MAX_EXACT_MWIS_K = 24;
constexpr size_t MAX_DFS_NODES = 200000;
constexpr size_t MAX_COMBO_LONER_PAIRS = 50000;

static std::string strip_xml_comments(const std::string& s, bool& unclosed_comment) {
    unclosed_comment = false;
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        if (i + 3 < s.size() && s.compare(i, 4, "<!--") == 0) {
            size_t end = s.find("-->", i + 4);
            if (end == std::string::npos) {
                unclosed_comment = true;
                break;
            }
            i = end + 3;
        } else {
            out.push_back(s[i++]);
        }
    }
    return out;
}

static std::unordered_map<std::string, std::string> parse_xml_attrs(const std::string& tag_body,
                                                                    bool& malformed) {
    malformed = false;
    std::unordered_map<std::string, std::string> attrs;
    size_t i = 0;
    size_t n = tag_body.size();
    while (i < n && !std::isspace((unsigned char)tag_body[i])) ++i;
    while (i < n) {
        while (i < n && std::isspace((unsigned char)tag_body[i])) ++i;
        if (i >= n || tag_body[i] == '/' || tag_body[i] == '?') break;
        size_t ks = i;
        while (i < n && tag_body[i] != '=' && !std::isspace((unsigned char)tag_body[i])) ++i;
        std::string key = tag_body.substr(ks, i - ks);
        while (i < n && std::isspace((unsigned char)tag_body[i])) ++i;
        if (i >= n || tag_body[i] != '=') continue;
        ++i;
        while (i < n && std::isspace((unsigned char)tag_body[i])) ++i;
        if (i >= n) { malformed = true; break; }
        char q = tag_body[i];
        std::string val;
        if (q == '"' || q == '\'') {
            ++i;
            size_t vs = i;
            while (i < n && tag_body[i] != q) ++i;
            if (i >= n) {
                malformed = true;
                break;
            }
            val = tag_body.substr(vs, i - vs);
            ++i;
        } else {
            size_t vs = i;
            while (i < n && !std::isspace((unsigned char)tag_body[i]) && tag_body[i] != '/') ++i;
            val = tag_body.substr(vs, i - vs);
        }
        if (!key.empty()) attrs[key] = val;
    }
    return attrs;
}

static bool parse_bool_attr(const std::unordered_map<std::string, std::string>& a, const std::string& k) {
    auto it = a.find(k);
    if (it == a.end()) return false;
    std::string v = it->second;
    for (char& c : v) c = (char)std::tolower((unsigned char)c);
    return (v == "1" || v == "true" || v == "yes");
}

static int parse_int_attr(const std::unordered_map<std::string, std::string>& a, const std::string& k, int def) {
    auto it = a.find(k);
    if (it == a.end() || it->second.empty()) return def;
    try {
        size_t pos = 0;
        int val = std::stoi(it->second, &pos);
        if (pos != it->second.size()) return def;
        return val;
    } catch (...) {
        return def;
    }
}

static MacSyPresence parse_presence(const std::string& s) {
    if (s == "mandatory") return MacSyPresence::MANDATORY;
    if (s == "accessory") return MacSyPresence::ACCESSORY;
    if (s == "neutral")   return MacSyPresence::NEUTRAL;
    if (s == "forbidden") return MacSyPresence::FORBIDDEN;
    return MacSyPresence::ACCESSORY;
}

static std::string base_gene_name(const std::string& raw) {
    size_t pos = raw.find_last_of('/');
    return (pos == std::string::npos) ? raw : raw.substr(pos + 1);
}

static std::pair<std::string, int> read_hmm_name_and_len(const std::string& path) {
    std::ifstream f(path);
    std::string line, name;
    int leng = 300;
    if (!f) return {name, leng};
    for (int ln = 0; ln < 30 && std::getline(f, line); ++ln) {
        if (line.rfind("NAME ", 0) == 0) {
            std::istringstream iss(line.substr(5));
            iss >> name;
        } else if (line.rfind("LENG ", 0) == 0) {
            std::istringstream iss(line.substr(5));
            int parsed = 0;
            if ((iss >> parsed) && parsed > 0) leng = parsed;
            break;
        }
    }
    return {name, leng};
}

} // namespace

MacSyFinderRuleLoader::MacSyFinderRuleLoader(const std::string& subdir_filter,
                                             double min_profile_cov,
                                             double i_evalue_sel,
                                             bool use_cut_ga,
                                             double evalue_search,
                                             double exchangeable_weight)
    : subdir_filter_(subdir_filter),
      min_profile_cov_(min_profile_cov),
      i_evalue_sel_(i_evalue_sel),
      use_cut_ga_(use_cut_ga),
      evalue_search_(evalue_search),
      exchangeable_weight_(exchangeable_weight) {}

bool MacSyFinderRuleLoader::parse_model_xml(const std::string& xml_content,
                                            const std::string& model_name,
                                            const std::string& family,
                                            MacSyModelSpec& out_model) {
    out_model = MacSyModelSpec();
    out_model.name = model_name;
    out_model.family = family;

    if (xml_content.empty()) return false;

    bool unclosed_comment = false;
    std::string clean = strip_xml_comments(xml_content, unclosed_comment);
    if (unclosed_comment) {
        std::cerr << "WARNING: Unclosed XML comment in model '" << model_name << "'\n";
        return false;
    }

    bool found_model = false;
    bool closed_model = false;
    bool in_exchangeables = false;
    int current_gene_idx = -1;

    size_t pos = 0;
    while ((pos = clean.find('<', pos)) != std::string::npos) {
        size_t end = clean.find('>', pos + 1);
        if (end == std::string::npos) {
            std::cerr << "WARNING: Unclosed XML tag in model '" << model_name << "'\n";
            return false;
        }
        std::string raw_tag = clean.substr(pos + 1, end - pos - 1);
        pos = end + 1;

        // Detect stray '<' inside a tag outside quoted attribute values
        char in_q = 0;
        for (char ch : raw_tag) {
            if (in_q) {
                if (ch == in_q) in_q = 0;
            } else {
                if (ch == '"' || ch == '\'') in_q = ch;
                else if (ch == '<') {
                    std::cerr << "WARNING: Malformed nested '<' in XML tag for model '" << model_name << "'\n";
                    return false;
                }
            }
        }

        size_t s = 0;
        while (s < raw_tag.size() && std::isspace((unsigned char)raw_tag[s])) ++s;
        if (s >= raw_tag.size() || raw_tag[s] == '?' || raw_tag[s] == '!') continue;

        bool is_closing = (raw_tag[s] == '/');
        if (is_closing) ++s;

        size_t trimmed_end = raw_tag.size();
        while (trimmed_end > s && std::isspace((unsigned char)raw_tag[trimmed_end - 1])) --trimmed_end;
        bool is_self_closing = (!is_closing && trimmed_end > s && raw_tag[trimmed_end - 1] == '/');

        size_t te = s;
        while (te < trimmed_end && !std::isspace((unsigned char)raw_tag[te]) && raw_tag[te] != '/') ++te;
        std::string tag_name = raw_tag.substr(s, te - s);
        if (tag_name.empty()) {
            std::cerr << "WARNING: Empty XML tag name in model '" << model_name << "'\n";
            return false;
        }

        if (is_closing) {
            if (tag_name == "exchangeables") {
                in_exchangeables = false;
            } else if (tag_name == "gene" && !in_exchangeables) {
                current_gene_idx = -1;
            } else if (tag_name == "model") {
                closed_model = true;
            }
            continue;
        }

        bool malformed_attrs = false;
        auto attrs = parse_xml_attrs(raw_tag.substr(s, trimmed_end - s), malformed_attrs);
        if (malformed_attrs) {
            std::cerr << "WARNING: Malformed XML attributes in <" << tag_name << "> for model '"
                      << model_name << "'\n";
            return false;
        }

        if (tag_name == "model") {
            found_model = true;
            if (is_self_closing) closed_model = true;
            out_model.inter_gene_max_space = parse_int_attr(attrs, "inter_gene_max_space", 5);
            out_model.min_mandatory_genes_required = parse_int_attr(attrs, "min_mandatory_genes_required", 1);
            out_model.min_genes_required = parse_int_attr(attrs, "min_genes_required", 1);
            out_model.multi_loci = parse_bool_attr(attrs, "multi_loci");
        } else if (tag_name == "exchangeables") {
            if (!is_self_closing) in_exchangeables = true;
        } else if (tag_name == "gene") {
            auto itn = attrs.find("name");
            if (itn == attrs.end() || itn->second.empty()) continue;
            std::string gname = base_gene_name(itn->second);
            if (gname.empty()) continue;
            if (in_exchangeables) {
                if (current_gene_idx >= 0 && current_gene_idx < (int)out_model.genes.size()) {
                    out_model.genes[current_gene_idx].exchangeables.push_back(gname);
                }
            } else {
                MacSyGeneSpec gs;
                gs.name = gname;
                auto itp = attrs.find("presence");
                gs.presence = (itp != attrs.end()) ? parse_presence(itp->second) : MacSyPresence::ACCESSORY;
                gs.loner = parse_bool_attr(attrs, "loner");
                gs.multi_system = parse_bool_attr(attrs, "multi_system");
                gs.multi_model = parse_bool_attr(attrs, "multi_model");
                gs.inter_gene_max_space = parse_int_attr(attrs, "inter_gene_max_space", -1);
                out_model.genes.push_back(std::move(gs));
                current_gene_idx = is_self_closing ? -1 : ((int)out_model.genes.size() - 1);
            }
        }
    }

    if (!found_model || !closed_model) {
        if (found_model && !closed_model) {
            std::cerr << "WARNING: Truncated XML (missing </model>) in model '" << model_name << "'\n";
        }
        return false;
    }
    if (out_model.genes.empty()) {
        std::cerr << "WARNING: Model '" << model_name << "' defines 0 genes; skipping\n";
        return false;
    }
    if (out_model.inter_gene_max_space < 0) {
        std::cerr << "WARNING: Negative inter_gene_max_space in model '" << model_name << "'; clamping to 0\n";
        out_model.inter_gene_max_space = 0;
    }
    if (out_model.min_genes_required <= 0) {
        std::cerr << "WARNING: Invalid min_genes_required (" << out_model.min_genes_required
                  << ") <= 0 in model '" << model_name << "'; skipping\n";
        return false;
    }
    if (out_model.min_mandatory_genes_required < 0) {
        std::cerr << "WARNING: Negative min_mandatory_genes_required in model '" << model_name << "'; clamping to 0\n";
        out_model.min_mandatory_genes_required = 0;
    }
    int num_mandatory = 0;
    for (const auto& g : out_model.genes) {
        if (g.presence == MacSyPresence::MANDATORY) num_mandatory++;
    }
    if (out_model.min_mandatory_genes_required > num_mandatory) {
        std::cerr << "WARNING: Model '" << model_name << "' requires " << out_model.min_mandatory_genes_required
                  << " mandatory genes but only defines " << num_mandatory << "; skipping\n";
        return false;
    }
    return true;
}

bool MacSyFinderRuleLoader::load(const std::string& data_dir,
                                 const std::string& strictness,
                                 double /*cutoff_mult*/,
                                 double /*neigh_mult*/,
                                 RuleDatabase& out_db) const {
    out_db = RuleDatabase();
    out_db.default_thresholds.use_cut_ga = use_cut_ga_;
    out_db.default_thresholds.evalue_search = evalue_search_;
    out_db.default_thresholds.i_evalue_sel = i_evalue_sel_;
    out_db.default_thresholds.min_profile_cov = min_profile_cov_;
    out_db.default_thresholds.exchangeable_weight = exchangeable_weight_;

    std::error_code ec;
    fs::path root(data_dir);
    fs::path def_root = root / "definitions";
    fs::path prof_root = root / "profiles";
    if (!fs::exists(def_root, ec) || !fs::is_directory(def_root, ec) ||
        !fs::exists(prof_root, ec) || !fs::is_directory(prof_root, ec)) {
        std::cerr << "ERROR: MacSyFinder model directory must contain definitions/ and profiles/: "
                  << data_dir << "\n";
        return false;
    }
    out_db.hmm_db_path = prof_root.string();

    std::string filter = subdir_filter_;
    if (filter.empty() && !strictness.empty() && strictness != "all" && strictness != "relaxed" &&
        strictness != "strict" && strictness != "loose") {
        filter = strictness;
    }

    fs::path search_root = filter.empty() ? def_root : (def_root / filter);
    if (!fs::exists(search_root, ec) || !fs::is_directory(search_root, ec)) {
        std::cerr << "ERROR: MacSyFinder definitions subdir not found: " << search_root.string() << "\n";
        return false;
    }

    std::unordered_map<std::string, std::pair<std::string, int>> stem_to_hmm;
    for (auto it = fs::directory_iterator(prof_root, fs::directory_options::skip_permission_denied, ec);
         !ec && it != fs::directory_iterator(); it.increment(ec)) {
        std::error_code entry_ec;
        if (!it->is_regular_file(entry_ec) || it->path().extension() != ".hmm") continue;
        std::string stem = it->path().stem().string();
        auto [hmm_name, leng] = read_hmm_name_and_len(it->path().string());
        if (hmm_name.empty()) hmm_name = stem;
        stem_to_hmm[stem] = {hmm_name, leng};
        if (hmm_name != stem) stem_to_hmm[hmm_name] = {hmm_name, leng};
    }

    std::vector<fs::path> xml_paths;
    ec.clear();
    for (auto it = fs::recursive_directory_iterator(search_root, fs::directory_options::skip_permission_denied, ec);
         !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
        std::error_code entry_ec;
        if (it->is_regular_file(entry_ec) && it->path().extension() == ".xml") {
            xml_paths.push_back(it->path());
        }
    }
    std::sort(xml_paths.begin(), xml_paths.end());

    std::unordered_set<std::string> warned_missing_hmms;
    for (const auto& xp : xml_paths) {
        std::ifstream f(xp);
        if (!f) continue;
        std::ostringstream ss;
        ss << f.rdbuf();
        std::error_code rel_ec;
        fs::path rel = fs::relative(xp, def_root, rel_ec);
        if (rel_ec) rel = xp.filename();
        std::string model_name = rel.replace_extension("").generic_string();
        std::string family = rel.has_parent_path() ? rel.parent_path().generic_string() : "";

        MacSyModelSpec spec;
        if (!parse_model_xml(ss.str(), model_name, family, spec)) continue;

        auto reg_gene = [&](const std::string& g) {
            if (out_db.sigs.count(g)) return;
            SigEntry se;
            se.sig_name = g;
            auto it = stem_to_hmm.find(g);
            if (it != stem_to_hmm.end()) {
                se.hmm_name = it->second.first;
                se.hmm_len = it->second.second;
            } else {
                if (warned_missing_hmms.insert(g).second) {
                    std::cerr << "WARNING: MacSyFinder model '" << model_name
                              << "' references missing HMM profile '" << g << ".hmm'\n";
                }
                se.hmm_name = g;
                se.hmm_len = 300;
            }
            se.bit_cutoff = 0.0;
            out_db.sigs[g] = se;
            out_db.hmm_to_sigs[se.hmm_name].push_back(se);
        };
        for (const auto& g : spec.genes) {
            reg_gene(g.name);
            for (const auto& ex : g.exchangeables) reg_gene(ex);
        }
        out_db.macsy_models.push_back(std::move(spec));
    }
    return !out_db.macsy_models.empty();
}

std::vector<Region> evaluate_macsy_models(
    const std::vector<MacSyModelSpec>& models,
    const std::string& contig_id,
    bool is_circular,
    const std::vector<CDSInfo>& cds_list,
    const std::vector<ProfileHit>& raw_hmm_hits,
    double exchangeable_weight) {
    std::vector<Region> regions;
    const int n_genes = (int)cds_list.size();
    if (n_genes == 0 || raw_hmm_hits.empty() || models.empty()) return regions;

    // MacSyFinder HitWeight defaults (macsypy/hit.py)
    constexpr double W_MANDATORY = 1.0;
    constexpr double W_ACCESSORY = 0.5;
    constexpr double W_NEUTRAL = 0.0;
    constexpr double W_ITSELF = 1.0;
    const double W_EXCHANGEABLE = exchangeable_weight;
    constexpr double W_OUT_OF_CLUSTER = 0.7;
    constexpr double REDUNDANCY_PENALTY = 1.5;

    std::unordered_map<std::string, int> cds_to_idx;
    cds_to_idx.reserve(n_genes * 2);
    for (int i = 0; i < n_genes; ++i) cds_to_idx[cds_list[i].id] = i;

    // 1. Best-hit per protein (macsypy/hit.py:get_best_hits(key='score'))
    std::unordered_map<int, ProfileHit> best_hit_by_cds;
    for (const auto& h : raw_hmm_hits) {
        auto it_idx = cds_to_idx.find(h.cds_id);
        if (it_idx == cds_to_idx.end()) continue;
        int ci = it_idx->second;
        auto it = best_hit_by_cds.find(ci);
        if (it == best_hit_by_cds.end() ||
            h.bitscore > it->second.bitscore ||
            (h.bitscore == it->second.bitscore && h.evalue < it->second.evalue)) {
            best_hit_by_cds[ci] = h;
        }
    }

    struct PosHit { int cds_idx; const ProfileHit* hit; };
    std::vector<PosHit> sorted_hits;
    sorted_hits.reserve(best_hit_by_cds.size());
    for (const auto& kv : best_hit_by_cds) sorted_hits.push_back({kv.first, &kv.second});
    std::sort(sorted_hits.begin(), sorted_hits.end(),
              [](const PosHit& a, const PosHit& b) { return a.cds_idx < b.cds_idx; });

    struct ModelHitRec {
        int cds_idx;
        int slot_idx;
        std::string matched_name;
        MacSyPresence presence;
        bool is_exchangeable;
        bool loner;
        bool is_true_loner_hit;
        bool multi_system;
        bool multi_model;
        double bitscore;
    };

    struct ClusterRec {
        std::vector<ModelHitRec> hits;
        bool is_true_loner = false; // single-gene loner out-of-cluster
        double score = 0.0;
    };

    struct CandidateSystem {
        int model_idx;
        std::string model_name;
        std::vector<ModelHitRec> hits;
        double score = 0.0;
        double wholeness = 0.0;
        std::vector<int> sorted_positions;
        std::unordered_map<int, ModelHitRec> hit_by_cds;
    };

    auto compute_cluster_score = [&](const ClusterRec& cl) -> double {
        std::unordered_map<int, double> best_by_slot;
        for (const auto& h : cl.hits) {
            double s = 0.0;
            if (h.presence == MacSyPresence::MANDATORY) s = W_MANDATORY;
            else if (h.presence == MacSyPresence::ACCESSORY) s = W_ACCESSORY;
            else if (h.presence == MacSyPresence::NEUTRAL) s = W_NEUTRAL;
            else continue;
            s *= (h.is_exchangeable ? W_EXCHANGEABLE : W_ITSELF);
            if (cl.is_true_loner) s *= W_OUT_OF_CLUSTER;
            auto it = best_by_slot.find(h.slot_idx);
            if (it == best_by_slot.end() || s > it->second) best_by_slot[h.slot_idx] = s;
        }
        double tot = 0.0;
        for (const auto& kv : best_by_slot) tot += kv.second;
        return tot;
    };

    std::vector<CandidateSystem> all_systems;

    // 2. Build clusters & candidate systems per model (matching macsypy/cluster.py + solution.py)
    for (int mi = 0; mi < (int)models.size(); ++mi) {
        const auto& model = models[mi];
        if (model.genes.empty() || model.min_genes_required <= 0) continue;

        int num_mandatory = 0;
        int total_quorum_genes = 0;
        std::unordered_map<std::string, std::vector<std::pair<int, bool>>> prof_to_slots;
        for (int si = 0; si < (int)model.genes.size(); ++si) {
            if (model.genes[si].presence == MacSyPresence::MANDATORY) num_mandatory++;
            if (model.genes[si].presence == MacSyPresence::MANDATORY ||
                model.genes[si].presence == MacSyPresence::ACCESSORY) {
                total_quorum_genes++;
            }
            prof_to_slots[model.genes[si].name].push_back({si, false});
            for (const auto& ex : model.genes[si].exchangeables) {
                prof_to_slots[ex].push_back({si, true});
            }
        }
        if (model.min_mandatory_genes_required > num_mandatory) continue;
        const int eff_min_mand = std::max(0, model.min_mandatory_genes_required);
        const int eff_model_space = std::max(0, model.inter_gene_max_space);

        std::vector<ModelHitRec> mhits;
        for (const auto& ph : sorted_hits) {
            auto it = prof_to_slots.find(ph.hit->query_id);
            if (it == prof_to_slots.end()) continue;
            // Prefer non-exchangeable, then mandatory > accessory > neutral > forbidden
            auto best = it->second[0];
            for (const auto& cand : it->second) {
                if ((cand.second < best.second) ||
                    (cand.second == best.second &&
                     (int)model.genes[cand.first].presence < (int)model.genes[best.first].presence)) {
                    best = cand;
                }
            }
            const auto& gs = model.genes[best.first];
            mhits.push_back({ph.cds_idx, best.first, ph.hit->query_id, gs.presence, best.second,
                             gs.loner, false, gs.multi_system, gs.multi_model, ph.hit->bitscore});
        }
        if (mhits.empty()) continue;

        auto pair_max_space = [&](const ModelHitRec& a, const ModelHitRec& b) -> int {
            int d1 = model.genes[a.slot_idx].inter_gene_max_space;
            int d2 = model.genes[b.slot_idx].inter_gene_max_space;
            if (d1 < 0 && d2 < 0) return eff_model_space;
            if (d1 < 0) return d2;
            if (d2 < 0) return d1;
            return std::min(d1, d2);
        };

        // Exact macsypy/cluster.py:_clusterize + circular merge + do_clst
        std::vector<std::vector<ModelHitRec>> scaffolds;
        std::vector<ModelHitRec> scaff = {mhits[0]};
        for (size_t i = 1; i < mhits.size(); ++i) {
            int dist = gene_index_distance(scaff.back().cds_idx, mhits[i].cds_idx, n_genes, false);
            if (dist <= pair_max_space(scaff.back(), mhits[i])) {
                scaff.push_back(mhits[i]);
            } else {
                scaffolds.push_back(std::move(scaff));
                scaff.clear();
                scaff.push_back(mhits[i]);
            }
        }
        scaffolds.push_back(std::move(scaff));

        // Circular merge between last and first scaffold BEFORE single-gene filtering
        if (is_circular && scaffolds.size() >= 2) {
            const auto& last_h = scaffolds.back().back();
            const auto& first_h = scaffolds.front().front();
            int wrap_dist = (n_genes - 1 - last_h.cds_idx) + first_h.cds_idx;
            if (wrap_dist <= pair_max_space(last_h, first_h)) {
                scaffolds.back().insert(scaffolds.back().end(),
                                        scaffolds.front().begin(),
                                        scaffolds.front().end());
                scaffolds.erase(scaffolds.begin());
            }
        }

        std::vector<ClusterRec> raw_clusters;
        for (auto& sc : scaffolds) {
            if (sc.size() > 1) {
                std::unordered_set<std::string> gtypes;
                bool all_neut = true;
                bool all_loner = true;
                for (const auto& h : sc) {
                    gtypes.insert(h.matched_name);
                    if (h.presence != MacSyPresence::NEUTRAL) all_neut = false;
                    if (!h.loner) all_loner = false;
                }
                if (gtypes.size() > 1) {
                    if (!all_neut) raw_clusters.push_back({std::move(sc), false, 0.0});
                } else if (all_loner) {
                    raw_clusters.push_back({std::move(sc), true, 0.0});
                }
            } else if (sc.size() == 1) {
                if (model.min_genes_required == 1 || sc[0].loner) {
                    bool is_l = sc[0].loner;
                    raw_clusters.push_back({std::move(sc), is_l, 0.0});
                }
            }
        }

        // Exact macsypy/cluster.py:_get_true_loners:
        // Separate true loners (single-function clusters with loner=true) by slot_idx,
        // keeping the single highest-scoring hit per loner function.
        std::vector<ClusterRec> regular_clusters;
        std::map<int, ClusterRec> true_loners;
        for (auto& cl : raw_clusters) {
            std::unordered_set<int> slots;
            bool all_loner = true;
            for (const auto& h : cl.hits) {
                slots.insert(h.slot_idx);
                if (!h.loner) all_loner = false;
            }
            if (slots.size() == 1 && all_loner) {
                int slot = *slots.begin();
                // Pick best hit in this loner cluster: prefer non-exchangeable (itself), then highest bitscore
                auto better_loner = [](const ModelHitRec& a, const ModelHitRec& b) {
                    if (a.is_exchangeable != b.is_exchangeable) return !a.is_exchangeable;
                    return a.bitscore > b.bitscore;
                };
                const ModelHitRec* best_h = &cl.hits[0];
                for (const auto& h : cl.hits) {
                    if (better_loner(h, *best_h)) best_h = &h;
                }
                ModelHitRec lh = *best_h;
                lh.is_true_loner_hit = true;
                ClusterRec lc;
                lc.hits = {lh};
                lc.is_true_loner = true;
                lc.score = compute_cluster_score(lc);
                auto it = true_loners.find(slot);
                if (it == true_loners.end() || better_loner(lh, it->second.hits[0])) {
                    true_loners[slot] = std::move(lc);
                }
            } else {
                cl.is_true_loner = false;
                cl.score = compute_cluster_score(cl);
                regular_clusters.push_back(std::move(cl));
            }
        }

        // Helper to evaluate a combination of clusters and record if valid CandidateSystem
        auto eval_combo = [&](const std::vector<const ClusterRec*>& combo) {
            std::unordered_set<int> mand_slots, acc_slots;
            std::vector<ModelHitRec> all_h;
            for (const auto* cl : combo) {
                for (const auto& h : cl->hits) {
                    if (h.presence == MacSyPresence::FORBIDDEN) return;
                    if (h.presence == MacSyPresence::MANDATORY) mand_slots.insert(h.slot_idx);
                    else if (h.presence == MacSyPresence::ACCESSORY) acc_slots.insert(h.slot_idx);
                    all_h.push_back(h);
                }
            }
            if ((int)mand_slots.size() < eff_min_mand) return;
            if ((int)(mand_slots.size() + acc_slots.size()) < model.min_genes_required) return;

            // Compute exact macsypy System.score()
            double sys_score = 0.0;
            std::unordered_map<int, int> reg_slot_clst_cnt;
            std::unordered_set<int> reg_slots;
            for (const auto* cl : combo) {
                if (!cl->is_true_loner) {
                    sys_score += cl->score;
                    std::unordered_set<int> cl_slots;
                    for (const auto& h : cl->hits) {
                        if (h.presence == MacSyPresence::MANDATORY || h.presence == MacSyPresence::ACCESSORY) {
                            cl_slots.insert(h.slot_idx);
                            reg_slots.insert(h.slot_idx);
                        }
                    }
                    for (int s : cl_slots) reg_slot_clst_cnt[s]++;
                }
            }
            for (const auto& kv : reg_slot_clst_cnt) {
                if (kv.second > 1) sys_score -= (kv.second - 1) * REDUNDANCY_PENALTY;
            }
            for (const auto* cl : combo) {
                if (cl->is_true_loner) {
                    int s = cl->hits[0].slot_idx;
                    if (!reg_slots.count(s)) sys_score += cl->score;
                }
            }

            CandidateSystem cs;
            cs.model_idx = mi;
            cs.model_name = model.name;
            cs.score = sys_score;
            cs.wholeness = total_quorum_genes > 0
                ? (double)(mand_slots.size() + acc_slots.size()) / (double)total_quorum_genes
                : 0.0;
            std::sort(all_h.begin(), all_h.end(),
                      [](const ModelHitRec& a, const ModelHitRec& b) { return a.cds_idx < b.cds_idx; });
            for (const auto& h : all_h) {
                cs.sorted_positions.push_back(h.cds_idx);
                cs.hit_by_cds[h.cds_idx] = h;
            }
            cs.hits = std::move(all_h);
            all_systems.push_back(std::move(cs));
        };

        // Generate cluster combinations (exact macsypy/solution.py:combine_clusters)
        std::vector<std::vector<const ClusterRec*>> base_combos;
        if (!regular_clusters.empty()) {
            if (!model.multi_loci) {
                for (const auto& cl : regular_clusters) base_combos.push_back({&cl});
            } else {
                // Limit combinatorial explosion if > 12 regular clusters
                size_t nrc = regular_clusters.size();
                if (nrc <= 12) {
                    size_t n_masks = (size_t)1 << nrc;
                    for (size_t mask = 1; mask < n_masks; ++mask) {
                        std::vector<const ClusterRec*> sub;
                        for (size_t b = 0; b < nrc; ++b) {
                            if (mask & ((size_t)1 << b)) sub.push_back(&regular_clusters[b]);
                        }
                        base_combos.push_back(std::move(sub));
                    }
                } else {
                    std::cerr << "WARNING: multi_loci model '" << model.name << "' has " << nrc
                              << " regular clusters (>12); using bounded singleton+union combinations.\n";
                    for (const auto& cl : regular_clusters) base_combos.push_back({&cl});
                    std::vector<const ClusterRec*> all_c;
                    for (const auto& cl : regular_clusters) all_c.push_back(&cl);
                    base_combos.push_back(std::move(all_c));
                }
            }
        }

        // Evaluate base_combos alone
        for (const auto& bc : base_combos) eval_combo(bc);

        // Combine with true_loners subsets
        if (!true_loners.empty()) {
            std::vector<std::pair<int, const ClusterRec*>> loner_vec;
            for (const auto& kv : true_loners) loner_vec.push_back({kv.first, &kv.second});
            size_t nl = std::min(loner_vec.size(), (size_t)10);
            size_t n_lmasks = (size_t)1 << nl;
            if (base_combos.size() * n_lmasks > MAX_COMBO_LONER_PAIRS) {
                std::cerr << "WARNING: Model '" << model.name << "' has " << base_combos.size()
                          << " cluster combos x " << n_lmasks
                          << " loner subsets; falling back to greedy loner attachment.\n";
                for (const auto& lv : loner_vec) eval_combo({lv.second});
                for (const auto& bc : base_combos) {
                    std::unordered_set<int> used_slots;
                    for (const auto* cl : bc) {
                        for (const auto& h : cl->hits) used_slots.insert(h.slot_idx);
                    }
                    std::vector<const ClusterRec*> merged = bc;
                    for (const auto& lv : loner_vec) {
                        if (!used_slots.count(lv.first)) merged.push_back(lv.second);
                    }
                    if (merged.size() > bc.size()) eval_combo(merged);
                }
            } else {
                for (size_t lmask = 1; lmask < n_lmasks; ++lmask) {
                    std::vector<int> lslots;
                    std::vector<const ClusterRec*> lclsts;
                    for (size_t b = 0; b < nl; ++b) {
                        if (lmask & ((size_t)1 << b)) {
                            lslots.push_back(loner_vec[b].first);
                            lclsts.push_back(loner_vec[b].second);
                        }
                    }
                    // Add loners alone (in case min_genes_required == 1 with loner)
                    eval_combo(lclsts);
                    // Add loners to each base_combo that doesn't already fulfill those loner slots
                    for (const auto& bc : base_combos) {
                        bool conflict = false;
                        for (const auto* cl : bc) {
                            for (const auto& h : cl->hits) {
                                for (int ls : lslots) {
                                    if (h.slot_idx == ls) { conflict = true; break; }
                                }
                                if (conflict) break;
                            }
                            if (conflict) break;
                        }
                        if (!conflict) {
                            std::vector<const ClusterRec*> merged = bc;
                            merged.insert(merged.end(), lclsts.begin(), lclsts.end());
                            eval_combo(merged);
                        }
                    }
                }
            }
        }
    }

    if (all_systems.empty()) return regions;

    // 3. Exact macsypy/solution.py:find_best_solutions (MWIS on conflict graph per connected component)
    const int NS = (int)all_systems.size();
    auto is_compatible = [&](int i, int j) -> bool {
        const auto& a = all_systems[i];
        const auto& b = all_systems[j];
        if (a.model_idx == b.model_idx) {
            for (const auto& kv : a.hit_by_cds) {
                if (kv.second.is_true_loner_hit || kv.second.multi_system) continue;
                auto it = b.hit_by_cds.find(kv.first);
                if (it != b.hit_by_cds.end() && !(it->second.is_true_loner_hit || it->second.multi_system)) {
                    return false;
                }
            }
            return true;
        } else {
            for (const auto& kv : a.hit_by_cds) {
                auto it = b.hit_by_cds.find(kv.first);
                if (it != b.hit_by_cds.end()) {
                    if (!(kv.second.multi_model && it->second.multi_model)) return false;
                }
            }
            return true;
        }
    };

    std::vector<std::vector<int>> conflict_adj(NS);
    for (int i = 0; i < NS; ++i) {
        for (int j = i + 1; j < NS; ++j) {
            if (!is_compatible(i, j)) {
                conflict_adj[i].push_back(j);
                conflict_adj[j].push_back(i);
            }
        }
    }

    // Connected components of the conflict graph
    std::vector<bool> vis(NS, false);
    std::vector<int> chosen_systems;

    struct SolKey {
        double score = -1e18;
        int hits_number = 0;
        int num_sys = 0;
        double avg_wholeness = 0.0;
        std::vector<int> positions;

        bool better_than(const SolKey& o) const {
            if (std::fabs(score - o.score) > 1e-9) return score > o.score;
            if (hits_number != o.hits_number) return hits_number > o.hits_number;
            if (num_sys != o.num_sys) return num_sys > o.num_sys;
            if (std::fabs(avg_wholeness - o.avg_wholeness) > 1e-9) return avg_wholeness > o.avg_wholeness;
            return positions > o.positions;
        }
    };

    auto eval_sol_key = [&](const std::vector<int>& idxs) -> SolKey {
        SolKey k;
        k.score = 0.0;
        k.num_sys = (int)idxs.size();
        double wsum = 0.0;
        for (int si : idxs) {
            k.score += all_systems[si].score;
            k.hits_number += (int)all_systems[si].hits.size();
            wsum += all_systems[si].wholeness;
            for (int p : all_systems[si].sorted_positions) k.positions.push_back(p);
        }
        k.avg_wholeness = k.num_sys > 0 ? (wsum / k.num_sys) : 0.0;
        std::sort(k.positions.begin(), k.positions.end());
        return k;
    };

    for (int start = 0; start < NS; ++start) {
        if (vis[start]) continue;
        std::vector<int> comp;
        std::vector<int> stk = {start};
        vis[start] = true;
        while (!stk.empty()) {
            int u = stk.back(); stk.pop_back();
            comp.push_back(u);
            for (int v : conflict_adj[u]) {
                if (!vis[v]) { vis[v] = true; stk.push_back(v); }
            }
        }
        if (comp.size() == 1) {
            chosen_systems.push_back(comp[0]);
            continue;
        }

        // Deterministic vertex order by descending score, hits, wholeness, positions
        std::sort(comp.begin(), comp.end(), [&](int a, int b) {
            if (std::fabs(all_systems[a].score - all_systems[b].score) > 1e-9)
                return all_systems[a].score > all_systems[b].score;
            if (all_systems[a].hits.size() != all_systems[b].hits.size())
                return all_systems[a].hits.size() > all_systems[b].hits.size();
            if (std::fabs(all_systems[a].wholeness - all_systems[b].wholeness) > 1e-9)
                return all_systems[a].wholeness > all_systems[b].wholeness;
            return all_systems[a].sorted_positions > all_systems[b].sorted_positions;
        });
        int K = (int)comp.size();
        std::unordered_map<int, int> g2l;
        for (int i = 0; i < K; ++i) g2l[comp[i]] = i;
        std::vector<std::vector<int>> local_conf(K);
        for (int i = 0; i < K; ++i) {
            for (int v : conflict_adj[comp[i]]) local_conf[i].push_back(g2l[v]);
        }

        auto greedy_mwis = [&]() -> std::vector<int> {
            std::vector<int> res;
            std::vector<bool> gblocked(K, false);
            for (int i = 0; i < K; ++i) {
                if (gblocked[i]) continue;
                if (all_systems[comp[i]].score < 0.0 && !res.empty()) continue;
                res.push_back(comp[i]);
                gblocked[i] = true;
                for (int nb : local_conf[i]) gblocked[nb] = true;
            }
            return res;
        };

        if (K > MAX_EXACT_MWIS_K) {
            std::cerr << "WARNING: MacSyFinder conflict component size K=" << K
                      << " exceeds exact MWIS limit (" << MAX_EXACT_MWIS_K
                      << "); falling back to deterministic greedy MWIS.\n";
            for (int si : greedy_mwis()) chosen_systems.push_back(si);
            continue;
        }

        std::vector<double> suffix_max(K + 1, 0.0);
        for (int i = K - 1; i >= 0; --i) {
            suffix_max[i] = suffix_max[i + 1] + std::max(0.0, all_systems[comp[i]].score);
        }

        // Seed branch-and-bound with deterministic greedy MWIS for tight pruning & safe fallback
        std::vector<int> best_set = greedy_mwis();
        SolKey best_key = eval_sol_key(best_set);
        std::vector<int> cur_set;
        std::vector<int> blocked(K, 0);
        size_t dfs_nodes = 0;
        bool budget_exceeded = false;

        std::function<void(int, double)> dfs = [&](int idx, double cur_score) {
            if (budget_exceeded) return;
            if (++dfs_nodes > MAX_DFS_NODES) {
                budget_exceeded = true;
                return;
            }
            if (cur_score + suffix_max[idx] < best_key.score - 1e-9) return;
            if (idx == K) {
                SolKey k = eval_sol_key(cur_set);
                if (k.better_than(best_key)) {
                    best_key = std::move(k);
                    best_set = cur_set;
                }
                return;
            }
            if (!blocked[idx]) {
                cur_set.push_back(comp[idx]);
                for (int nb : local_conf[idx]) blocked[nb]++;
                dfs(idx + 1, cur_score + all_systems[comp[idx]].score);
                for (int nb : local_conf[idx]) blocked[nb]--;
                cur_set.pop_back();
            }
            if (!budget_exceeded) {
                dfs(idx + 1, cur_score);
            }
        };
        dfs(0, 0.0);
        if (budget_exceeded) {
            std::cerr << "WARNING: MacSyFinder MWIS DFS node budget (" << MAX_DFS_NODES
                      << ") exceeded for component K=" << K
                      << "; using best deterministic solution found.\n";
        }
        for (int si : best_set) chosen_systems.push_back(si);
    }

    // 4. Convert winning best_solution systems to Region structs
    for (int si : chosen_systems) {
        const auto& cs = all_systems[si];
        Region reg;
        reg.contig = contig_id;
        reg.products = {cs.model_name};
        int min_bp = std::numeric_limits<int>::max();
        int max_bp = std::numeric_limits<int>::min();
        for (const auto& h : cs.hits) {
            if (h.cds_idx < 0 || h.cds_idx >= n_genes) continue;
            reg.cds_indices.push_back(h.cds_idx);
            min_bp = std::min(min_bp, cds_list[h.cds_idx].start);
            max_bp = std::max(max_bp, cds_list[h.cds_idx].end);
        }
        std::sort(reg.cds_indices.begin(), reg.cds_indices.end());
        reg.cds_indices.erase(std::unique(reg.cds_indices.begin(), reg.cds_indices.end()), reg.cds_indices.end());
        if (min_bp <= max_bp) {
            reg.start = std::max(0, min_bp);
            reg.end = std::max(reg.start, max_bp);
        } else {
            reg.start = 0;
            reg.end = 0;
        }
        reg.crosses_origin = false;
        regions.push_back(std::move(reg));
    }

    std::sort(regions.begin(), regions.end(), [](const Region& a, const Region& b) {
        if (a.start != b.start) return a.start < b.start;
        if (a.end != b.end) return a.end < b.end;
        return a.products < b.products;
    });
    return regions;
}

} // namespace omnilocus

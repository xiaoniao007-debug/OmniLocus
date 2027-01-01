#include "omnilocus/rule_engine.hpp"
#include "omnilocus/macsyfinder_loader.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>

namespace omnilocus {

static std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

void CondNode::collect_profiles(std::unordered_set<std::string>& out) const {
    if (kind == CondKind::SINGLE || kind == CondKind::MINSCORE) {
        if (!profile.empty()) out.insert(profile);
    }
    for (const auto& p : list_profiles) {
        if (!p.empty()) out.insert(p);
    }
    for (const auto& ch : children) {
        if (ch) ch->collect_profiles(out);
    }
}

namespace {

constexpr int MAX_PARSE_DEPTH = 128;
constexpr int MAX_MACRO_DEPTH = 64;

bool safe_parse_int(const std::string& raw, int& out) {
    std::string t = trim(raw);
    if (t.empty()) return false;
    try {
        size_t pos = 0;
        int val = std::stoi(t, &pos);
        if (pos != t.size()) return false;
        out = val;
        return true;
    } catch (...) {
        return false;
    }
}

bool safe_parse_double(const std::string& raw, double& out) {
    std::string t = trim(raw);
    if (t.empty()) return false;
    try {
        size_t pos = 0;
        double val = std::stod(t, &pos);
        if (pos != t.size() || !std::isfinite(val)) return false;
        out = val;
        return true;
    } catch (...) {
        return false;
    }
}

bool is_valid_profile_token(const std::string& tok) {
    if (tok.empty()) return false;
    if (tok == "(" || tok == ")" || tok == "[" || tok == "]" || tok == ",") return false;
    if (tok == "and" || tok == "or" || tok == "not" ||
        tok == "cds" || tok == "minimum" || tok == "repeatable" || tok == "minscore") {
        return false;
    }
    return true;
}

struct Lexer {
    std::vector<std::string> toks;
    size_t pos = 0;
    bool failed = false;
    std::string error_msg;

    explicit Lexer(const std::string& s) {
        size_t i = 0, n = s.size();
        while (i < n) {
            if (std::isspace((unsigned char)s[i])) { i++; continue; }
            if (s[i] == '(' || s[i] == ')' || s[i] == '[' || s[i] == ']' || s[i] == ',') {
                toks.push_back(std::string(1, s[i]));
                i++;
            } else {
                size_t j = i;
                while (j < n && !std::isspace((unsigned char)s[j]) &&
                       s[j] != '(' && s[j] != ')' && s[j] != '[' && s[j] != ']' && s[j] != ',') {
                    j++;
                }
                toks.push_back(s.substr(i, j - i));
                i = j;
            }
        }
    }
    bool eof() const { return pos >= toks.size(); }
    const std::string& peek() const { static const std::string empty; return eof() ? empty : toks[pos]; }
    std::string next() { return eof() ? "" : toks[pos++]; }
    bool match(const std::string& t) { if (!eof() && toks[pos] == t) { pos++; return true; } return false; }
    void fail(const std::string& msg) {
        if (!failed) {
            failed = true;
            error_msg = msg;
        }
    }
};

std::shared_ptr<CondNode> parse_or(Lexer& lx, int depth);

std::shared_ptr<CondNode> parse_primary(Lexer& lx, int depth) {
    if (lx.failed) return nullptr;
    if (depth > MAX_PARSE_DEPTH) {
        lx.fail("condition expression exceeds maximum recursion depth");
        return nullptr;
    }
    if (lx.eof()) {
        lx.fail("unexpected end of condition expression");
        return nullptr;
    }
    if (lx.match("(")) {
        auto node = parse_or(lx, depth + 1);
        if (!node || lx.failed) return nullptr;
        if (!lx.match(")")) {
            lx.fail("unbalanced '(' in condition expression");
            return nullptr;
        }
        return node;
    }
    std::string tok = lx.next();
    if (tok == "cds") {
        if (!lx.match("(")) {
            lx.fail("expected '(' after cds");
            return nullptr;
        }
        auto child = parse_or(lx, depth + 1);
        if (!child || lx.failed) return nullptr;
        if (!lx.match(")")) {
            lx.fail("unbalanced '(' in cds(...)");
            return nullptr;
        }
        auto node = std::make_shared<CondNode>();
        node->kind = CondKind::CDS;
        node->children.push_back(std::move(child));
        return node;
    }
    if (tok == "minimum" || tok == "repeatable") {
        if (!lx.match("(")) {
            lx.fail("expected '(' after " + tok);
            return nullptr;
        }
        int cnt = 0;
        if (!safe_parse_int(lx.next(), cnt) || cnt < 1) {
            lx.fail("invalid count in " + tok + "(...)");
            return nullptr;
        }
        if (!lx.match(",") || !lx.match("[")) {
            lx.fail("expected ', [' in " + tok + "(...)");
            return nullptr;
        }
        auto node = std::make_shared<CondNode>();
        node->kind = (tok == "minimum") ? CondKind::MINIMUM : CondKind::REPEATABLE;
        node->min_count = cnt;
        while (!lx.eof() && lx.peek() != "]") {
            if (lx.match(",")) continue;
            std::string p = lx.next();
            if (!is_valid_profile_token(p)) {
                lx.fail("invalid profile token '" + p + "' in " + tok + "(...)");
                return nullptr;
            }
            node->list_profiles.push_back(std::move(p));
        }
        if (node->list_profiles.empty()) {
            lx.fail("empty profile list in " + tok + "(...)");
            return nullptr;
        }
        if (!lx.match("]") || !lx.match(")")) {
            lx.fail("unclosed '[' or '(' in " + tok + "(...)");
            return nullptr;
        }
        return node;
    }
    if (tok == "minscore") {
        if (!lx.match("(")) {
            lx.fail("expected '(' after minscore");
            return nullptr;
        }
        std::string prof = lx.next();
        if (!is_valid_profile_token(prof)) {
            lx.fail("invalid profile token '" + prof + "' in minscore(...)");
            return nullptr;
        }
        if (!lx.match(",")) {
            lx.fail("expected ',' in minscore(...)");
            return nullptr;
        }
        double score = 0.0;
        if (!safe_parse_double(lx.next(), score)) {
            lx.fail("invalid numeric score in minscore(...)");
            return nullptr;
        }
        if (!lx.match(")")) {
            lx.fail("unclosed '(' in minscore(...)");
            return nullptr;
        }
        auto node = std::make_shared<CondNode>();
        node->kind = CondKind::MINSCORE;
        node->profile = std::move(prof);
        node->min_score = score;
        return node;
    }
    if (!is_valid_profile_token(tok)) {
        lx.fail("unexpected token '" + tok + "' in condition expression");
        return nullptr;
    }
    auto node = std::make_shared<CondNode>();
    node->kind = CondKind::SINGLE;
    node->profile = std::move(tok);
    return node;
}

std::shared_ptr<CondNode> parse_unary(Lexer& lx, int depth) {
    if (lx.failed) return nullptr;
    if (depth > MAX_PARSE_DEPTH) {
        lx.fail("condition expression exceeds maximum recursion depth");
        return nullptr;
    }
    if (lx.match("not")) {
        auto child = parse_unary(lx, depth + 1);
        if (!child || lx.failed) return nullptr;
        auto node = std::make_shared<CondNode>();
        node->kind = CondKind::NOT;
        node->children.push_back(std::move(child));
        return node;
    }
    return parse_primary(lx, depth + 1);
}

std::shared_ptr<CondNode> parse_and(Lexer& lx, int depth) {
    auto left = parse_unary(lx, depth);
    if (!left || lx.failed) return nullptr;
    if (lx.peek() != "and") return left;
    auto node = std::make_shared<CondNode>();
    node->kind = CondKind::AND;
    node->children.push_back(std::move(left));
    while (lx.match("and")) {
        auto right = parse_unary(lx, depth);
        if (!right || lx.failed) return nullptr;
        node->children.push_back(std::move(right));
    }
    return node;
}

std::shared_ptr<CondNode> parse_or(Lexer& lx, int depth) {
    auto left = parse_and(lx, depth);
    if (!left || lx.failed) return nullptr;
    if (lx.peek() != "or") return left;
    auto node = std::make_shared<CondNode>();
    node->kind = CondKind::OR;
    node->children.push_back(std::move(left));
    while (lx.match("or")) {
        auto right = parse_and(lx, depth);
        if (!right || lx.failed) return nullptr;
        node->children.push_back(std::move(right));
    }
    return node;
}

struct EvalResult {
    bool met = false;
    std::vector<int> matched_cds;
};

bool eval_on_single_cds(const std::shared_ptr<CondNode>& node, const std::vector<ProfileHit>& cds_hits) {
    if (!node) return false;
    switch (node->kind) {
        case CondKind::SINGLE:
            for (const auto& h : cds_hits) if (h.query_id == node->profile) return true;
            return false;
        case CondKind::MINSCORE:
            for (const auto& h : cds_hits) if (h.query_id == node->profile && h.bitscore >= node->min_score) return true;
            return false;
        case CondKind::NOT:
            if (node->children.empty() || !node->children[0]) return false;
            return !eval_on_single_cds(node->children[0], cds_hits);
        case CondKind::AND:
            for (const auto& ch : node->children) {
                if (!ch || !eval_on_single_cds(ch, cds_hits)) return false;
            }
            return !node->children.empty();
        case CondKind::OR:
            for (const auto& ch : node->children) {
                if (ch && eval_on_single_cds(ch, cds_hits)) return true;
            }
            return false;
        case CondKind::CDS:
            if (node->children.empty() || !node->children[0]) return false;
            return eval_on_single_cds(node->children[0], cds_hits);
        case CondKind::MINIMUM: {
            std::unordered_set<std::string> found;
            for (const auto& p : node->list_profiles)
                for (const auto& h : cds_hits) if (h.query_id == p) found.insert(p);
            return (int)found.size() >= node->min_count;
        }
        case CondKind::REPEATABLE: {
            int cnt = 0;
            for (const auto& p : node->list_profiles)
                for (const auto& h : cds_hits) if (h.query_id == p) cnt++;
            return cnt >= node->min_count;
        }
    }
    return false;
}

EvalResult eval_in_neighbourhood(
    const std::shared_ptr<CondNode>& node,
    int anchor_idx,
    const std::vector<int>& nearby_indices,
    const std::vector<CDSInfo>& cds_list,
    const std::unordered_map<std::string, std::vector<ProfileHit>>& hits_by_cds
) {
    EvalResult res;
    if (!node) return res;
    static const std::vector<ProfileHit> empty_hits;
    auto get_hits = [&](int idx) -> const std::vector<ProfileHit>& {
        if (idx < 0 || idx >= (int)cds_list.size()) return empty_hits;
        auto it = hits_by_cds.find(cds_list[idx].id);
        return (it != hits_by_cds.end()) ? it->second : empty_hits;
    };

    switch (node->kind) {
        case CondKind::SINGLE: {
            for (int ni : nearby_indices) {
                for (const auto& h : get_hits(ni)) {
                    if (h.query_id == node->profile) { res.met = true; res.matched_cds.push_back(ni); break; }
                }
            }
            return res;
        }
        case CondKind::MINSCORE: {
            for (int ni : nearby_indices) {
                for (const auto& h : get_hits(ni)) {
                    if (h.query_id == node->profile && h.bitscore >= node->min_score) {
                        res.met = true; res.matched_cds.push_back(ni); break;
                    }
                }
            }
            return res;
        }
        case CondKind::CDS: {
            if (node->children.empty() || !node->children[0]) return res;
            for (int ni : nearby_indices) {
                if (eval_on_single_cds(node->children[0], get_hits(ni))) {
                    res.met = true; res.matched_cds.push_back(ni);
                }
            }
            return res;
        }
        case CondKind::NOT: {
            if (node->children.empty() || !node->children[0]) return res;
            auto sub = eval_in_neighbourhood(node->children[0], anchor_idx, nearby_indices, cds_list, hits_by_cds);
            res.met = !sub.met;
            return res;
        }
        case CondKind::AND: {
            if (node->children.empty()) return res;
            res.met = true;
            for (const auto& ch : node->children) {
                auto sub = eval_in_neighbourhood(ch, anchor_idx, nearby_indices, cds_list, hits_by_cds);
                if (!sub.met) { res.met = false; res.matched_cds.clear(); return res; }
                res.matched_cds.insert(res.matched_cds.end(), sub.matched_cds.begin(), sub.matched_cds.end());
            }
            return res;
        }
        case CondKind::OR: {
            for (const auto& ch : node->children) {
                auto sub = eval_in_neighbourhood(ch, anchor_idx, nearby_indices, cds_list, hits_by_cds);
                if (sub.met) {
                    res.met = true;
                    res.matched_cds.insert(res.matched_cds.end(), sub.matched_cds.begin(), sub.matched_cds.end());
                }
            }
            return res;
        }
        case CondKind::MINIMUM: {
            std::unordered_set<std::string> found_profs;
            for (const auto& h : get_hits(anchor_idx)) {
                if (std::find(node->list_profiles.begin(), node->list_profiles.end(), h.query_id) != node->list_profiles.end())
                    found_profs.insert(h.query_id);
            }
            if ((int)found_profs.size() >= node->min_count) {
                res.met = true; res.matched_cds.push_back(anchor_idx);
                return res;
            }
            std::vector<int> cands;
            if (!found_profs.empty()) cands.push_back(anchor_idx);
            for (int ni : nearby_indices) {
                if (ni == anchor_idx) continue;
                bool matched_ni = false;
                for (const auto& h : get_hits(ni)) {
                    if (std::find(node->list_profiles.begin(), node->list_profiles.end(), h.query_id) != node->list_profiles.end()) {
                        found_profs.insert(h.query_id);
                        matched_ni = true;
                    }
                }
                if (matched_ni) cands.push_back(ni);
            }
            if ((int)found_profs.size() >= node->min_count) {
                res.met = true; res.matched_cds = std::move(cands);
            }
            return res;
        }
        case CondKind::REPEATABLE: {
            int cnt = 0;
            for (const auto& h : get_hits(anchor_idx)) {
                if (std::find(node->list_profiles.begin(), node->list_profiles.end(), h.query_id) != node->list_profiles.end())
                    cnt++;
            }
            if (cnt >= node->min_count) {
                res.met = true; res.matched_cds.push_back(anchor_idx);
                return res;
            }
            std::vector<int> cands;
            if (cnt > 0) cands.push_back(anchor_idx);
            for (int ni : nearby_indices) {
                if (ni == anchor_idx) continue;
                bool matched_ni = false;
                for (const auto& h : get_hits(ni)) {
                    if (std::find(node->list_profiles.begin(), node->list_profiles.end(), h.query_id) != node->list_profiles.end()) {
                        cnt++; matched_ni = true;
                    }
                }
                if (matched_ni) cands.push_back(ni);
            }
            if (cnt >= node->min_count) {
                res.met = true; res.matched_cds = std::move(cands);
            }
            return res;
        }
    }
    return res;
}
} // namespace

std::shared_ptr<CondNode> AntiSmashRuleLoader::parse_condition_expr(const std::string& expr) {
    Lexer lx(expr);
    if (lx.eof()) return nullptr;
    auto root = parse_or(lx, 0);
    if (!root || lx.failed) {
        std::cerr << "WARNING: Failed to parse condition expression: "
                  << (lx.error_msg.empty() ? "syntax error" : lx.error_msg) << "\n";
        return nullptr;
    }
    if (!lx.eof()) {
        std::cerr << "WARNING: Unexpected trailing token '" << lx.peek()
                  << "' in condition expression\n";
        return nullptr;
    }
    return root;
}

bool AntiSmashRuleLoader::load(const std::string& hmm_detection_dir,
                               const std::string& strictness,
                               double cutoff_mult,
                               double neigh_mult,
                               RuleDatabase& out_db) const {
    out_db = RuleDatabase();
    if (!std::isfinite(cutoff_mult) || cutoff_mult < 0.0) cutoff_mult = 1.0;
    if (!std::isfinite(neigh_mult) || neigh_mult < 0.0) neigh_mult = 1.0;

    std::string data_dir = hmm_detection_dir + "/data";
    std::string bundle = data_dir + "/bgc_seeds.hmm";
    std::error_code ec;
    out_db.hmm_db_path = std::filesystem::exists(bundle, ec) ? bundle : data_dir;

    std::ifstream sig_in(data_dir + "/hmmdetails.txt");
    if (!sig_in) {
        std::cerr << "ERROR: Missing required hmmdetails.txt in " << data_dir << "\n";
        return false;
    }
    std::string line;
    size_t line_no = 0;
    while (std::getline(sig_in, line)) {
        line_no++;
        line = trim(line);
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> cols;
        std::stringstream ss(line);
        std::string col;
        while (std::getline(ss, col, '\t')) cols.push_back(col);
        if (cols.size() < 4) {
            std::cerr << "WARNING: Skipping malformed hmmdetails.txt line " << line_no
                      << " (expected >=4 tab columns)\n";
            continue;
        }
        SigEntry se;
        se.sig_name = trim(cols[0]);
        if (se.sig_name.empty()) {
            std::cerr << "WARNING: Skipping hmmdetails.txt line " << line_no << " (empty signature name)\n";
            continue;
        }
        double cutoff_val = 0.0;
        if (!safe_parse_double(cols[2], cutoff_val)) {
            std::cerr << "WARNING: Skipping malformed bit_cutoff on hmmdetails.txt line " << line_no
                      << ": '" << cols[2] << "'\n";
            continue;
        }
        se.bit_cutoff = cutoff_val;
        se.hmm_name = se.sig_name;
        se.hmm_len = 300;
        std::ifstream hf(data_dir + "/" + trim(cols[3]));
        if (hf) {
            std::string hl;
            while (std::getline(hf, hl)) {
                if (hl.rfind("NAME ", 0) == 0) {
                    std::istringstream iss(hl.substr(5));
                    std::string parsed_name;
                    if (iss >> parsed_name) se.hmm_name = parsed_name;
                } else if (hl.rfind("LENG ", 0) == 0) {
                    int parsed_len = 0;
                    if (safe_parse_int(hl.substr(5), parsed_len) && parsed_len > 0) {
                        se.hmm_len = parsed_len;
                    }
                    break;
                }
            }
        }
        out_db.sigs[se.sig_name] = se;
        out_db.hmm_to_sigs[se.hmm_name].push_back(se);
    }

    std::ifstream eq_in(hmm_detection_dir + "/filterhmmdetails.txt");
    if (eq_in) {
        while (std::getline(eq_in, line)) {
            line = trim(line);
            if (line.empty() || line[0] == '#') continue;
            std::unordered_set<std::string> grp;
            std::stringstream ss(line);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                tok = trim(tok);
                if (!tok.empty() && out_db.sigs.count(tok)) grp.insert(tok);
            }
            if (grp.size() > 1) out_db.eq_groups.push_back(std::move(grp));
        }
    }

    std::vector<std::string> files = {"strict.txt"};
    if (strictness == "relaxed" || strictness == "loose") files.push_back("relaxed.txt");
    if (strictness == "loose") files.push_back("loose.txt");

    std::unordered_map<std::string, std::shared_ptr<CondNode>> raw_macros;
    std::function<std::shared_ptr<CondNode>(const std::shared_ptr<CondNode>&,
                                            std::unordered_set<std::string>&,
                                            int,
                                            bool&)> expand_macros;
    expand_macros = [&](const std::shared_ptr<CondNode>& n,
                        std::unordered_set<std::string>& visiting,
                        int depth,
                        bool& ok) -> std::shared_ptr<CondNode> {
        if (!n || !ok) return nullptr;
        if (depth > MAX_MACRO_DEPTH) {
            std::cerr << "WARNING: DEFINE macro expansion exceeded maximum depth (" << MAX_MACRO_DEPTH << ")\n";
            ok = false;
            return nullptr;
        }
        if (n->kind == CondKind::SINGLE) {
            auto it = raw_macros.find(n->profile);
            if (it != raw_macros.end()) {
                if (visiting.count(n->profile)) {
                    std::cerr << "WARNING: Cyclic DEFINE macro detected involving '" << n->profile << "'\n";
                    ok = false;
                    return nullptr;
                }
                if (!it->second) {
                    std::cerr << "WARNING: DEFINE macro '" << n->profile << "' has invalid/empty definition\n";
                    ok = false;
                    return nullptr;
                }
                visiting.insert(n->profile);
                auto expanded = expand_macros(it->second, visiting, depth + 1, ok);
                visiting.erase(n->profile);
                return expanded;
            }
            return n;
        }
        auto copy = std::make_shared<CondNode>(*n);
        copy->children.clear();
        for (const auto& ch : n->children) {
            auto exp_ch = expand_macros(ch, visiting, depth + 1, ok);
            if (!ok || !exp_ch) {
                ok = false;
                return nullptr;
            }
            copy->children.push_back(std::move(exp_ch));
        }
        return copy;
    };

    auto expand_root = [&](const std::shared_ptr<CondNode>& n) -> std::shared_ptr<CondNode> {
        if (!n) return nullptr;
        std::unordered_set<std::string> visiting;
        bool ok = true;
        auto res = expand_macros(n, visiting, 0, ok);
        return ok ? res : nullptr;
    };

    for (size_t fi = 0; fi < files.size(); ++fi) {
        const auto& fn = files[fi];
        std::ifstream rin(hmm_detection_dir + "/cluster_rules/" + fn);
        if (!rin) {
            if (fi == 0) {
                std::cerr << "ERROR: Missing required cluster rule file: "
                          << hmm_detection_dir << "/cluster_rules/" << fn << "\n";
                return false;
            }
            std::cerr << "WARNING: Optional cluster rule file not found, skipping: "
                      << hmm_detection_dir << "/cluster_rules/" << fn << "\n";
            continue;
        }

        DetectionRule cur;
        bool in_rule = false, in_define = false;
        std::string def_name, def_buf, active_field, cond_buf, ext_buf;

        auto flush_define = [&]() {
            if (!in_define) return;
            if (!def_name.empty()) {
                auto parsed = parse_condition_expr(def_buf);
                raw_macros[def_name] = parsed;
            }
            def_name.clear(); def_buf.clear(); in_define = false;
        };
        auto flush_rule = [&]() {
            flush_define();
            if (!in_rule) return;
            if (!cur.name.empty()) {
                if (!cond_buf.empty()) cur.condition = expand_root(parse_condition_expr(cond_buf));
                if (!ext_buf.empty()) cur.extender = expand_root(parse_condition_expr(ext_buf));
                out_db.rule_idx[cur.name] = out_db.rules.size();
                out_db.rules.push_back(cur);
            }
            cur = DetectionRule();
            cond_buf.clear(); ext_buf.clear(); active_field.clear();
            in_rule = false;
        };

        while (std::getline(rin, line)) {
            size_t hash = line.find('#');
            if (hash != std::string::npos) line = line.substr(0, hash);
            std::string t = trim(line);
            if (t.empty()) { if (in_define) flush_define(); continue; }

            if (t.rfind("DEFINE ", 0) == 0) {
                flush_rule();
                size_t as_pos = t.find(" AS ");
                if (as_pos != std::string::npos) {
                    in_define = true;
                    def_name = trim(t.substr(7, as_pos - 7));
                    def_buf = trim(t.substr(as_pos + 4));
                } else {
                    std::cerr << "WARNING: Malformed DEFINE line (missing AS) in " << fn << "\n";
                }
                continue;
            }
            if (t.rfind("RULE ", 0) == 0) {
                flush_rule();
                in_rule = true;
                cur.name = trim(t.substr(5));
                continue;
            }
            if (in_define) { def_buf += " " + t; continue; }
            if (!in_rule) continue;

            auto starts_kw = [&](const char* kw) -> bool {
                size_t kl = std::strlen(kw);
                return t.rfind(kw, 0) == 0 && (t.size() == kl || std::isspace((unsigned char)t[kl]));
            };
            if (starts_kw("CATEGORY")) {
                cur.category = trim(t.substr(8)); active_field = "CATEGORY";
            } else if (starts_kw("CUTOFF")) {
                double val = 0.0;
                std::string raw_v = trim(t.substr(6));
                if (safe_parse_double(raw_v, val) && val >= 0.0) {
                    double bp = std::clamp(val * 1000.0 * cutoff_mult, 0.0, 1e9);
                    cur.cutoff_bp = (int)std::lround(bp);
                } else {
                    std::cerr << "WARNING: Invalid CUTOFF '" << raw_v << "' in rule " << cur.name
                              << "; keeping default (" << cur.cutoff_bp << " bp)\n";
                }
                active_field = "CUTOFF";
            } else if (starts_kw("NEIGHBOURHOOD")) {
                double val = 0.0;
                std::string raw_v = trim(t.substr(13));
                if (safe_parse_double(raw_v, val) && val >= 0.0) {
                    double bp = std::clamp(val * 1000.0 * neigh_mult, 0.0, 1e9);
                    cur.neighbourhood_bp = (int)std::lround(bp);
                } else {
                    std::cerr << "WARNING: Invalid NEIGHBOURHOOD '" << raw_v << "' in rule " << cur.name
                              << "; keeping default (" << cur.neighbourhood_bp << " bp)\n";
                }
                active_field = "NEIGHBOURHOOD";
            } else if (starts_kw("SUPERIORS")) {
                std::istringstream iss(t.substr(9));
                std::string sup;
                while (iss >> sup) {
                    sup.erase(std::remove(sup.begin(), sup.end(), ','), sup.end());
                    if (!sup.empty()) cur.superiors.push_back(sup);
                }
                active_field = "SUPERIORS";
            } else if (starts_kw("CONDITIONS")) {
                cond_buf = trim(t.substr(10)); active_field = "CONDITIONS";
            } else if (starts_kw("EXTENDERS")) {
                ext_buf = trim(t.substr(9)); active_field = "EXTENDERS";
            } else if (starts_kw("DESCRIPTION") || starts_kw("EXAMPLE") || starts_kw("RELATED")) {
                active_field = "OTHER";
            } else {
                if (active_field == "CONDITIONS") cond_buf += " " + t;
                else if (active_field == "EXTENDERS") ext_buf += " " + t;
                else if (active_field == "SUPERIORS") {
                    std::istringstream iss(t);
                    std::string sup;
                    while (iss >> sup) {
                        sup.erase(std::remove(sup.begin(), sup.end(), ','), sup.end());
                        if (!sup.empty()) cur.superiors.push_back(sup);
                    }
                }
            }
        }
        flush_rule();
    }
    return true;
}

RuleEngine::RuleEngine() {
    dyn_registry_.register_antismash8_defaults();
}

bool RuleEngine::load(const IRuleLoader& loader, const std::string& data_dir,
                      const std::string& strictness, double cutoff_mult, double neigh_mult) {
    return loader.load(data_dir, strictness, cutoff_mult, neigh_mult, db_);
}

bool RuleEngine::load_antismash_data(const std::string& hmm_detection_dir,
                                     const std::string& strictness,
                                     double cutoff_mult, double neigh_mult) {
    AntiSmashRuleLoader loader;
    return load(loader, hmm_detection_dir, strictness, cutoff_mult, neigh_mult);
}

TierPlan RuleEngine::build_tier_plan() const {
    TierPlan plan;
    plan.thresholds = db_.default_thresholds;

    if (!db_.macsy_models.empty()) {
        std::unordered_map<std::string, int> hmm_deg;
        for (const auto& m : db_.macsy_models) {
            std::unordered_set<std::string> uniq;
            for (const auto& g : m.genes) {
                uniq.insert(g.name);
                for (const auto& ex : g.exchangeables) uniq.insert(ex);
            }
            for (const auto& h : uniq) hmm_deg[h]++;
        }
        auto group_cost = [&](const std::vector<std::string>& grp) -> double {
            double tot = 0.0;
            for (const auto& h : grp) {
                int leng = 300;
                auto it = db_.sigs.find(h);
                if (it != db_.sigs.end()) leng = it->second.hmm_len;
                if (leng > 1500) tot += leng * 1000.0;
                else {
                    int deg = std::max(1, hmm_deg[h]);
                    tot += (double)leng * deg * deg;
                }
            }
            return tot;
        };

        struct RawMTrig {
            std::string name;
            int win_genes;
            std::set<std::string> anc;
            std::set<std::string> def;
        };
        std::vector<RawMTrig> raw_trigs;

        for (const auto& m : db_.macsy_models) {
            std::vector<std::vector<std::string>> mand_groups, acc_groups;
            std::set<std::string> all_hmms;
            bool has_loner = false;
            for (const auto& g : m.genes) {
                if (g.loner) has_loner = true;
                std::vector<std::string> grp;
                grp.push_back(g.name);
                all_hmms.insert(g.name);
                for (const auto& ex : g.exchangeables) {
                    grp.push_back(ex);
                    all_hmms.insert(ex);
                }
                if (g.presence == MacSyPresence::MANDATORY) mand_groups.push_back(std::move(grp));
                else if (g.presence == MacSyPresence::ACCESSORY) acc_groups.push_back(std::move(grp));
            }

            std::set<std::string> anc_hmms;
            if (m.min_mandatory_genes_required > 0 && !mand_groups.empty()) {
                std::sort(mand_groups.begin(), mand_groups.end(),
                          [&](const auto& a, const auto& b) { return group_cost(a) < group_cost(b); });
                int M = (int)mand_groups.size();
                int K = std::min(M, std::max(1, m.min_mandatory_genes_required));
                int n_tier1 = std::min(M, M - K + 1);
                for (int i = 0; i < n_tier1; ++i) {
                    for (const auto& h : mand_groups[i]) anc_hmms.insert(h);
                }
            } else if (!mand_groups.empty() || !acc_groups.empty()) {
                // Include BOTH mandatory and accessory groups in the quorum candidate set S_Q
                // so n - k + 1 selection is strictly lossless even when min_mandatory_genes_required == 0
                // with non-empty mandatory genes.
                std::vector<std::vector<std::string>> quorum_groups;
                quorum_groups.reserve(mand_groups.size() + acc_groups.size());
                for (auto& grp : mand_groups) quorum_groups.push_back(std::move(grp));
                for (auto& grp : acc_groups) quorum_groups.push_back(std::move(grp));
                std::sort(quorum_groups.begin(), quorum_groups.end(),
                          [&](const auto& a, const auto& b) { return group_cost(a) < group_cost(b); });
                int n = (int)quorum_groups.size();
                int k = std::min(n, std::max(1, m.min_genes_required));
                int n_tier1 = std::min(n, n - k + 1);
                for (int i = 0; i < n_tier1; ++i) {
                    for (const auto& h : quorum_groups[i]) anc_hmms.insert(h);
                }
            } else {
                anc_hmms = all_hmms;
            }

            for (const auto& h : anc_hmms) plan.tier1_hmms.insert(h);
            std::set<std::string> def_hmms;
            for (const auto& h : all_hmms) {
                if (!anc_hmms.count(h)) def_hmms.insert(h);
            }
            if (!def_hmms.empty()) {
                int max_sp = std::max(0, m.inter_gene_max_space);
                for (const auto& g : m.genes) {
                    if (g.inter_gene_max_space > max_sp) max_sp = g.inter_gene_max_space;
                }
                int win_g = (m.multi_loci || has_loner)
                    ? 1000000000
                    : ((int)m.genes.size() + 2) * (max_sp + 1);
                raw_trigs.push_back({m.name, win_g, std::move(anc_hmms), std::move(def_hmms)});
            }
        }

        for (const auto& rt : raw_trigs) {
            std::vector<std::string> dh;
            for (const auto& h : rt.def) {
                if (!plan.tier1_hmms.count(h)) dh.push_back(h);
            }
            if (!rt.anc.empty() && !dh.empty()) {
                plan.triggers.push_back({rt.name, 0, {rt.anc.begin(), rt.anc.end()}, std::move(dh), rt.win_genes});
            }
        }

        // Lossless global best-hit competition guard (win_genes=-1, win_bp=0 -> same CDS only):
        // On the tiny subset of proteins that hit any Tier-1 HMM, also check deferred Tier-2 HMMs
        // so cross-model best-hit competition (get_best_hits) is 100% exact.
        std::vector<std::string> all_t1(plan.tier1_hmms.begin(), plan.tier1_hmms.end());
        std::vector<std::string> all_t2;
        for (const auto& kv : db_.sigs) {
            if (!plan.tier1_hmms.count(kv.first)) all_t2.push_back(kv.first);
        }
        if (!all_t1.empty() && !all_t2.empty()) {
            plan.triggers.push_back({"best_hit_guard", 0, std::move(all_t1), std::move(all_t2), -1});
        }
        return plan;
    }

    std::unordered_map<std::string, int> sig_deg;
    for (const auto& r : db_.rules) {
        if (!r.condition) continue;
        std::unordered_set<std::string> ps;
        r.condition->collect_profiles(ps);
        for (const auto& s : ps) sig_deg[s]++;
    }

    auto clause_cost = [&](const std::unordered_set<std::string>& ss) -> double {
        double tot = 0.0;
        for (const auto& s : ss) {
            int leng = 300;
            auto it = db_.sigs.find(s);
            if (it != db_.sigs.end()) leng = it->second.hmm_len;
            if (leng > 1500) tot += leng * 1000.0;
            else {
                int deg = std::max(1, sig_deg[s]);
                tot += (double)leng * deg * deg;
            }
        }
        return tot;
    };

    std::function<std::unordered_set<std::string>(const std::shared_ptr<CondNode>&)> min_anchor;
    min_anchor = [&](const std::shared_ptr<CondNode>& c) -> std::unordered_set<std::string> {
        if (!c || c->kind == CondKind::NOT) return {};
        if (c->kind == CondKind::OR) {
            std::unordered_set<std::string> res;
            for (const auto& ch : c->children) {
                auto sub = min_anchor(ch);
                res.insert(sub.begin(), sub.end());
            }
            return res;
        }
        if (c->kind == CondKind::CDS && !c->children.empty()) return min_anchor(c->children[0]);
        if (c->kind == CondKind::AND) {
            std::vector<std::unordered_set<std::string>> cands;
            for (const auto& ch : c->children) {
                if (!ch || ch->kind == CondKind::NOT) continue;
                auto a = min_anchor(ch);
                if (!a.empty()) cands.push_back(std::move(a));
            }
            if (cands.empty()) {
                std::unordered_set<std::string> all;
                c->collect_profiles(all);
                return all;
            }
            return *std::min_element(cands.begin(), cands.end(),
                [&](const auto& a, const auto& b){ return clause_cost(a) < clause_cost(b); });
        }
        std::unordered_set<std::string> all;
        c->collect_profiles(all);
        return all;
    };

    std::unordered_set<std::string> tier1_sigs = dyn_registry_.all_required_tier1_sigs();

    struct RawDep { std::string name; int win_bp; std::unordered_set<std::string> anc; std::unordered_set<std::string> def; };
    std::vector<RawDep> deps;
    for (const auto& et : dyn_registry_.all_extra_triggers()) {
        deps.push_back({et.name, et.win_bp,
                        {et.anchor_hmms.begin(), et.anchor_hmms.end()},
                        {et.deferred_hmms.begin(), et.deferred_hmms.end()}});
    }

    for (const auto& r : db_.rules) {
        if (!r.condition) continue;
        std::unordered_set<std::string> all_s, anc_s = min_anchor(r.condition);
        r.condition->collect_profiles(all_s);
        tier1_sigs.insert(anc_s.begin(), anc_s.end());

        std::unordered_set<std::string> def_s;
        for (const auto& s : all_s) if (!anc_s.count(s)) def_s.insert(s);
        // Ensure win_bp >= 2 * cutoff_bp + max(neighbourhood_bp, 10000) so long CDSs
        // cannot push deferred positive or NOT-filter hits outside the Stage-2 window.
        int win_bp = 2 * r.cutoff_bp + std::max(r.neighbourhood_bp, 10000);
        if (r.extender) {
            r.extender->collect_profiles(def_s);
            win_bp = std::max(win_bp, 2 * (r.cutoff_bp + std::max(r.neighbourhood_bp, 10000)));
        }
        if (!def_s.empty()) deps.push_back({r.name, win_bp, std::move(anc_s), std::move(def_s)});
    }

    // Lossless equivalence-group closure: if any deferred signature in a rule belongs to an
    // equivalence group G (filterhmmdetails.txt), include all other members of G in that
    // rule's deferred set so filter_equivalence_groups() observes identical competitors on
    // every Stage-2 CDS as exhaustive scanning (Stage-2-to-Stage-2 competition).
    for (auto& d : deps) {
        std::unordered_set<std::string> extra_eq;
        for (const auto& s : d.def) {
            for (const auto& grp : db_.eq_groups) {
                if (grp.count(s)) {
                    for (const auto& mate : grp) {
                        if (!d.def.count(mate)) extra_eq.insert(mate);
                    }
                }
            }
        }
        d.def.insert(extra_eq.begin(), extra_eq.end());
    }

    for (const auto& kv : db_.sigs) {
        const auto& se = kv.second;
        auto it = plan.hmm_cutoffs.find(se.hmm_name);
        if (it == plan.hmm_cutoffs.end() || se.bit_cutoff < it->second) {
            plan.hmm_cutoffs[se.hmm_name] = se.bit_cutoff;
        }
    }
    for (const auto& s : tier1_sigs) {
        auto it = db_.sigs.find(s);
        if (it != db_.sigs.end()) plan.tier1_hmms.insert(it->second.hmm_name);
    }

    for (const auto& d : deps) {
        std::set<std::string> ah, dh;
        for (const auto& s : d.anc) if (db_.sigs.count(s)) ah.insert(db_.sigs.at(s).hmm_name);
        for (const auto& s : d.def) {
            if (db_.sigs.count(s)) {
                const auto& hn = db_.sigs.at(s).hmm_name;
                if (!plan.tier1_hmms.count(hn)) dh.insert(hn);
            }
        }
        if (!ah.empty() && !dh.empty()) {
            plan.triggers.push_back({d.name, d.win_bp, {ah.begin(), ah.end()}, {dh.begin(), dh.end()}});
        }
    }

    for (size_t gi = 0; gi < db_.eq_groups.size(); ++gi) {
        std::set<std::string> ah, dh;
        for (const auto& s : db_.eq_groups[gi]) {
            if (!db_.sigs.count(s)) continue;
            const auto& hn = db_.sigs.at(s).hmm_name;
            if (plan.tier1_hmms.count(hn)) ah.insert(hn);
            else dh.insert(hn);
        }
        if (!ah.empty() && !dh.empty()) {
            plan.triggers.push_back({"eq_group_" + std::to_string(gi), 0, {ah.begin(), ah.end()}, {dh.begin(), dh.end()}});
        }
    }
    return plan;
}

void RuleEngine::filter_equivalence_groups(std::unordered_map<std::string, std::vector<ProfileHit>>& hits_by_cds) const {
    const int MAX_OVERLAP = 20;
    for (const auto& grp : db_.eq_groups) {
        for (auto& kv : hits_by_cds) {
            auto& hits = kv.second;
            std::vector<size_t> in_grp;
            for (size_t i = 0; i < hits.size(); ++i) {
                if (grp.count(hits[i].query_id)) in_grp.push_back(i);
            }
            if (in_grp.size() < 2) continue;

            size_t k = in_grp.size();
            std::vector<int> parent(k);
            for (size_t i = 0; i < k; ++i) parent[i] = (int)i;
            auto find_p = [&](int x) {
                while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
                return x;
            };
            for (size_t i = 0; i < k; ++i) {
                for (size_t j = i + 1; j < k; ++j) {
                    const auto& a = hits[in_grp[i]];
                    const auto& b = hits[in_grp[j]];
                    int ov = std::min(a.hit_end, b.hit_end) - std::max(a.hit_start, b.hit_start);
                    if (ov > MAX_OVERLAP) {
                        int pa = find_p((int)i), pb = find_p((int)j);
                        if (pa != pb) parent[pa] = pb;
                    }
                }
            }
            std::unordered_map<int, size_t> comp_best;
            for (size_t i = 0; i < k; ++i) {
                int r = find_p((int)i);
                if (!comp_best.count(r) || hits[in_grp[i]].bitscore > hits[in_grp[comp_best[r]]].bitscore) {
                    comp_best[r] = i;
                }
            }
            std::vector<bool> keep(hits.size(), true);
            for (size_t i = 0; i < k; ++i) {
                if (comp_best[find_p((int)i)] != i) keep[in_grp[i]] = false;
            }
            std::vector<ProfileHit> filtered;
            filtered.reserve(hits.size());
            for (size_t i = 0; i < hits.size(); ++i) if (keep[i]) filtered.push_back(std::move(hits[i]));
            hits = std::move(filtered);
        }
    }
}

void RuleEngine::filter_multiple_per_cds(std::unordered_map<std::string, std::vector<ProfileHit>>& hits_by_cds) const {
    for (auto& kv : hits_by_cds) {
        std::unordered_map<std::string, ProfileHit> best;
        for (const auto& h : kv.second) {
            auto it = best.find(h.query_id);
            if (it == best.end() || h.bitscore > it->second.bitscore) best[h.query_id] = h;
        }
        kv.second.clear();
        for (auto& b : best) kv.second.push_back(std::move(b.second));
    }
}

std::vector<Region> RuleEngine::detect_regions(
    const std::string& contig_id,
    int contig_len,
    bool is_circular,
    const std::vector<CDSInfo>& cds_list,
    const std::vector<ProfileHit>& raw_hmm_hits,
    const std::string& contig_seq
) const {
    if (cds_list.empty()) return {};
    if (!db_.macsy_models.empty()) {
        return evaluate_macsy_models(db_.macsy_models, contig_id, is_circular, cds_list, raw_hmm_hits,
                                     db_.default_thresholds.exchangeable_weight);
    }
    if (contig_len <= 0) return {};

    // Sanitize CDS coordinates while preserving original indices
    const size_t n_cds = cds_list.size();
    std::vector<int> c_start(n_cds, 0), c_end(n_cds, 0), c_wrap_end(n_cds, 0);
    std::vector<bool> c_valid(n_cds, false), c_origin(n_cds, false);
    std::vector<int> sorted_idx;
    sorted_idx.reserve(n_cds);
    int64_t max_cds_len = 0;

    for (size_t i = 0; i < n_cds; ++i) {
        int rs = cds_list[i].start;
        int re = cds_list[i].end;
        if (is_circular && rs > re && rs >= 0 && rs < contig_len && re > 0 && re <= contig_len) {
            // Origin-spanning CDS encoded as [rs, contig_len) U [0, re)
            c_start[i] = rs;
            c_end[i] = contig_len;
            c_wrap_end[i] = re;
            c_origin[i] = true;
            c_valid[i] = true;
            sorted_idx.push_back((int)i);
            max_cds_len = std::max<int64_t>(max_cds_len, (int64_t)(contig_len - rs) + re);
        } else if (rs < re && re > 0 && rs < contig_len) {
            int cs = std::clamp(rs, 0, contig_len);
            int ce = std::clamp(re, 0, contig_len);
            if (cs < ce) {
                c_start[i] = cs;
                c_end[i] = ce;
                if (is_circular && (rs < 0 || re > contig_len)) c_origin[i] = true;
                c_valid[i] = true;
                sorted_idx.push_back((int)i);
                max_cds_len = std::max<int64_t>(max_cds_len, (int64_t)ce - cs);
            }
        }
    }
    if (sorted_idx.empty()) return {};

    std::sort(sorted_idx.begin(), sorted_idx.end(), [&](int a, int b) {
        if (c_start[a] != c_start[b]) return c_start[a] < c_start[b];
        if (c_end[a] != c_end[b]) return c_end[a] < c_end[b];
        return a < b;
    });

    std::vector<int> rank_of(n_cds, -1);
    for (size_t r = 0; r < sorted_idx.size(); ++r) rank_of[sorted_idx[r]] = (int)r;

    auto seg_dist = [&](int s1, int e1, int s2, int e2) -> int64_t {
        int64_t lin = (e1 <= s2) ? ((int64_t)s2 - e1) : ((e2 <= s1) ? ((int64_t)s1 - e2) : 0);
        if (!is_circular || lin == 0) return lin;
        int64_t wrap1 = ((int64_t)contig_len - e1) + s2;
        int64_t wrap2 = ((int64_t)contig_len - e2) + s1;
        return std::min({lin, wrap1, wrap2});
    };

    auto cds_dist = [&](int i, int j) -> int64_t {
        int64_t d = seg_dist(c_start[i], c_end[i], c_start[j], c_end[j]);
        if (c_wrap_end[i] > 0) d = std::min(d, seg_dist(0, c_wrap_end[i], c_start[j], c_end[j]));
        if (c_wrap_end[j] > 0) d = std::min(d, seg_dist(c_start[i], c_end[i], 0, c_wrap_end[j]));
        if (c_wrap_end[i] > 0 && c_wrap_end[j] > 0) d = 0;
        return d;
    };

    auto find_nearby = [&](int ci, int cutoff_bp) -> std::vector<int> {
        std::vector<int> nb;
        if (!c_valid[ci]) return nb;
        if (!is_circular) {
            int64_t lo_start = (int64_t)c_start[ci] - cutoff_bp - max_cds_len;
            int64_t hi_start = (int64_t)c_end[ci] + cutoff_bp;
            auto it = std::lower_bound(sorted_idx.begin(), sorted_idx.end(), lo_start,
                [&](int idx, int64_t val){ return (int64_t)c_start[idx] < val; });
            for (; it != sorted_idx.end(); ++it) {
                int j = *it;
                if ((int64_t)c_start[j] > hi_start) break;
                if (cds_dist(ci, j) <= cutoff_bp) nb.push_back(j);
            }
        } else {
            for (int j : sorted_idx) {
                if (cds_dist(ci, j) <= cutoff_bp) nb.push_back(j);
            }
        }
        return nb;
    };

    std::unordered_map<std::string, std::vector<ProfileHit>> hits_by_cds;
    for (const auto& rh : raw_hmm_hits) {
        auto it = db_.hmm_to_sigs.find(rh.query_id);
        if (it != db_.hmm_to_sigs.end()) {
            for (const auto& se : it->second) {
                if (rh.bitscore >= se.bit_cutoff) {
                    ProfileHit sh = rh;
                    sh.query_id = se.sig_name;
                    hits_by_cds[sh.cds_id].push_back(std::move(sh));
                }
            }
        } else {
            auto it2 = db_.sigs.find(rh.query_id);
            if (it2 == db_.sigs.end() || rh.bitscore >= it2->second.bit_cutoff) {
                hits_by_cds[rh.cds_id].push_back(rh);
            }
        }
    }

    filter_equivalence_groups(hits_by_cds);
    filter_multiple_per_cds(hits_by_cds);
    dyn_registry_.apply_all(contig_len, is_circular, cds_list, hits_by_cds, contig_seq);

    std::unordered_map<std::string, std::set<int>> rule_core_cds;
    for (int ci : sorted_idx) {
        if (!hits_by_cds.count(cds_list[ci].id)) continue;
        std::unordered_map<int, std::vector<int>> nearby_cache;
        for (const auto& r : db_.rules) {
            if (!r.condition) continue;
            auto it_n = nearby_cache.find(r.cutoff_bp);
            if (it_n == nearby_cache.end()) {
                it_n = nearby_cache.emplace(r.cutoff_bp, find_nearby(ci, r.cutoff_bp)).first;
            }
            auto er = eval_in_neighbourhood(r.condition, ci, it_n->second, cds_list, hits_by_cds);
            if (er.met && !er.matched_cds.empty()) {
                bool anchor_involved = std::find(er.matched_cds.begin(), er.matched_cds.end(), ci) != er.matched_cds.end();
                if (anchor_involved) {
                    auto& dst = rule_core_cds[r.name];
                    dst.insert(ci);
                    for (int m : er.matched_cds) {
                        if (m >= 0 && m < (int)n_cds && c_valid[m]) dst.insert(m);
                    }
                }
            }
        }
    }

    std::vector<Protocluster> clusters;
    for (const auto& kv : rule_core_cds) {
        auto it_r = db_.rule_idx.find(kv.first);
        if (it_r == db_.rule_idx.end()) continue;
        const auto& r = db_.rules[it_r->second];
        std::vector<int> cores(kv.second.begin(), kv.second.end());
        std::sort(cores.begin(), cores.end(), [&](int a, int b) {
            if (c_start[a] != c_start[b]) return c_start[a] < c_start[b];
            return c_end[a] < c_end[b];
        });

        std::vector<std::vector<int>> groups;
        for (int idx : cores) {
            if (groups.empty()) {
                groups.push_back({idx});
            } else {
                int prev_end = c_end[groups.back().front()];
                for (int g : groups.back()) prev_end = std::max(prev_end, c_end[g]);
                if ((int64_t)c_start[idx] - prev_end <= r.cutoff_bp) groups.back().push_back(idx);
                else groups.push_back({idx});
            }
        }

        bool wrapped_first = false;
        if (is_circular && groups.size() >= 2) {
            int first_s = c_start[groups.front().front()];
            for (int idx : groups.front()) first_s = std::min(first_s, c_start[idx]);
            int last_e = c_end[groups.back().front()];
            for (int idx : groups.back()) last_e = std::max(last_e, c_end[idx]);
            if (((int64_t)contig_len - last_e) + first_s < r.cutoff_bp) {
                auto last_g = std::move(groups.back());
                groups.pop_back();
                groups.front().insert(groups.front().end(), last_g.begin(), last_g.end());
                wrapped_first = true;
            }
        }

        for (size_t gi = 0; gi < groups.size(); ++gi) {
            auto& g = groups[gi];
            if (g.empty()) continue;
            if (r.extender) {
                auto can_ext = [&](int idx) {
                    auto it = hits_by_cds.find(cds_list[idx].id);
                    return (it != hits_by_cds.end()) && eval_on_single_cds(r.extender, it->second);
                };
                int max_rank = rank_of[g[0]], min_rank = rank_of[g[0]];
                for (int idx : g) {
                    if (rank_of[idx] > max_rank) max_rank = rank_of[idx];
                    if (rank_of[idx] < min_rank) min_rank = rank_of[idx];
                }
                int prev_end = c_end[sorted_idx[max_rank]];
                for (int idx : g) prev_end = std::max(prev_end, c_end[idx]);
                for (int rk = max_rank + 1; rk < (int)sorted_idx.size(); ++rk) {
                    int j = sorted_idx[rk];
                    if ((int64_t)c_start[j] - prev_end > r.cutoff_bp) break;
                    if (can_ext(j)) { g.push_back(j); prev_end = std::max(prev_end, c_end[j]); }
                }
                int prev_start = c_start[sorted_idx[min_rank]];
                for (int idx : g) prev_start = std::min(prev_start, c_start[idx]);
                for (int rk = min_rank - 1; rk >= 0; --rk) {
                    int j = sorted_idx[rk];
                    if ((int64_t)prev_start - c_end[j] > r.cutoff_bp) break;
                    if (can_ext(j)) { g.push_back(j); prev_start = std::min(prev_start, c_start[j]); }
                }
            }

            Protocluster pc;
            pc.contig = contig_id;
            pc.product = r.name;
            pc.category = r.category;
            pc.cutoff_bp = r.cutoff_bp;
            pc.neighbourhood_bp = r.neighbourhood_bp;
            pc.core_cds_indices = g;

            bool any_origin = false;
            int core_s = c_start[g[0]], core_e = c_end[g[0]];
            for (int idx : g) {
                core_s = std::min(core_s, c_start[idx]);
                core_e = std::max(core_e, c_end[idx]);
                if (c_origin[idx]) any_origin = true;
            }
            pc.crosses_origin = (gi == 0 && wrapped_first) || any_origin;
            pc.core_start = core_s;
            pc.core_end = core_e;
            pc.start = (int)std::max<int64_t>(0, (int64_t)core_s - r.neighbourhood_bp);
            pc.end = (int)std::min<int64_t>(contig_len, (int64_t)core_e + r.neighbourhood_bp);
            if (pc.start > pc.end) pc.start = pc.end;
            clusters.push_back(std::move(pc));
        }
    }

    std::unordered_map<std::string, std::vector<size_t>> by_prod;
    for (size_t i = 0; i < clusters.size(); ++i) by_prod[clusters[i].product].push_back(i);
    std::vector<Protocluster> kept;
    for (size_t i = 0; i < clusters.size(); ++i) {
        const auto& pc = clusters[i];
        auto it_r = db_.rule_idx.find(pc.product);
        if (it_r == db_.rule_idx.end()) { kept.push_back(pc); continue; }
        const auto& r = db_.rules[it_r->second];
        bool redundant = false;
        for (const auto& sup : r.superiors) {
            auto it = by_prod.find(sup);
            if (it == by_prod.end()) continue;
            for (size_t oi : it->second) {
                const auto& other = clusters[oi];
                if (!(other.core_end < pc.core_start || pc.core_end < other.core_start)) {
                    redundant = true; break;
                }
            }
            if (redundant) break;
        }
        if (!redundant) kept.push_back(pc);
    }

    if (kept.empty()) return {};
    std::sort(kept.begin(), kept.end(), [](const Protocluster& a, const Protocluster& b){
        return (a.start != b.start) ? (a.start < b.start) : (a.end < b.end);
    });

    std::vector<Region> regions;
    Region cur;
    cur.contig = contig_id;
    cur.start = kept[0].start;
    cur.end = kept[0].end;
    cur.crosses_origin = kept[0].crosses_origin;
    std::set<std::string> prods = {kept[0].product};

    for (size_t i = 1; i < kept.size(); ++i) {
        if (kept[i].start < cur.end) {
            cur.end = std::max(cur.end, kept[i].end);
            cur.crosses_origin = cur.crosses_origin || kept[i].crosses_origin;
            prods.insert(kept[i].product);
        } else {
            cur.products.assign(prods.begin(), prods.end());
            regions.push_back(std::move(cur));
            cur = Region();
            cur.contig = contig_id;
            cur.start = kept[i].start;
            cur.end = kept[i].end;
            cur.crosses_origin = kept[i].crosses_origin;
            prods = {kept[i].product};
        }
    }
    cur.products.assign(prods.begin(), prods.end());
    regions.push_back(std::move(cur));
    return regions;
}

} // namespace omnilocus

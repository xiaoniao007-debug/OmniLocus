#include "omnilocus/orf_provider.hpp"
#include <omp.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zlib.h>
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace fs = std::filesystem;

namespace omnilocus {

namespace {

static void strip_cr(std::string& s) {
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n')) s.pop_back();
}

static std::string to_lower_str(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

static bool ends_with_ci(const std::string& s, const std::string& suffix) {
    if (s.size() < suffix.size()) return false;
    size_t off = s.size() - suffix.size();
    for (size_t i = 0; i < suffix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(s[off + i])) !=
            std::tolower(static_cast<unsigned char>(suffix[i]))) {
            return false;
        }
    }
    return true;
}

static std::string shell_quote(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('\'');
    for (char c : s) {
        if (c == '\'') {
            out += "'\\''";
        } else {
            out.push_back(c);
        }
    }
    out.push_back('\'');
    return out;
}

static bool is_executable_file(const std::string& p) {
    std::error_code ec;
    if (!fs::exists(p, ec) || fs::is_directory(p, ec)) return false;
    return access(p.c_str(), X_OK) == 0;
}

static bool resolve_executable(const std::string& bin) {
    if (bin.empty()) return false;
    if (bin.find('/') != std::string::npos) {
        return is_executable_file(bin);
    }
    const char* path_env = std::getenv("PATH");
    if (!path_env) return false;
    std::stringstream ss(path_env);
    std::string dir;
    while (std::getline(ss, dir, ':')) {
        if (dir.empty()) dir = ".";
        std::string cand = dir + "/" + bin;
        if (is_executable_file(cand)) return true;
    }
    return false;
}

static void check_readable_regular_file(const std::string& path, const char* kind) {
    if (path.empty()) {
        throw std::runtime_error(std::string("Empty ") + kind + " path.");
    }
    std::error_code ec;
    if (!fs::exists(path, ec)) {
        throw std::runtime_error(std::string("Cannot open ") + kind + " (file does not exist): " + path);
    }
    if (fs::is_directory(path, ec)) {
        throw std::runtime_error(std::string("Cannot open ") + kind + " (path is a directory): " + path);
    }
    std::ifstream probe(path, std::ios::binary);
    if (!probe.is_open()) {
        throw std::runtime_error(std::string("Cannot open ") + kind + " (unreadable): " + path);
    }
}

// Transparent line reader supporting both plain text and .gz compressed files via zlib.
class GzLineReader {
public:
    explicit GzLineReader(const std::string& path) : path_(path) {
        gz_ = gzopen(path.c_str(), "rb");
        if (!gz_) {
            throw std::runtime_error("Cannot open file: " + path);
        }
        gzbuffer(gz_, 1 << 17); // 128 KB internal buffer
    }
    ~GzLineReader() {
        if (gz_) gzclose(gz_);
    }
    GzLineReader(const GzLineReader&) = delete;
    GzLineReader& operator=(const GzLineReader&) = delete;

    bool getline(std::string& out) {
        out.clear();
        char buf[8192];
        bool got_any = false;
        while (true) {
            char* res = gzgets(gz_, buf, sizeof(buf));
            if (!res) {
                int errnum = Z_OK;
                const char* msg = gzerror(gz_, &errnum);
                if (errnum != Z_OK && errnum != Z_STREAM_END) {
                    throw std::runtime_error("Gzip/I/O error while reading '" + path_ + "': " + (msg ? msg : "unknown"));
                }
                break;
            }
            got_any = true;
            size_t len = std::strlen(res);
            out.append(res, len);
            if (len > 0 && res[len - 1] == '\n') break;
            if (len < sizeof(buf) - 1) break; // EOF without trailing newline
        }
        if (got_any) strip_cr(out);
        return got_any;
    }

    void close_and_verify() {
        if (!gz_) return;
        int rc = gzclose(gz_);
        gz_ = nullptr;
        if (rc != Z_OK) {
            throw std::runtime_error("Corrupted or truncated gzip stream in file: " + path_);
        }
    }

private:
    std::string path_;
    gzFile gz_ = nullptr;
};

static char complement_base(char b) {
    switch (std::toupper(static_cast<unsigned char>(b))) {
        case 'A': return 'T';
        case 'T': case 'U': return 'A';
        case 'C': return 'G';
        case 'G': return 'C';
        case 'R': return 'Y';
        case 'Y': return 'R';
        case 'S': return 'S';
        case 'W': return 'W';
        case 'K': return 'M';
        case 'M': return 'K';
        case 'B': return 'V';
        case 'V': return 'B';
        case 'D': return 'H';
        case 'H': return 'D';
        default:  return 'N';
    }
}

static char translate_codon_table11(char a, char b, char c) {
    auto idx = [](char ch) -> int {
        switch (std::toupper(static_cast<unsigned char>(ch))) {
            case 'T': case 'U': return 0;
            case 'C': return 1;
            case 'A': return 2;
            case 'G': return 3;
            default:  return -1;
        }
    };
    int i0 = idx(a), i1 = idx(b), i2 = idx(c);
    if (i0 < 0 || i1 < 0 || i2 < 0) return 'X';
    // Standard / Bacterial Genetic Code (Table 11)
    static const char* kTable11 =
        "FFLLSSSSYY**CC*W"
        "LLLLPPPPHHQQRRRR"
        "IIIMTTTTNNKKSSRR"
        "VVVVAAAADDEEGGGG";
    return kTable11[i0 * 16 + i1 * 4 + i2];
}

static std::string translate_dna_segments(const std::string& dna,
                                          const std::vector<std::pair<int, int>>& segs,
                                          int strand) {
    if (segs.empty() || dna.empty()) return "";
    std::string sub;
    for (const auto& sg : segs) {
        if (sg.first < 0 || sg.second <= sg.first || sg.second > static_cast<int>(dna.size())) return "";
        sub.append(dna, static_cast<size_t>(sg.first), static_cast<size_t>(sg.second - sg.first));
    }
    if (strand < 0) {
        std::reverse(sub.begin(), sub.end());
        for (char& ch : sub) ch = complement_base(ch);
    }
    std::string aa;
    aa.reserve(sub.size() / 3);
    for (size_t i = 0; i + 2 < sub.size(); i += 3) {
        char r = translate_codon_table11(sub[i], sub[i + 1], sub[i + 2]);
        if (r == '*') {
            if (i + 3 >= sub.size()) break; // terminal stop
            continue;
        }
        aa.push_back(r);
    }
    if (!aa.empty() && strand != 0) {
        if (aa[0] == 'V' || aa[0] == 'L' || aa[0] == 'I') aa[0] = 'M';
    }
    return aa;
}

static bool parse_gbk_location(const std::string& loc,
                               int contig_len,
                               int& out_start0,
                               int& out_end0,
                               int& out_strand,
                               std::vector<std::pair<int, int>>& out_segs) {
    out_segs.clear();
    out_strand = (loc.find("complement(") != std::string::npos) ? -1 : 1;

    // Parse ordered (start..end) intervals from GenBank location (handles join, order, <, >)
    size_t i = 0;
    while (i < loc.size()) {
        if (std::isdigit(static_cast<unsigned char>(loc[i]))) {
            long long a = 0;
            while (i < loc.size() && std::isdigit(static_cast<unsigned char>(loc[i]))) {
                a = a * 10 + (loc[i] - '0');
                ++i;
            }
            long long b = a;
            if (i + 1 < loc.size() && loc[i] == '.' && loc[i + 1] == '.') {
                i += 2;
                if (i < loc.size() && (loc[i] == '>' || loc[i] == '<')) ++i;
                if (i < loc.size() && std::isdigit(static_cast<unsigned char>(loc[i]))) {
                    b = 0;
                    while (i < loc.size() && std::isdigit(static_cast<unsigned char>(loc[i]))) {
                        b = b * 10 + (loc[i] - '0');
                        ++i;
                    }
                }
            }
            if (a > 0 && b >= a) {
                out_segs.emplace_back(static_cast<int>(a - 1), static_cast<int>(b));
            }
        } else {
            ++i;
        }
    }
    if (out_segs.empty()) return false;

    int min_s = out_segs.front().first;
    int max_e = out_segs.front().second;
    for (const auto& sg : out_segs) {
        min_s = std::min(min_s, sg.first);
        max_e = std::max(max_e, sg.second);
    }

    // Circular origin-wrapping CDS (e.g., join(4641200..4641652,1..300)):
    // detected when a later segment wraps backward to a smaller coordinate across the origin.
    bool wraps_origin = false;
    for (size_t k = 1; k < out_segs.size(); ++k) {
        if (out_segs[k].first < out_segs[k - 1].first) {
            wraps_origin = true;
            break;
        }
    }
    if (wraps_origin && contig_len > 0 && (max_e - min_s) > (contig_len / 2)) {
        auto best = out_segs.front();
        for (const auto& sg : out_segs) {
            if ((sg.second - sg.first) > (best.second - best.first)) best = sg;
        }
        out_start0 = best.first;
        out_end0 = best.second;
    } else {
        out_start0 = min_s;
        out_end0 = max_e;
    }
    return true;
}

} // namespace

bool is_fasta_path(const std::string& path) {
    return ends_with_ci(path, ".fna") || ends_with_ci(path, ".fa") || ends_with_ci(path, ".fasta") ||
           ends_with_ci(path, ".fna.gz") || ends_with_ci(path, ".fa.gz") || ends_with_ci(path, ".fasta.gz");
}

bool is_genbank_path(const std::string& path) {
    return ends_with_ci(path, ".gbk") || ends_with_ci(path, ".gbff") || ends_with_ci(path, ".genbank") ||
           ends_with_ci(path, ".gbk.gz") || ends_with_ci(path, ".gbff.gz") || ends_with_ci(path, ".genbank.gz");
}

bool is_faa_path(const std::string& path) {
    return ends_with_ci(path, ".faa") || ends_with_ci(path, ".faa.gz");
}

std::string strip_bio_extensions(const std::string& filename) {
    std::string base = fs::path(filename).filename().string();
    if (ends_with_ci(base, ".gz")) {
        base = base.substr(0, base.size() - 3);
    }
    static const char* kExts[] = {".fasta", ".genbank", ".gbff", ".fna", ".gbk", ".faa", ".fa"};
    for (const char* ext : kExts) {
        if (ends_with_ci(base, ext)) {
            return base.substr(0, base.size() - std::strlen(ext));
        }
    }
    return fs::path(base).stem().string();
}

std::vector<ContigSeq> read_fasta_contigs(const std::string& path, int min_len, bool force_circular) {
    check_readable_regular_file(path, "FASTA");
    GzLineReader reader(path);

    std::vector<ContigSeq> contigs;
    std::unordered_set<std::string> seen_ids;
    std::string line;
    ContigSeq cur;
    bool has = false;
    int anon_idx = 0;

    auto flush_contig = [&]() {
        if (!has) return;
        if (!cur.seq.empty() && static_cast<int>(cur.seq.size()) >= min_len) {
            if (cur.id.empty()) {
                do {
                    cur.id = "contig_" + std::to_string(++anon_idx);
                } while (seen_ids.count(cur.id));
                std::cerr << "WARNING: Empty FASTA header ID in " << path
                          << "; assigned fallback ID '" << cur.id << "'.\n";
            } else if (seen_ids.count(cur.id)) {
                std::string orig = cur.id;
                int suffix = 2;
                std::string candidate;
                do {
                    candidate = orig + "_dup" + std::to_string(suffix++);
                } while (seen_ids.count(candidate));
                std::cerr << "WARNING: Duplicate contig ID '" << orig << "' in " << path
                          << "; renamed to '" << candidate << "'.\n";
                cur.id = std::move(candidate);
            }
            seen_ids.insert(cur.id);
            contigs.push_back(std::move(cur));
        }
        cur = ContigSeq();
        has = false;
    };

    while (reader.getline(line)) {
        if (line.empty()) continue;
        if (line[0] == '>') {
            flush_contig();
            has = true;
            std::istringstream iss(line.substr(1));
            iss >> cur.id;
            std::string desc;
            std::getline(iss, desc);
            size_t dstart = desc.find_first_not_of(" \t");
            cur.description = (dstart != std::string::npos) ? desc.substr(dstart) : "";
            cur.is_circular = force_circular;
        } else {
            if (!has) continue;
            for (char c : line) {
                unsigned char uc = static_cast<unsigned char>(c);
                if (std::isspace(uc)) continue;
                if (std::isalpha(uc)) {
                    cur.seq.push_back(c);
                }
            }
        }
    }
    reader.close_and_verify();
    flush_contig();
    return contigs;
}

void read_genbank_contigs_and_cds(
    const std::string& path,
    int min_len,
    bool force_circular,
    std::vector<ContigSeq>& out_contigs,
    std::vector<std::vector<CDSInfo>>& out_per_contig_cds)
{
    check_readable_regular_file(path, "GenBank");
    GzLineReader reader(path);

    out_contigs.clear();
    out_per_contig_cds.clear();
    std::unordered_set<std::string> seen_ids;
    int anon_idx = 0;

    enum class Sec { NONE, HEADER, FEATURES, ORIGIN };
    Sec sec = Sec::NONE;

    ContigSeq cur_ctg;
    std::string locus_id, version_id;
    bool has_record = false;

    struct RawCds {
        std::string loc;
        std::string locus_tag;
        std::string protein_id;
        std::string gene;
        std::string translation;
        bool is_pseudo = false;
    };
    std::vector<RawCds> raw_cds;
    bool in_cds = false;
    bool in_location = false;
    std::string active_qual;
    bool qual_quoted = false;

    auto flush_record = [&]() {
        if (!has_record) return;
        std::string cid = !version_id.empty() ? version_id : locus_id;
        if (!cur_ctg.seq.empty() && static_cast<int>(cur_ctg.seq.size()) >= min_len) {
            if (cid.empty()) {
                do {
                    cid = "contig_" + std::to_string(++anon_idx);
                } while (seen_ids.count(cid));
            } else if (seen_ids.count(cid)) {
                std::string orig = cid;
                int suffix = 2;
                std::string cand;
                do {
                    cand = orig + "_dup" + std::to_string(suffix++);
                } while (seen_ids.count(cand));
                std::cerr << "WARNING: Duplicate GenBank record ID '" << orig << "' in " << path
                          << "; renamed to '" << cand << "'.\n";
                cid = std::move(cand);
            }
            seen_ids.insert(cid);
            cur_ctg.id = cid;

            std::vector<CDSInfo> cds_list;
            cds_list.reserve(raw_cds.size());
            int cds_idx = 0;
            for (const auto& rc : raw_cds) {
                if (rc.is_pseudo) continue;
                int s0 = 0, e0 = 0, st = 1;
                std::vector<std::pair<int, int>> segs;
                if (!parse_gbk_location(rc.loc, static_cast<int>(cur_ctg.seq.size()), s0, e0, st, segs)) continue;
                std::string prot;
                if (!rc.translation.empty()) {
                    prot.reserve(rc.translation.size());
                    for (char ch : rc.translation) {
                        unsigned char uc = static_cast<unsigned char>(ch);
                        if (std::isspace(uc) || ch == '*' || ch == '-' || ch == '.') continue;
                        if (std::isalpha(uc)) prot.push_back(static_cast<char>(std::toupper(uc)));
                    }
                } else {
                    prot = translate_dna_segments(cur_ctg.seq, segs, st);
                }
                if (prot.empty()) continue;
                ++cds_idx;
                std::string id = !rc.locus_tag.empty() ? rc.locus_tag
                               : (!rc.protein_id.empty() ? rc.protein_id
                               : (!rc.gene.empty() ? rc.gene
                               : (cid + "_cds" + std::to_string(cds_idx))));
                cds_list.push_back({std::move(id), cid, s0, e0, st, std::move(prot)});
            }
            std::sort(cds_list.begin(), cds_list.end(),
                      [](const CDSInfo& a, const CDSInfo& b) {
                          if (a.start != b.start) return a.start < b.start;
                          return a.end < b.end;
                      });
            out_contigs.push_back(std::move(cur_ctg));
            out_per_contig_cds.push_back(std::move(cds_list));
        }
        cur_ctg = ContigSeq();
        locus_id.clear();
        version_id.clear();
        raw_cds.clear();
        in_cds = false;
        in_location = false;
        active_qual.clear();
        qual_quoted = false;
        has_record = false;
        sec = Sec::NONE;
    };

    auto append_qual = [&](RawCds& c, const std::string& qname, const std::string& val) {
        if (qname == "locus_tag") c.locus_tag += val;
        else if (qname == "protein_id") c.protein_id += val;
        else if (qname == "gene") c.gene += val;
        else if (qname == "translation") c.translation += val;
    };

    std::string line;
    while (reader.getline(line)) {
        if (line.size() >= 2 && line[0] == '/' && line[1] == '/') {
            flush_record();
            continue;
        }
        if (line.rfind("LOCUS", 0) == 0 && (line.size() == 5 || std::isspace(static_cast<unsigned char>(line[5])))) {
            if (has_record) flush_record();
            has_record = true;
            sec = Sec::HEADER;
            std::istringstream iss(line.substr(5));
            iss >> locus_id;
            std::string low = to_lower_str(line);
            cur_ctg.is_circular = force_circular || (low.find("circular") != std::string::npos);
            continue;
        }
        if (!has_record) continue;

        if (line.rfind("FEATURES", 0) == 0 && (line.size() == 8 || std::isspace(static_cast<unsigned char>(line[8])))) {
            sec = Sec::FEATURES;
            in_cds = false;
            in_location = false;
            active_qual.clear();
            continue;
        }
        if (line.rfind("ORIGIN", 0) == 0 && (line.size() == 6 || std::isspace(static_cast<unsigned char>(line[6])))) {
            sec = Sec::ORIGIN;
            in_cds = false;
            in_location = false;
            active_qual.clear();
            continue;
        }

        if (sec == Sec::HEADER) {
            if (line.rfind("VERSION", 0) == 0 && line.size() > 7) {
                std::istringstream iss(line.substr(7));
                iss >> version_id;
            } else if (line.rfind("DEFINITION", 0) == 0 && line.size() > 10) {
                size_t p = line.find_first_not_of(" \t", 10);
                if (p != std::string::npos) cur_ctg.description = line.substr(p);
            }
        } else if (sec == Sec::FEATURES) {
            // Feature key starts at column 5 (0-based), qualifiers at column 21
            bool is_new_feature = (line.size() > 5 && line[0] == ' ' && line[5] != ' ' && line[5] != '\t');
            if (is_new_feature) {
                std::istringstream iss(line.substr(5));
                std::string fkey, floc;
                iss >> fkey >> floc;
                in_cds = (fkey == "CDS");
                active_qual.clear();
                qual_quoted = false;
                if (in_cds) {
                    RawCds rc;
                    rc.loc = floc;
                    raw_cds.push_back(std::move(rc));
                    // Multi-line location if unbalanced parens or ends with comma
                    int opens = static_cast<int>(std::count(floc.begin(), floc.end(), '('));
                    int closes = static_cast<int>(std::count(floc.begin(), floc.end(), ')'));
                    in_location = (opens > closes) || (!floc.empty() && floc.back() == ',');
                } else {
                    in_location = false;
                }
            } else if (in_cds && !raw_cds.empty()) {
                size_t p = line.find_first_not_of(" \t");
                if (p == std::string::npos) continue;
                std::string trimmed = line.substr(p);
                RawCds& cur = raw_cds.back();

                if (in_location && trimmed[0] != '/') {
                    cur.loc += trimmed;
                    int opens = static_cast<int>(std::count(cur.loc.begin(), cur.loc.end(), '('));
                    int closes = static_cast<int>(std::count(cur.loc.begin(), cur.loc.end(), ')'));
                    in_location = (opens > closes) || (!cur.loc.empty() && cur.loc.back() == ',');
                    continue;
                }
                in_location = false;

                if (trimmed[0] == '/') {
                    size_t eq = trimmed.find('=');
                    if (eq == std::string::npos) {
                        std::string qname = trimmed.substr(1);
                        if (qname == "pseudo" || qname == "pseudogene") cur.is_pseudo = true;
                        active_qual.clear();
                        qual_quoted = false;
                    } else {
                        std::string qname = trimmed.substr(1, eq - 1);
                        std::string val = trimmed.substr(eq + 1);
                        if (qname == "pseudo" || qname == "pseudogene") cur.is_pseudo = true;
                        if (!val.empty() && val.front() == '"') {
                            val.erase(0, 1);
                            if (!val.empty() && val.back() == '"') {
                                val.pop_back();
                                append_qual(cur, qname, val);
                                active_qual.clear();
                                qual_quoted = false;
                            } else {
                                append_qual(cur, qname, val);
                                active_qual = qname;
                                qual_quoted = true;
                            }
                        } else {
                            append_qual(cur, qname, val);
                            active_qual.clear();
                            qual_quoted = false;
                        }
                    }
                } else if (qual_quoted && !active_qual.empty()) {
                    if (!trimmed.empty() && trimmed.back() == '"') {
                        trimmed.pop_back();
                        append_qual(cur, active_qual, trimmed);
                        active_qual.clear();
                        qual_quoted = false;
                    } else {
                        append_qual(cur, active_qual, trimmed);
                    }
                }
            }
        } else if (sec == Sec::ORIGIN) {
            for (char c : line) {
                unsigned char uc = static_cast<unsigned char>(c);
                if (std::isalpha(uc)) {
                    cur_ctg.seq.push_back(static_cast<char>(std::toupper(uc)));
                }
            }
        }
    }
    reader.close_and_verify();
    flush_record();
}

void read_standalone_faa(
    const std::string& faa_path,
    bool force_circular,
    std::vector<ContigSeq>& out_contigs,
    std::vector<std::vector<CDSInfo>>& out_per_contig_cds)
{
    check_readable_regular_file(faa_path, "protein FASTA");
    GzLineReader reader(faa_path);

    out_contigs.clear();
    out_per_contig_cds.clear();

    std::unordered_map<std::string, int> ctg_map;
    std::string line, cur_id, cur_ctg, cur_seq;
    int cur_start = 0, cur_end = 0, cur_strand = 1;
    int auto_idx = 0;
    bool has_header = false;

    auto flush = [&]() {
        if (!has_header || cur_seq.empty()) return;
        if (cur_id.empty()) cur_id = "cds_" + std::to_string(auto_idx);
        if (cur_ctg.empty()) cur_ctg = "replicon_1";
        auto it = ctg_map.find(cur_ctg);
        int ci = -1;
        if (it == ctg_map.end()) {
            ci = static_cast<int>(out_contigs.size());
            ctg_map[cur_ctg] = ci;
            out_contigs.push_back({cur_ctg, "", "", force_circular});
            out_per_contig_cds.emplace_back();
        } else {
            ci = it->second;
        }
        out_per_contig_cds[ci].push_back({cur_id, cur_ctg, cur_start, cur_end, cur_strand, cur_seq});
    };

    while (reader.getline(line)) {
        if (line.empty()) continue;
        if (line[0] == '>') {
            flush();
            cur_id.clear();
            cur_ctg.clear();
            cur_seq.clear();
            has_header = true;
            auto_idx++;
            std::string hdr = line.substr(1);
            std::istringstream iss(hdr);
            iss >> cur_id;
            size_t p1 = hdr.find('#');
            if (p1 != std::string::npos) {
                size_t p2 = hdr.find('#', p1 + 1);
                size_t p3 = (p2 != std::string::npos) ? hdr.find('#', p2 + 1) : std::string::npos;
                bool parsed_coords = false;
                if (p2 != std::string::npos && p3 != std::string::npos) {
                    try {
                        int s1 = std::stoi(hdr.substr(p1 + 1, p2 - p1 - 1));
                        int e1 = std::stoi(hdr.substr(p2 + 1, p3 - p2 - 1));
                        int st = std::stoi(hdr.substr(p3 + 1));
                        cur_start = std::max(0, s1 - 1);
                        cur_end = std::max(cur_start, e1);
                        cur_strand = (st == -1) ? -1 : 1;
                        parsed_coords = true;
                    } catch (...) {
                        parsed_coords = false;
                    }
                }
                if (!parsed_coords) {
                    cur_start = auto_idx * 1000;
                    cur_end = auto_idx * 1000 + 900;
                    cur_strand = 1;
                }
                size_t us = cur_id.rfind('_');
                cur_ctg = (us != std::string::npos && us > 0) ? cur_id.substr(0, us) : "replicon_1";
            } else {
                cur_ctg = "replicon_1";
                cur_start = auto_idx * 1000;
                cur_end = auto_idx * 1000 + 900;
                cur_strand = 1;
            }
        } else {
            if (!has_header) continue;
            for (char ch : line) {
                unsigned char uc = static_cast<unsigned char>(ch);
                if (std::isspace(uc) || ch == '*' || ch == '-' || ch == '.') continue;
                if (std::isalpha(uc)) {
                    cur_seq.push_back(static_cast<char>(std::toupper(uc)));
                }
            }
        }
    }
    reader.close_and_verify();
    flush();
}

static void parse_prodigal_faa_into(const std::string& faa_path,
                                    const std::unordered_map<std::string, int>& contig_map,
                                    const std::string& fixed_contig,
                                    int fixed_ci,
                                    std::vector<std::vector<CDSInfo>>& out) {
    GzLineReader reader(faa_path);
    std::string line;
    CDSInfo cur;
    int cur_ci = -1;
    bool has = false;
    int auto_idx = 0;

    auto flush = [&]() {
        if (has && cur_ci >= 0 && cur_ci < static_cast<int>(out.size()) && !cur.translation.empty()) {
            out[cur_ci].push_back(std::move(cur));
        }
        has = false;
    };

    while (reader.getline(line)) {
        if (line.empty()) continue;
        if (line[0] == '>') {
            flush();
            cur = CDSInfo();
            has = true;
            ++auto_idx;
            std::istringstream iss(line.substr(1));
            iss >> cur.id;
            if (cur.id.empty()) {
                cur.id = (fixed_ci >= 0 ? fixed_contig : "cds") + "_" + std::to_string(auto_idx);
            }
            if (fixed_ci >= 0) {
                cur.contig = fixed_contig;
                cur_ci = fixed_ci;
            } else {
                size_t us = cur.id.rfind('_');
                cur.contig = (us != std::string::npos) ? cur.id.substr(0, us) : cur.id;
                auto it = contig_map.find(cur.contig);
                cur_ci = (it != contig_map.end()) ? it->second : -1;
            }
            size_t h1 = line.find(" # ");
            int s1 = 0, e1 = 0, st = 1;
            int n_parsed = 0;
            if (h1 != std::string::npos) {
                n_parsed = std::sscanf(line.c_str() + h1, " # %d # %d # %d", &s1, &e1, &st);
            }
            if (n_parsed >= 2 && s1 > 0 && e1 >= s1) {
                cur.start = s1 - 1;
                cur.end = e1;
                cur.strand = (n_parsed >= 3 && (st == 1 || st == -1)) ? st : 1;
            } else {
                cur.start = 0;
                cur.end = 0;
                cur.strand = 1;
            }
        } else {
            if (!has) continue;
            for (char ch : line) {
                unsigned char uc = static_cast<unsigned char>(ch);
                if (std::isspace(uc) || ch == '*' || ch == '-' || ch == '.') continue;
                if (std::isalpha(uc)) {
                    cur.translation.push_back(static_cast<char>(std::toupper(uc)));
                }
            }
        }
    }
    reader.close_and_verify();
    flush();
}

ParallelProdigalProvider::ParallelProdigalProvider(std::string prodigal_bin, std::string scratch_dir)
    : prodigal_bin_(std::move(prodigal_bin)), scratch_dir_(std::move(scratch_dir)) {}

std::vector<std::vector<CDSInfo>> ParallelProdigalProvider::predict_orfs(
    const std::vector<ContigSeq>& contigs, int threads) const {
    std::vector<std::vector<CDSInfo>> per_contig(contigs.size());
    if (contigs.empty()) return per_contig;

    if (!resolve_executable(prodigal_bin_)) {
        throw std::runtime_error(
            "Prodigal binary not found or not executable: '" + prodigal_bin_ +
            "'. Specify a valid path with --prodigal or supply precomputed proteins with --proteins.");
    }

    std::string tmp_dir = scratch_dir_ + "/.tmp_orf_" + std::to_string(getpid());
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);
    if (ec || !fs::is_directory(tmp_dir, ec)) {
        throw std::runtime_error("Cannot create temporary directory for Prodigal: " + tmp_dir);
    }

    std::unordered_map<std::string, int> empty_map;
    std::string q_bin = shell_quote(prodigal_bin_);
    int safe_threads = std::max(1, threads);

    omp_set_num_threads(safe_threads);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int ci = 0; ci < static_cast<int>(contigs.size()); ++ci) {
        const auto& ctg = contigs[ci];
        if (ctg.seq.empty()) continue;

        std::string fna_p = tmp_dir + "/c_" + std::to_string(ci) + ".fna";
        std::string faa_p = tmp_dir + "/c_" + std::to_string(ci) + ".faa";
        bool write_ok = false;
        {
            std::ofstream out(fna_p);
            if (out.is_open()) {
                out << ">" << ctg.id << "\n" << ctg.seq << "\n";
                out.flush();
                write_ok = out.good();
            }
        }
        if (!write_ok) {
            #pragma omp critical
            std::cerr << "WARNING: Failed to write temporary FASTA for contig '" << ctg.id
                      << "' to " << fna_p << "\n";
            std::remove(fna_p.c_str());
            continue;
        }

        std::string q_fna = shell_quote(fna_p);
        std::string q_faa = shell_quote(faa_p);
        auto run_prodigal = [&](const char* mode) -> int {
            std::string cmd = q_bin + " -i " + q_fna + " -a " + q_faa +
                              " -o /dev/null -q -p " + mode + " 2>/dev/null";
            return std::system(cmd.c_str());
        };

        int rc = -1;
        if (ctg.seq.size() < 20000) {
            #pragma omp critical
            std::cerr << "WARNING: Contig '" << ctg.id << "' (" << ctg.seq.size()
                      << " bp) is shorter than 20 kb; running Prodigal in metagenomic mode (-p meta).\n";
            rc = run_prodigal("meta");
        } else {
            rc = run_prodigal("single");
            if (rc != 0) {
                #pragma omp critical
                std::cerr << "WARNING: Prodigal normal mode (-p single) failed on contig '" << ctg.id
                          << "' (" << ctg.seq.size()
                          << " bp); falling back to metagenomic mode (-p meta).\n";
                std::remove(faa_p.c_str());
                rc = run_prodigal("meta");
            }
        }

        if (rc == 0) {
            parse_prodigal_faa_into(faa_p, empty_map, ctg.id, ci, per_contig);
        } else {
            #pragma omp critical
            std::cerr << "WARNING: Prodigal failed on contig '" << ctg.id
                      << "' (" << ctg.seq.size() << " bp); 0 ORFs predicted.\n";
        }
        std::remove(fna_p.c_str());
        std::remove(faa_p.c_str());
    }
    rmdir(tmp_dir.c_str());
    return per_contig;
}

PrecomputedFaaProvider::PrecomputedFaaProvider(std::string faa_path) : faa_path_(std::move(faa_path)) {}

std::vector<std::vector<CDSInfo>> PrecomputedFaaProvider::predict_orfs(
    const std::vector<ContigSeq>& contigs, int) const {
    check_readable_regular_file(faa_path_, "protein FASTA");
    std::vector<std::vector<CDSInfo>> per_contig(contigs.size());
    if (contigs.empty()) return per_contig;
    std::unordered_map<std::string, int> cmap;
    for (int i = 0; i < static_cast<int>(contigs.size()); ++i) cmap[contigs[i].id] = i;
    parse_prodigal_faa_into(faa_path_, cmap, "", -1, per_contig);
    return per_contig;
}

} // namespace omnilocus

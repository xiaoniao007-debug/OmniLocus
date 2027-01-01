#include "omnilocus/output_writer.hpp"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace omnilocus {

namespace {

static std::string join_products(const std::vector<std::string>& prods) {
    std::string out;
    for (size_t k = 0; k < prods.size(); ++k) {
        if (k > 0) out += ",";
        out += prods[k];
    }
    return out;
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
                break;
        }
    }
    return out;
}

static std::string sanitize_single_line(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '\r' || c == '\n') out.push_back(' ');
        else out.push_back(c);
    }
    return out;
}

static std::string sanitize_filename_component(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (c == '/' || c == '\\' || c < 0x20 || c == 0x7f) {
            out.push_back('_');
        } else {
            out.push_back((char)c);
        }
    }
    if (out.empty() || out == "." || out == "..") return "contig";
    return out;
}

static int compute_region_length(const Region& r, int contig_len) {
    if (r.crosses_origin && r.end < r.start && contig_len > 0) {
        int s = std::clamp(r.start, 0, contig_len);
        int e = std::clamp(r.end, 0, contig_len);
        return (contig_len - s) + e;
    }
    return std::max(0, r.end - r.start);
}

static void write_gbk_cds(std::ofstream& gbk, const CDSInfo& c, int ls, int le) {
    if (ls < 1 || le < ls) return;
    gbk << "     CDS             ";
    if (c.strand < 0) gbk << "complement(" << ls << ".." << le << ")\n";
    else gbk << ls << ".." << le << "\n";
    gbk << "                     /locus_tag=\"" << sanitize_single_line(c.id) << "\"\n";
    gbk << "                     /translation=\"" << sanitize_single_line(c.translation) << "\"\n";
}

} // namespace

void TsvWriter::write(const std::string& out_dir, const std::vector<ContigSeq>& contigs,
                      const std::vector<std::vector<CDSInfo>>&,
                      const std::vector<std::vector<Region>>& per_contig_regions) const {
    const std::string path = out_dir + "/regions.tsv";
    std::ofstream tsv(path);
    if (!tsv.is_open()) {
        throw std::runtime_error("Cannot open output TSV file for writing: " + path);
    }
    tsv << "contig\tregion_id\tstart\tend\tlength\tproducts\n";
    const size_t n_ctgs = std::min(contigs.size(), per_contig_regions.size());
    for (size_t ci = 0; ci < n_ctgs; ++ci) {
        const int ctg_len = (int)contigs[ci].seq.size();
        for (size_t ri = 0; ri < per_contig_regions[ci].size(); ++ri) {
            const auto& r = per_contig_regions[ci][ri];
            int rlen = compute_region_length(r, ctg_len);
            tsv << r.contig << "\tregion" << (ri + 1) << "\t" << r.start << "\t" << r.end
                << "\t" << rlen << "\t" << join_products(r.products) << "\n";
        }
    }
    tsv.flush();
    if (!tsv.good()) {
        throw std::runtime_error("Failed writing output TSV file: " + path);
    }
}

void Gff3Writer::write(const std::string& out_dir, const std::vector<ContigSeq>& contigs,
                       const std::vector<std::vector<CDSInfo>>&,
                       const std::vector<std::vector<Region>>& per_contig_regions) const {
    const std::string path = out_dir + "/regions.gff3";
    std::ofstream gff(path);
    if (!gff.is_open()) {
        throw std::runtime_error("Cannot open output GFF3 file for writing: " + path);
    }
    gff << "##gff-version 3\n";
    const size_t n_ctgs = std::min(contigs.size(), per_contig_regions.size());
    for (size_t ci = 0; ci < n_ctgs; ++ci) {
        const int ctg_len = (int)contigs[ci].seq.size();
        for (size_t ri = 0; ri < per_contig_regions[ci].size(); ++ri) {
            const auto& r = per_contig_regions[ci][ri];
            std::string prods = join_products(r.products);
            int gff_start = std::max(1, r.start + 1);
            int gff_end = (r.crosses_origin && r.end < r.start && ctg_len > 0)
                ? (ctg_len + std::max(0, r.end))
                : std::max(gff_start, r.end);
            gff << r.contig << "\tomnilocus\tregion\t" << gff_start << "\t" << gff_end
                << "\t.\t+\t.\tID=" << r.contig << "_region" << (ri + 1) << ";product=" << prods << "\n";
        }
    }
    gff.flush();
    if (!gff.good()) {
        throw std::runtime_error("Failed writing output GFF3 file: " + path);
    }
}

void JsonlWriter::write(const std::string& out_dir, const std::vector<ContigSeq>& contigs,
                        const std::vector<std::vector<CDSInfo>>&,
                        const std::vector<std::vector<Region>>& per_contig_regions) const {
    const std::string path = out_dir + "/regions.jsonl";
    std::ofstream jsonl(path);
    if (!jsonl.is_open()) {
        throw std::runtime_error("Cannot open output JSONL file for writing: " + path);
    }
    const size_t n_ctgs = std::min(contigs.size(), per_contig_regions.size());
    for (size_t ci = 0; ci < n_ctgs; ++ci) {
        for (size_t ri = 0; ri < per_contig_regions[ci].size(); ++ri) {
            const auto& r = per_contig_regions[ci][ri];
            jsonl << "{\"contig\":\"" << json_escape(r.contig) << "\",\"region_id\":\"region" << (ri + 1)
                  << "\",\"start\":" << r.start << ",\"end\":" << r.end << ",\"products\":[";
            for (size_t k = 0; k < r.products.size(); ++k) {
                if (k > 0) jsonl << ",";
                jsonl << "\"" << json_escape(r.products[k]) << "\"";
            }
            jsonl << "]}\n";
        }
    }
    jsonl.flush();
    if (!jsonl.good()) {
        throw std::runtime_error("Failed writing output JSONL file: " + path);
    }
}

void RegionGenBankWriter::write(const std::string& out_dir, const std::vector<ContigSeq>& contigs,
                                const std::vector<std::vector<CDSInfo>>& per_contig_cds,
                                const std::vector<std::vector<Region>>& per_contig_regions) const {
    const size_t n_ctgs = std::min(contigs.size(), per_contig_regions.size());
    for (size_t ci = 0; ci < n_ctgs; ++ci) {
        const auto& ctg = contigs[ci];
        const int ctg_len = (int)ctg.seq.size();
        const std::vector<CDSInfo> empty_cds;
        const auto& cds_list = (ci < per_contig_cds.size()) ? per_contig_cds[ci] : empty_cds;

        for (size_t ri = 0; ri < per_contig_regions[ci].size(); ++ri) {
            const auto& r = per_contig_regions[ci][ri];
            std::ostringstream fn_ss;
            fn_ss << out_dir << "/" << sanitize_filename_component(r.contig)
                  << ".region" << std::setw(3) << std::setfill('0') << (ri + 1) << ".gbk";
            const std::string fname = fn_ss.str();

            std::ofstream gbk(fname);
            if (!gbk.is_open()) {
                throw std::runtime_error("Cannot open GenBank file for writing: " + fname);
            }

            std::string sub;
            int rlen = 0;
            bool wrapped = (r.crosses_origin && r.end < r.start && ctg_len > 0);
            int s = 0, e = 0;
            if (wrapped) {
                s = std::clamp(r.start, 0, ctg_len);
                e = std::clamp(r.end, 0, ctg_len);
                sub = ctg.seq.substr((size_t)s) + ctg.seq.substr(0, (size_t)e);
                rlen = (int)sub.size();
            } else {
                s = std::max(0, r.start);
                e = std::max(s, r.end);
                int nominal_len = e - s;
                if (s < ctg_len) {
                    sub = ctg.seq.substr((size_t)s, (size_t)std::min(nominal_len, ctg_len - s));
                }
                rlen = (ctg_len > 0) ? (int)sub.size() : nominal_len;
            }

            std::string clean_id = sanitize_single_line(r.contig);
            std::string clean_desc = sanitize_single_line(ctg.description);
            gbk << "LOCUS       " << clean_id << " " << rlen << " bp DNA "
                << (ctg.is_circular ? "circular" : "linear") << " BCT 01-JAN-2026\n";
            gbk << "DEFINITION  " << clean_id << " region " << (ri + 1)
                << " [" << r.start << ":" << r.end << "]";
            if (!clean_desc.empty()) gbk << " " << clean_desc;
            gbk << "\n";
            gbk << "ACCESSION   " << clean_id << "\n";
            gbk << "FEATURES             Location/Qualifiers\n";
            if (rlen > 0) {
                gbk << "     region          1.." << rlen << "\n";
            } else {
                gbk << "     region          1..1\n";
            }
            for (const auto& pr : r.products) {
                gbk << "                     /product=\"" << sanitize_single_line(pr) << "\"\n";
            }
            gbk << "                     /orig_start=" << r.start << "\n";
            gbk << "                     /orig_end=" << r.end << "\n";
            if (r.crosses_origin) {
                gbk << "                     /crosses_origin=true\n";
            }

            if (rlen > 0) {
                if (wrapped) {
                    const int tail_len = ctg_len - s;
                    for (const auto& c : cds_list) {
                        if (c.end > s && c.start < ctg_len) {
                            int ls = std::max(1, c.start - s + 1);
                            int le = std::min(tail_len, c.end - s);
                            write_gbk_cds(gbk, c, ls, le);
                        } else if (c.start < e && c.end > 0) {
                            int ls = tail_len + std::max(1, c.start + 1);
                            int le = tail_len + std::min(e, c.end);
                            write_gbk_cds(gbk, c, ls, std::min(rlen, le));
                        }
                    }
                } else {
                    for (const auto& c : cds_list) {
                        if (c.end <= s || c.start >= e) continue;
                        int ls = std::max(1, c.start - s + 1);
                        int le = std::min(rlen, c.end - s);
                        write_gbk_cds(gbk, c, ls, le);
                    }
                }
            }

            gbk << "ORIGIN\n";
            for (char& ch : sub) ch = (char)std::tolower((unsigned char)ch);
            for (size_t pos = 0; pos < sub.size(); pos += 60) {
                gbk << std::setw(9) << (pos + 1);
                for (size_t blk = 0; blk < 60 && pos + blk < sub.size(); blk += 10) {
                    gbk << " " << sub.substr(pos + blk, std::min<size_t>(10, sub.size() - pos - blk));
                }
                gbk << "\n";
            }
            gbk << "//\n";
            gbk.flush();
            if (!gbk.good()) {
                throw std::runtime_error("Failed writing GenBank file: " + fname);
            }
        }
    }
}

static std::vector<size_t> collect_region_cds_indices(const std::vector<CDSInfo>& cds_list,
                                                      const Region& r,
                                                      int ctg_len) {
    std::vector<size_t> idxs;
    const bool wrapped = (r.crosses_origin && r.end < r.start && ctg_len > 0);
    for (size_t i = 0; i < cds_list.size(); ++i) {
        const auto& c = cds_list[i];
        bool ov = wrapped ? ((c.end > r.start) || (c.start < r.end))
                          : (c.end > r.start && c.start < r.end);
        if (ov) idxs.push_back(i);
    }
    return idxs;
}

void DefenseFinderTsvWriter::write(const std::string& out_dir, const std::vector<ContigSeq>& contigs,
                                   const std::vector<std::vector<CDSInfo>>& per_contig_cds,
                                   const std::vector<std::vector<Region>>& per_contig_regions) const {
    const std::string path = out_dir + "/defense_finder_systems.tsv";
    std::ofstream out(path);
    if (!out.is_open()) {
        throw std::runtime_error("Cannot open defense_finder_systems.tsv for writing: " + path);
    }
    out << "sys_id\ttype\tsubtype\tactivity\tsys_beg\tsys_end\tprotein_in_syst\tgenes_count\tname_of_profiles_in_sys\n";
    const size_t n_ctgs = std::min(contigs.size(), per_contig_regions.size());
    const std::vector<CDSInfo> empty_cds;
    for (size_t ci = 0; ci < n_ctgs; ++ci) {
        const int ctg_len = static_cast<int>(contigs[ci].seq.size());
        const auto& cds_list = (ci < per_contig_cds.size()) ? per_contig_cds[ci] : empty_cds;
        for (size_t ri = 0; ri < per_contig_regions[ci].size(); ++ri) {
            const auto& r = per_contig_regions[ci][ri];
            std::string subtype = r.products.empty() ? "unknown" : r.products[0];
            size_t sep = subtype.find('_');
            std::string type = (sep != std::string::npos && sep > 0) ? subtype.substr(0, sep) : subtype;
            std::string sys_id = r.contig + "_" + subtype + "_" + std::to_string(ri + 1);

            auto idxs = collect_region_cds_indices(cds_list, r, ctg_len);
            std::string beg = idxs.empty() ? "-" : cds_list[idxs.front()].id;
            std::string end = idxs.empty() ? "-" : cds_list[idxs.back()].id;
            std::string prots;
            for (size_t k = 0; k < idxs.size(); ++k) {
                if (k > 0) prots += ",";
                prots += cds_list[idxs[k]].id;
            }
            if (prots.empty()) prots = "-";

            out << sys_id << "\t" << type << "\t" << subtype << "\tDefense\t"
                << beg << "\t" << end << "\t" << prots << "\t" << idxs.size() << "\t"
                << join_products(r.products) << "\n";
        }
    }
    out.flush();
    if (!out.good()) {
        throw std::runtime_error("Failed writing defense_finder_systems.tsv: " + path);
    }
}

void MacSyFinderTsvWriter::write(const std::string& out_dir, const std::vector<ContigSeq>& contigs,
                                 const std::vector<std::vector<CDSInfo>>& per_contig_cds,
                                 const std::vector<std::vector<Region>>& per_contig_regions) const {
    const std::string path = out_dir + "/best_solution.tsv";
    std::ofstream out(path);
    if (!out.is_open()) {
        throw std::runtime_error("Cannot open best_solution.tsv for writing: " + path);
    }
    out << "# omnilocus MacSyFinder-compatible output\n";
    out << "replicon\thit_id\tgene_name\thit_pos\tmodel_fqn\tsys_id\tsys_loci\tlocus_num\t"
           "sys_wholeness\tsys_score\tsys_occ\thit_gene_ref\thit_status\thit_seq_len\t"
           "hit_i_eval\thit_score\thit_profile_cov\thit_seq_cov\thit_begin_match\thit_end_match\t"
           "counterpart\tused_in\n";
    const size_t n_ctgs = std::min(contigs.size(), per_contig_regions.size());
    const std::vector<CDSInfo> empty_cds;
    for (size_t ci = 0; ci < n_ctgs; ++ci) {
        const int ctg_len = static_cast<int>(contigs[ci].seq.size());
        const auto& cds_list = (ci < per_contig_cds.size()) ? per_contig_cds[ci] : empty_cds;
        for (size_t ri = 0; ri < per_contig_regions[ci].size(); ++ri) {
            const auto& r = per_contig_regions[ci][ri];
            std::string model = r.products.empty() ? "unknown" : r.products[0];
            std::string sys_id = r.contig + "_" + model + "_" + std::to_string(ri + 1);
            auto idxs = collect_region_cds_indices(cds_list, r, ctg_len);
            if (idxs.empty()) {
                out << r.contig << "\t-\t" << model << "\t0\t" << model << "\t" << sys_id
                    << "\t1\t1\t1.000\t1.000\t1\t" << model << "\tmandatory\t0\t0\t0\t0\t0\t0\t0\t\t\n";
                continue;
            }
            for (size_t idx : idxs) {
                const auto& c = cds_list[idx];
                out << r.contig << "\t" << c.id << "\t" << model << "\t" << (idx + 1) << "\t"
                    << model << "\t" << sys_id << "\t1\t1\t1.000\t1.000\t1\t" << model
                    << "\tmandatory\t" << c.translation.size() << "\t0\t0\t0\t0\t0\t0\t\t\n";
            }
        }
    }
    out.flush();
    if (!out.good()) {
        throw std::runtime_error("Failed writing best_solution.tsv: " + path);
    }
}

void write_run_metadata_json(const std::string& out_dir, const RunMetadata& meta) {
    const std::string path = out_dir + "/run_metadata.json";
    std::ofstream out(path);
    if (!out.is_open()) {
        throw std::runtime_error("Cannot open run_metadata.json for writing: " + path);
    }
    out << std::fixed << std::setprecision(4);
    out << "{\n";
    out << "  \"version\": \"" << json_escape(meta.version) << "\",\n";
    out << "  \"mode\": \"" << json_escape(meta.mode) << "\",\n";
    out << "  \"backend_requested\": \"" << json_escape(meta.backend_requested) << "\",\n";
    out << "  \"backend_active\": \"" << json_escape(meta.backend_active) << "\",\n";
    out << "  \"simd_active\": \"" << json_escape(meta.simd_active) << "\",\n";
    out << "  \"threads\": " << meta.threads << ",\n";
    out << "  \"cache_enabled\": " << (meta.cache_enabled ? "true" : "false") << ",\n";
    out << "  \"cache_dir\": \"" << json_escape(meta.cache_dir) << "\",\n";
    out << "  \"annotations\": {\n";
    out << "    \"smcogs\": " << (meta.annotate_smcogs ? "true" : "false") << ",\n";
    out << "    \"resfam\": " << (meta.annotate_resfam ? "true" : "false") << "\n";
    out << "  },\n";
    out << "  \"num_genomes\": " << meta.num_genomes << ",\n";
    out << "  \"total_cds\": " << meta.total_cds << ",\n";
    out << "  \"total_detected\": " << meta.total_detected << ",\n";
    out << "  \"orf_time_s\": " << meta.orf_time_s << ",\n";
    out << "  \"total_time_s\": " << meta.total_time_s << ",\n";
    out << "  \"systems\": [\n";
    for (size_t i = 0; i < meta.systems.size(); ++i) {
        const auto& s = meta.systems[i];
        out << "    {\n";
        out << "      \"id\": \"" << json_escape(s.id) << "\",\n";
        out << "      \"rules\": " << s.rules << ",\n";
        out << "      \"total_hmms\": " << s.total_hmms << ",\n";
        out << "      \"tier1_hmms\": " << s.tier1_hmms << ",\n";
        out << "      \"total_cds\": " << s.total_cds << ",\n";
        out << "      \"tier2_pairs\": " << s.tier2_pairs << ",\n";
        out << "      \"tier2_pct\": " << s.tier2_pct << ",\n";
        out << "      \"detected\": " << s.detected << ",\n";
        out << "      \"cache_hit\": " << (s.cache_hit ? "true" : "false") << ",\n";
        out << "      \"hmm_load_s\": " << s.hmm_load_s << ",\n";
        out << "      \"tier1_s\": " << s.tier1_s << ",\n";
        out << "      \"tier2_s\": " << s.tier2_s << ",\n";
        out << "      \"rules_s\": " << s.rules_s << ",\n";
        out << "      \"write_s\": " << s.write_s << ",\n";
        out << "      \"annot_s\": " << s.annot_s << ",\n";
        out << "      \"sys_total_s\": " << s.sys_total_s << "\n";
        out << "    }" << (i + 1 < meta.systems.size() ? "," : "") << "\n";
    }
    out << "  ]\n";
    out << "}\n";
    out.flush();
    if (!out.good()) {
        throw std::runtime_error("Failed writing run_metadata.json: " + path);
    }
}

} // namespace omnilocus

#include "omnilocus/region_annotator.hpp"
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

extern "C" {
#include "easel.h"
#include "esl_alphabet.h"
#include "esl_exponential.h"
#include "esl_sq.h"
#include "hmmer.h"
}

namespace fs = std::filesystem;

namespace omnilocus {

namespace {

static std::once_flag g_annot_logsum_once;
static void ensure_logsum_init() {
    std::call_once(g_annot_logsum_once, []() { p7_FLogsumInit(); });
}

// Lightweight extractor for smcogs cog_annotations.json: maps "SMCOG1000.1" -> description
static void load_smcog_descriptions(const std::string& hmm_path,
                                    std::unordered_map<std::string, std::string>& out_desc) {
    fs::path jpath = fs::path(hmm_path).parent_path() / "cog_annotations.json";
    std::error_code ec;
    if (!fs::exists(jpath, ec)) return;
    std::ifstream in(jpath);
    if (!in.is_open()) return;
    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    size_t pos = 0;
    while ((pos = content.find("\"id\":", pos)) != std::string::npos) {
        size_t q1 = content.find('"', pos + 5);
        if (q1 == std::string::npos) break;
        size_t q2 = content.find('"', q1 + 1);
        if (q2 == std::string::npos) break;
        std::string id = content.substr(q1 + 1, q2 - q1 - 1);

        size_t obj_end = content.find('}', q2);
        size_t dpos = content.find("\"description\":", q2);
        if (dpos == std::string::npos || (obj_end != std::string::npos && dpos > obj_end)) {
            pos = (obj_end != std::string::npos) ? (obj_end + 1) : (q2 + 1);
            continue;
        }
        size_t dq1 = content.find('"', dpos + 14);
        if (dq1 == std::string::npos) break;
        size_t dq2 = content.find('"', dq1 + 1);
        if (dq2 == std::string::npos) break;
        std::string desc = content.substr(dq1 + 1, dq2 - dq1 - 1);
        out_desc[id] = desc;
        // Also index without version suffix (e.g., SMCOG1000)
        size_t dot = id.find('.');
        if (dot != std::string::npos) out_desc[id.substr(0, dot)] = desc;
        pos = dq2 + 1;
    }
}

struct AnnotProfile {
    std::string db_name;
    std::string name;
    std::string acc;
    std::string desc;
    P7_OPROFILE* om = nullptr;
    std::unique_ptr<PreparedProfile> prep;
    bool use_ga = false;
    double ga_seq = 0.0;
    double min_bitscore = 25.0;
    double max_evalue = 1e-5;
};

static bool cds_overlaps_region(const CDSInfo& c, const Region& r, int ctg_len) {
    if (r.crosses_origin && r.end < r.start && ctg_len > 0) {
        return (c.end > r.start) || (c.start < r.end);
    }
    return (c.end > r.start && c.start < r.end);
}

} // namespace

struct RegionAnnotator::Impl {
    const IHmmPrefilterBackend& backend;
    ESL_ALPHABET* abc = nullptr;
    std::vector<AnnotProfile> profiles;
    size_t max_ws_bytes = 64;

    explicit Impl(const IHmmPrefilterBackend& b) : backend(b) {
        ensure_logsum_init();
        abc = esl_alphabet_Create(eslAMINO);
    }
    ~Impl() {
        for (auto& p : profiles) {
            if (p.om) p7_oprofile_Destroy(p.om);
        }
        if (abc) esl_alphabet_Destroy(abc);
    }
};

RegionAnnotator::RegionAnnotator(const IHmmPrefilterBackend& backend)
    : impl_(std::make_unique<Impl>(backend)) {}

RegionAnnotator::~RegionAnnotator() = default;

bool RegionAnnotator::load_database(const std::string& db_name,
                                    const std::string& hmm_path,
                                    bool use_cut_ga,
                                    double min_bitscore,
                                    double max_evalue,
                                    std::string& out_err) {
    out_err.clear();
    if (!impl_->abc) {
        out_err = "Failed to initialize Easel amino alphabet for RegionAnnotator.";
        return false;
    }
    std::error_code ec;
    if (!fs::exists(hmm_path, ec) || fs::is_directory(hmm_path, ec)) {
        out_err = "Annotation HMM database not found: " + hmm_path;
        return false;
    }

    std::unordered_map<std::string, std::string> extra_desc;
    if (db_name == "smcogs") {
        load_smcog_descriptions(hmm_path, extra_desc);
    }

    P7_HMMFILE* hfp = nullptr;
    if (p7_hmmfile_Open(hmm_path.c_str(), nullptr, &hfp, nullptr) != eslOK) {
        out_err = "Cannot open annotation HMM database: " + hmm_path;
        return false;
    }

    P7_BG* bg = p7_bg_Create(impl_->abc);
    P7_HMM* hmm = nullptr;
    size_t loaded = 0;

    while (true) {
        int st = p7_hmmfile_Read(hfp, &impl_->abc, &hmm);
        if (st == eslEOF) break;
        if (st != eslOK || !hmm) {
            if (hmm) p7_hmm_Destroy(hmm);
            hmm = nullptr;
            break;
        }
        P7_PROFILE* gm = p7_profile_Create(hmm->M, impl_->abc);
        P7_OPROFILE* om = p7_oprofile_Create(hmm->M, impl_->abc);
        if (!gm || !om || p7_ProfileConfig(hmm, bg, gm, 400, p7_LOCAL) != eslOK ||
            p7_oprofile_Convert(gm, om) != eslOK) {
            if (gm) p7_profile_Destroy(gm);
            if (om) p7_oprofile_Destroy(om);
            p7_hmm_Destroy(hmm);
            hmm = nullptr;
            continue;
        }
        double cutoff = (use_cut_ga && (hmm->flags & p7H_GA)) ? hmm->cutoff[p7_GA1] : min_bitscore;
        auto prep = impl_->backend.prepare_profile(om, static_cast<int>(impl_->profiles.size()), cutoff, true);
        if (!prep) {
            p7_profile_Destroy(gm);
            p7_oprofile_Destroy(om);
            p7_hmm_Destroy(hmm);
            hmm = nullptr;
            continue;
        }

        AnnotProfile ap;
        ap.db_name = db_name;
        ap.name = hmm->name ? hmm->name : "";
        ap.acc = hmm->acc ? hmm->acc : "";
        ap.desc = hmm->desc ? hmm->desc : "";
        if (ap.desc.empty()) {
            auto it = extra_desc.find(ap.name);
            if (it == extra_desc.end() && !ap.acc.empty()) it = extra_desc.find(ap.acc);
            if (it != extra_desc.end()) ap.desc = it->second;
        }
        ap.om = om;
        ap.use_ga = use_cut_ga && ((hmm->flags & p7H_GA) != 0);
        ap.ga_seq = ap.use_ga ? hmm->cutoff[p7_GA1] : 0.0;
        ap.min_bitscore = min_bitscore;
        ap.max_evalue = max_evalue;
        impl_->max_ws_bytes = std::max(impl_->max_ws_bytes, prep->workspace_bytes());
        ap.prep = std::move(prep);
        impl_->profiles.push_back(std::move(ap));
        ++loaded;

        p7_profile_Destroy(gm);
        p7_hmm_Destroy(hmm);
        hmm = nullptr;
    }

    p7_bg_Destroy(bg);
    p7_hmmfile_Close(hfp);
    if (loaded == 0) {
        out_err = "No valid HMM profiles loaded from annotation database: " + hmm_path;
        return false;
    }
    return true;
}

bool RegionAnnotator::has_databases() const {
    return !impl_->profiles.empty();
}

size_t RegionAnnotator::num_profiles() const {
    return impl_->profiles.size();
}

size_t RegionAnnotator::annotate_and_write(
    const std::string& out_dir,
    const std::vector<ContigSeq>& contigs,
    const std::vector<std::vector<CDSInfo>>& per_contig_cds,
    const std::vector<std::vector<Region>>& per_contig_regions,
    int threads) const
{
    if (impl_->profiles.empty()) return 0;

    // 1. Collect unique region-associated CDS targets
    struct TargetCds {
        size_t ci = 0;
        size_t ri = 0;
        const CDSInfo* cds = nullptr;
    };
    std::vector<TargetCds> targets;
    const size_t n_ctgs = std::min(contigs.size(), per_contig_regions.size());
    for (size_t ci = 0; ci < n_ctgs; ++ci) {
        if (ci >= per_contig_cds.size() || per_contig_regions[ci].empty()) continue;
        int ctg_len = static_cast<int>(contigs[ci].seq.size());
        for (size_t ri = 0; ri < per_contig_regions[ci].size(); ++ri) {
            const auto& r = per_contig_regions[ci][ri];
            for (const auto& c : per_contig_cds[ci]) {
                if (!c.translation.empty() && cds_overlaps_region(c, r, ctg_len)) {
                    targets.push_back({ci, ri, &c});
                }
            }
        }
    }

    const std::string out_path = out_dir + "/region_annotations.tsv";
    std::ofstream out(out_path);
    if (!out.is_open()) {
        throw std::runtime_error("Cannot open region_annotations.tsv for writing: " + out_path);
    }
    out << "contig\tregion_id\tcds_id\tcds_start\tcds_end\tstrand\tdb\thmm_name\thmm_acc\tbitscore\tevalue\tdescription\n";

    if (targets.empty()) {
        out.flush();
        return 0;
    }

    // Digitize target CDS sequences once
    const size_t n_tgt = targets.size();
    std::vector<std::vector<ESL_DSQ>> dsqs(n_tgt);
    std::vector<int> lens(n_tgt, 0);
    for (size_t t = 0; t < n_tgt; ++t) {
        const std::string& seq = targets[t].cds->translation;
        lens[t] = static_cast<int>(seq.size());
        dsqs[t].assign(seq.size() + 2, eslDSQ_SENTINEL);
        esl_abc_Digitize(impl_->abc, seq.c_str(), dsqs[t].data());
    }

    // Best hit per (target, db_name), aggregated safely from per-thread maps
    std::vector<std::unordered_map<std::string, RegionAnnotationHit>> best_per_target(n_tgt);
    const double Z = static_cast<double>(std::max<size_t>(1, n_tgt));
    const int n_threads = std::max(1, threads);

    // Precompute null scores once per target sequence
    std::vector<float> null_scores(n_tgt, 0.0f);
    {
        P7_BG* bg0 = p7_bg_Create(impl_->abc);
        for (size_t ti = 0; ti < n_tgt; ++ti) {
            if (lens[ti] > 0) {
                p7_bg_SetLength(bg0, lens[ti]);
                p7_bg_NullOne(bg0, dsqs[ti].data(), lens[ti], &null_scores[ti]);
            }
        }
        p7_bg_Destroy(bg0);
    }

    std::vector<std::vector<std::unordered_map<std::string, RegionAnnotationHit>>> tls_best(
        static_cast<size_t>(n_threads),
        std::vector<std::unordered_map<std::string, RegionAnnotationHit>>(n_tgt));

    omp_set_num_threads(n_threads);
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        P7_OMX* oxf = p7_omx_Create(400, 0, 0);
        std::vector<uint8_t> raw_ws(impl_->max_ws_bytes + 64, 0);
        uintptr_t addr = reinterpret_cast<uintptr_t>(raw_ws.data());
        void* aligned_ws = reinterpret_cast<void*>((addr + 63u) & ~uintptr_t(63u));

        #pragma omp for schedule(dynamic, 4)
        for (int pi = 0; pi < static_cast<int>(impl_->profiles.size()); ++pi) {
            const auto& ap = impl_->profiles[static_cast<size_t>(pi)];
            P7_OPROFILE* om = p7_oprofile_Clone(ap.om);
            if (!om) continue;

            for (size_t ti = 0; ti < n_tgt; ++ti) {
                const int L = lens[ti];
                if (L <= 0) continue;
                const ESL_DSQ* dsq = dsqs[ti].data();
                bool passed = false;
                impl_->backend.score_and_filter(*ap.prep, dsq, L, 0.025, aligned_ws, passed);
                if (!passed) continue;

                p7_oprofile_ReconfigLength(om, L);
                p7_omx_GrowTo(oxf, om->M, 0, L);
                float fwdsc = 0.0f;
                if (p7_ForwardParser(dsq, L, om, oxf, &fwdsc) != eslOK) continue;
                double seq_score = static_cast<double>(fwdsc - null_scores[ti]) / eslCONST_LOG2;
                if (!std::isfinite(seq_score)) continue;
                double pval = esl_exp_surv(seq_score, om->evparam[p7_FTAU], om->evparam[p7_FLAMBDA]);
                double evalue = pval * Z;

                bool keep = ap.use_ga ? (seq_score >= ap.ga_seq)
                                      : (seq_score >= ap.min_bitscore && evalue <= ap.max_evalue);
                if (!keep || tid < 0 || tid >= static_cast<int>(tls_best.size())) continue;

                auto& db_map = tls_best[static_cast<size_t>(tid)][ti];
                auto it = db_map.find(ap.db_name);
                if (it == db_map.end() || seq_score > it->second.bitscore) {
                    RegionAnnotationHit h;
                    h.contig = targets[ti].cds->contig;
                    h.region_id = "region" + std::to_string(targets[ti].ri + 1);
                    h.cds_id = targets[ti].cds->id;
                    h.cds_start = targets[ti].cds->start;
                    h.cds_end = targets[ti].cds->end;
                    h.strand = targets[ti].cds->strand;
                    h.db_name = ap.db_name;
                    h.hmm_name = ap.name;
                    h.hmm_acc = ap.acc;
                    h.bitscore = seq_score;
                    h.evalue = evalue;
                    h.description = ap.desc;
                    db_map[ap.db_name] = std::move(h);
                }
            }
            p7_oprofile_Destroy(om);
        }

        p7_omx_Destroy(oxf);
    }

    for (int tid = 0; tid < n_threads; ++tid) {
        for (size_t ti = 0; ti < n_tgt; ++ti) {
            for (auto& kv : tls_best[static_cast<size_t>(tid)][ti]) {
                auto it = best_per_target[ti].find(kv.first);
                if (it == best_per_target[ti].end() || kv.second.bitscore > it->second.bitscore) {
                    best_per_target[ti][kv.first] = std::move(kv.second);
                }
            }
        }
    }

    size_t written = 0;
    for (size_t ti = 0; ti < n_tgt; ++ti) {
        // Deterministic DB order: smcogs then resfam (alphabetical)
        std::vector<const RegionAnnotationHit*> hits;
        for (const auto& kv : best_per_target[ti]) hits.push_back(&kv.second);
        std::sort(hits.begin(), hits.end(), [](const RegionAnnotationHit* a, const RegionAnnotationHit* b) {
            return a->db_name < b->db_name;
        });
        for (const auto* h : hits) {
            out << h->contig << "\t" << h->region_id << "\t" << h->cds_id << "\t"
                << h->cds_start << "\t" << h->cds_end << "\t" << (h->strand < 0 ? "-" : "+") << "\t"
                << h->db_name << "\t" << h->hmm_name << "\t" << (h->hmm_acc.empty() ? "-" : h->hmm_acc) << "\t"
                << std::fixed << std::setprecision(1) << h->bitscore << "\t"
                << std::scientific << std::setprecision(2) << h->evalue << "\t"
                << (h->description.empty() ? "-" : h->description) << "\n";
            ++written;
        }
    }
    out.flush();
    if (!out.good()) {
        throw std::runtime_error("Failed writing region_annotations.tsv: " + out_path);
    }
    return written;
}

} // namespace omnilocus

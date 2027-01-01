#include "omnilocus/hmm_scanner.hpp"
#include <omp.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

extern "C" {
#include "easel.h"
#include "esl_alphabet.h"
#include "esl_sq.h"
#include "hmmer.h"
}

namespace fs = std::filesystem;

namespace omnilocus {

namespace {

static void ensure_flogsum_init() {
    static std::once_flag flag;
    std::call_once(flag, []() { p7_FLogsumInit(); });
}

static bool build_profile_from_hmm(P7_HMM* hmm,
                                   P7_BG* bg,
                                   ESL_ALPHABET* abc,
                                   const IHmmPrefilterBackend& backend,
                                   int idx,
                                   double cut,
                                   bool is_tier1,
                                   P7_OPROFILE*& out_om,
                                   std::unique_ptr<PreparedProfile>& out_pp) {
    out_om = nullptr;
    out_pp.reset();
    if (!hmm || hmm->M <= 0 || !bg || !abc) return false;
    P7_PROFILE* gm = p7_profile_Create(hmm->M, abc);
    if (!gm) return false;
    if (p7_ProfileConfig(hmm, bg, gm, 400, p7_LOCAL) != eslOK) {
        p7_profile_Destroy(gm);
        return false;
    }
    P7_OPROFILE* om = p7_oprofile_Create(gm->M, abc);
    if (!om) {
        p7_profile_Destroy(gm);
        return false;
    }
    if (p7_oprofile_Convert(gm, om) != eslOK) {
        p7_oprofile_Destroy(om);
        p7_profile_Destroy(gm);
        return false;
    }
    p7_profile_Destroy(gm);
    auto pp = backend.prepare_profile(om, idx, cut, is_tier1);
    if (!pp) {
        p7_oprofile_Destroy(om);
        return false;
    }
    out_om = om;
    out_pp = std::move(pp);
    return true;
}

static uint64_t fnv1a_update(uint64_t h, const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t compute_cache_fingerprint(const std::string& hmm_db_path,
                                          bool is_dir_db,
                                          const TierPlan& plan,
                                          const std::vector<std::pair<std::string, std::string>>& t1_files) {
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_update(h, hmm_db_path.data(), hmm_db_path.size());
    std::vector<std::string> sorted_t1(plan.tier1_hmms.begin(), plan.tier1_hmms.end());
    std::sort(sorted_t1.begin(), sorted_t1.end());
    for (const auto& s : sorted_t1) {
        h = fnv1a_update(h, s.data(), s.size());
        uint8_t sep = 0;
        h = fnv1a_update(h, &sep, 1);
    }
    if (is_dir_db) {
        for (const auto& kv : t1_files) {
            std::error_code ec1, ec2;
            uintmax_t sz = fs::file_size(kv.second, ec1);
            if (ec1) sz = 0;
            auto mtime = fs::last_write_time(kv.second, ec2);
            auto mt = ec2 ? 0 : mtime.time_since_epoch().count();
            h = fnv1a_update(h, &sz, sizeof(sz));
            h = fnv1a_update(h, &mt, sizeof(mt));
        }
    } else {
        std::error_code ec1, ec2;
        uintmax_t sz = fs::file_size(hmm_db_path, ec1);
        if (ec1) sz = 0;
        auto mtime = fs::last_write_time(hmm_db_path, ec2);
        auto mt = ec2 ? 0 : mtime.time_since_epoch().count();
        h = fnv1a_update(h, &sz, sizeof(sz));
        h = fnv1a_update(h, &mt, sizeof(mt));
    }
    return h;
}

struct SeqListGuard {
    std::vector<ESL_SQ*>& seqs;
    ~SeqListGuard() {
        for (auto* sq : seqs) {
            if (sq) esl_sq_Destroy(sq);
        }
    }
};

} // namespace

struct PreparedHmmIndex::Impl {
    ESL_ALPHABET* abc = nullptr;
    std::vector<P7_OPROFILE*> oprofiles;
    std::vector<std::unique_ptr<PreparedProfile>> prepped;
    std::vector<std::string> loaded_names;
    std::unordered_map<std::string, int> name2pi;
    std::unordered_map<std::string, std::string> lazy_t2_paths;
    bool is_dir_db = false;
    size_t num_tier1 = 0;
    size_t num_total = 0;
    size_t max_ws = 64;
    double load_s = 0.0;
    bool from_cache = false;
    TierPlan plan;

    struct TrigDef { int win_bp; int win_genes; std::vector<std::string> def_names; };
    std::vector<TrigDef> trigs;
    std::unordered_map<int, std::vector<int>> anc_to_trigs;

    ~Impl() {
        for (auto* om : oprofiles) if (om) p7_oprofile_Destroy(om);
        if (abc) esl_alphabet_Destroy(abc);
    }

    void clear_loaded_profiles() {
        for (auto* om : oprofiles) if (om) p7_oprofile_Destroy(om);
        oprofiles.clear();
        prepped.clear();
        loaded_names.clear();
        name2pi.clear();
        num_tier1 = 0;
        num_total = 0;
        max_ws = 64;
        from_cache = false;
    }

    void lazy_load_profiles(const std::vector<std::pair<std::string, std::string>>& to_load,
                            const IHmmPrefilterBackend& backend,
                            int threads) {
        if (to_load.empty() || !abc) return;
        threads = std::max(1, threads);
        int base_idx = (int)oprofiles.size();
        int n_add = (int)to_load.size();
        oprofiles.resize(base_idx + n_add, nullptr);
        prepped.resize(base_idx + n_add);
        loaded_names.resize(base_idx + n_add);

        #pragma omp parallel num_threads(threads)
        {
            P7_BG* tbg = p7_bg_Create(abc);
            #pragma omp for schedule(dynamic, 4)
            for (int i = 0; i < n_add; ++i) {
                if (!tbg) continue;
                const auto& [key, path] = to_load[i];
                P7_HMMFILE* hfp = nullptr;
                if (p7_hmmfile_Open(path.c_str(), nullptr, &hfp, nullptr) != eslOK || !hfp) {
                    #pragma omp critical(omnilocus_cerr)
                    std::cerr << "[omnilocus] WARNING: cannot open Tier-2 HMM file (skipping): " << path << "\n";
                    continue;
                }
                P7_HMM* hmm = nullptr;
                ESL_ALPHABET* abc_ptr = abc;
                int st = p7_hmmfile_Read(hfp, &abc_ptr, &hmm);
                if (st == eslOK && hmm && hmm->M > 0) {
                    auto itc = plan.hmm_cutoffs.find(key);
                    double cut = (itc != plan.hmm_cutoffs.end()) ? itc->second : 0.0;
                    P7_OPROFILE* om = nullptr;
                    std::unique_ptr<PreparedProfile> pp;
                    if (build_profile_from_hmm(hmm, tbg, abc, backend, base_idx + i, cut, false, om, pp)) {
                        oprofiles[base_idx + i] = om;
                        prepped[base_idx + i] = std::move(pp);
                        loaded_names[base_idx + i] = key;
                    } else {
                        #pragma omp critical(omnilocus_cerr)
                        std::cerr << "[omnilocus] WARNING: failed to build profile for Tier-2 HMM (skipping): " << path << "\n";
                    }
                    p7_hmm_Destroy(hmm);
                } else {
                    if (hmm) p7_hmm_Destroy(hmm);
                    #pragma omp critical(omnilocus_cerr)
                    std::cerr << "[omnilocus] WARNING: malformed/empty Tier-2 HMM file (skipping): " << path << "\n";
                }
                p7_hmmfile_Close(hfp);
            }
            if (tbg) p7_bg_Destroy(tbg);
        }
        for (int i = 0; i < n_add; ++i) {
            if (oprofiles[base_idx + i] && prepped[base_idx + i]) {
                name2pi[loaded_names[base_idx + i]] = base_idx + i;
                max_ws = std::max(max_ws, prepped[base_idx + i]->workspace_bytes());
            }
        }
    }
};

PreparedHmmIndex::PreparedHmmIndex() = default;
PreparedHmmIndex::~PreparedHmmIndex() = default;
PreparedHmmIndex::PreparedHmmIndex(PreparedHmmIndex&&) noexcept = default;
PreparedHmmIndex& PreparedHmmIndex::operator=(PreparedHmmIndex&&) noexcept = default;
size_t PreparedHmmIndex::num_tier1_hmms() const { return impl_ ? impl_->num_tier1 : 0; }
size_t PreparedHmmIndex::num_total_hmms() const { return impl_ ? impl_->num_total : 0; }
double PreparedHmmIndex::initial_load_s() const { return impl_ ? impl_->load_s : 0.0; }
bool PreparedHmmIndex::loaded_from_cache() const { return impl_ ? impl_->from_cache : false; }

TwoStageHmmScanner::TwoStageHmmScanner(const IHmmPrefilterBackend& backend,
                                       double msv_f1,
                                       const IBatchPrefilterBackend* batch_backend,
                                       BackendConfig backend_cfg)
    : backend_(backend), msv_f1_(msv_f1), batch_backend_(batch_backend), backend_cfg_(backend_cfg) {}

PreparedHmmIndex TwoStageHmmScanner::prepare_index(
    const std::string& hmm_db_path,
    const TierPlan& plan,
    int threads,
    const std::string& cache_dir,
    const std::string& cache_tag) const {
    ensure_flogsum_init();
    threads = std::max(1, threads);

    auto t0 = std::chrono::high_resolution_clock::now();
    PreparedHmmIndex idx;
    idx.impl_ = std::make_unique<PreparedHmmIndex::Impl>();
    auto& d = *idx.impl_;
    d.abc = esl_alphabet_Create(eslAMINO);
    if (!d.abc) {
        std::cerr << "[omnilocus] ERROR: failed to create Easel amino alphabet\n";
        d.load_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
        return idx;
    }
    d.plan = plan;

    std::error_code ec;
    if (hmm_db_path.empty() || !fs::exists(hmm_db_path, ec) || ec) {
        std::cerr << "[omnilocus] ERROR: HMM DB path does not exist or is inaccessible: " << hmm_db_path << "\n";
        d.load_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
        return idx;
    }
    d.is_dir_db = fs::is_directory(hmm_db_path, ec);
    if (ec) {
        std::cerr << "[omnilocus] ERROR: cannot inspect HMM DB path: " << hmm_db_path << " (" << ec.message() << ")\n";
        d.load_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
        return idx;
    }

    std::unordered_set<std::string> needed = plan.tier1_hmms;
    for (const auto& tr : plan.triggers) {
        for (const auto& s : tr.anchor_hmms) needed.insert(s);
        for (const auto& s : tr.deferred_hmms) needed.insert(s);
    }

    // Enumerate directory entries once (needed for both lazy T2 paths and cache fingerprint)
    std::vector<std::pair<std::string, std::string>> t1_files;
    if (d.is_dir_db) {
        fs::directory_iterator dit(hmm_db_path, ec);
        if (ec) {
            std::cerr << "[omnilocus] ERROR: cannot open HMM DB directory: " << hmm_db_path << " (" << ec.message() << ")\n";
            d.load_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
            return idx;
        }
        for (const auto& entry : dit) {
            std::error_code eec;
            if (!entry.is_regular_file(eec) || eec || entry.path().extension() != ".hmm") continue;
            std::string stem = entry.path().stem().string();
            if (!needed.count(stem)) continue;
            if (plan.tier1_hmms.count(stem)) t1_files.push_back({stem, entry.path().string()});
            else d.lazy_t2_paths[stem] = entry.path().string();
        }
        std::sort(t1_files.begin(), t1_files.end());
    }

    // Native HMMER3 binary cache (.olhmm = standard binary HMMER3 stream + sidecar key list)
    std::string cache_hmm_file, cache_keys_file;
    if (!cache_dir.empty()) {
        uint64_t fp_hash = compute_cache_fingerprint(hmm_db_path, d.is_dir_db, plan, t1_files);
        char hex[32];
        std::snprintf(hex, sizeof(hex), "%016llx", (unsigned long long)fp_hash);
        std::string tag = cache_tag.empty() ? "db" : cache_tag;
        cache_hmm_file = cache_dir + "/" + tag + "_" + hex + ".olhmm";
        cache_keys_file = cache_dir + "/" + tag + "_" + hex + ".keys";

        std::error_code ec_h, ec_k;
        bool has_hmm = fs::exists(cache_hmm_file, ec_h) && !ec_h;
        bool has_keys = fs::exists(cache_keys_file, ec_k) && !ec_k;

        if (has_hmm != has_keys) {
            std::cerr << "[omnilocus] WARNING: incomplete binary HMM cache (missing .olhmm or .keys sidecar) at "
                      << cache_hmm_file << "; falling back to ASCII .hmm loading\n";
        } else if (has_hmm && has_keys) {
            std::vector<std::string> keys;
            std::vector<uint8_t> t1flags;
            bool keys_ok = true;
            {
                std::ifstream kfs(cache_keys_file, std::ios::binary);
                if (!kfs.is_open()) {
                    keys_ok = false;
                } else {
                    std::string line;
                    while (std::getline(kfs, line)) {
                        if (!line.empty() && line.back() == '\r') line.pop_back();
                        if (line.empty()) continue;
                        if (line.size() < 3 || (line[0] != '0' && line[0] != '1') || line[1] != '\t') {
                            keys_ok = false;
                            break;
                        }
                        t1flags.push_back(line[0] == '1' ? 1 : 0);
                        keys.emplace_back(line.substr(2));
                    }
                    if (kfs.bad()) keys_ok = false;
                }
            }

            std::vector<P7_HMM*> hmms;
            bool stream_ok = false;
            if (keys_ok && !keys.empty()) {
                P7_HMMFILE* hfp = nullptr;
                if (p7_hmmfile_Open(cache_hmm_file.c_str(), nullptr, &hfp, nullptr) == eslOK && hfp) {
                    int st = eslFAIL;
                    P7_HMM* hmm = nullptr;
                    ESL_ALPHABET* abc_ptr = d.abc;
                    while ((st = p7_hmmfile_Read(hfp, &abc_ptr, &hmm)) == eslOK) {
                        if (!hmm || hmm->M <= 0) {
                            if (hmm) p7_hmm_Destroy(hmm);
                            hmm = nullptr;
                            st = eslEFORMAT;
                            break;
                        }
                        hmms.push_back(hmm);
                        hmm = nullptr;
                    }
                    if (hmm) p7_hmm_Destroy(hmm);
                    p7_hmmfile_Close(hfp);
                    stream_ok = (st == eslEOF);
                }
            }

            if (keys_ok && stream_ok && !hmms.empty() && hmms.size() == keys.size()) {
                const int nprof = (int)hmms.size();
                d.oprofiles.resize(nprof, nullptr);
                d.prepped.resize(nprof);
                d.loaded_names = std::move(keys);
                std::atomic<bool> build_ok{true};

                #pragma omp parallel num_threads(threads)
                {
                    P7_BG* tbg = p7_bg_Create(d.abc);
                    if (!tbg) build_ok.store(false);
                    #pragma omp for schedule(dynamic, 8)
                    for (int i = 0; i < nprof; ++i) {
                        auto itc = plan.hmm_cutoffs.find(d.loaded_names[i]);
                        double cut = (itc != plan.hmm_cutoffs.end()) ? itc->second : 0.0;
                        P7_OPROFILE* om = nullptr;
                        std::unique_ptr<PreparedProfile> pp;
                        if (tbg && build_profile_from_hmm(hmms[i], tbg, d.abc, backend_, i, cut, t1flags[i] != 0, om, pp)) {
                            d.oprofiles[i] = om;
                            d.prepped[i] = std::move(pp);
                        } else {
                            build_ok.store(false);
                        }
                        p7_hmm_Destroy(hmms[i]);
                        hmms[i] = nullptr;
                    }
                    if (tbg) p7_bg_Destroy(tbg);
                }

                if (build_ok.load()) {
                    for (int i = 0; i < nprof; ++i) {
                        d.name2pi[d.loaded_names[i]] = i;
                        if (t1flags[i]) d.num_tier1++;
                    }
                    d.num_total = d.is_dir_db ? (d.num_tier1 + d.lazy_t2_paths.size()) : d.oprofiles.size();
                    d.from_cache = true;
                } else {
                    std::cerr << "[omnilocus] WARNING: failed to prepare profiles from binary HMM cache "
                              << cache_hmm_file << "; falling back to ASCII .hmm loading\n";
                    d.clear_loaded_profiles();
                }
            } else {
                std::cerr << "[omnilocus] WARNING: corrupted/truncated/mismatched binary HMM cache "
                          << cache_hmm_file << " (keys_ok=" << (keys_ok ? 1 : 0)
                          << ", keys=" << keys.size() << ", stream_ok=" << (stream_ok ? 1 : 0)
                          << ", hmms=" << hmms.size() << "); falling back to ASCII .hmm loading\n";
                for (auto* h : hmms) if (h) p7_hmm_Destroy(h);
            }
        }
    }

    if (!d.from_cache) {
        std::vector<P7_HMM*> cache_hmms;
        std::vector<std::string> cache_keys;
        std::vector<uint8_t> cache_t1;
        const bool want_cache_write = !cache_hmm_file.empty();

        if (d.is_dir_db) {
            const int n_t1 = (int)t1_files.size();
            d.oprofiles.resize(n_t1, nullptr);
            d.prepped.resize(n_t1);
            d.loaded_names.resize(n_t1);
            if (want_cache_write) cache_hmms.resize(n_t1, nullptr);

            #pragma omp parallel num_threads(threads)
            {
                P7_BG* tbg = p7_bg_Create(d.abc);
                #pragma omp for schedule(dynamic, 8)
                for (int i = 0; i < n_t1; ++i) {
                    if (!tbg) continue;
                    const auto& [key, path] = t1_files[i];
                    P7_HMMFILE* hfp = nullptr;
                    if (p7_hmmfile_Open(path.c_str(), nullptr, &hfp, nullptr) != eslOK || !hfp) {
                        #pragma omp critical(omnilocus_cerr)
                        std::cerr << "[omnilocus] WARNING: cannot open HMM file (skipping): " << path << "\n";
                        continue;
                    }
                    P7_HMM* hmm = nullptr;
                    ESL_ALPHABET* abc_ptr = d.abc;
                    int st = p7_hmmfile_Read(hfp, &abc_ptr, &hmm);
                    if (st == eslOK && hmm && hmm->M > 0) {
                        auto itc = plan.hmm_cutoffs.find(key);
                        double cut = (itc != plan.hmm_cutoffs.end()) ? itc->second : 0.0;
                        P7_OPROFILE* om = nullptr;
                        std::unique_ptr<PreparedProfile> pp;
                        if (build_profile_from_hmm(hmm, tbg, d.abc, backend_, i, cut, true, om, pp)) {
                            d.oprofiles[i] = om;
                            d.prepped[i] = std::move(pp);
                            d.loaded_names[i] = key;
                            if (want_cache_write) cache_hmms[i] = hmm;
                            else p7_hmm_Destroy(hmm);
                        } else {
                            #pragma omp critical(omnilocus_cerr)
                            std::cerr << "[omnilocus] WARNING: failed to build profile for HMM (skipping): " << path << "\n";
                            p7_hmm_Destroy(hmm);
                        }
                    } else {
                        if (hmm) p7_hmm_Destroy(hmm);
                        #pragma omp critical(omnilocus_cerr)
                        std::cerr << "[omnilocus] WARNING: malformed/empty HMM file (skipping): " << path << "\n";
                    }
                    p7_hmmfile_Close(hfp);
                }
                if (tbg) p7_bg_Destroy(tbg);
            }
            for (int i = 0; i < n_t1; ++i) {
                if (d.oprofiles[i] && d.prepped[i]) {
                    d.name2pi[d.loaded_names[i]] = i;
                    d.num_tier1++;
                    if (want_cache_write && cache_hmms[i]) {
                        cache_keys.push_back(d.loaded_names[i]);
                        cache_t1.push_back(1);
                    }
                }
            }
            d.num_total = d.num_tier1 + d.lazy_t2_paths.size();
        } else {
            P7_BG* bg_proto = p7_bg_Create(d.abc);
            P7_HMMFILE* hfp = nullptr;
            if (!bg_proto || p7_hmmfile_Open(hmm_db_path.c_str(), nullptr, &hfp, nullptr) != eslOK || !hfp) {
                std::cerr << "[omnilocus] ERROR: cannot open HMM DB: " << hmm_db_path << "\n";
                if (hfp) p7_hmmfile_Close(hfp);
                if (bg_proto) p7_bg_Destroy(bg_proto);
                d.load_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
                return idx;
            }
            P7_HMM* hmm = nullptr;
            ESL_ALPHABET* abc_ptr = d.abc;
            int st = eslEOF;
            while ((st = p7_hmmfile_Read(hfp, &abc_ptr, &hmm)) == eslOK) {
                if (!hmm || !hmm->name || hmm->M <= 0) {
                    if (hmm) p7_hmm_Destroy(hmm);
                    hmm = nullptr;
                    std::cerr << "[omnilocus] WARNING: skipping invalid HMM record in " << hmm_db_path << "\n";
                    continue;
                }
                if (needed.count(hmm->name) && !d.name2pi.count(hmm->name)) {
                    int pi = (int)d.oprofiles.size();
                    auto itc = plan.hmm_cutoffs.find(hmm->name);
                    double cut = (itc != plan.hmm_cutoffs.end()) ? itc->second : 0.0;
                    bool is_t1 = plan.tier1_hmms.count(hmm->name) > 0;
                    P7_OPROFILE* om = nullptr;
                    std::unique_ptr<PreparedProfile> pp;
                    if (build_profile_from_hmm(hmm, bg_proto, d.abc, backend_, pi, cut, is_t1, om, pp)) {
                        d.name2pi[hmm->name] = pi;
                        d.oprofiles.push_back(om);
                        d.prepped.push_back(std::move(pp));
                        d.loaded_names.push_back(hmm->name);
                        if (is_t1) d.num_tier1++;
                        if (want_cache_write) {
                            cache_hmms.push_back(hmm);
                            cache_keys.push_back(hmm->name);
                            cache_t1.push_back(is_t1 ? 1 : 0);
                        } else {
                            p7_hmm_Destroy(hmm);
                        }
                    } else {
                        std::cerr << "[omnilocus] WARNING: failed to build profile for HMM '" << hmm->name
                                  << "' in " << hmm_db_path << "\n";
                        p7_hmm_Destroy(hmm);
                    }
                } else {
                    p7_hmm_Destroy(hmm);
                }
                hmm = nullptr;
            }
            if (hmm) p7_hmm_Destroy(hmm);
            if (st != eslEOF) {
                std::cerr << "[omnilocus] WARNING: malformed/truncated HMM record encountered while reading "
                          << hmm_db_path << " (status=" << st << "); loaded " << d.oprofiles.size() << " profiles\n";
            }
            p7_hmmfile_Close(hfp);
            p7_bg_Destroy(bg_proto);
            d.num_total = d.oprofiles.size();
        }

        // Write native HMMER3 binary cache atomically (100% bit-exact by construction!)
        if (want_cache_write && !cache_keys.empty()) {
            std::error_code cec;
            fs::create_directories(cache_dir, cec);
            std::error_code dec;
            bool dir_ready = (!cec) && fs::is_directory(cache_dir, dec) && !dec;
            std::string tmp_hmm = cache_hmm_file + ".tmp";
            std::string tmp_keys = cache_keys_file + ".tmp";
            FILE* hfp = dir_ready ? std::fopen(tmp_hmm.c_str(), "wb") : nullptr;
            FILE* kfp = dir_ready ? std::fopen(tmp_keys.c_str(), "wb") : nullptr;
            bool ok = (dir_ready && hfp != nullptr && kfp != nullptr);
            size_t ki = 0;
            for (size_t i = 0; i < cache_hmms.size(); ++i) {
                if (!cache_hmms[i]) continue;
                if (ok && p7_hmmfile_WriteBinary(hfp, -1, cache_hmms[i]) != eslOK) ok = false;
                if (ok && ki < cache_keys.size()) {
                    if (std::fprintf(kfp, "%d\t%s\n", (int)cache_t1[ki], cache_keys[ki].c_str()) < 0) ok = false;
                }
                ki++;
                p7_hmm_Destroy(cache_hmms[i]);
                cache_hmms[i] = nullptr;
            }
            if (hfp && std::fclose(hfp) != 0) ok = false;
            if (kfp && std::fclose(kfp) != 0) ok = false;
            if (ok) {
                std::error_code rec1, rec2;
                fs::rename(tmp_hmm, cache_hmm_file, rec1);
                fs::rename(tmp_keys, cache_keys_file, rec2);
                if (rec1 || rec2) {
                    ok = false;
                    std::cerr << "[omnilocus] WARNING: failed to finalize binary HMM cache in "
                              << cache_dir << "; continuing without cache\n";
                    std::error_code rme;
                    fs::remove(tmp_hmm, rme);
                    fs::remove(tmp_keys, rme);
                }
            } else {
                std::cerr << "[omnilocus] WARNING: cannot write binary HMM cache to "
                          << cache_dir << "; continuing without cache\n";
                std::error_code rme;
                fs::remove(tmp_hmm, rme);
                fs::remove(tmp_keys, rme);
            }
        } else {
            for (auto* h : cache_hmms) if (h) p7_hmm_Destroy(h);
        }
    }

    for (const auto& p : d.prepped) if (p) d.max_ws = std::max(d.max_ws, p->workspace_bytes());

    for (const auto& tr : plan.triggers) {
        std::vector<int> anc_pis;
        for (const auto& s : tr.anchor_hmms) if (d.name2pi.count(s)) anc_pis.push_back(d.name2pi[s]);
        if (!anc_pis.empty() && !tr.deferred_hmms.empty()) {
            int tidx = (int)d.trigs.size();
            for (int ap : anc_pis) d.anc_to_trigs[ap].push_back(tidx);
            d.trigs.push_back({tr.win_bp, tr.win_genes, tr.deferred_hmms});
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    d.load_s = std::chrono::duration<double>(t1 - t0).count();
    return idx;
}

std::vector<std::vector<ProfileHit>> TwoStageHmmScanner::scan_with_index(
    PreparedHmmIndex& index,
    const std::vector<ContigSeq>& contigs,
    const std::vector<std::vector<CDSInfo>>& per_contig_cds,
    int threads,
    ScanStats& out_stats) const {
    ensure_flogsum_init();
    threads = std::max(1, threads);
    out_stats = ScanStats();
    std::vector<std::vector<ProfileHit>> hits_by_contig(contigs.size());
    if (!index.impl_ || !index.impl_->abc) return hits_by_contig;

    auto& d = *index.impl_;
    out_stats.num_tier1_hmms = d.num_tier1;
    out_stats.num_loaded_hmms = d.num_total;

    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<ESL_SQ*> seqs;
    SeqListGuard seq_guard{seqs};
    struct FlatCDS { int ci; int local_idx; int start; int end; };
    std::vector<FlatCDS> flat_cds;
    std::vector<std::vector<int>> contig_to_flat(contigs.size());

    const uint8_t unk_sym = (uint8_t)std::clamp((int)esl_abc_XGetUnknown(d.abc), 0, d.abc->Kp - 1);
    const int n_contigs = (int)std::min(contigs.size(), per_contig_cds.size());

    for (int ci = 0; ci < n_contigs; ++ci) {
        for (int li = 0; li < (int)per_contig_cds[ci].size(); ++li) {
            const auto& c = per_contig_cds[ci][li];
            int fi = (int)seqs.size();
            ESL_SQ* sq = esl_sq_CreateDigital(d.abc);
            if (!sq) {
                std::cerr << "[omnilocus] ERROR: esl_sq_CreateDigital failed for CDS " << c.id << "\n";
                continue;
            }
            esl_sq_SetName(sq, c.id.c_str());
            const size_t tlen = c.translation.size();
            if (esl_sq_GrowTo(sq, (int64_t)tlen) != eslOK) {
                std::cerr << "[omnilocus] ERROR: esl_sq_GrowTo(" << tlen << ") failed for CDS " << c.id << "\n";
                esl_sq_Destroy(sq);
                continue;
            }
            sq->dsq[0] = eslDSQ_SENTINEL;
            for (size_t k = 0; k < tlen; ++k) {
                unsigned char ch = static_cast<unsigned char>(c.translation[k]);
                uint8_t sym = (ch < 128) ? d.abc->inmap[ch] : eslDSQ_ILLEGAL;
                sq->dsq[k + 1] = (sym < d.abc->Kp) ? sym : unk_sym;
            }
            sq->dsq[tlen + 1] = eslDSQ_SENTINEL;
            sq->n = (int64_t)tlen;
            seqs.push_back(sq);
            flat_cds.push_back({ci, li, c.start, c.end});
            contig_to_flat[ci].push_back(fi);
        }
    }
    const int N_seqs = (int)seqs.size();
    out_stats.total_cds = (uint64_t)N_seqs;
    if (N_seqs == 0) return hits_by_contig;

    auto t1 = std::chrono::high_resolution_clock::now();

    const HmmThresholdConfig& tcfg = d.plan.thresholds;
    // Lossless E-value tightening: keep 10x safety margin above i_evalue_sel so reporting/traceback
    // skips clearly non-passing domains (E in (0.01, 10.0]) while remaining 100% exact.
    const double eff_evalue = (tcfg.i_evalue_sel > 0.0)
        ? std::min(tcfg.evalue_search, tcfg.i_evalue_sel * 10.0)
        : tcfg.evalue_search;
    auto configure_pipeline_for_profile = [&](P7_PIPELINE* pli, P7_OPROFILE* om, const PreparedProfile& mp) {
        if (tcfg.use_cut_ga) {
            if (om->cutoff[p7_GA1] != p7_CUTOFF_UNSET && om->cutoff[p7_GA2] != p7_CUTOFF_UNSET) {
                pli->by_E = FALSE;
                pli->dom_by_E = FALSE;
                pli->T = om->cutoff[p7_GA1];
                pli->domT = om->cutoff[p7_GA2];
                pli->incT = om->cutoff[p7_GA1];
                pli->incdomT = om->cutoff[p7_GA2];
            } else {
                pli->by_E = TRUE;
                pli->dom_by_E = TRUE;
                pli->E = eff_evalue;
                pli->domE = eff_evalue;
                pli->incE = eff_evalue;
                pli->incdomE = eff_evalue;
            }
        } else if (tcfg.i_evalue_sel > 0.0) {
            pli->by_E = TRUE;
            pli->dom_by_E = TRUE;
            pli->E = eff_evalue;
            pli->domE = eff_evalue;
            pli->incE = eff_evalue;
            pli->incdomE = eff_evalue;
        } else {
            double cut = std::max(0.0, mp.bit_cutoff - 1.0);
            pli->by_E = FALSE;
            pli->dom_by_E = FALSE;
            pli->T = cut;
            pli->domT = cut;
        }
    };

    auto domain_passes = [&](P7_PIPELINE* pli, P7_OPROFILE* om, const PreparedProfile& mp, P7_DOMAIN* dom, double& out_ievalue) -> bool {
        out_ievalue = std::exp(dom->lnP) * pli->Z;
        if (!std::isfinite(out_ievalue)) out_ievalue = 0.0;
        if (tcfg.use_cut_ga || tcfg.i_evalue_sel > 0.0) {
            if (tcfg.i_evalue_sel > 0.0 && out_ievalue > tcfg.i_evalue_sel) return false;
            if (tcfg.min_profile_cov > 0.0) {
                if (!dom->ad || om->M <= 0) return false;
                double cov = (double)(dom->ad->hmmto - dom->ad->hmmfrom + 1) / (double)om->M;
                if (cov < tcfg.min_profile_cov) return false;
            }
            return true;
        }
        return dom->bitscore >= mp.bit_cutoff - 0.05;
    };

    // STAGE 1: Tier-1 Scan (GPU batch MSV prefilter when active, otherwise 2D LPT CPU SIMD)
    struct RawHit { int pi; int fi; ProfileHit ph; };
    std::vector<std::vector<RawHit>> t1_hits(threads);

    bool used_gpu_t1 = false;
    if (batch_backend_ && batch_backend_->is_gpu() && d.num_tier1 > 0) {
        std::vector<int> t1_pis;
        std::vector<const P7_OPROFILE*> t1_ops;
        std::vector<const PreparedProfile*> t1_preps;
        t1_pis.reserve(d.num_tier1);
        t1_ops.reserve(d.num_tier1);
        t1_preps.reserve(d.num_tier1);
        for (int pi = 0; pi < (int)d.oprofiles.size(); ++pi) {
            if (!d.oprofiles[pi] || !d.prepped[pi] || !d.prepped[pi]->is_tier1) continue;
            t1_pis.push_back(pi);
            t1_ops.push_back(d.oprofiles[pi]);
            t1_preps.push_back(d.prepped[pi].get());
        }
        std::vector<const ESL_DSQ*> dsqs(N_seqs, nullptr);
        std::vector<int> seq_lens(N_seqs, 0);
        for (int si = 0; si < N_seqs; ++si) {
            if (seqs[si] && seqs[si]->n > 0) {
                dsqs[si] = seqs[si]->dsq;
                seq_lens[si] = (int)seqs[si]->n;
            }
        }
        std::vector<BatchCandidatePair> gpu_cands;
        std::string gpu_err;
        BackendConfig run_bcfg = backend_cfg_;
        run_bcfg.msv_f1 = msv_f1_;
        if (batch_backend_->filter_batch(t1_ops, t1_preps, dsqs, seq_lens, run_bcfg, gpu_cands, gpu_err)) {
            used_gpu_t1 = true;
            std::vector<std::vector<int>> cands_by_t1(t1_pis.size());
            for (const auto& cp : gpu_cands) {
                if (cp.profile_idx >= 0 && cp.profile_idx < (int)t1_pis.size() &&
                    cp.seq_idx >= 0 && cp.seq_idx < N_seqs) {
                    cands_by_t1[cp.profile_idx].push_back(cp.seq_idx);
                }
            }
            std::vector<int> active_t1;
            active_t1.reserve(t1_pis.size());
            for (int k = 0; k < (int)t1_pis.size(); ++k) {
                if (!cands_by_t1[k].empty()) {
                    std::sort(cands_by_t1[k].begin(), cands_by_t1[k].end());
                    active_t1.push_back(k);
                }
            }
            if (!active_t1.empty()) {
                #pragma omp parallel num_threads(threads)
                {
                    int tid = omp_get_thread_num();
                    P7_BG* bg = p7_bg_Create(d.abc);
                    P7_PIPELINE* pli = p7_pipeline_Create(nullptr, 400, 400, FALSE, p7_SEARCH_SEQS);
                    bool thread_ok = (bg != nullptr && pli != nullptr);
                    if (thread_ok) {
                        pli->Z = (double)N_seqs;
                        pli->Z_setby = p7_ZSETBY_OPTION;
                    }
                    #pragma omp for schedule(dynamic, 1)
                    for (int ai = 0; ai < (int)active_t1.size(); ++ai) {
                        if (!thread_ok) continue;
                        int k = active_t1[ai];
                        int pi = t1_pis[k];
                        P7_OPROFILE* om = p7_oprofile_Clone(d.oprofiles[pi]);
                        if (!om) continue;
                        const PreparedProfile& mp = *d.prepped[pi];
                        configure_pipeline_for_profile(pli, om, mp);
                        P7_TOPHITS* th = p7_tophits_Create();
                        if (!th) { p7_oprofile_Destroy(om); continue; }
                        p7_pli_NewModel(pli, om, bg);
                        const auto& slist = cands_by_t1[k];
                        for (int si : slist) {
                            ESL_SQ* sq = seqs[si];
                            if (!sq || sq->n <= 0) continue;
                            p7_bg_SetLength(bg, sq->n);
                            p7_oprofile_ReconfigLength(om, sq->n);
                            p7_Pipeline(pli, om, bg, sq, nullptr, th);
                            p7_pipeline_Reuse(pli);
                        }
                        p7_tophits_SortBySortkey(th);
                        p7_tophits_Threshold(th, pli);
                        for (uint64_t h = 0; h < th->N; ++h) {
                            P7_HIT* hit = th->hit[h];
                            if (!hit || !(hit->flags & p7_IS_REPORTED)) continue;
                            int found_si = -1;
                            for (int si : slist) {
                                if (seqs[si] && std::strcmp(seqs[si]->name, hit->name) == 0) { found_si = si; break; }
                            }
                            if (found_si < 0) continue;
                            for (int d_i = 0; d_i < hit->ndom; ++d_i) {
                                P7_DOMAIN* dom = &hit->dcl[d_i];
                                if (!dom->is_reported || !dom->ad) continue;
                                double ieval = 0.0;
                                if (domain_passes(pli, om, mp, dom, ieval)) {
                                    ProfileHit ph{d.loaded_names[pi], hit->name, dom->bitscore, ieval,
                                                  (int)dom->ad->hmmfrom - 1, (int)dom->ad->hmmto,
                                                  (int)dom->ad->sqfrom - 1, (int)dom->ad->sqto, false};
                                    if (tid >= 0 && tid < (int)t1_hits.size()) {
                                        t1_hits[tid].push_back({pi, found_si, std::move(ph)});
                                    }
                                }
                            }
                        }
                        p7_tophits_Destroy(th);
                        p7_oprofile_Destroy(om);
                    }
                    if (pli) p7_pipeline_Destroy(pli);
                    if (bg) p7_bg_Destroy(bg);
                }
            }
        } else {
            std::cerr << "[omnilocus] WARNING: GPU Tier-1 prefilter failed (" << gpu_err
                      << "); falling back to CPU SIMD for this genome.\n";
        }
    }

    if (!used_gpu_t1) {
    struct Task { int pi; int s_begin; int s_end; int64_t weight; };
    std::vector<Task> t1_tasks;
    bool split_chunks = (d.num_tier1 < (size_t)threads * 8);
    for (int pi = 0; pi < (int)d.oprofiles.size(); ++pi) {
        if (!d.oprofiles[pi] || !d.prepped[pi] || !d.prepped[pi]->is_tier1) continue;
        int M = d.oprofiles[pi]->M;
        int chunk = split_chunks ? ((M >= 600) ? 256 : 1024) : N_seqs;
        for (int s = 0; s < N_seqs; s += chunk) {
            int e = std::min(s + chunk, N_seqs);
            t1_tasks.push_back({pi, s, e, (int64_t)M * (e - s)});
        }
    }
    std::sort(t1_tasks.begin(), t1_tasks.end(), [](const Task& a, const Task& b){ return a.weight > b.weight; });

    if (!t1_tasks.empty()) {
        #pragma omp parallel num_threads(threads)
        {
            int tid = omp_get_thread_num();
            P7_BG* bg = p7_bg_Create(d.abc);
            P7_PIPELINE* pli = p7_pipeline_Create(nullptr, 400, 400, FALSE, p7_SEARCH_SEQS);
            void* ws = nullptr;
            bool thread_ok = (bg != nullptr && pli != nullptr &&
                              posix_memalign(&ws, 64, d.max_ws + 64) == 0 && ws != nullptr);
            if (!thread_ok) {
                #pragma omp critical(omnilocus_cerr)
                std::cerr << "[omnilocus] ERROR: failed to allocate Tier-1 worker resources on thread " << tid << "\n";
            } else {
                pli->Z = (double)N_seqs;
                pli->Z_setby = p7_ZSETBY_OPTION;
            }

            #pragma omp for schedule(dynamic, 1)
            for (int ti = 0; ti < (int)t1_tasks.size(); ++ti) {
                if (!thread_ok) continue;
                const Task& tk = t1_tasks[ti];
                P7_OPROFILE* om = p7_oprofile_Clone(d.oprofiles[tk.pi]);
                if (!om) continue;
                const PreparedProfile& mp = *d.prepped[tk.pi];
                configure_pipeline_for_profile(pli, om, mp);

                P7_TOPHITS* th = p7_tophits_Create();
                if (!th) {
                    p7_oprofile_Destroy(om);
                    continue;
                }
                p7_pli_NewModel(pli, om, bg);

                for (int si = tk.s_begin; si < tk.s_end; ++si) {
                    ESL_SQ* sq = seqs[si];
                    if (!sq || sq->n <= 0) continue;
                    bool passed = false;
                    backend_.score_and_filter(mp, sq->dsq, (int)sq->n, msv_f1_, ws, passed);
                    if (!passed) continue;
                    p7_bg_SetLength(bg, sq->n);
                    p7_oprofile_ReconfigLength(om, sq->n);
                    p7_Pipeline(pli, om, bg, sq, nullptr, th);
                    p7_pipeline_Reuse(pli);
                }

                p7_tophits_SortBySortkey(th);
                p7_tophits_Threshold(th, pli);
                for (uint64_t h = 0; h < th->N; ++h) {
                    P7_HIT* hit = th->hit[h];
                    if (!hit || !(hit->flags & p7_IS_REPORTED)) continue;
                    int found_si = -1;
                    for (int si = tk.s_begin; si < tk.s_end; ++si) {
                        if (seqs[si] && std::strcmp(seqs[si]->name, hit->name) == 0) { found_si = si; break; }
                    }
                    if (found_si < 0) continue;
                    for (int d_i = 0; d_i < hit->ndom; ++d_i) {
                        P7_DOMAIN* dom = &hit->dcl[d_i];
                        if (!dom->is_reported || !dom->ad) continue;
                        double ieval = 0.0;
                        if (domain_passes(pli, om, mp, dom, ieval)) {
                            ProfileHit ph{d.loaded_names[tk.pi], hit->name, dom->bitscore, ieval,
                                          (int)dom->ad->hmmfrom - 1, (int)dom->ad->hmmto,
                                          (int)dom->ad->sqfrom - 1, (int)dom->ad->sqto, false};
                            if (tid >= 0 && tid < (int)t1_hits.size()) {
                                t1_hits[tid].push_back({tk.pi, found_si, std::move(ph)});
                            }
                        }
                    }
                }
                p7_tophits_Destroy(th);
                p7_oprofile_Destroy(om);
            }
            if (ws) free(ws);
            if (pli) p7_pipeline_Destroy(pli);
            if (bg) p7_bg_Destroy(bg);
        }
    }
    }
    auto t2 = std::chrono::high_resolution_clock::now();

    // STAGE 2: Tier-2 Neighbourhood-Restricted Scan (lazy-loads and caches newly triggered Tier-2 HMMs)
    std::unordered_map<std::string, std::vector<int>> t2_cands_by_name;
    for (const auto& vec : t1_hits) {
        for (const auto& rh : vec) {
            const auto& fc = flat_cds[rh.fi];
            hits_by_contig[fc.ci].push_back(rh.ph);
            auto it = d.anc_to_trigs.find(rh.pi);
            if (it == d.anc_to_trigs.end()) continue;
            const auto& c_flat = contig_to_flat[fc.ci];
            int n_ctg_genes = (int)c_flat.size();
            int ctg_len = (int)contigs[fc.ci].seq.size();
            bool circ = contigs[fc.ci].is_circular;
            for (int tidx : it->second) {
                const auto& tr = d.trigs[tidx];
                if (tr.win_genes >= 0) {
                    if (tr.win_genes >= n_ctg_genes) {
                        for (int cfi : c_flat) {
                            for (const auto& dn : tr.def_names) t2_cands_by_name[dn].push_back(cfi);
                        }
                    } else {
                        int lo = fc.local_idx - tr.win_genes - 1;
                        int hi = fc.local_idx + tr.win_genes + 1;
                        if (!circ) {
                            lo = std::max(0, lo);
                            hi = std::min(n_ctg_genes - 1, hi);
                            for (int li = lo; li <= hi; ++li) {
                                int cfi = c_flat[li];
                                for (const auto& dn : tr.def_names) t2_cands_by_name[dn].push_back(cfi);
                            }
                        } else {
                            for (int off = -(tr.win_genes + 1); off <= (tr.win_genes + 1); ++off) {
                                int li = ((fc.local_idx + off) % n_ctg_genes + n_ctg_genes) % n_ctg_genes;
                                int cfi = c_flat[li];
                                for (const auto& dn : tr.def_names) t2_cands_by_name[dn].push_back(cfi);
                            }
                        }
                    }
                } else if (tr.win_bp == 0) {
                    for (const auto& dn : tr.def_names) t2_cands_by_name[dn].push_back(rh.fi);
                } else {
                    for (int cfi : c_flat) {
                        const auto& fc2 = flat_cds[cfi];
                        if (interval_distance(fc.start, fc.end, fc2.start, fc2.end, ctg_len, circ) <= tr.win_bp) {
                            for (const auto& dn : tr.def_names) t2_cands_by_name[dn].push_back(cfi);
                        }
                    }
                }
            }
        }
    }

    if (d.is_dir_db && !t2_cands_by_name.empty()) {
        std::vector<std::pair<std::string, std::string>> to_load;
        for (const auto& kv : t2_cands_by_name) {
            if (!d.name2pi.count(kv.first)) {
                auto itp = d.lazy_t2_paths.find(kv.first);
                if (itp != d.lazy_t2_paths.end()) to_load.push_back({kv.first, itp->second});
            }
        }
        d.lazy_load_profiles(to_load, backend_, threads);
    }

    struct T2Task { int pi; std::vector<int> fis; };
    auto run_t2_tasks = [&](const std::vector<T2Task>& tasks, std::vector<std::vector<RawHit>>& out_hits) {
        if (tasks.empty()) return;
        #pragma omp parallel num_threads(threads)
        {
            int tid = omp_get_thread_num();
            P7_BG* bg = p7_bg_Create(d.abc);
            P7_PIPELINE* pli = p7_pipeline_Create(nullptr, 400, 400, FALSE, p7_SEARCH_SEQS);
            void* ws = nullptr;
            bool thread_ok = (bg != nullptr && pli != nullptr &&
                              posix_memalign(&ws, 64, d.max_ws + 64) == 0 && ws != nullptr);
            if (!thread_ok) {
                #pragma omp critical(omnilocus_cerr)
                std::cerr << "[omnilocus] ERROR: failed to allocate Tier-2 worker resources on thread " << tid << "\n";
            } else {
                pli->Z = (double)N_seqs;
                pli->Z_setby = p7_ZSETBY_OPTION;
            }

            #pragma omp for schedule(dynamic, 1)
            for (int ti = 0; ti < (int)tasks.size(); ++ti) {
                if (!thread_ok) continue;
                const auto& tk = tasks[ti];
                if (!d.oprofiles[tk.pi] || !d.prepped[tk.pi]) continue;
                P7_OPROFILE* om = p7_oprofile_Clone(d.oprofiles[tk.pi]);
                if (!om) continue;
                const PreparedProfile& mp = *d.prepped[tk.pi];
                configure_pipeline_for_profile(pli, om, mp);

                P7_TOPHITS* th = p7_tophits_Create();
                if (!th) {
                    p7_oprofile_Destroy(om);
                    continue;
                }
                p7_pli_NewModel(pli, om, bg);

                for (int fi : tk.fis) {
                    ESL_SQ* sq = seqs[fi];
                    if (!sq || sq->n <= 0) continue;
                    bool passed = false;
                    backend_.score_and_filter(mp, sq->dsq, (int)sq->n, msv_f1_, ws, passed);
                    if (!passed) continue;
                    p7_bg_SetLength(bg, sq->n);
                    p7_oprofile_ReconfigLength(om, sq->n);
                    p7_Pipeline(pli, om, bg, sq, nullptr, th);
                    p7_pipeline_Reuse(pli);
                }

                p7_tophits_SortBySortkey(th);
                p7_tophits_Threshold(th, pli);
                for (uint64_t h = 0; h < th->N; ++h) {
                    P7_HIT* hit = th->hit[h];
                    if (!hit || !(hit->flags & p7_IS_REPORTED)) continue;
                    int found_fi = -1;
                    for (int fi : tk.fis) {
                        if (seqs[fi] && std::strcmp(seqs[fi]->name, hit->name) == 0) { found_fi = fi; break; }
                    }
                    if (found_fi < 0) continue;
                    for (int d_i = 0; d_i < hit->ndom; ++d_i) {
                        P7_DOMAIN* dom = &hit->dcl[d_i];
                        if (!dom->is_reported || !dom->ad) continue;
                        double ieval = 0.0;
                        if (domain_passes(pli, om, mp, dom, ieval)) {
                            ProfileHit ph{d.loaded_names[tk.pi], hit->name, dom->bitscore, ieval,
                                          (int)dom->ad->hmmfrom - 1, (int)dom->ad->hmmto,
                                          (int)dom->ad->sqfrom - 1, (int)dom->ad->sqto, false};
                            if (tid >= 0 && tid < (int)out_hits.size()) {
                                out_hits[tid].push_back({tk.pi, found_fi, std::move(ph)});
                            }
                        }
                    }
                }
                p7_tophits_Destroy(th);
                p7_oprofile_Destroy(om);
            }
            if (ws) free(ws);
            if (pli) p7_pipeline_Destroy(pli);
            if (bg) p7_bg_Destroy(bg);
        }
    };

    std::vector<T2Task> t2_tasks;
    for (auto& kv : t2_cands_by_name) {
        auto itpi = d.name2pi.find(kv.first);
        if (itpi == d.name2pi.end()) continue;
        int pi = itpi->second;
        if (!d.oprofiles[pi] || !d.prepped[pi]) continue;
        auto& v = kv.second;
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        out_stats.tier2_pairs += v.size();
        int chunk = (d.oprofiles[pi]->M >= 1000) ? 16 : 64;
        for (size_t off = 0; off < v.size(); off += chunk) {
            size_t end = std::min(off + chunk, v.size());
            t2_tasks.push_back({pi, std::vector<int>(v.begin() + off, v.begin() + end)});
        }
    }
    std::sort(t2_tasks.begin(), t2_tasks.end(), [&](const T2Task& a, const T2Task& b){
        return (uint64_t)d.oprofiles[a.pi]->M * a.fis.size() > (uint64_t)d.oprofiles[b.pi]->M * b.fis.size();
    });

    std::vector<std::vector<RawHit>> t2_hits(threads);
    run_t2_tasks(t2_tasks, t2_hits);
    for (const auto& vec : t2_hits) {
        for (const auto& rh : vec) hits_by_contig[flat_cds[rh.fi].ci].push_back(rh.ph);
    }

    // STAGE 2b: Best-hit competition guard on Stage-2 hit CDSs (for MacSyFinder/DefenseFinder)
    if (tcfg.use_cut_ga || tcfg.i_evalue_sel > 0.0) {
        std::unordered_set<int> t2_hit_fis;
        for (const auto& vec : t2_hits) {
            for (const auto& rh : vec) t2_hit_fis.insert(rh.fi);
        }
        if (!t2_hit_fis.empty()) {
            std::unordered_set<std::string> all_t2_names;
            for (const auto& tr : d.plan.triggers) {
                for (const auto& dn : tr.deferred_hmms) all_t2_names.insert(dn);
            }
            if (d.is_dir_db) {
                std::vector<std::pair<std::string, std::string>> to_load;
                for (const auto& dn : all_t2_names) {
                    if (!d.name2pi.count(dn)) {
                        auto itp = d.lazy_t2_paths.find(dn);
                        if (itp != d.lazy_t2_paths.end()) to_load.push_back({dn, itp->second});
                    }
                }
                d.lazy_load_profiles(to_load, backend_, threads);
            }
            std::vector<T2Task> t2b_tasks;
            for (const auto& dn : all_t2_names) {
                auto itpi = d.name2pi.find(dn);
                if (itpi == d.name2pi.end() || !d.oprofiles[itpi->second] || !d.prepped[itpi->second]) continue;
                int pi = itpi->second;
                const auto& already = t2_cands_by_name[dn];
                std::vector<int> extra_fis;
                for (int fi : t2_hit_fis) {
                    if (!std::binary_search(already.begin(), already.end(), fi)) extra_fis.push_back(fi);
                }
                if (!extra_fis.empty()) {
                    std::sort(extra_fis.begin(), extra_fis.end());
                    out_stats.tier2_pairs += extra_fis.size();
                    t2b_tasks.push_back({pi, std::move(extra_fis)});
                }
            }
            std::vector<std::vector<RawHit>> t2b_hits(threads);
            run_t2_tasks(t2b_tasks, t2b_hits);
            for (const auto& vec : t2b_hits) {
                for (const auto& rh : vec) hits_by_contig[flat_cds[rh.fi].ci].push_back(rh.ph);
            }
        }
    }
    auto t3 = std::chrono::high_resolution_clock::now();

    auto sec = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
    out_stats.hmm_load_s = sec(t0, t1);
    out_stats.tier1_s = sec(t1, t2);
    out_stats.tier2_s = sec(t2, t3);
    return hits_by_contig;
}

std::vector<std::vector<ProfileHit>> TwoStageHmmScanner::scan(
    const std::string& hmm_db_path,
    const TierPlan& plan,
    const std::vector<ContigSeq>& contigs,
    const std::vector<std::vector<CDSInfo>>& per_contig_cds,
    int threads,
    ScanStats& out_stats) const {
    PreparedHmmIndex idx = prepare_index(hmm_db_path, plan, threads);
    auto hits = scan_with_index(idx, contigs, per_contig_cds, threads, out_stats);
    out_stats.hmm_load_s += idx.initial_load_s();
    return hits;
}

} // namespace omnilocus

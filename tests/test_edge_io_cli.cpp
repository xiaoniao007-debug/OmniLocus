#include "omnilocus/orf_provider.hpp"
#include "omnilocus/output_writer.hpp"
#include "omnilocus/system_registry.hpp"
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace omnilocus;

static bool run_parse(const SystemRegistry& reg, std::vector<std::string> args, RunConfig& cfg, std::string& err) {
    std::vector<char*> argv;
    for (auto& s : args) argv.push_back(s.data());
    return parse_cli_args((int)argv.size(), argv.data(), reg, cfg, err);
}

static std::string read_all(const std::string& path) {
    std::ifstream f(path);
    assert(f.is_open());
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static void write_file(const std::string& path, const std::string& content) {
    std::ofstream f(path, std::ios::binary);
    assert(f.is_open());
    f.write(content.data(), (std::streamsize)content.size());
    f.flush();
    assert(f.good());
}

static int run_cmd_exit_code(const std::string& cmd) {
    int status = std::system(cmd.c_str());
    if (status == -1) return -1;
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    return 128 + WTERMSIG(status);
}

static std::string make_synthetic_gene_dna(size_t n_codons) {
    // Valid bacterial ORF: ATG + repeating non-stop sense codons + TAA
    static const char* codons[] = {"GCT", "GAC", "GAA", "TTC", "GGT", "CAT", "ATC", "AAA", "CTG", "CCG"};
    std::string seq = "ATG";
    for (size_t i = 0; i < n_codons; ++i) {
        seq += codons[i % 10];
    }
    seq += "TAA";
    return seq;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const std::string tmp_root = "/tmp/omnilocus_edge_io_cli_" + std::to_string(getpid());
    fs::remove_all(tmp_root);
    fs::create_directories(tmp_root);

    // =========================================================================
    // 1. CLI Numeric & Flag Validation Edge Cases
    // =========================================================================
    {
        SystemRegistry reg;
        RunConfig cfg;
        std::string err;

        // Invalid non-numeric strings (must NOT throw std::invalid_argument)
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out", "-t", "abc"}, cfg, err));
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out", "--minlength", "xyz"}, cfg, err));
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out", "--coverage", "nope"}, cfg, err));
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out", "--i-evalue", "bad"}, cfg, err));
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out", "--coverage-casfinder", "bad"}, cfg, err));

        // Out-of-range overflow strings (must NOT throw std::out_of_range)
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out", "-t", "99999999999999999999"}, cfg, err));
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out", "--minlength", "99999999999999999999"}, cfg, err));
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out", "--coverage", "1e999"}, cfg, err));
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out", "--i-evalue", "1e999"}, cfg, err));

        // Trailing junk rejected
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out", "-t", "4abc"}, cfg, err));
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out", "--minlength", "100bp"}, cfg, err));
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out", "--coverage", "0.5x"}, cfg, err));
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out", "--i-evalue", "0.01z"}, cfg, err));

        // Invalid numeric ranges & NaN / Inf
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out", "-t", "0"}, cfg, err));
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out", "-t", "-2"}, cfg, err));
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out", "--minlength", "-1"}, cfg, err));
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out", "--coverage", "-0.01"}, cfg, err));
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out", "--coverage", "1.01"}, cfg, err));
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out", "--coverage", "NaN"}, cfg, err));
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out", "--coverage", "inf"}, cfg, err));
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out", "--coverage-txsscan", "-0.1"}, cfg, err));
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out", "--coverage-txsscan", "1.5"}, cfg, err));
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out", "--coverage-txsscan", "NaN"}, cfg, err));
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out", "--i-evalue", "-0.001"}, cfg, err));
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out", "--i-evalue", "NaN"}, cfg, err));
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out", "--i-evalue", "inf"}, cfg, err));

        // Empty paths / empty formats / missing system name in override flags
        assert(!run_parse(reg, {"omnilocus", "-i", "", "-o", "out"}, cfg, err));
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", ""}, cfg, err));
        assert(!run_parse(reg, {"omnilocus", "--proteins", "", "-o", "out"}, cfg, err));
        assert(!run_parse(reg, {"omnilocus", "--input-dir", "", "-o", "out"}, cfg, err));
        assert(!run_parse(reg, {"omnilocus", "--proteins-dir", "", "-o", "out"}, cfg, err));
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out", "--formats", ""}, cfg, err));
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out", "--coverage-", "0.5"}, cfg, err));
        assert(!run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out", "-t"}, cfg, err));

        // Valid boundary values accepted
        assert(run_parse(reg, {"omnilocus", "-i", "a.fna", "-o", "out",
                               "-t", "1", "--minlength", "0", "--coverage", "0.0",
                               "--i-evalue", "0.0", "--coverage-casfinder", "1.0"}, cfg, err));
        assert(cfg.threads == 1 && cfg.min_len == 0 && cfg.global_coverage == 0.0 && cfg.global_i_evalue == 0.0);
        assert(cfg.coverage_overrides["casfinder"] == 1.0);
        std::printf("[PASS] 1. CLI numeric, range, NaN/Inf, overflow, and empty-arg validation\n");
    }

    // =========================================================================
    // 2. FASTA Parsing Edge Cases (read_fasta_contigs)
    // =========================================================================
    {
        // Missing file -> throws runtime_error
        bool threw = false;
        try {
            (void)read_fasta_contigs(tmp_root + "/does_not_exist.fna", 0, false);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        assert(threw);

        // Directory passed as FASTA -> throws runtime_error
        threw = false;
        try {
            (void)read_fasta_contigs(tmp_root, 0, false);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        assert(threw);

        // Empty file -> 0 contigs
        std::string empty_fna = tmp_root + "/empty.fna";
        write_file(empty_fna, "");
        assert(read_fasta_contigs(empty_fna, 0, false).empty());

        // Whitespace / CRLF-only file -> 0 contigs
        std::string ws_fna = tmp_root + "/ws.fna";
        write_file(ws_fna, "   \r\n\t\r\n  \n\r\n");
        assert(read_fasta_contigs(ws_fna, 0, false).empty());

        // CRLF, missing trailing newline, duplicate IDs, empty header, IUPAC ambiguous + lowercase DNA
        std::string edge_fna = tmp_root + "/edge.fna";
        write_file(edge_fna,
            "orphan text before header\r\n"
            ">dup_ctg desc with crlf\r\n"
            "ACGTNRY SWKM\r\n"
            "bdhvacgt\r\n"
            ">dup_ctg second copy\r\n"
            "ATGCNNNRYSWKMBDHV\r\n"
            ">   \r\n"
            "ACGTACGTACGT"); // no trailing newline!
        auto ctgs = read_fasta_contigs(edge_fna, 10, true);
        assert(ctgs.size() == 3);
        assert(ctgs[0].id == "dup_ctg");
        assert(ctgs[0].description == "desc with crlf");
        assert(ctgs[0].seq == "ACGTNRYSWKMbdhvacgt");
        assert(ctgs[0].is_circular);
        assert(ctgs[1].id == "dup_ctg_dup2");
        assert(ctgs[1].seq == "ATGCNNNRYSWKMBDHV");
        assert(ctgs[2].id == "contig_1");
        assert(ctgs[2].seq == "ACGTACGTACGT");

        // All contigs filtered out by min_len -> empty vector cleanly
        auto filtered = read_fasta_contigs(edge_fna, 10000, false);
        assert(filtered.empty());
        std::printf("[PASS] 2. FASTA edge cases (missing/dir/empty/CRLF/no-NL/dup-ID/IUPAC/minlength)\n");
    }

    // =========================================================================
    // 3. Precomputed FAA Parsing Edge Cases
    // =========================================================================
    {
        std::vector<ContigSeq> ctgs = {{"ctg1", "", "ACGT", false}};

        // Missing FAA -> throws runtime_error
        bool threw = false;
        try {
            PrecomputedFaaProvider prov(tmp_root + "/missing.faa");
            (void)prov.predict_orfs(ctgs, 1);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        assert(threw);

        // Directory as FAA -> throws runtime_error
        threw = false;
        try {
            PrecomputedFaaProvider prov(tmp_root);
            (void)prov.predict_orfs(ctgs, 1);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        assert(threw);

        // Empty / whitespace-only FAA -> 0 CDSs
        std::string empty_faa = tmp_root + "/empty.faa";
        write_file(empty_faa, " \r\n\t\r\n");
        {
            PrecomputedFaaProvider prov(empty_faa);
            auto res = prov.predict_orfs(ctgs, 1);
            assert(res.size() == 1 && res[0].empty());
        }

        // Non-standard AA (B,Z,J,O,U,X, lowercase), internal stops (*), missing coords, no trailing newline
        std::string edge_faa = tmp_root + "/edge.faa";
        write_file(edge_faa,
            ">ctg1_1 # 10 # 100 # -1\r\n"
            "MKT*BZJOUX\r\n"
            "bzjoux*\r\n"
            ">ctg1_2 no_coords_here\r\n"
            "ACDEF*GHIK\r\n"
            ">ctg1_3 # 1 # 3 # 1\r\n"
            "***\r\n"
            ">ctg1_4 # 200 # 300 # 1\r\n"
            "MNPQRS"); // no trailing newline
        {
            PrecomputedFaaProvider prov(edge_faa);
            auto res = prov.predict_orfs(ctgs, 1);
            assert(res.size() == 1 && res[0].size() == 3); // ctg1_3 skipped because empty after stripping '*'
            assert(res[0][0].id == "ctg1_1");
            assert(res[0][0].start == 9 && res[0][0].end == 100 && res[0][0].strand == -1);
            assert(res[0][0].translation == "MKTBZJOUXBZJOUX");
            assert(res[0][1].id == "ctg1_2");
            assert(res[0][1].start == 0 && res[0][1].end == 0 && res[0][1].strand == 1);
            assert(res[0][1].translation == "ACDEFGHIK");
            assert(res[0][2].id == "ctg1_4");
            assert(res[0][2].translation == "MNPQRS");
        }
        std::printf("[PASS] 3. FAA edge cases (missing/dir/empty/non-std AA BZJOUX/internal */no-coords/no-NL)\n");
    }

    // =========================================================================
    // 4. Prodigal Provider Edge Cases (missing binary, short contig, -p single -> -p meta fallback)
    // =========================================================================
    {
        std::vector<ContigSeq> one_ctg = {{"short1", "", make_synthetic_gene_dna(300), false}};

        // Missing prodigal binary -> throws runtime_error cleanly
        bool threw = false;
        try {
            ParallelProdigalProvider prov("/nonexistent/prodigal_bin_xyz", tmp_root);
            (void)prov.predict_orfs(one_ctg, 2);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        assert(threw);

        // Non-executable file as prodigal binary -> throws runtime_error cleanly
        std::string non_exec = tmp_root + "/not_exec_prodigal";
        write_file(non_exec, "#!/bin/sh\necho hi\n");
        chmod(non_exec.c_str(), 0644);
        threw = false;
        try {
            ParallelProdigalProvider prov(non_exec, tmp_root);
            (void)prov.predict_orfs(one_ctg, 2);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        assert(threw);

        // Deterministic mock Prodigal that fails on -p single and succeeds on -p meta
        {
            std::string mock_prod = tmp_root + "/mock_prodigal.sh";
            write_file(mock_prod,
                "#!/bin/sh\n"
                "OUT=\"\"\n"
                "MODE=\"\"\n"
                "while [ $# -gt 0 ]; do\n"
                "  case \"$1\" in\n"
                "    -a) OUT=\"$2\"; shift 2;;\n"
                "    -p) MODE=\"$2\"; shift 2;;\n"
                "    *) shift;;\n"
                "  esac\n"
                "done\n"
                "if [ \"$MODE\" = \"single\" ]; then exit 1; fi\n"
                "printf \">mock_ctg_1 # 1 # 300 # 1\\nMKTACDEFGHIK\\n\" > \"$OUT\"\n"
                "exit 0\n");
            chmod(mock_prod.c_str(), 0755);
            std::vector<ContigSeq> big_ctg = {{"mock_ctg", "", std::string(25000, 'A'), false}};
            ParallelProdigalProvider prov(mock_prod, tmp_root);
            auto res = prov.predict_orfs(big_ctg, 2);
            assert(res.size() == 1 && res[0].size() == 1);
            assert(res[0][0].translation == "MKTACDEFGHIK");
        }

        // Empty contigs -> returns empty without error
        const char* env_prod = std::getenv("OMNILOCUS_PRODIGAL");
        const std::string prodigal_bin = (env_prod && env_prod[0]) ? std::string(env_prod) : "prodigal";
        {
            ParallelProdigalProvider prov(prodigal_bin, tmp_root);
            auto res = prov.predict_orfs({}, 2);
            assert(res.empty());
        }

        // Real Prodigal on:
        // (a) short contig (< 20 kb) -> -p meta
        // (b) >= 20 kb contig with mostly Ns so -p single fails -> falls back to -p meta!
        if (fs::exists(prodigal_bin)) {
            std::string short_seq = "GGGGGGAGGAAAAAA" + make_synthetic_gene_dna(400) + "TTTTTTTTTT";
            // 21,500 bp total, but 20,000 Ns so Prodigal -p single fails (< 20kb non-N) and must fall back to -p meta!
            std::string n_heavy_seq = std::string(20000, 'N') + short_seq;
            std::vector<ContigSeq> test_ctgs = {
                {"short_ctg", "", short_seq, false},
                {"n_heavy_21kb", "", n_heavy_seq, false}
            };
            ParallelProdigalProvider prov(prodigal_bin, tmp_root);
            auto res = prov.predict_orfs(test_ctgs, 2);
            assert(res.size() == 2);
            assert(!res[0].empty()); // short contig predicted via -p meta
            assert(!res[1].empty()); // 21kb N-heavy contig fell back from -p single to -p meta
            std::printf("[PASS] 4. Prodigal edge cases (missing/non-exec, short <20kb meta, >=20kb single->meta fallback: %zu + %zu ORFs)\n",
                        res[0].size(), res[1].size());
        } else {
            std::printf("[PASS] 4. Prodigal missing/non-exec checks (real prodigal not present)\n");
        }
    }

    // =========================================================================
    // 5. Output Writer Edge Cases (unwritable, empty, crosses_origin, truncated, long desc/ID)
    // =========================================================================
    {
        // Unwritable / non-existent output directory -> all 4 writers throw runtime_error
        std::string bad_dir = tmp_root + "/no_such_out_dir";
        std::vector<ContigSeq> c1 = {{"c1", "", "ACGTACGTACGT", false}};
        std::vector<std::vector<CDSInfo>> cds1 = {{{ "c1_1", "c1", 0, 12, 1, "MKT" }}};
        std::vector<std::vector<Region>> regs1 = {{{ "c1", 0, 12, false, {"NRPS"}, {0} }}};

        auto expect_throw = [&](const IOutputWriter& w) {
            bool threw = false;
            try { w.write(bad_dir, c1, cds1, regs1); }
            catch (const std::runtime_error&) { threw = true; }
            assert(threw);
        };
        expect_throw(TsvWriter());
        expect_throw(Gff3Writer());
        expect_throw(JsonlWriter());
        expect_throw(RegionGenBankWriter());

        // Empty regions -> valid header-only TSV, GFF3 with ##gff-version 3, empty JSONL, 0 gbk files
        std::string empty_out = tmp_root + "/empty_out";
        fs::create_directories(empty_out);
        std::vector<ContigSeq> empty_ctgs;
        std::vector<std::vector<CDSInfo>> empty_cds;
        std::vector<std::vector<Region>> empty_regs;
        TsvWriter().write(empty_out, empty_ctgs, empty_cds, empty_regs);
        Gff3Writer().write(empty_out, empty_ctgs, empty_cds, empty_regs);
        JsonlWriter().write(empty_out, empty_ctgs, empty_cds, empty_regs);
        RegionGenBankWriter().write(empty_out, empty_ctgs, empty_cds, empty_regs);
        assert(read_all(empty_out + "/regions.tsv") == "contig\tregion_id\tstart\tend\tlength\tproducts\n");
        assert(read_all(empty_out + "/regions.gff3") == "##gff-version 3\n");
        assert(read_all(empty_out + "/regions.jsonl").empty());

        // crosses_origin + truncated contig + long description + special chars in ID
        std::string edge_out = tmp_root + "/edge_out";
        fs::create_directories(edge_out);

        std::string circ_seq(1000, 'A');
        for (size_t i = 900; i < 1000; ++i) circ_seq[i] = 'G';
        for (size_t i = 0; i < 150; ++i) circ_seq[i] = 'C';
        std::string long_desc(2500, 'D');
        long_desc += "\nmultiline_should_be_sanitized";
        std::string long_id = std::string(120, 'X') + "/slash\"quote";

        std::vector<ContigSeq> edge_ctgs = {
            {"circ_ctg", long_desc, circ_seq, true},
            {long_id, long_desc, "ACGTACGTACGTACGT", false} // only 16 bp (truncated relative to region 0..500)
        };
        std::vector<std::vector<CDSInfo>> edge_cds = {
            {
                {"circ_tail_cds", "circ_ctg", 910, 990, 1, "MKT"},
                {"circ_head_cds", "circ_ctg", 10, 100, -1, "MNP"}
            },
            {
                {"trunc_cds", long_id, 0, 16, 1, "MQR"}
            }
        };
        std::vector<std::vector<Region>> edge_regs = {
            {{"circ_ctg", 900, 150, true, {"T1PKS", "NRPS"}, {0, 1}}},
            {{long_id, 0, 500, false, {"terpene"}, {0}}}
        };

        TsvWriter().write(edge_out, edge_ctgs, edge_cds, edge_regs);
        Gff3Writer().write(edge_out, edge_ctgs, edge_cds, edge_regs);
        JsonlWriter().write(edge_out, edge_ctgs, edge_cds, edge_regs);
        RegionGenBankWriter().write(edge_out, edge_ctgs, edge_cds, edge_regs);

        std::string tsv_txt = read_all(edge_out + "/regions.tsv");
        assert(tsv_txt.find("circ_ctg\tregion1\t900\t150\t250\tT1PKS,NRPS") != std::string::npos);

        std::string gff_txt = read_all(edge_out + "/regions.gff3");
        assert(gff_txt.find("circ_ctg\tomnilocus\tregion\t901\t1150\t") != std::string::npos);

        std::string jsonl_txt = read_all(edge_out + "/regions.jsonl");
        assert(jsonl_txt.find("\\\"quote") != std::string::npos); // properly JSON-escaped!

        std::string gbk_circ = read_all(edge_out + "/circ_ctg.region001.gbk");
        assert(gbk_circ.find("LOCUS       circ_ctg 250 bp DNA circular") != std::string::npos);
        assert(gbk_circ.find("/crosses_origin=true") != std::string::npos);
        assert(gbk_circ.find("11..90") != std::string::npos);              // tail CDS local coords
        assert(gbk_circ.find("complement(111..200)") != std::string::npos); // head CDS wrapped local coords
        assert(gbk_circ.find("gggggggggg") != std::string::npos);
        assert(gbk_circ.find("cccccccccc") != std::string::npos);
        assert(gbk_circ.find("//\n") != std::string::npos);

        // Truncated contig GenBank with sanitized filename (no '/' in basename, no buffer overflow)
        std::string expected_sanitized = std::string(120, 'X') + "_slash\"quote.region001.gbk";
        std::string gbk_trunc = read_all(edge_out + "/" + expected_sanitized);
        assert(gbk_trunc.find("16 bp DNA linear") != std::string::npos);
        assert(gbk_trunc.find("//\n") != std::string::npos);

        std::printf("[PASS] 5. Output writer edge cases (unwritable, empty, crosses_origin, truncated, long desc/ID)\n");
    }

    // =========================================================================
    // 6. End-to-End CLI Binary Edge Cases (./build/omnilocus)
    // =========================================================================
    {
        const std::string bin = "./build/omnilocus";
        if (fs::exists(bin)) {
            std::string e2e_out = tmp_root + "/e2e_out";

            // Invalid numeric flags -> exit != 0 (no crash / SIGABRT)
            assert(run_cmd_exit_code(bin + " -i /tmp/x.fna -o " + e2e_out + " -t -1 2>/dev/null") == 1);
            assert(run_cmd_exit_code(bin + " -i /tmp/x.fna -o " + e2e_out + " --coverage NaN 2>/dev/null") == 1);
            assert(run_cmd_exit_code(bin + " -i /tmp/x.fna -o " + e2e_out + " --minlength abc 2>/dev/null") == 1);

            // Missing input file / directory as input / missing input-dir / empty input-dir
            assert(run_cmd_exit_code(bin + " -i " + tmp_root + "/nope.fna -o " + e2e_out + " -t 2 2>/dev/null") == 1);
            assert(run_cmd_exit_code(bin + " -i " + tmp_root + " -o " + e2e_out + " -t 2 2>/dev/null") == 1);
            assert(run_cmd_exit_code(bin + " --input-dir " + tmp_root + "/nope_dir -o " + e2e_out + " -t 2 2>/dev/null") == 1);

            std::string empty_dir = tmp_root + "/empty_batch_dir";
            fs::create_directories(empty_dir);
            assert(run_cmd_exit_code(bin + " --input-dir " + empty_dir + " -o " + e2e_out + " -t 2 2>/dev/null") == 1);

            // Unwritable -o (regular file passed as -o)
            std::string file_as_out = tmp_root + "/file_not_dir";
            write_file(file_as_out, "blocker");
            std::string tiny_fna = tmp_root + "/tiny.fna";
            write_file(tiny_fna, ">c1\n" + std::string(500, 'A') + "\n");
            assert(run_cmd_exit_code(bin + " -i " + tiny_fna + " -o " + file_as_out + " -t 2 2>/dev/null") == 1);

            // Missing prodigal binary on valid contig -> exit 1
            std::string no_prod_out = tmp_root + "/no_prod_out";
            assert(run_cmd_exit_code(bin + " -i " + tiny_fna + " -o " + no_prod_out +
                                     " --minlength 100 --prodigal /nonexistent/prodigal -t 2 2>/dev/null") == 1);

            // All contigs filtered out by --minlength -> graceful 0-region output, exit 0!
            std::string zero_out = tmp_root + "/zero_region_out";
            int rc = run_cmd_exit_code(bin + " -i " + tiny_fna + " -o " + zero_out +
                                       " --minlength 50000 -t 2 >/dev/null 2>/dev/null");
            assert(rc == 0);
            assert(read_all(zero_out + "/regions.tsv") == "contig\tregion_id\tstart\tend\tlength\tproducts\n");
            assert(read_all(zero_out + "/regions.gff3") == "##gff-version 3\n");
            assert(read_all(zero_out + "/regions.jsonl").empty());

            // Empty standalone --proteins FAA -> graceful 0-region output, exit 0
            std::string empty_faa_e2e = tmp_root + "/empty_e2e.faa";
            write_file(empty_faa_e2e, "  \r\n\t\n");
            std::string zero_faa_out = tmp_root + "/zero_faa_out";
            int rc_faa = run_cmd_exit_code(bin + " --proteins " + empty_faa_e2e + " -o " + zero_faa_out +
                                           " -t 2 >/dev/null 2>/dev/null");
            assert(rc_faa == 0);
            assert(read_all(zero_faa_out + "/regions.tsv") == "contig\tregion_id\tstart\tend\tlength\tproducts\n");
            assert(read_all(zero_faa_out + "/regions.gff3") == "##gff-version 3\n");
            assert(read_all(zero_faa_out + "/regions.jsonl").empty());

            std::printf("[PASS] 6. End-to-end CLI binary edge cases (bad flags, bad paths, unwritable -o, 0-region exit 0)\n");
        }
    }

    fs::remove_all(tmp_root);
    std::printf("ALL EDGE IO & CLI HARDENING TESTS PASSED!\n");
    return 0;
}

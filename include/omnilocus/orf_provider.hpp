#pragma once
#include "omnilocus/types.hpp"
#include <memory>
#include <string>
#include <vector>

namespace omnilocus {

// File extension helpers (all recognize optional trailing .gz)
bool is_fasta_path(const std::string& path);
bool is_genbank_path(const std::string& path);
bool is_faa_path(const std::string& path);
std::string strip_bio_extensions(const std::string& filename);

// Read nucleotide FASTA (.fna/.fa/.fasta, plain or .gz)
std::vector<ContigSeq> read_fasta_contigs(const std::string& path, int min_len, bool force_circular);

// Read multi-record GenBank (.gbk/.gbff/.genbank, plain or .gz) extracting contigs and CDS annotations
void read_genbank_contigs_and_cds(
    const std::string& path,
    int min_len,
    bool force_circular,
    std::vector<ContigSeq>& out_contigs,
    std::vector<std::vector<CDSInfo>>& out_per_contig_cds);

// Read standalone protein FASTA (.faa, plain or .gz) into synthetic contigs and CDS lists
void read_standalone_faa(
    const std::string& faa_path,
    bool force_circular,
    std::vector<ContigSeq>& out_contigs,
    std::vector<std::vector<CDSInfo>>& out_per_contig_cds);

class IOrfProvider {
public:
    virtual ~IOrfProvider() = default;
    virtual const char* name() const = 0;
    virtual std::vector<std::vector<CDSInfo>> predict_orfs(
        const std::vector<ContigSeq>& contigs,
        int threads) const = 0;
};

// Per-contig parallel Prodigal (matches antiSMASH 8 per-record training 100%)
class ParallelProdigalProvider : public IOrfProvider {
public:
    ParallelProdigalProvider(std::string prodigal_bin, std::string scratch_dir);
    const char* name() const override { return "ParallelProdigal"; }
    std::vector<std::vector<CDSInfo>> predict_orfs(
        const std::vector<ContigSeq>& contigs, int threads) const override;
private:
    std::string prodigal_bin_;
    std::string scratch_dir_;
};

// Read precomputed Prodigal-formatted protein FASTA (--proteins, plain or .gz) skipping ORF prediction
class PrecomputedFaaProvider : public IOrfProvider {
public:
    explicit PrecomputedFaaProvider(std::string faa_path);
    const char* name() const override { return "PrecomputedFAA"; }
    std::vector<std::vector<CDSInfo>> predict_orfs(
        const std::vector<ContigSeq>& contigs, int threads) const override;
private:
    std::string faa_path_;
};

} // namespace omnilocus

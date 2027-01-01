# OmniLocus

**OmniLocus** (v1.0.0) is a unified, high-throughput C++20/OpenMP engine for detecting multi-gene functional loci across prokaryotic genomes and metagenome-assembled genomes (MAGs). It executes native antiSMASH, gutSMASH, DefenseFinder, and MacSyFinder rule grammars over a single two-stage SIMD/GPU-accelerated profile-HMM engine (`libhmmer`/`libeasel`) with exact quorum pruning and binary `.olhmm` caching.

## Key Features

- **Unified multi-system locus detection**: Supports 7 built-in prokaryotic functional systems (secondary metabolism, gut primary metabolism, anti-phage defense, restriction-modification, bacterial secretion, conjugation, and CRISPR-Cas) plus user-defined custom MacSyFinder model packs (`--custom-macsy`).
- **Two-stage SIMD & optional CUDA acceleration**: Multi-architecture vectorized MSV prefilter (x86-64 AVX-512 / AVX2 / SSE2, Apple Silicon & ARM64 NEON, portable scalar fallback, and optional CUDA GPU backend) followed by exact HMMER3 Viterbi/Forward/Domain verification.
- **Exact quorum pruning**: Automatically partitions HMM libraries into anchor profiles and deferred profiles, skipping non-candidate contigs with zero loss of sensitivity relative to exhaustive scanning.
- **Flexible inputs & streaming batch mode**: Accepts single or directory-level FASTA (`.fna`/`.fa`/`.fasta`, plain or `.gz`), GenBank (`.gbk`/`.gbff`, plain or `.gz`), and precomputed protein FASTA (`.faa`, plain or `.gz`), with parallel Prodigal ORF prediction when needed.
- **Standard interoperable outputs**: Writes `regions.tsv`, `regions.gff3`, `regions.jsonl`, `run_metadata.json`, optional antiSMASH-compatible `.regionNNN.gbk` files (`--export-gbk`), optional DefenseFinder/MacSyFinder tabular outputs (`--formats`), and optional post-detection smCOGs / ResFams region annotations.

## Supported Functional Systems

| System ID | Functional Domain | Rule Grammar | Default Mode | Models / Rules | HMM Profiles |
| :--- | :--- | :--- | :--- | ---: | ---: |
| `antismash` | Secondary metabolite BGCs (antiSMASH 8) | antiSMASH | `relaxed` | 97 rules | 363 |
| `gutsmash` | Gut primary metabolic gene clusters (gutSMASH) | gutSMASH | `relaxed` | 74 rules | 369 |
| `defensefinder` | Anti-phage defense systems (DefenseFinder main) | DefenseFinder | `DefenseFinder` | 486 models | 1,040 |
| `defensefinder_rm` | Restriction-Modification systems (DefenseFinder RM) | DefenseFinder | `RM` | 24 models | 120 |
| `txsscan` | Bacterial secretion systems T1SS–T9SS (TXSScan) | MacSyFinder | `bacteria/diderm` | 17 models | 181 |
| `conjscan` | Conjugation / T4SS mobilization systems (CONJScan) | MacSyFinder | `Chromosome` | 17 models | 125 |
| `casfinder` | CRISPR-Cas adaptive immunity systems (CasFinder) | MacSyFinder | `all` | 44 models | 525 |

Convenience aliases for `--systems`: `all` (all 7 systems), `defense` (`defensefinder,defensefinder_rm,casfinder`), and `metabolism` (`antismash,gutsmash`).

## Installation & Quickstart

### Prerequisites

- C++20 compiler (`g++ >= 11` or `clang++ >= 14` with OpenMP)
- `cmake >= 3.16`
- `zlib` development headers
- HMMER3 (`libhmmer` + `libeasel` headers and libraries — either from a HMMER3 source/prefix install via `-DHMMER_PREFIX=...` or from `pyhmmer` via `-DPYHMMER_LIBS_DIR=...`)
- Optional runtime dependency: `prodigal` (only required when scanning nucleotide FASTA inputs without `--proteins`)

### 1. Linux (x86-64)

```bash
# Configure (auto-detects pyhmmer if installed, or pass -DHMMER_PREFIX=/usr/local)
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# Optional install
sudo cmake --install build
```

### 2. macOS (Apple Silicon ARM64)

On macOS ARM64, OmniLocus automatically enables the 16-way ARM64 NEON MSV prefilter. With AppleClang and `libomp` (from Homebrew or Conda):

```bash
cmake -B build -S . \
  -DCMAKE_BUILD_TYPE=Release \
  -DOpenMP_CXX_FLAGS="-Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include" \
  -DOpenMP_CXX_LIB_NAMES="omp" \
  -DOpenMP_omp_LIBRARY="/opt/homebrew/opt/libomp/lib/libomp.dylib" \
  -DHMMER_PREFIX=/path/to/hmmer_install
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### 3. Optional CUDA GPU Backend (Linux x86-64 + NVIDIA GPU)

```bash
cmake -B build_cuda -S . \
  -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_CUDA=ON
cmake --build build_cuda -j
ctest --test-dir build_cuda --output-on-failure
```

Run with `--backend cuda` (or `--backend auto` for automatic GPU/CPU selection).

### 4. Docker (Reproducible Container)

```bash
docker build -t omnilocus:1.0.0 .
docker run --rm omnilocus:1.0.0 --help
docker run --rm -v "$PWD:/work" omnilocus:1.0.0 --list-systems
```

## Model Database Setup

OmniLocus is distributed as a clean software engine and does **not** redistribute third-party rule or HMM model databases from antiSMASH, gutSMASH, DefenseFinder, or MacSyFinder. Run the helper script to see installation commands and configure environment variables (`OMNILOCUS_DB`, `OMNILOCUS_MODELS`, `OMNILOCUS_DEFENSEFINDER_MODELS`):

```bash
bash scripts/setup_models.sh --help
```

Check model readiness at any time:

```bash
omnilocus --list-systems
```

## Quick CLI Examples

```bash
# 1. Secondary metabolite BGC detection on a single genome (FASTA or GenBank, plain or .gz)
omnilocus -i genome.fna.gz -o results/bgc --systems antismash -t 8

# 2. Multi-system scan (BGCs + anti-phage defense + CRISPR-Cas) using precomputed proteins
omnilocus --proteins genome.faa -o results/multi \
  --systems antismash,defensefinder,casfinder -t 16

# 3. Full 7-system streaming batch scan over a directory of MAGs (default --batch-chunk-size 32 keeps peak RSS O(1))
omnilocus --input-dir mags/ -o results/mags_all \
  --systems all --batch-chunk-size 32 --export-gbk -t 32

# 4. Run a custom user-defined MacSyFinder model directory (definitions/ + profiles/)
omnilocus --proteins genome.faa -o results/custom \
  --custom-macsy /path/to/my_models --custom-macsy-name my_locus -t 8

# 5. Optional post-detection smCOGs / ResFams annotation of detected regions
omnilocus -i genome.fna -o results/annotated \
  --systems antismash --annotate-smcogs --smcogs-db /path/to/smcogs.hmm -t 8
```

## Extensible Custom HMMER Rules

OmniLocus is designed to run user-defined locus grammars and profile-HMM collections without modifying the core engine:

1. **Zero-code custom MacSyFinder models (`--custom-macsy <dir>`)**: Point to any directory containing `definitions/` (MacSyFinder v2 XML rules) and `profiles/` (`.hmm` files), optionally naming the system with `--custom-macsy-name <id>` and filtering subdirectories with `--custom-macsy-subdir <s>`.
2. **Custom antiSMASH / gutSMASH rules (`--data-<sys> <dir>`)**: Override any built-in system directory (e.g., `--data-antismash <dir>` or `--data-gutsmash <dir>`) to add or edit `.txt` detection rules and custom `.hmm` profiles.
3. **Custom C++ rule dialects (`IRuleLoader`)**: Implement the `omnilocus::IRuleLoader` interface in `include/omnilocus/rule_engine.hpp` and register a new `SystemProfile` in `SystemRegistry` to plug in arbitrary new rule formats while reusing the SIMD/CUDA scanner, exact quorum pruning, and output writers.

## Documentation

- English User Manual: [docs/USER_MANUAL.md](docs/USER_MANUAL.md)
- Chinese User Manual (中文使用手册): [docs/USER_MANUAL_ZH.md](docs/USER_MANUAL_ZH.md)
- Third-Party Licenses & Model Attribution: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

## Reproducibility

[scripts/reproduce_paper.sh](scripts/reproduce_paper.sh) provides a unified, self-checking driver covering:

1. **C++ Release build & 10-suite CTest verification** (always runnable from this standalone repository).
2. **Optional cohort benchmark stage** (`--run-bench --genome-dir <dir>`, requiring installed upstream models).
3. **Optional statistical analyses** (`--run-stats`, invoking `run_revision_stats.py` when the accompanying `source_data/` package is present).
4. **Optional manuscript figure regeneration** (`--run-figures`, running `scripts/make_fig*.py` / `scripts/generate_fig*.py` when the accompanying paper figure scripts and `source_data/` are present).

```bash
bash scripts/reproduce_paper.sh --help
```

## License

OmniLocus is released under the **MIT License**. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for details.

## Citation

If you use OmniLocus in your research, please cite:

> *[Manuscript citation placeholder — will be updated with journal, volume, pages, and DOI upon publication.]*

Please also cite the upstream rule and HMM model databases you use with OmniLocus (antiSMASH 8, gutSMASH, DefenseFinder, MacSyFinder / TXSScan / CONJScan / CasFinder, HMMER3, and Prodigal).

# OmniLocus User Manual (v1.0.0)

**OmniLocus** (MIT License) is a unified, high-throughput C++20/OpenMP engine for detecting multi-gene functional loci in prokaryotic genomes and metagenome-assembled genomes (MAGs). It executes native antiSMASH, gutSMASH, DefenseFinder, and MacSyFinder rule grammars on top of a two-stage SIMD/GPU-accelerated profile-HMM engine (`libhmmer`/`libeasel`) with exact quorum pruning and binary `.olhmm` profile caching.

---

## Table of Contents

1. [System Overview and Supported Functional Gene Systems](#1-system-overview-and-supported-functional-gene-systems)
2. [Installation and Compilation](#2-installation-and-compilation)
3. [Model and Database Setup](#3-model-and-database-setup)
4. [Complete CLI Reference](#4-complete-cli-reference)
5. [Practical End-to-End Workflows](#5-practical-end-to-end-workflows)
6. [Output Files and Schema Reference](#6-output-files-and-schema-reference)
7. [Performance Tuning, Hardware Guidelines, and Troubleshooting](#7-performance-tuning-hardware-guidelines-and-troubleshooting)

---

## 1. System Overview and Supported Functional Gene Systems

### 1.1 Architecture Summary

OmniLocus consolidates seven prokaryotic functional locus detection systems into a single binary:

1. **Input Ingestion and ORF Provision**: Accepts single files or directories of nucleotide FASTA (`.fna`, `.fa`, `.fasta`, plain or `.gz`), annotated GenBank (`.gbk`, `.gbff`, plain or `.gz`), or precomputed protein FASTA (`.faa`, plain or `.gz`). For nucleotide FASTA without paired protein files, OmniLocus invokes Prodigal in parallel across contigs.
2. **Exact Quorum Pruning (Two-Tier HMM Scheduling)**: Each system's rule grammar is analyzed at startup to partition HMM profiles into **anchor (Tier-1) profiles** (a minimal necessary set required to trigger any rule) and **deferred (Tier-2) profiles**. Contigs lacking anchor hits skip deferred scanning completely without altering detection outcomes.
3. **Two-Stage SIMD / Optional CUDA Prefilter + Exact HMMER3 Verification**: Stage 1 runs a vectorized MSV prefilter (x86-64 AVX-512, AVX2, SSE2; ARM64 NEON; portable scalar; or optional CUDA GPU). Candidate pairs passing Stage 1 proceed to exact `libhmmer` Viterbi, Forward, and domain-envelope scoring.
4. **Native Rule Evaluation and Interoperable Export**: Evaluates antiSMASH/gutSMASH Boolean cluster rules (including dynamic profiles for antiSMASH) and MacSyFinder/DefenseFinder XML system models, then exports standard tabular, genomic, JSONL, GenBank, and upstream-compatible TSV outputs.

### 1.2 Supported Built-In Functional Systems

| System ID | Functional Domain | Rule Grammar | Default Mode (`--strictness`) | Default Coverage | Default i-Evalue | Models / Rules | HMM Profiles |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `antismash` | Secondary metabolite BGCs (antiSMASH 8) | antiSMASH | `relaxed` | — | — | 97 rules | 363 |
| `gutsmash` | Gut primary metabolic gene clusters (gutSMASH) | gutSMASH | `relaxed` | — | — | 74 rules | 369 |
| `defensefinder` | Anti-phage defense systems (DefenseFinder main) | DefenseFinder | `DefenseFinder` | `0.4` | `0.001` | 486 models | 1,040 |
| `defensefinder_rm` | Restriction-Modification systems (DefenseFinder RM) | DefenseFinder | `RM` | `0.4` | `0.001` | 24 models | 120 |
| `txsscan` | Bacterial secretion systems T1SS–T9SS (TXSScan diderm) | MacSyFinder | `bacteria/diderm` | `0.5` | `0.001` | 17 models | 181 |
| `conjscan` | Conjugation / T4SS mobilization systems (CONJScan) | MacSyFinder | `Chromosome` | `0.5` | `0.001` | 17 models | 125 |
| `casfinder` | CRISPR-Cas adaptive immunity systems (CasFinder) | MacSyFinder | `all` | `0.5` | `0.001` | 44 models | 525 |

**System selection aliases** (passed to `--systems`):
- `all`: `antismash,gutsmash,defensefinder,defensefinder_rm,txsscan,conjscan,casfinder`
- `defense`: `defensefinder,defensefinder_rm,casfinder`
- `metabolism`: `antismash,gutsmash`

**Custom MacSyFinder models**: Any third-party or in-house MacSyFinder model directory containing `definitions/` (XML files) and `profiles/` (`.hmm` files) can be registered dynamically at runtime via `--custom-macsy <dir>` (see [Workflow 5.7](#57-extending-omnilocus-with-custom-hmmer-rules-three-ways)).

---

## 2. Installation and Compilation

### 2.1 Prerequisites

- **C++20 compiler**: GCC (`g++ >= 11`) or Clang (`clang++ >= 14`) with OpenMP support.
- **CMake**: `cmake >= 3.16`.
- **zlib**: development headers (`zlib1g-dev` on Debian/Ubuntu, `zlib-devel` on RHEL/CentOS, or system SDK on macOS).
- **HMMER3 (`libhmmer` + `libeasel`)**: headers (`hmmer.h`, `easel.h`) and libraries (`libhmmer`, `libeasel`). OmniLocus locates them via:
  1. `-DHMMER_PREFIX=/path/to/hmmer_install` (source build or prefix installation),
  2. `-DPYHMMER_LIBS_DIR=/path/to/pyhmmer.libs` (or automatic detection when `pyhmmer` is installed in the active `python3` environment), or
  3. standard system, Homebrew, or Conda library search paths.
- **Prodigal** (optional runtime dependency): required only when scanning nucleotide FASTA inputs without precomputed `--proteins` / `--proteins-dir`.

### 2.2 Linux x86-64 (AVX-512 / AVX2 / SSE2)

OmniLocus detects the host CPU instruction set at runtime (`--simd auto`) and dispatches to AVX-512, AVX2, SSE2, or scalar MSV kernels automatically.

```bash
# 1. Install build tools (Ubuntu/Debian example)
sudo apt-get update && sudo apt-get install -y \
  build-essential cmake g++ zlib1g-dev prodigal

# 2. Optional: build HMMER 3.4 static libraries if not using pyhmmer
curl -fsSL https://eddylab.org/software/hmmer/hmmer-3.4.tar.gz -o hmmer-3.4.tar.gz
tar -xzf hmmer-3.4.tar.gz && cd hmmer-3.4
./configure --prefix=/opt/hmmer && make -j"$(nproc)" && sudo make install
sudo mkdir -p /opt/hmmer/include/hmmer /opt/hmmer/include/easel /opt/hmmer/lib
sudo cp src/*.h /opt/hmmer/include/hmmer/
sudo cp easel/*.h /opt/hmmer/include/easel/
sudo cp src/libhmmer.a easel/libeasel.a /opt/hmmer/lib/
cd ..

# 3. Configure and build OmniLocus
cmake -B build -S . \
  -DCMAKE_BUILD_TYPE=Release \
  -DHMMER_PREFIX=/opt/hmmer
cmake --build build -j"$(nproc)"

# 4. Run the 10-suite CTest verification
ctest --test-dir build --output-on-failure

# 5. Optional system-wide installation (/usr/local/bin/omnilocus)
sudo cmake --install build
```

> **Tip:** If `pyhmmer` is already installed in your active Conda or Python environment, omit `-DHMMER_PREFIX=/opt/hmmer`; `CMakeLists.txt` auto-detects `pyhmmer.libs` via `python3`.

### 2.3 macOS Apple Silicon (ARM64 with NEON)

On Apple Silicon (M1/M2/M3/M4), OmniLocus compiles with the 16-way ARM64 NEON MSV prefilter and automatically passes `-Wno-register` for Easel's `esl_neon.h` header. Install `libomp` via Homebrew:

```bash
brew install cmake libomp prodigal

cmake -B build -S . \
  -DCMAKE_BUILD_TYPE=Release \
  -DOpenMP_CXX_FLAGS="-Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include" \
  -DOpenMP_CXX_LIB_NAMES="omp" \
  -DOpenMP_omp_LIBRARY="/opt/homebrew/opt/libomp/lib/libomp.dylib" \
  -DHMMER_PREFIX=/path/to/hmmer_install
cmake --build build -j"$(sysctl -n hw.ncpu)"
ctest --test-dir build --output-on-failure
```

### 2.4 Optional NVIDIA CUDA GPU Build (Linux x86-64)

To enable the optional CUDA GPU prefilter backend (`src/prefilter_cuda.cu`), install the NVIDIA CUDA Toolkit (`nvcc`) and configure with `-DENABLE_CUDA=ON` (which defines the compile-time macro `OMNILOCUS_ENABLE_CUDA=1`):

```bash
cmake -B build_cuda -S . \
  -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_CUDA=ON \
  -DHMMER_PREFIX=/opt/hmmer
cmake --build build_cuda -j"$(nproc)"
ctest --test-dir build_cuda --output-on-failure
```

### 2.5 Docker Container

A reproducible multi-stage Ubuntu 22.04 `Dockerfile` (building HMMER 3.4, compiling OmniLocus, running all 10 unit tests, and installing Prodigal) is included at the repository root:

```bash
# Build image
docker build -t omnilocus:1.0.0 .

# Verify CLI help
docker run --rm omnilocus:1.0.0 --help

# Run with local data and models mounted into /work and /models
docker run --rm \
  -v "$PWD:/work" \
  -v "$HOME/.local/share/omnilocus/models:/models:ro" \
  -e OMNILOCUS_MODELS=/models \
  omnilocus:1.0.0 -i /work/genome.fna.gz -o /work/out --systems defensefinder -t 8
```

### 2.6 Verifying the Build with CTest (10 Unit Test Suites)

Running `ctest --test-dir build --output-on-failure` executes all 10 built-in verification suites:

| Suite Name | Coverage |
| :--- | :--- |
| `test_simd_msv` | SIMD MSV kernel parity across active vector ISA and scalar reference |
| `test_rule_engine` | antiSMASH/gutSMASH rule evaluation, cutoffs, and cluster merging |
| `test_io_and_regression` | FASTA/GenBank/FAA parsing, gzip support, and output regression checks |
| `test_macsyfinder` | MacSyFinder/DefenseFinder XML parsing, exchangeables, and system assembly |
| `test_cli_config` | CLI argument parsing, system aliases, and per-system overrides |
| `test_edge_io_cli` | Malformed inputs, missing files, invalid numeric ranges, and boundary CLI errors |
| `test_edge_scanner` | Empty contigs, short sequences, and two-tier scanner edge cases |
| `test_edge_rules` | Circular contigs crossing origin, degenerate rules, and overlap boundaries |
| `test_backend_config` | Compute backend validation (`cpu`, `cuda`, `auto`) and GPU parameter checks |
| `test_features` | Streaming batch chunking, `.olhmm` caching, custom MacSyFinder, and annotations |

---

## 3. Model and Database Setup

OmniLocus is released under the **MIT License** as a standalone engine and does **not** redistribute third-party rule or HMM databases. Users obtain official upstream models under their respective licenses and point OmniLocus to them via environment variables, the default directory layout, or `--data-<sys>` flags.

### 3.1 Using the Helper Script

```bash
# Show all upstream model download/configuration instructions
bash scripts/setup_models.sh --help

# Install gutSMASH rules and MacSyFinder packs (TXSScan, CONJScan, CasFinder, DefenseFinder)
bash scripts/setup_models.sh --models-dir ~/.local/share/omnilocus/models \
  --install-gutsmash --install-macsy

# Print shell export lines for ~/.bashrc or ~/.zshrc
bash scripts/setup_models.sh --models-dir ~/.local/share/omnilocus/models --print-env
```

### 3.2 Default Directory Layout and Environment Variables

By default, OmniLocus resolves models under `$OMNILOCUS_MODELS` (default: `~/.local/share/omnilocus/models`):

```text
~/.local/share/omnilocus/models/
├── antismash/
│   └── hmm_detection/          # antiSMASH 8 rules & HMMs (or set $OMNILOCUS_DB)
├── gutsmash/
│   └── gut_hmm_detection/      # gutSMASH rules & HMMs
├── defense-finder-models/      # DefenseFinder + RM (or set $OMNILOCUS_DEFENSEFINDER_MODELS)
└── macsy/
    ├── TXSScan/                # definitions/ + profiles/
    ├── CONJScan/               # definitions/ + profiles/
    └── CasFinder/              # definitions/ + profiles/
```

Supported environment variables:

| Environment Variable | Purpose | Default Value |
| :--- | :--- | :--- |
| `OMNILOCUS_MODELS` | Root directory for all model packs | `~/.local/share/omnilocus/models` |
| `OMNILOCUS_DB` | Directory for `antismash` (`hmm_detection`) | `$OMNILOCUS_MODELS/antismash/hmm_detection` |
| `OMNILOCUS_DEFENSEFINDER_MODELS` | Directory for `defensefinder` and `defensefinder_rm` | `$OMNILOCUS_MODELS/defense-finder-models` |
| `OMNILOCUS_PRODIGAL` | Path to `prodigal` executable | `prodigal` (on `PATH`) |
| `OMNILOCUS_SMCOGS_DB` | Path to smCOGs `.hmm` database | *(unset; pass `--smcogs-db` if needed)* |
| `OMNILOCUS_RESFAM_DB` | Path to ResFams `.hmm` database | *(unset; pass `--resfam-db` if needed)* |
| `OMNILOCUS_CACHE` | Directory for binary `.olhmm` profile caches | `~/.cache/omnilocus` |

**Resolution precedence for model paths**:
`--data-<sys> <dir>` > `--data <dir>` (single-system mode only) > environment variable (`OMNILOCUS_DB` / `OMNILOCUS_DEFENSEFINDER_MODELS` / `OMNILOCUS_MODELS`) > `~/.local/share/omnilocus/models`.

Check readiness of all registered systems at any time:

```bash
omnilocus --list-systems
```

### 3.3 Binary `.olhmm` Profile Cache

Parsing ASCII HMMER3 libraries on every run adds startup latency. OmniLocus automatically compiles each system's HMM library into a compact binary `.olhmm` cache file in `~/.cache/omnilocus` (configurable via `--cache-dir <dir>` or `$OMNILOCUS_CACHE`).

- Subsequent runs load directly from the `.olhmm` cache (`HMMLoad(CACHE)` in stdout and `"cache_hit": true` in `run_metadata.json`).
- To disable caching (for example, on read-only shared filesystems), pass `--no-cache`.
- On HPC clusters, point `--cache-dir` to fast local scratch (e.g., `/tmp/omnilocus_cache`) or a shared writable project cache.

---

## 4. Complete CLI Reference

Every flag listed below is verified directly against `src/main.cpp` and `src/system_registry.cpp` (OmniLocus v1.0.0).

### 4.1 System Selection and Discovery

| Flag | Argument | Default | Description |
| :--- | :--- | :--- | :--- |
| `-h`, `--help` | — | — | Print usage help and exit with code `0`. |
| `--list-systems` | — | — | List all registered systems (including any `--custom-macsy` pack), default modes, and `READY`/`MISSING` status, then exit with code `0`. |
| `--systems` | `<list>` | `antismash` | Comma-separated system IDs (`antismash`, `gutsmash`, `defensefinder`, `defensefinder_rm`, `txsscan`, `conjscan`, `casfinder`) or aliases (`all`, `defense`, `metabolism`). Duplicates are automatically removed. |
| `--system` | `<id>` | `antismash` | Alias for `--systems <id>`. Also accepts legacy `macsyfinder` (maps to `txsscan` with default coverage `0.5`, intended to be paired with `--data` and `--strictness`). |

### 4.2 Input, Batch Streaming, and Output Directory

| Flag | Argument | Default | Description |
| :--- | :--- | :--- | :--- |
| `-i`, `--input` | `<file>` | *(none)* | Single input genome in FASTA (`.fna`, `.fa`, `.fasta`, plain or `.gz`) or GenBank (`.gbk`, `.gbff`, plain or `.gz`) format. |
| `--proteins` | `<file.faa>` | *(none)* | Single precomputed Prodigal or GenBank protein FASTA (`.faa`, plain or `.gz`). May be used standalone or paired with `-i`. |
| `--input-dir` | `<dir>` | *(none)* | Batch mode directory containing nucleotide FASTA and/or GenBank files (plain or `.gz`). Cannot be mixed with `-i`/`--proteins`. |
| `--proteins-dir` | `<dir>` | *(none)* | Batch mode directory containing `*.faa[.gz]` files. Runs standalone (protein-only batch) or paired with `--input-dir` by matching genome basename. |
| `--batch-chunk-size` | `<N>` | `32` | Number of genomes held in memory per streaming chunk in batch mode (`0`–`1000000`; `0` loads all genomes at once). Keeps peak RSS bounded at $O(1)$ relative to dataset size. |
| `-o`, `--output-dir` | `<dir>` | *(required)* | Output directory (created automatically if absent; validated for write permission). Writes `run_metadata.json` and per-system outputs. |

### 4.3 Compute Backend, Threading, and Sequence Handling

| Flag | Argument | Default | Description |
| :--- | :--- | :--- | :--- |
| `-t`, `--cpus` | `<N>` | `8` | Number of OpenMP CPU threads (positive integer `> 0`). |
| `--simd` | `<level>` | `auto` | Force SIMD prefilter kernel: `auto`, `avx512`, `avx2`, `sse2`, `neon`, or `scalar`. |
| `--backend` | `<mode>` | `cpu` | Compute backend: `cpu`, `cuda`, or `auto`. In `auto` mode, workloads with `< 20,000` estimated CDS stay on CPU SIMD to avoid GPU transfer overhead; larger workloads use CUDA if compiled and available, otherwise fall back cleanly to CPU SIMD. |
| `--gpu-id` | `<N>` | `0` | CUDA device index (`>= 0`) when using `--backend cuda` or `--backend auto`. |
| `--gpu-mem-mb` | `<M>` | `2048` | GPU memory budget in MB (`64`–`262144`). |
| `--no-gpu-viterbi` | — | *(enabled)* | Disable Stage-2 Viterbi prefilter on GPU (run MSV-only on GPU). |
| `--prodigal` | `<path>` | `prodigal` | Path to the `prodigal` binary (overrides `$OMNILOCUS_PRODIGAL`). |
| `--minlength` | `<bp>` | `1000` | Minimum contig length in base pairs (`>= 0`) for nucleotide FASTA/GenBank inputs. Contigs shorter than `1000` bp are skipped by default (matching antiSMASH's `1 kb` cutoff). In highly fragmented MAGs where MacSyFinder/DefenseFinder models may span `< 1 kb` contigs, pass `--minlength 0` to match official MacSyFinder behavior on ultra-short contigs. |
| `--circular` | — | `false` | Treat all input contigs as circular (enables origin-spanning locus detection). |

### 4.4 Per-System Thresholds, Model Paths, and Custom MacSyFinder

| Flag | Argument | Default | Description |
| :--- | :--- | :--- | :--- |
| `--models-root` | `<dir>` | `~/.local/share/omnilocus/models` | Override default models root directory (overrides `$OMNILOCUS_MODELS`). |
| `--data` | `<dir>` | *(system default)* | Override model/rule directory in single-system mode. |
| `--data-<sys>` | `<dir>` | *(system default)* | Override model/rule directory for a specific system `<sys>` (e.g., `--data-antismash`, `--data-casfinder`). |
| `--strictness` | `<mode>` | *(system default)* | Global strictness (`relaxed`, `strict`, `loose` for antiSMASH/gutSMASH) or subdirectory filter for MacSyFinder/DefenseFinder (in single-system mode). |
| `--strictness-<sys>` | `<mode>` | *(system default)* | Per-system strictness or MacSyFinder subdirectory override (e.g., `--strictness-txsscan bacteria/monoderm`, `--strictness-antismash strict`). |
| `--coverage` | `<float>` | *(system default)* | Global minimum HMM profile coverage in `[0.0, 1.0]` for MacSyFinder/DefenseFinder systems. |
| `--coverage-<sys>` | `<float>` | *(system default)* | Per-system minimum HMM profile coverage in `[0.0, 1.0]` (e.g., `--coverage-defensefinder 0.4`). |
| `--i-evalue` | `<float>` | `0.001` | Maximum domain independent E-value (`>= 0.0`) for MacSyFinder/DefenseFinder systems. |
| `--no-cut-ga` | — | `false` | Disable `--cut_ga` gathering thresholds in MacSyFinder/DefenseFinder mode (falls back to `-E 0.1`). |
| `--custom-macsy` | `<dir>` | *(none)* | Register and execute a custom MacSyFinder model directory containing `definitions/` and `profiles/`. |
| `--custom-macsy-name` | `<id>` | `custom_macsy` | System ID assigned to the `--custom-macsy` model pack (cannot collide with any built-in system ID). |
| `--custom-macsy-subdir` | `<s>` | `all` | Subdirectory filter under `definitions/` for `--custom-macsy` (`all` loads all XML definitions). |

### 4.5 Region Annotation, Caching, and Output Formats

| Flag | Argument | Default | Description |
| :--- | :--- | :--- | :--- |
| `--annotate-smcogs` | — | `false` | Annotate CDSs inside detected regions against smCOGs (writes `region_annotations.tsv`; zero overhead when disabled). |
| `--annotate-resfam` | — | `false` | Annotate CDSs inside detected regions against ResFams (writes `region_annotations.tsv`; zero overhead when disabled). |
| `--smcogs-db` | `<file.hmm>` | `$OMNILOCUS_SMCOGS_DB` | Path to smCOGs HMM database file. |
| `--resfam-db` | `<file.hmm>` | `$OMNILOCUS_RESFAM_DB` | Path to ResFams HMM database file. |
| `--cache-dir` | `<dir>` | `~/.cache/omnilocus` | Directory for binary `.olhmm` profile caches (overrides `$OMNILOCUS_CACHE`). |
| `--no-cache` | — | `false` | Disable reading and writing binary `.olhmm` caches. |
| `--no-pruning` | — | `false` | Disable two-stage anchor pruning and scan all active HMMs exhaustively in Stage 1 (for reproducibility/ablation). |
| `--formats` | `<list>` | `tsv,gff3,jsonl` | Comma-separated output formats. Accepted values: `tsv`, `gff3` (or `gff`), `jsonl` (or `json`), `gbk` (or `genbank`), `defensefinder` (or `df`), `macsyfinder` (or `msf`). |
| `--export-gbk` | — | `false` | Additionally export antiSMASH-compatible `<contig>.regionNNN.gbk` files (requires nucleotide input; skipped in protein-only mode). |

---

## 5. Practical End-to-End Workflows

### 5.1 Single Bacterial Genome BGC Scan

Detect secondary metabolite biosynthetic gene clusters on a single bacterial genome (compressed FASTA or GenBank), exporting standard tables plus GenBank region records and smCOGs annotations:

```bash
omnilocus \
  -i ./genomes/streptomyces_coelicolor.fna.gz \
  -o ./results/scoe_bgc \
  --systems antismash \
  --strictness relaxed \
  --export-gbk \
  --annotate-smcogs \
  --smcogs-db /path/to/smcogs.hmm \
  -t 8
```

### 5.2 Selective Multi-System Run (Defense and CRISPR-Cas)

Run `defensefinder` and `casfinder` together in a single pass, exporting both OmniLocus native tables and DefenseFinder/MacSyFinder compatible TSVs:

```bash
omnilocus \
  -i ./genomes/escherichia_coli.gbff.gz \
  -o ./results/ecoli_defense \
  --systems defensefinder,casfinder \
  --formats tsv,gff3,jsonl,defensefinder,macsyfinder \
  -t 8
```

To run all three defense-related systems (`defensefinder`, `defensefinder_rm`, `casfinder`), use the built-in alias `--systems defense`.

### 5.3 Large-Scale 1,000–10,000 Genome Streaming Batch (`O(1)` Memory)

In batch mode, OmniLocus loads all selected HMM indexes once upfront and streams genomes in bounded chunks (`--batch-chunk-size`, default `32`), freeing DNA and protein buffers after every chunk:

```bash
omnilocus \
  --input-dir ./cohort_10k_genomes \
  -o ./results/cohort_10k_all7 \
  --systems all \
  --batch-chunk-size 32 \
  --cache-dir /tmp/omnilocus_cache \
  --formats tsv,jsonl \
  -t 16
```

All detections across the cohort are aggregated into `./results/cohort_10k_all7/batch_summary.tsv`, alongside per-genome subdirectories and a top-level `run_metadata.json`.

### 5.4 Fragmented MAGs and Precomputed Prodigal `.faa.gz` Proteins

For large MAG collections where Prodigal has already been executed (e.g., `prodigal -p meta`), run directly on compressed `.faa.gz` protein files to skip ORF prediction completely:

```bash
# Protein-only batch mode (fastest for precomputed MAG proteomes)
omnilocus \
  --proteins-dir ./mags_prodigal_faa \
  -o ./results/mags_all7 \
  --systems all \
  --batch-chunk-size 64 \
  -t 16

# Paired mode: supply both nucleotide FASTA and precomputed proteins
# (skips Prodigal while still enabling --export-gbk)
omnilocus \
  --input-dir ./mags_fna \
  --proteins-dir ./mags_prodigal_faa \
  -o ./results/mags_with_gbk \
  --systems antismash,gutsmash \
  --minlength 1000 \
  --export-gbk \
  -t 16
```

### 5.5 Apple Silicon Laptop Run (macOS ARM64 NEON)

On Apple Silicon laptops (M1/M2/M3/M4), `--simd auto` automatically selects the ARM64 NEON kernel. Use `8` threads (matching performance cores on M1 Pro/M2 Pro/M3 Pro):

```bash
omnilocus \
  --proteins-dir ./my_genomes_faa \
  -o ./results/mac_run \
  --systems all \
  --simd neon \
  --batch-chunk-size 16 \
  -t 8
```

### 5.6 Optional CUDA GPU Run (Linux x86-64 + NVIDIA GPU)

When compiled with `-DENABLE_CUDA=ON`, pass `--backend auto` (recommended) or `--backend cuda` for large protein batches (`>= 20,000` CDS):

```bash
# Automatic backend selection (uses GPU for >= 20,000 CDS, CPU for smaller inputs)
omnilocus \
  --proteins-dir ./large_cohort_faa \
  -o ./results/cuda_auto \
  --systems all \
  --backend auto \
  --gpu-id 0 \
  --gpu-mem-mb 4096 \
  -t 16

# Explicit GPU mode with MSV-only prefilter (disabling GPU Stage-2 Viterbi)
omnilocus \
  --proteins-dir ./large_cohort_faa \
  -o ./results/cuda_msv \
  --systems defensefinder \
  --backend cuda \
  --gpu-id 0 \
  --no-gpu-viterbi \
  -t 16
```

### 5.7 Extending OmniLocus with Custom HMMER Rules (Three Ways)

OmniLocus supports custom functional locus definitions at three levels of abstraction, from zero-code model packs to custom C++ rule dialects.

#### Method A: Zero-Code Custom MacSyFinder XML + HMMs (`--custom-macsy`)

Prepare a model directory following standard MacSyFinder layout:

```text
my_custom_pack/
├── definitions/
│   └── my_system.xml
└── profiles/
    ├── GeneA.hmm
    └── GeneB.hmm
```

Verify registration and run it standalone or alongside built-in systems:

```bash
# 1. Verify that OmniLocus sees the custom pack as READY
omnilocus \
  --custom-macsy ./my_custom_pack \
  --custom-macsy-name my_operon \
  --list-systems

# 2. Run custom pack together with antiSMASH and DefenseFinder
omnilocus \
  --proteins ./genomes/sample.faa.gz \
  -o ./results/custom_and_builtin \
  --systems antismash,defensefinder \
  --custom-macsy ./my_custom_pack \
  --custom-macsy-name my_operon \
  --custom-macsy-subdir all \
  --coverage-my_operon 0.5 \
  --formats tsv,gff3,macsyfinder \
  -t 8
```

#### Method B: Custom antiSMASH / gutSMASH `.txt` Rules + `.hmm` Profiles (`--data-antismash` / `--data-gutsmash`)

To add or modify Boolean cluster rules without recompiling:

1. Copy the official `hmm_detection/` (antiSMASH) or `gut_hmm_detection/` (gutSMASH) directory to a local workspace (e.g., `./my_antismash_rules/`).
2. Append your custom profile HMM(s) to the HMM library (or place them alongside the existing `.hmm` files) and register their signature bit-score cutoffs in `hmmdetails.txt`.
3. Add or edit a rule file under `cluster_rules/` (e.g., `cluster_rules/my_cluster.txt`) using standard antiSMASH rule syntax (`CATEGORY`, `CUTOFF`, `NEIGHBOURHOOD`, `CONDITIONS`).
4. Point OmniLocus to the customized directory:

```bash
omnilocus \
  -i ./genomes/sample.fna.gz \
  -o ./results/custom_bgc \
  --systems antismash \
  --data-antismash ./my_antismash_rules \
  --strictness relaxed \
  -t 8
```

#### Method C: Implementing a New C++ Rule Dialect (`IRuleLoader`)

For custom rule grammars beyond antiSMASH and MacSyFinder XML, subclass `omnilocus::IRuleLoader` in `include/omnilocus/rule_engine.hpp` and populate `RuleDatabase` (`rules`, `sigs`, `hmm_to_sigs`, `hmm_db_path`, `default_thresholds`):

```cpp
#include "omnilocus/rule_engine.hpp"

class MyCustomRuleLoader final : public omnilocus::IRuleLoader {
public:
    bool load(const std::string& data_dir,
              const std::string& strictness,
              double cutoff_mult,
              double neigh_mult,
              omnilocus::RuleDatabase& out_db) const override {
        // Parse custom rule files in data_dir and populate out_db.rules,
        // out_db.sigs, out_db.hmm_to_sigs, and out_db.hmm_db_path.
        return true;
    }
};
```

Pass the loader to `RuleEngine::load(loader, data_dir, strictness)` (or register a new `SystemProfile` in `src/system_registry.cpp`) to inherit exact quorum pruning, SIMD/CUDA prefiltering, `.olhmm` caching, and all output writers automatically.

---

## 6. Output Files and Schema Reference

### 6.1 Directory Layout

- **Single genome, single system**: outputs are written directly into `-o <out_dir>/` together with `run_metadata.json`.
- **Single genome, multiple systems**: writes `<out_dir>/all_systems_summary.tsv`, `<out_dir>/run_metadata.json`, and per-system subdirectories `<out_dir>/<system_id>/`.
- **Batch mode, single system**: writes `<out_dir>/batch_summary.tsv`, `<out_dir>/run_metadata.json`, and per-genome subdirectories `<out_dir>/<genome_id>/`.
- **Batch mode, multiple systems**: writes `<out_dir>/batch_summary.tsv`, `<out_dir>/run_metadata.json`, and `<out_dir>/<genome_id>/<system_id>/`.

### 6.2 `run_metadata.json`

Written at `<out_dir>/run_metadata.json` after every run. Top-level fields:

| Field | Type | Description |
| :--- | :--- | :--- |
| `version` | string | OmniLocus version (e.g., `"1.0.0"`). |
| `mode` | string | `"SINGLE"` or `"BATCH"`. |
| `backend_requested` | string | Requested `--backend` value (`"cpu"`, `"cuda"`, or `"auto"`). |
| `backend_active` | string | Actual compute backend executed. |
| `simd_active` | string | Active CPU SIMD prefilter kernel name. |
| `threads` | integer | OpenMP thread count (`-t`). |
| `cache_enabled` | boolean | Whether binary `.olhmm` caching was enabled. |
| `cache_dir` | string | Active cache directory (empty string if `--no-cache`). |
| `annotations` | object | `{"smcogs": bool, "resfam": bool}`. |
| `num_genomes` | integer | Total genomes processed. |
| `total_cds` | integer | Total CDSs processed across all genomes. |
| `total_detected` | integer | Total loci detected across all systems and genomes. |
| `orf_time_s` | number | Total ORF loading / Prodigal runtime in seconds. |
| `total_time_s` | number | End-to-end wall-clock runtime in seconds. |
| `systems` | array | Per-system objects containing `id`, `rules`, `total_hmms`, `tier1_hmms`, `total_cds`, `tier2_pairs`, `tier2_pct`, `detected`, `cache_hit`, `hmm_load_s`, `tier1_s`, `tier2_s`, `rules_s`, `write_s`, `annot_s`, and `sys_total_s`. |

### 6.3 Summary Tables (`batch_summary.tsv` and `all_systems_summary.tsv`)

- **`batch_summary.tsv`** (batch mode): `genome`, `system`, `contig`, `region_id`, `start`, `end`, `length`, `products`
- **`all_systems_summary.tsv`** (single-genome multi-system mode): `system`, `contig`, `region_id`, `start`, `end`, `length`, `products`

### 6.4 Per-System `regions.tsv`

Default format (`tsv`). Coordinates are 0-based half-open (`[start, end)`), with `length` computed across the origin when `crosses_origin` is true on circular contigs.

| Column | Description |
| :--- | :--- |
| `contig` | Contig or replicon identifier. |
| `region_id` | 1-based region index within the contig (`region1`, `region2`, ...). |
| `start` | 0-based start coordinate (bp). |
| `end` | 0-based exclusive end coordinate (bp). |
| `length` | Region length in base pairs. |
| `products` | Comma-separated list of detected product/system labels. |

### 6.5 Per-System `regions.gff3`

Default format (`gff3`). Standard 9-column GFF3 (`##gff-version 3`) using 1-based inclusive coordinates (`start + 1` to `end`; origin-crossing circular regions use `contig_len + end` for the GFF3 end coordinate):

```text
##gff-version 3
contig_1	omnilocus	region	12001	48500	.	+	.	ID=contig_1_region1;product=NRPS,T1PKS
```

### 6.6 Per-System `regions.jsonl`

Default format (`jsonl`). One JSON object per line:

```json
{"contig":"contig_1","region_id":"region1","start":12000,"end":48500,"products":["NRPS","T1PKS"]}
```

### 6.7 GenBank Region Files (`<contig>.regionNNN.gbk`)

Enabled via `--export-gbk` or `--formats ...,gbk` (requires nucleotide input). Each detected region is written as a standalone GenBank record containing:
- `LOCUS`, `DEFINITION` (with original `[start:end]` coordinates), and `ACCESSION`.
- A `region` feature (`1..rlen`) carrying `/product="..."`, `/orig_start=`, `/orig_end=`, and optional `/crosses_origin=true`.
- Local `CDS` features (with `/locus_tag` and `/translation`) for all overlapping CDSs.
- Wrapped DNA sequence under `ORIGIN` (concatenated cleanly across the origin for circular contigs).

### 6.8 DefenseFinder-Compatible `defense_finder_systems.tsv`

Enabled via `--formats ...,defensefinder` (or `df`). Exact columns:

| Column | Description |
| :--- | :--- |
| `sys_id` | Unique system identifier (`<contig>_<subtype>_<index>`). |
| `type` | System family prefix before the first `_` in `subtype`. |
| `subtype` | Primary detected product/subtype label. |
| `activity` | Activity classification (`Defense`). |
| `sys_beg` | First overlapping CDS identifier (or `-`). |
| `sys_end` | Last overlapping CDS identifier (or `-`). |
| `protein_in_syst` | Comma-separated CDS identifiers within the locus. |
| `genes_count` | Number of overlapping CDSs in the locus. |
| `name_of_profiles_in_sys` | Comma-separated list of detected product/profile names. |

### 6.9 MacSyFinder-Compatible `best_solution.tsv`

Enabled via `--formats ...,macsyfinder` (or `msf`). Starts with `# omnilocus MacSyFinder-compatible output` followed by the 22-column MacSyFinder v2 header:

`replicon`, `hit_id`, `gene_name`, `hit_pos`, `model_fqn`, `sys_id`, `sys_loci`, `locus_num`, `sys_wholeness`, `sys_score`, `sys_occ`, `hit_gene_ref`, `hit_status`, `hit_seq_len`, `hit_i_eval`, `hit_score`, `hit_profile_cov`, `hit_seq_cov`, `hit_begin_match`, `hit_end_match`, `counterpart`, `used_in`.

### 6.10 Optional `region_annotations.tsv`

Written when `--annotate-smcogs` and/or `--annotate-resfam` is enabled. Reports the best hit per `(CDS, db)` for CDSs overlapping detected regions:

| Column | Description |
| :--- | :--- |
| `contig` | Contig identifier. |
| `region_id` | Region identifier (`region1`, ...). |
| `cds_id` | CDS identifier. |
| `cds_start`, `cds_end`, `strand` | CDS genomic coordinates and strand (`+` or `-`). |
| `db` | Annotation database (`smcogs` or `resfam`). |
| `hmm_name`, `hmm_acc` | Matched HMM profile name and accession (or `-`). |
| `bitscore`, `evalue` | Sequence Forward bit score and E-value. |
| `description` | Functional description (or `-`). |

---

## 7. Performance Tuning, Hardware Guidelines, and Troubleshooting

### 7.1 CPU Thread Scaling Sweet Spots

- **Single genome**: `4` to `8` threads typically saturate HMM scanning and parallel Prodigal on a single bacterial chromosome without OpenMP scheduling overhead.
- **Multi-genome batch (x86-64 servers)**: `16` to `32` threads provide high throughput across chunks. Beyond `32` threads on dual-socket NUMA systems, memory bandwidth and file I/O can become the primary bottleneck; consider running independent shard batches pinned per NUMA socket if scaling beyond 64 cores.
- **Apple Silicon laptops**: set `-t` to the number of performance cores (e.g., `-t 8` on M1 Pro / M2 Pro / M3 Pro) to avoid efficiency-core tail latency.

### 7.2 When to Use CPU SIMD vs. CUDA GPU

| Workload Profile | Recommended Backend | Rationale |
| :--- | :--- | :--- |
| Single genome or small batch (`< 20,000` CDS) | `--backend cpu` (default) | Zero PCIe transfer or GPU initialization latency; CPU AVX-512/AVX2/NEON completes in seconds. |
| Large protein batch (`>= 20,000` CDS) on a CUDA-enabled host | `--backend auto` or `--backend cuda` | Amortizes GPU setup across large profile-by-sequence matrices; `--backend auto` falls back gracefully to CPU if no GPU is present. |
| Systems without NVIDIA GPU or built with `ENABLE_CUDA=OFF` | `--backend cpu` or `--backend auto` | Explicit `--backend cuda` fails fast with exit code `1` when CUDA is unavailable. |

### 7.3 Memory Budgeting with `--batch-chunk-size`

Each chunk holds at most `N` genomes' nucleotide and protein sequences in RAM simultaneously, while HMM indexes are loaded once and shared across all chunks.
- **Default (`--batch-chunk-size 32`)**: keeps peak RSS bounded at $O(1)$ relative to dataset size (typically ~1–2 GB even across 1,000–10,000 genomes).
- **Low-RAM laptops / containers (8–16 GB RAM)**: reduce to `--batch-chunk-size 8` or `16` if needed.
- **High-RAM servers with very fragmented MAGs**: `32` to `64` balances chunk I/O and memory footprint.
- **Disable chunking (`--batch-chunk-size 0`)**: loads all genomes at once; use only for small cohorts.

### 7.4 Contig Length Filtering and Deterministic MWIS Solver Caps

- **Contig length cutoff (`--minlength 1000`)**: Nucleotide FASTA and GenBank inputs skip contigs shorter than `1,000` bp by default (matching antiSMASH). When running MacSyFinder or DefenseFinder models on heavily fragmented MAGs containing `< 1 kb` contigs, pass `--minlength 0` (or supply precomputed `--proteins` / `--proteins-dir`) to retain ultra-short contigs and match official MacSyFinder behavior.
- **Deterministic MacSyFinder/DefenseFinder MWIS fallback caps**: To guarantee bounded worst-case runtime on dense, repetitive genomic islands, OmniLocus enforces three compile-time safety caps in `src/macsyfinder_loader.cpp` (each emits a `WARNING` to `stderr` if triggered):
  - `MAX_EXACT_MWIS_K = 24`: Connected components with at most `24` overlapping candidate systems are solved via exact branch-and-bound Maximum Weight Independent Set (MWIS); larger components fall back deterministically to greedy weight-ordered selection.
  - `MAX_DFS_NODES = 200,000`: Exact MWIS branch-and-bound terminates after exploring `200,000` DFS nodes and returns the best deterministic solution found.
  - `nrc <= 12`: For `multi_loci` models, subset enumeration over regular clusters runs exhaustively up to `12` clusters ($2^{12} = 4,096$ subsets); above `12`, OmniLocus falls back deterministically to evaluating the combined cluster union.

### 7.5 Common Error Messages and Exit Codes

OmniLocus uses standard POSIX exit codes:
- **`0`**: Success (including `--help` and `--list-systems`).
- **`1`**: Configuration, I/O, model-loading, backend, or runtime error (details printed to `stderr` prefixed with `ERROR:`).

| Error Message Pattern | Cause | Resolution |
| :--- | :--- | :--- |
| `Must specify -o <out_dir> and either -i/--proteins (single) or --input-dir/--proteins-dir (batch).` | Missing required input or output flag. | Provide `-o <dir>` and one input source. |
| `Cannot mix single-genome (-i/--proteins) with batch (--input-dir/--proteins-dir) options.` | Both single and batch flags were passed together. | Use either single-genome flags or batch directory flags, not both. |
| `Unknown system '<name>'. Run --list-systems to see available systems.` | Typo in `--systems` or unregistered custom name. | Run `omnilocus --list-systems` to verify exact IDs. |
| `Failed to load rules for '<sys>' from <dir>` / `Failed to load MacSyFinder models for '<sys>' from <dir>` | Model database missing or path incorrect. | Run `bash scripts/setup_models.sh --help`, set `OMNILOCUS_MODELS`/`OMNILOCUS_DB`, or pass `--data-<sys> <dir>`. |
| `CUDA backend requested (...), but this OmniLocus binary was compiled without CUDA support (ENABLE_CUDA=OFF).` | `--backend cuda` used on a CPU-only build. | Rebuild with `-DENABLE_CUDA=ON` on a CUDA host, or rerun with `--backend cpu` or `--backend auto`. |
| `Custom MacSyFinder name '<id>' conflicts with a built-in system ID` | `--custom-macsy-name` matched one of the 7 built-in IDs. | Choose a distinct name via `--custom-macsy-name`. |
| `Output directory is not writable: <dir>` | Insufficient filesystem permissions or read-only mount. | Choose a writable `-o` path (and check Docker `-v` mount permissions). |
| `WARNING: No contigs >= <N> bp found in <file>; producing 0-region output.` | All contigs in an input file were shorter than `--minlength`. | Lower `--minlength` (e.g., `--minlength 500`) if scanning short metagenomic contigs. |

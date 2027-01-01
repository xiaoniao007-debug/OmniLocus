#!/usr/bin/env bash
# Reproducibility driver for OmniLocus v1.0.0:
#   1) Clean out-of-source CMake Release build and 10/10 CTest unit test suite
#   2) Optional multi-system benchmark execution when models and genome cohorts are provided
#   3) Optional statistical analysis regeneration (invokes run_revision_stats.py when source_data/ is present)
#   4) Optional manuscript figure regeneration (invokes scripts/make_fig*.py or scripts/generate_fig*.py when present)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PAPER_ROOT="${PAPER_ROOT:-$(cd "${REPO_ROOT}/../.." 2>/dev/null && pwd || echo "${REPO_ROOT}")}"
BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/build_repro}"
THREADS="${THREADS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8)}"
GENOME_DIR="${GENOME_DIR:-}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/repro_outputs}"
SOURCE_DATA_DIR="${SOURCE_DATA_DIR:-}"
FIG_SCRIPTS_DIR="${FIG_SCRIPTS_DIR:-}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
RUN_BENCH=0
RUN_STATS=0
RUN_FIGURES=0
KEEP_BUILD=0

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Reproduce OmniLocus v1.0.0 build verification, 10-suite CTest unit tests, and
(when accompanying datasets/scripts are present) cohort benchmarks, statistical
analyses, and manuscript figure generation.

Options:
  --build-dir <dir>        Out-of-source build directory (default: ./build_repro)
  --threads <N>            CPU threads for build and benchmarks (default: ${THREADS})
  --genome-dir <dir>       Optional directory of FASTA/GenBank genomes for benchmark stage
  --out-dir <dir>          Output directory for benchmark results (default: ./repro_outputs)
  --source-data-dir <dir>  Optional path to accompanying source_data/ directory
  --fig-scripts-dir <dir>  Optional path to directory containing make_fig*.py / generate_fig*.py
  --run-bench              Run 7-system batch benchmark over --genome-dir (requires installed models)
  --run-stats              Run revision statistical analyses via run_revision_stats.py (requires source_data/)
  --run-figures            Run manuscript figure scripts if present (requires source_data/ + Python plotting deps)
  --keep-build             Keep --build-dir after verification completes
  -h, --help               Show this help message

Environment variables:
  HMMER_PREFIX             Optional HMMER3 install prefix passed to CMake (-DHMMER_PREFIX)
  PYHMMER_LIBS_DIR         Optional pyhmmer.libs directory passed to CMake (-DPYHMMER_LIBS_DIR)
  OMNILOCUS_DB             Path to antiSMASH 8 hmm_detection directory
  OMNILOCUS_MODELS         Path to OmniLocus upstream models root
  OMNILOCUS_TEST_DATA      Optional directory with regression test files
  PYTHON_BIN               Python interpreter for stats/figure stages (default: python3)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --build-dir)       BUILD_DIR="$2"; shift 2 ;;
        --threads)         THREADS="$2"; shift 2 ;;
        --genome-dir)      GENOME_DIR="$2"; shift 2 ;;
        --out-dir)         OUT_DIR="$2"; shift 2 ;;
        --source-data-dir) SOURCE_DATA_DIR="$2"; shift 2 ;;
        --fig-scripts-dir) FIG_SCRIPTS_DIR="$2"; shift 2 ;;
        --run-bench)       RUN_BENCH=1; shift ;;
        --run-stats)       RUN_STATS=1; shift ;;
        --run-figures)     RUN_FIGURES=1; shift ;;
        --keep-build)      KEEP_BUILD=1; shift ;;
        -h|--help)         usage; exit 0 ;;
        *)
            echo "ERROR: Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

echo "=== [1/4] Configuring and building OmniLocus v1.0.0 (${THREADS} threads) ==="
CMAKE_ARGS=(-B "${BUILD_DIR}" -S "${REPO_ROOT}" -DCMAKE_BUILD_TYPE=Release)
if [[ -n "${HMMER_PREFIX:-}" ]]; then
    CMAKE_ARGS+=(-DHMMER_PREFIX="${HMMER_PREFIX}")
fi
if [[ -n "${PYHMMER_LIBS_DIR:-}" ]]; then
    CMAKE_ARGS+=(-DPYHMMER_LIBS_DIR="${PYHMMER_LIBS_DIR}")
fi

cmake "${CMAKE_ARGS[@]}"
cmake --build "${BUILD_DIR}" -j "${THREADS}"

echo "=== [2/4] Running 10-suite CTest verification ==="
ctest --test-dir "${BUILD_DIR}" --output-on-failure

echo "=== [3/4] Checking CLI & optional cohort benchmark stage ==="
"${BUILD_DIR}/omnilocus" --list-systems

if [[ "${RUN_BENCH}" -eq 1 ]]; then
    if [[ -z "${GENOME_DIR}" || ! -d "${GENOME_DIR}" ]]; then
        echo "ERROR: --run-bench requires an existing --genome-dir <dir>." >&2
        exit 1
    fi
    mkdir -p "${OUT_DIR}"
    echo "[reproduce_paper] Running 7-system streaming batch scan (--batch-chunk-size 32) on ${GENOME_DIR} -> ${OUT_DIR}/all_systems"
    /usr/bin/time -p "${BUILD_DIR}/omnilocus" \
        --input-dir "${GENOME_DIR}" \
        -o "${OUT_DIR}/all_systems" \
        --systems all \
        --batch-chunk-size 32 \
        -t "${THREADS}"
    echo "[reproduce_paper] Benchmark outputs and run_metadata.json written to ${OUT_DIR}/all_systems"
else
    echo "[reproduce_paper] Cohort benchmark stage skipped (pass --run-bench --genome-dir <dir> to execute)."
fi

echo "=== [4/4] Optional statistical analyses & manuscript figure regeneration ==="

# Auto-detect source_data/ directory if not explicitly supplied
if [[ -z "${SOURCE_DATA_DIR}" ]]; then
    for cand in "${REPO_ROOT}/source_data" "${PAPER_ROOT}/source_data"; do
        if [[ -d "${cand}" ]]; then
            SOURCE_DATA_DIR="${cand}"
            break
        fi
    done
fi

if [[ "${RUN_STATS}" -eq 1 ]]; then
    STATS_SCRIPT=""
    if [[ -n "${SOURCE_DATA_DIR}" ]]; then
        for cand in \
            "${SOURCE_DATA_DIR}/stats/run_revision_stats.py" \
            "${SOURCE_DATA_DIR}/run_revision_stats.py"; do
            if [[ -f "${cand}" ]]; then
                STATS_SCRIPT="${cand}"
                break
            fi
        done
    fi
    if [[ -n "${STATS_SCRIPT}" ]]; then
        echo "[reproduce_paper] Running statistical analyses: ${STATS_SCRIPT}"
        "${PYTHON_BIN}" "${STATS_SCRIPT}"
    else
        echo "[reproduce_paper] NOTE: run_revision_stats.py not found under source_data/ (standalone software checkout does not bundle cohort source_data). Pass --source-data-dir <dir> after downloading the Zenodo/paper source_data archive."
    fi
else
    echo "[reproduce_paper] Statistical analysis stage skipped (pass --run-stats to invoke run_revision_stats.py when source_data/ is present)."
fi

if [[ "${RUN_FIGURES}" -eq 1 ]]; then
    if [[ -z "${FIG_SCRIPTS_DIR}" ]]; then
        for cand in "${REPO_ROOT}/scripts" "${PAPER_ROOT}/scripts"; do
            if compgen -G "${cand}/make_fig*.py" >/dev/null 2>&1 || compgen -G "${cand}/generate_fig*.py" >/dev/null 2>&1; then
                FIG_SCRIPTS_DIR="${cand}"
                break
            fi
        done
    fi
    if [[ -n "${FIG_SCRIPTS_DIR}" && -d "${FIG_SCRIPTS_DIR}" ]]; then
        shopt -s nullglob
        FIG_SCRIPTS=("${FIG_SCRIPTS_DIR}"/make_fig*.py "${FIG_SCRIPTS_DIR}"/generate_fig*.py)
        shopt -u nullglob
        if [[ "${#FIG_SCRIPTS[@]}" -gt 0 ]]; then
            for fscript in "${FIG_SCRIPTS[@]}"; do
                echo "[reproduce_paper] Generating figure via ${fscript}"
                "${PYTHON_BIN}" "${fscript}"
            done
        else
            echo "[reproduce_paper] NOTE: No make_fig*.py or generate_fig*.py scripts found in ${FIG_SCRIPTS_DIR}."
        fi
    else
        echo "[reproduce_paper] NOTE: Manuscript figure scripts are not bundled in the standalone software tree. Pass --fig-scripts-dir <dir> (with source_data/ present) to regenerate figures."
    fi
else
    echo "[reproduce_paper] Figure generation stage skipped (pass --run-figures when figure scripts and source_data/ are present)."
fi

if [[ "${KEEP_BUILD}" -eq 0 ]]; then
    rm -rf "${BUILD_DIR}"
fi
echo "=== Reproduction workflow finished cleanly ==="

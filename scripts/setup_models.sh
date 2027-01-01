#!/usr/bin/env bash
# Helper script to install or locate official upstream model databases for OmniLocus.
# OmniLocus does not redistribute third-party rule/HMM databases; this script fetches
# official upstream packages into a user-chosen directory (default: ~/.local/share/omnilocus/models).

set -euo pipefail

MODELS_DIR="${OMNILOCUS_MODELS:-${HOME}/.local/share/omnilocus/models}"
INSTALL_MACSY=0
INSTALL_GUTSMASH=0
PRINT_ENV=0

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Locate or install official upstream model packs for OmniLocus.

Options:
  --models-dir <dir>    Target root directory (default: \$OMNILOCUS_MODELS or ~/.local/share/omnilocus/models)
  --install-macsy       Install DefenseFinder, TXSScan, CONJScan, and CasFinder via macsydata
  --install-gutsmash    Sparse-checkout gutSMASH detection rules & HMMs from official GitHub repo
  --print-env           Print shell export statements for OMNILOCUS_* environment variables
  -h, --help            Show this help message

Upstream model installation overview:
  1. antiSMASH 8 (provides antismash rules + HMMs):
       Install antiSMASH 8 in a conda/pip environment and point OMNILOCUS_DB to:
       \$(python3 -c "import antismash, os; print(os.path.join(os.path.dirname(antismash.__file__), 'detection', 'hmm_detection'))")
  2. gutSMASH:
       Use --install-gutsmash or clone https://github.com/victoriapascal/gutsmash
       and point --data-gutsmash to antismash/detection/gut_hmm_detection
  3. DefenseFinder & MacSyFinder model packs (TXSScan, CONJScan, CasFinder):
       Use --install-macsy (requires macsyfinder/macsydata) or download official releases from:
         - https://github.com/mdmparis/defense-finder-models
         - https://github.com/macsy-models/TXSScan
         - https://github.com/macsy-models/CONJScan
         - https://github.com/macsy-models/CasFinder
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --models-dir)
            MODELS_DIR="$2"
            shift 2
            ;;
        --install-macsy)
            INSTALL_MACSY=1
            shift
            ;;
        --install-gutsmash)
            INSTALL_GUTSMASH=1
            shift
            ;;
        --print-env)
            PRINT_ENV=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

mkdir -p "${MODELS_DIR}/macsy"

if [[ "${INSTALL_GUTSMASH}" -eq 1 ]]; then
    if ! command -v git >/dev/null 2>&1; then
        echo "ERROR: git is required for --install-gutsmash" >&2
        exit 1
    fi
    GUT_DEST="${MODELS_DIR}/gutsmash_repo"
    if [[ ! -d "${GUT_DEST}" ]]; then
        echo "[setup_models] Sparse-cloning gutSMASH detection rules into ${GUT_DEST}..."
        git clone --depth 1 --filter=blob:none --sparse \
            https://github.com/victoriapascal/gutsmash.git "${GUT_DEST}"
        git -C "${GUT_DEST}" sparse-checkout set antismash/detection/gut_hmm_detection
    fi
    ln -sfn "${GUT_DEST}/antismash/detection" "${MODELS_DIR}/gutsmash"
    echo "[setup_models] gutSMASH ready at ${MODELS_DIR}/gutsmash/gut_hmm_detection"
fi

if [[ "${INSTALL_MACSY}" -eq 1 ]]; then
    if ! command -v macsydata >/dev/null 2>&1; then
        echo "ERROR: macsydata (from MacSyFinder) is not on PATH." >&2
        echo "Install via: pip install macsyfinder" >&2
        exit 1
    fi
    echo "[setup_models] Installing official MacSyFinder model packs into ${MODELS_DIR}/macsy..."
    macsydata install -t "${MODELS_DIR}/macsy" TXSScan CONJScan CasFinder
    if command -v defense-finder >/dev/null 2>&1; then
        echo "[setup_models] Updating DefenseFinder models..."
        defense-finder update --models-dir "${MODELS_DIR}"
    else
        echo "[setup_models] Note: 'defense-finder' CLI not found; install via 'pip install mdmparis-defense-finder' or clone https://github.com/mdmparis/defense-finder-models into ${MODELS_DIR}/defense-finder-models"
    fi
fi

# Auto-detect antiSMASH 8 hmm_detection if installed in active Python
ANTISMASH_DIR=""
if command -v python3 >/dev/null 2>&1; then
    ANTISMASH_DIR="$(python3 -c 'import os, antismash; print(os.path.join(os.path.dirname(antismash.__file__), "detection", "hmm_detection"))' 2>/dev/null || true)"
fi

if [[ "${PRINT_ENV}" -eq 1 || ( "${INSTALL_MACSY}" -eq 0 && "${INSTALL_GUTSMASH}" -eq 0 ) ]]; then
    echo "# Add the following to your shell profile (~/.bashrc or ~/.zshrc):"
    echo "export OMNILOCUS_MODELS=\"${MODELS_DIR}\""
    if [[ -n "${ANTISMASH_DIR}" ]]; then
        echo "export OMNILOCUS_DB=\"${ANTISMASH_DIR}\""
    else
        echo "# export OMNILOCUS_DB=\"/path/to/antismash/detection/hmm_detection\""
    fi
    echo "export OMNILOCUS_DEFENSEFINDER_MODELS=\"${MODELS_DIR}/defense-finder-models\""
    echo ""
    echo "# Verify model readiness:"
    echo "omnilocus --list-systems"
fi

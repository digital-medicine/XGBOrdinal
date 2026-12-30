#!/usr/bin/env bash
# Reproduces manuscript Experiments 2a and 2b, and the TOC-UCO half of
# the dataset characteristics table (Table 2), completely from
# scratch. Self-contained - runs independently of the other
# reproduce_experiment_*.sh scripts.
#
# The Experiment 2a run alone is 3,300 (unit, dataset, seed)
# combinations, each its own hyperparameter search. The manuscript's
# own numbers were produced with 32 parallel workers on a 32-thread
# machine.
#
# Prerequisites (see README.md "Reproduce everything from scratch"):
#   - the README Setup steps done (environment, requirements.txt, and the GitHub installs,
#     including the OEAB clone in experiments/third_party/OEAB)
#   - TOC-UCO downloaded and extracted into data/TOC-UCO/
#   - TOC-UCO's precomputed baseline predictions (for Experiment 2b)
#     downloaded and extracted into data/TOC-UCO/tocuco_results/
#     - checked separately below and skipped (non-fatal) if missing,
#     since only 2b needs it, not 2a.
#
# Usage:
#   ./reproduce_experiment_2.sh [workers]
# workers defaults to the number of detected CPU cores. Can be run from
# any directory; every path is resolved relative to this script's own
# location, not the caller's working directory. Safe to re-run: the raw
# run is resumable (completed (unit, dataset, seed) combinations are
# never redone); aggregation and table steps always overwrite fresh.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
# shellcheck source=_reproduce_common.sh
source "$SCRIPT_DIR/_reproduce_common.sh"

WORKERS_OVERRIDE="${1:-}"
WORKERS="$(detect_workers)"

if [ ! -f "../data/TOC-UCO/TOC-UCO/metadata.csv" ]; then
    echo "../data/TOC-UCO/TOC-UCO/metadata.csv not found." >&2
    echo "Download and extract TOC-UCO into data/TOC-UCO/ first - see README.md." >&2
    exit 1
fi
HAVE_BASELINE_PREDICTIONS=1
if [ ! -d "../data/TOC-UCO/tocuco_results" ]; then
    HAVE_BASELINE_PREDICTIONS=0
fi

OEAB_DIR="${OEAB_DIR:-$SCRIPT_DIR/third_party/OEAB}"
if [ ! -f "$OEAB_DIR/ordinal_boosting_v3.py" ]; then
    echo "OEAB source not found at $OEAB_DIR." >&2
    echo "Clone it as described in README.md (Setup) first." >&2
    exit 1
fi
export OEAB_DIR

echo "Using $WORKERS parallel workers (pass a number as \$1 to override)."
echo "The manuscript's own numbers were produced with 32 workers on a 32-thread machine."
echo

backup_results "$SCRIPT_DIR/../results" "$SCRIPT_DIR/../results_old"

echo "=================================================================="
echo "Raw model run (Experiment 2a, TOC-UCO)"
echo "=================================================================="
run_step Experiment_2 01_run_experiment_2a.py \
    --workers "$WORKERS" --output-root raw_results/tocuco_experiment_2a --manifest raw_results/tocuco_experiment_2a_manifest.csv

echo "=================================================================="
echo "Aggregation (raw per-unit predictions -> results/ CSVs)"
echo "=================================================================="
run_step Experiment_2 02_aggregate_experiment_2a.py

echo "=================================================================="
echo "Dataset characteristics (Table 2: TOC-UCO)"
echo "=================================================================="
# Before 07 below: it needs
# results/Dataset_Characteristics/dataset_characteristics_tocuco.csv
# for the K column of its per-dataset tables.
run_step utils dataset_characteristics.py --tocuco

echo "=================================================================="
echo "Experiments 2a, 2b tables"
echo "=================================================================="
run_step Experiment_2 03_build_results_table_experiment_2a.py
if [ "$HAVE_BASELINE_PREDICTIONS" -eq 1 ]; then
    run_step Experiment_2 04_compute_experiment_2b_baseline_metrics.py
else
    SKIPPED+=("Experiment_2/04_compute_experiment_2b_baseline_metrics.py")
    echo ">>> SKIPPED (non-fatal): ../data/TOC-UCO/tocuco_results/ not found."
    echo "    Only Experiment 2b needs this - 2a above is unaffected."
    echo "    Experiment 2b is therefore not reproduced; the steps below that need"
    echo "    experiment_2b_results.csv will fail and are listed in the summary."
    echo
fi
run_step Experiment_2 05_analyze_experiment_2b.py
run_step Experiment_2 06_build_appendix_tables_experiment_2a.py
run_step Experiment_2 07_build_per_dataset_tables_experiment_2.py

print_summary

if [ ${#FAILED[@]} -ne 0 ]; then
    exit 1
fi

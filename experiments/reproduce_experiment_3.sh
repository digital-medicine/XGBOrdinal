#!/usr/bin/env bash
# Reproduces manuscript Experiment 3 (the ablation) completely from
# scratch. Self-contained - runs independently of the other
# reproduce_experiment_*.sh scripts. Uses the same TOC-UCO data as
# Experiment 2, but never the baseline predictions (that's Experiment
# 2b only), so this script has no optional/soft data dependency.
#
# The ablation run is 3,960 (unit, dataset, seed) combinations, each
# its own hyperparameter search. The manuscript's own numbers were
# produced with 32 parallel workers on a 32-thread machine.
#
# Prerequisites (see README.md "Reproduce everything from scratch"):
#   - the README Setup steps done (environment, requirements.txt, and the GitHub installs)
#   - TOC-UCO downloaded and extracted into data/TOC-UCO/
#
# Usage:
#   ./reproduce_experiment_3.sh [workers]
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

echo "Using $WORKERS parallel workers (pass a number as \$1 to override)."
echo "The manuscript's own numbers were produced with 32 workers on a 32-thread machine."
echo

backup_results "$SCRIPT_DIR/../results" "$SCRIPT_DIR/../results_old"

echo "=================================================================="
echo "Raw model run (Experiment 3, ablation)"
echo "=================================================================="
run_step Experiment_3 01_run_experiment_3.py \
    --workers "$WORKERS" --output-root raw_results/ablation --manifest raw_results/ablation_manifest.csv

echo "=================================================================="
echo "Aggregation (raw per-unit predictions -> results/ CSVs)"
echo "=================================================================="
run_step Experiment_3 02_aggregate_experiment_3.py

echo "=================================================================="
echo "Experiment 3 tables"
echo "=================================================================="
run_step Experiment_3 03_build_results_table_experiment_3.py
run_step Experiment_3 04_build_appendix_tables_experiment_3.py
run_step Experiment_3 05_analyze_experiment_3_violations.py

print_summary

if [ ${#FAILED[@]} -ne 0 ]; then
    exit 1
fi

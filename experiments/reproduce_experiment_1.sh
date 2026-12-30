#!/usr/bin/env bash
# Reproduces manuscript Experiments 1a, 1b, and 1c, and the ORCA half
# of the dataset characteristics table (Table 1), completely from
# scratch. Self-contained - runs independently of the other
# reproduce_experiment_*.sh scripts, so this still works if ORCA is
# ever the only data source still available.
#
# The ORCA run alone is 4,080 (unit, dataset, seed) combinations, each
# its own hyperparameter search. The manuscript's own numbers were
# produced with 32 parallel workers on a 32-thread machine.
#
# Prerequisites (see README.md "Reproduce everything from scratch"):
#   - the README Setup steps done (environment, requirements.txt, and the GitHub installs,
#     including the OEAB clone in experiments/third_party/OEAB)
#   - the ORCA datasets downloaded and extracted into data/ORCA/
#   - ORCA's precomputed baseline results (for Experiment 1c)
#     downloaded and extracted into data/ORCA/DetailedResultsREVIEW/
#
# Usage:
#   ./reproduce_experiment_1.sh [workers]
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

if [ ! -d "../data/ORCA/datasets-orreview/ordinal-regression" ]; then
    echo "../data/ORCA/datasets-orreview/ordinal-regression not found." >&2
    echo "Download and extract the ORCA datasets into data/ORCA/ first - see README.md." >&2
    exit 1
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
echo "Raw model run (Experiment 1, ORCA)"
echo "=================================================================="
run_step Experiment_1 01_run_experiment_1ab.py \
    --workers "$WORKERS" --output-root raw_results/orca --manifest raw_results/orca_manifest.csv

echo "=================================================================="
echo "Aggregation (raw per-unit predictions -> results/ CSVs)"
echo "=================================================================="
run_step Experiment_1 02_aggregate_experiment_1ab.py

echo "=================================================================="
echo "Dataset characteristics (Table 1: ORCA)"
echo "=================================================================="
# Before 05 below: it needs
# results/Dataset_Characteristics/dataset_characteristics_orca.csv for
# the K column of its per-dataset tables.
run_step utils dataset_characteristics.py --orca

echo "=================================================================="
echo "Experiments 1a, 1b, 1c tables"
echo "=================================================================="
run_step Experiment_1 03_build_results_tables_experiment_1ab.py
run_step Experiment_1 04_analyze_experiment_1c.py
run_step Experiment_1 05_build_appendix_tables_experiment_1.py

print_summary

if [ ${#FAILED[@]} -ne 0 ]; then
    exit 1
fi

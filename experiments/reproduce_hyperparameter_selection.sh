#!/usr/bin/env bash
# Reproduces the Hyperparameter Selection appendix tables
# (tab:selection-alpha-alignment, tab:selection-base-grid). Genuinely
# spans Experiments 1 and 2 - one of the two tables has a row each for
# their own alpha/alignment selection frequency, side by side - so
# this can't be attributed to either experiment's own script the way
# Table 1/Table 2 (dataset characteristics) can. Needs
# reproduce_experiment_1.sh and reproduce_experiment_2.sh to have each
# already been run at least once (their own aggregation step is what
# writes the CSVs this reads from results/Hyperparameter_Selection/) -
# checked below, with a clear message rather than a raw traceback if
# either is missing.
#
# Writes nothing to disk itself - both tables print to the terminal -
# so there's no results/ to back up here.
#
# Usage:
#   ./reproduce_hyperparameter_selection.sh
# Can be run from any directory; every path is resolved relative to
# this script's own location, not the caller's working directory.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
# shellcheck source=_reproduce_common.sh
source "$SCRIPT_DIR/_reproduce_common.sh"

HP_DIR="$SCRIPT_DIR/../results/Hyperparameter_Selection"
MISSING=()
for f in orca_selection_frequency.csv orca_xgbordinalv2_alpha_alignment_frequency.csv xgbordinalv2_alpha_alignment_frequency.csv; do
    if [ ! -f "$HP_DIR/$f" ]; then
        MISSING+=("$f")
    fi
done
if [ ${#MISSING[@]} -ne 0 ]; then
    echo "Missing from results/Hyperparameter_Selection/:" >&2
    for f in "${MISSING[@]}"; do
        echo "  - $f" >&2
    done
    echo "Run reproduce_experiment_1.sh and reproduce_experiment_2.sh first" >&2
    echo "(at least through their own aggregation step) to produce these." >&2
    exit 1
fi

echo "=================================================================="
echo "Hyperparameter Selection appendix tables"
echo "=================================================================="
run_step utils build_appendix_hyperparameter_selection_tables.py

print_summary

if [ ${#FAILED[@]} -ne 0 ]; then
    exit 1
fi

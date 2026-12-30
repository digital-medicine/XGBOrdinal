#!/usr/bin/env bash
# Reproduces manuscript Experiment 4 (runtime and memory) completely
# from scratch. Self-contained - runs independently of the other
# reproduce_experiment_*.sh scripts, and needs neither ORCA nor
# TOC-UCO: the synthetic Q sweep this runs uses only generated data.
#
# Strictly serial by design (see 01_run_experiment_4.py's own
# docstring) - no worker parallelism, so the $1 argument other
# reproduce_experiment_*.sh scripts accept is ignored here; kept as a
# no-op parameter only so reproduce_from_scratch.sh can call every
# reproduce_experiment_*.sh script the same way.
#
# Prerequisites: the README Setup steps done (environment,
# requirements.txt, and the GitHub installs, including the OEAB clone in
# experiments/third_party/OEAB). No data download needed.
#
# Usage:
#   ./reproduce_experiment_4.sh
# Can be run from any directory; every path is resolved relative to
# this script's own location, not the caller's working directory.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
# shellcheck source=_reproduce_common.sh
source "$SCRIPT_DIR/_reproduce_common.sh"

OEAB_DIR="${OEAB_DIR:-$SCRIPT_DIR/third_party/OEAB}"
if [ ! -f "$OEAB_DIR/ordinal_boosting_v3.py" ]; then
    echo "OEAB source not found at $OEAB_DIR." >&2
    echo "Clone it as described in README.md (Setup) first." >&2
    exit 1
fi
export OEAB_DIR

backup_results "$SCRIPT_DIR/../results" "$SCRIPT_DIR/../results_old"

echo "=================================================================="
echo "Experiment 4 (runtime and memory)"
echo "=================================================================="
run_step Experiment_4 01_run_experiment_4.py
run_step Experiment_4 02_report_experiment_4.py

print_summary

if [ ${#FAILED[@]} -ne 0 ]; then
    exit 1
fi

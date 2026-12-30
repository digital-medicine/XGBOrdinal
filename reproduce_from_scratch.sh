#!/usr/bin/env bash
# Reproduces every manuscript result completely from scratch: calls
# reproduce_experiment_1.sh, _2.sh, _3.sh, and _4.sh in turn (each
# fully self-contained - see their own headers), then
# reproduce_hyperparameter_selection.sh (spans Experiments 1 and 2 -
# one of its two tables has a row each for their own selection
# frequency, side by side, so it can't be attributed to just one).
#
# By default, runs all four experiments. Pass --experiments to run a
# subset instead - e.g. if a data source is ever unavailable, or you
# only need to redo one experiment:
#   ./reproduce_from_scratch.sh --experiments 1,3
# When ORCA or TOC-UCO is genuinely unavailable, running the affected
# reproduce_experiment_*.sh script(s) directly (or via --experiments
# here) is the way to still reproduce everything that IS derivable from
# what remains.
#
# Prerequisites: see each reproduce_experiment_*.sh's own header, and
# README.md "Reproduce everything from scratch".
#
# Usage:
#   ./reproduce_from_scratch.sh [workers] [--experiments 1,2,3,4]
# workers defaults to the number of detected CPU cores, passed through
# to every selected experiment's own script (ignored by
# reproduce_experiment_4.sh, which is strictly serial). --experiments
# defaults to 1,2,3,4 (order given does not matter - always runs
# 1, then 2, then 3, then 4). Can be run from any directory; every path
# is resolved relative to this script's own location, not the caller's
# working directory.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXPERIMENTS_DIR="$SCRIPT_DIR/experiments"
cd "$SCRIPT_DIR"
# shellcheck source=experiments/_reproduce_common.sh
source "$EXPERIMENTS_DIR/_reproduce_common.sh"

WORKERS_ARG=""
EXPERIMENTS="1,2,3,4"
while [ $# -gt 0 ]; do
    case "$1" in
        --experiments)
            EXPERIMENTS="$2"
            shift 2
            ;;
        --experiments=*)
            EXPERIMENTS="${1#--experiments=}"
            shift
            ;;
        *)
            WORKERS_ARG="$1"
            shift
            ;;
    esac
done

experiment_selected() {
    # $1 = experiment number to test against the comma-separated
    # EXPERIMENTS list, e.g. "1,3" - substring match padded with
    # leading/trailing commas so "1" doesn't also match "10" etc. (not
    # a real concern with only 1-4, but cheap to do right).
    case ",$EXPERIMENTS," in
        *",$1,"*) return 0 ;;
        *) return 1 ;;
    esac
}

# Done here, once, rather than leaving each reproduce_experiment_*.sh
# to do its own: backup_results' guard is exported, so the four
# scripts below (each invoked as its own subprocess) inherit it and
# skip their own call - without this, Experiment 2's own call would
# wipe Experiment 1's just-produced output before Experiment 3 even
# starts.
backup_results "$SCRIPT_DIR/results" "$SCRIPT_DIR/results_old"

for n in 1 2 3 4; do
    if ! experiment_selected "$n"; then
        echo "Skipping Experiment $n (not in --experiments $EXPERIMENTS)."
        continue
    fi
    echo "=================================================================="
    echo "Experiment $n (reproduce_experiment_$n.sh)"
    echo "=================================================================="
    "$EXPERIMENTS_DIR/reproduce_experiment_$n.sh" "$WORKERS_ARG"
    if [ $? -ne 0 ]; then
        FAILED+=("reproduce_experiment_$n.sh")
    fi
    echo
done

echo "=================================================================="
echo "Hyperparameter Selection (reproduce_hyperparameter_selection.sh)"
echo "=================================================================="
"$EXPERIMENTS_DIR/reproduce_hyperparameter_selection.sh"
if [ $? -ne 0 ]; then
    FAILED+=("reproduce_hyperparameter_selection.sh")
fi

print_summary

if [ ${#FAILED[@]} -ne 0 ]; then
    exit 1
fi

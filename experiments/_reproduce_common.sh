#!/usr/bin/env bash
# Shared helpers for reproduce_experiment_1.sh, _2.sh, _3.sh, _4.sh, and
# reproduce_from_scratch.sh - not meant to be run directly, only
# sourced. Each of those five scripts sources this fresh in its own
# process, so FAILED/SKIPPED below are always that process's own, even
# when reproduce_from_scratch.sh runs the other four as subprocesses.

# Python warnings are suppressed in every step (including the worker
# processes the run engine spawns, which inherit this environment).
export PYTHONWARNINGS=ignore

FAILED=()
SKIPPED=()

detect_workers() {
    echo "${WORKERS_OVERRIDE:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || nproc 2>/dev/null || echo 4)}"
}

run_step() {
    # $1 = folder (relative to the calling script), $2 = script filename, $3.. = its own args
    local dir="$1"
    local script="$2"
    shift 2
    echo "--- $dir/$script $* ---"
    (cd "$dir" && python3 "$script" "$@")
    local status=$?
    if [ "$status" -ne 0 ]; then
        FAILED+=("$dir/$script")
        echo ">>> FAILED: $dir/$script (exit $status)"
    fi
    echo
}

backup_results() {
    # Moves the existing results/ to results_old/ (overwriting any
    # results_old/ left by a previous run - one generation of backup,
    # not a history), then leaves a genuinely empty results/ behind -
    # no subfolders at all. Every aggregation/table/figure step
    # downstream creates its own output directory (os.makedirs(...,
    # exist_ok=True)) right before it writes, so nothing needs to
    # pre-exist. This means a step that isn't run this time (an
    # unselected experiment, a skipped step) leaves its results/
    # subfolder simply ABSENT rather than stale - the fresh results/
    # only ever contains what THIS run actually produced.
    #
    # Runs at most once per invocation, even across the several
    # scripts that each call this: the guard below is exported, so a
    # script invoked as a subprocess (e.g. by reproduce_from_scratch.sh)
    # inherits it and skips its own call, letting output accumulate
    # across the whole invocation instead of each script wiping the
    # previous one's.
    if [ -n "${REPRODUCE_RESULTS_PREPARED:-}" ]; then
        return 0
    fi
    export REPRODUCE_RESULTS_PREPARED=1

    local results_dir="$1"
    local results_old_dir="$2"
    if [ -d "$results_dir" ]; then
        echo "=================================================================="
        echo "Moving existing results/ to results_old/ before regenerating"
        echo "(overwriting any results_old/ left by a previous run)"
        echo "=================================================================="
        rm -rf "$results_old_dir"
        mv "$results_dir" "$results_old_dir"
        echo
    fi
    mkdir -p "$results_dir"
}

print_summary() {
    echo "=================================================================="
    if [ ${#FAILED[@]} -eq 0 ]; then
        echo "All required steps completed successfully."
    else
        echo "The following steps FAILED:"
        for f in "${FAILED[@]}"; do
            echo "  - $f"
        done
    fi
    if [ ${#SKIPPED[@]} -ne 0 ]; then
        echo "Skipped (non-fatal, see above for why):"
        for s in "${SKIPPED[@]}"; do
            echo "  - $s"
        done
    fi
    echo "=================================================================="
}

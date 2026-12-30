"""
Shared run engine behind every experiment's own entry-point script
(Experiment_1/01_run_experiment_1ab.py, Experiment_2/01_run_experiment_2a.py,
Experiment_3/01_run_experiment_3.py). Three concerns in one file, each
single-purpose glue around the one before it: build_tasks() enumerates
a named run's (protocol, unit, dataset, seed) work items; run_parallel()
executes them through a resumable, atomic process pool; summarize()
reads the result back off disk to answer "finished or not." run()/cli()
wire the three together for each experiment's own entry-point script.

THE INVARIANT (run_parallel): parallelism only across whole run units,
never inside one. Each worker is a separate OS PROCESS (not a thread)
executing one (protocol, unit, dataset, seed) at a time from a shared
work queue.

Thread pinning: the four env vars below are set as the FIRST lines of
this file, before numpy/pandas/sklearn/xgboost/lightgbm are imported
anywhere - required because with multiprocessing's "spawn" start
method each worker re-executes this module from the top, so anything
after these lines still runs before the heavy imports happen. Belt and
suspenders on top of the explicit n_jobs=1/nthread=1 already set on
every estimator in tocuco_runner.py/orca_runner.py.

Safe to re-run: run_parallel's skip_existing=True means a completed
unit is never redone - runs are resumable and idempotent.

Not meant to be run directly: build_tasks/run_parallel/run() are invoked
by each experiment's own 01_run_experiment_*.py.
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import shutil
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from dataset_lists import ABLATION_UNITS, ORCA_17, ORCA_UNITS, TOC_UCO_22, TOCUCO_EXPERIMENT_2A_UNITS  # noqa: E402

TOCUCO_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "TOC-UCO", "TOC-UCO")
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))

N_SEEDS_TOCUCO = 30  # seeds 0..29
N_SPLITS_ORCA = 30  # splits 0..29 (seed = split_index + 1 on disk)

RUN_SPECS = {
    "ablation": {"protocol": "tocuco", "units": ABLATION_UNITS, "datasets": TOC_UCO_22, "n_seeds": N_SEEDS_TOCUCO},
    "tocuco_experiment_2a": {"protocol": "tocuco", "units": TOCUCO_EXPERIMENT_2A_UNITS, "datasets": TOC_UCO_22, "n_seeds": N_SEEDS_TOCUCO},
    "orca": {"protocol": "orca", "units": ORCA_UNITS, "datasets": ORCA_17, "n_seeds": N_SPLITS_ORCA},
}


# ---------------------------------------------------------------------
# Task enumeration
# ---------------------------------------------------------------------

def build_tasks(run_name, output_root):
    spec = RUN_SPECS[run_name]
    return [
        (spec["protocol"], unit, dataset, seed_or_split, output_root)
        for unit in spec["units"]
        for dataset in spec["datasets"]
        for seed_or_split in range(spec["n_seeds"])
    ]


# ---------------------------------------------------------------------
# Parallel execution (resumable, atomic per-unit commit)
# ---------------------------------------------------------------------

def unit_is_complete(protocol, final_output_root, unit_name, dataset, seed_or_split):
    """A unit is complete iff its hyperparameter_configuration_seed_N.csv
    exists - the last thing run_unit writes in both runners, so its
    presence is a genuine completion marker rather than a started-but-
    interrupted unit.

    orca_runner.py's `seed` is 1-based (seed = split_index + 1), while
    tocuco_runner.py's `seed` is exactly `seed_or_split` (0-based) -
    checking the wrong one silently breaks resumability, since the file
    is real but under a different name than the one checked."""
    seed = seed_or_split + 1 if protocol == "orca" else seed_or_split
    return os.path.exists(
        os.path.join(final_output_root, unit_name, dataset, f"hyperparameter_configuration_seed_{seed}.csv")
    )


def _run_one_task(task_and_workers):
    """Runs inside a worker process. Writes to an ISOLATED temp
    directory; the driver commits it atomically only after this
    returns OK - unit output is written atomically (temp
    directory, then move) - a worker killed mid-unit leaves its temp
    dir orphaned and never committed, so resume logic can never mistake
    a partial unit for a completed one."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

    task, n_workers = task_and_workers
    protocol, unit_name, dataset, seed_or_split, final_output_root = task
    sys.path.insert(0, _SRC_DIR)
    tmp_root = tempfile.mkdtemp(prefix=f"unit_{unit_name}_{dataset}_{seed_or_split}_")
    t0 = time.time()
    try:
        if protocol == "tocuco":
            from tocuco_runner import run_unit
            run_unit(unit_name, dataset, seed_or_split, TOCUCO_ROOT, tmp_root, worker_count=n_workers)
        elif protocol == "orca":
            from orca_runner import run_unit
            run_unit(unit_name, dataset, seed_or_split, tmp_root, worker_count=n_workers)
        else:
            raise ValueError(f"Unknown protocol {protocol!r}")
        return {
            "status": "OK", "protocol": protocol, "unit": unit_name, "dataset": dataset,
            "seed_or_split": seed_or_split, "time_s": time.time() - t0, "tmp_root": tmp_root,
            "final_output_root": final_output_root, "worker_pid": os.getpid(),
        }
    except Exception as e:
        shutil.rmtree(tmp_root, ignore_errors=True)
        return {
            "status": "FAIL", "protocol": protocol, "unit": unit_name, "dataset": dataset,
            "seed_or_split": seed_or_split, "time_s": time.time() - t0,
            "error_type": type(e).__name__, "error": str(e)[:500],
            "traceback": traceback.format_exc(), "worker_pid": os.getpid(),
        }


def _commit_atomic(result):
    """Moves a completed unit's temp output into its final location.
    Called only in the driver process, only for a task that already
    returned OK - this move itself is the atomic step."""
    tmp_root = result["tmp_root"]
    final_root = result["final_output_root"]
    for unit_dir in os.listdir(tmp_root):
        src_unit = os.path.join(tmp_root, unit_dir)
        dst_unit = os.path.join(final_root, unit_dir)
        os.makedirs(dst_unit, exist_ok=True)
        for dataset_dir in os.listdir(src_unit):
            src_ds = os.path.join(src_unit, dataset_dir)
            dst_ds = os.path.join(dst_unit, dataset_dir)
            if not os.path.exists(dst_ds):
                shutil.move(src_ds, dst_ds)
                continue
            # dst_ds already exists (another seed of this unit/dataset
            # already committed) - merge in the new, disjoint items only
            # (predictions_by_seed/seed_N and
            # hyperparameter_configuration_seed_N.csv are unique per
            # task, so there is never an actual name collision here).
            for item in os.listdir(src_ds):
                s, d = os.path.join(src_ds, item), os.path.join(dst_ds, item)
                if os.path.isdir(s) and os.path.isdir(d):
                    for sub in os.listdir(s):
                        shutil.move(os.path.join(s, sub), os.path.join(d, sub))
                else:
                    shutil.move(s, d)
    shutil.rmtree(tmp_root, ignore_errors=True)


def run_parallel(tasks, n_workers, manifest_path, skip_existing=True):
    """tasks: list of (protocol, unit_name, dataset, seed_or_split, final_output_root).
    Resumable: tasks whose output already exists are skipped, not
    re-run and not double-counted as failures or successes."""
    if skip_existing:
        pending = [
            t for t in tasks if not unit_is_complete(t[0], t[4], t[1], t[2], t[3])
        ]
        skipped = len(tasks) - len(pending)
    else:
        pending, skipped = list(tasks), 0

    total = len(tasks)
    completed = total - len(pending)
    failures = []

    while pending:
        try:
            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                futures = {executor.submit(_run_one_task, (t, n_workers)): t for t in pending}
                pending = []
                for future in as_completed(futures):
                    task = futures[future]
                    try:
                        result = future.result()
                    except BrokenProcessPool:
                        # this future's worker (or a sibling in the same
                        # pool) died - OOM kill included. Record it and
                        # keep going; do not lose the batch.
                        completed += 1
                        failures.append(
                            {
                                "protocol": task[0], "unit": task[1], "dataset": task[2],
                                "seed_or_split": task[3], "error_type": "BrokenProcessPool",
                                "error": "worker process died (possible OOM kill)",
                                "traceback": "",
                            }
                        )
                        print(f"[{completed}/{total}] WORKER DIED {task[1]} {task[2]} seed={task[3]}")
                        continue

                    completed += 1
                    if result["status"] == "OK":
                        _commit_atomic(result)
                        print(
                            f"[{completed}/{total}] OK {result['unit']} {result['dataset']} "
                            f"seed={result['seed_or_split']} ({result['time_s']:.2f}s, pid={result['worker_pid']})"
                        )
                    else:
                        failures.append(result)
                        print(
                            f"[{completed}/{total}] FAIL {result['unit']} {result['dataset']} "
                            f"seed={result['seed_or_split']}: {result['error_type']}: {result['error']}"
                        )
        except BrokenProcessPool:
            # The pool broke while futures were still outstanding - every
            # task not yet marked done above is unaccounted for. Record
            # each once and stop; a fresh invocation of this same command
            # picks them up via skip_existing/resume rather than retrying
            # in-process.
            remaining_tasks = [futures[f] for f in futures if not f.done()]
            for task in remaining_tasks:
                completed += 1
                failures.append(
                    {
                        "protocol": task[0], "unit": task[1], "dataset": task[2],
                        "seed_or_split": task[3], "error_type": "BrokenProcessPool",
                        "error": "worker pool broke before this unit's result was retrieved",
                        "traceback": "",
                    }
                )
            print(f"Worker pool broke with {len(remaining_tasks)} units unaccounted for - "
                  f"logged to manifest. Re-run this command to retry them (resumable).")
            pending = []  # stop; do not auto-retry in-process

    print(f"\n{skipped} already-complete units skipped, {len(failures)}/{total} FAILED, "
          f"{total - skipped - len(failures)} newly succeeded.")
    if failures:
        pd.DataFrame(failures).to_csv(manifest_path, index=False)
        print(f"Manifest: {manifest_path}")
    return failures


# ---------------------------------------------------------------------
# Post-run status summary (reads file existence + the failure manifest
# only - never opens a prediction file)
# ---------------------------------------------------------------------

def summarize(run_name, output_root, manifest_path, summary_path):
    """Answers "finished or not" for a named run, any time after it
    starts - including while it's still running. Reuses build_tasks for
    the same (protocol, unit, dataset, seed) enumeration run_parallel
    itself works from; output_root is dropped from each tuple since
    completion here is checked by path, not carried on the task."""
    tasks = [
        (protocol, unit, dataset, seed_or_split)
        for protocol, unit, dataset, seed_or_split, _ in build_tasks(run_name, output_root)
    ]

    manifest_failed = set()
    if manifest_path and os.path.exists(manifest_path):
        mf = pd.read_csv(manifest_path)
        for _, r in mf.iterrows():
            manifest_failed.add((r["protocol"], r["unit"], r["dataset"], r["seed_or_split"]))

    rows = []
    for protocol, unit, dataset, seed_or_split in tasks:
        seed = seed_or_split + 1 if protocol == "orca" else seed_or_split
        config_path = os.path.join(output_root, unit, dataset, f"hyperparameter_configuration_seed_{seed}.csv")
        if os.path.exists(config_path):
            status = "OK"
        elif (protocol, unit, dataset, seed_or_split) in manifest_failed:
            status = "FAILED"
        else:
            status = "MISSING"
        rows.append({"unit": unit, "dataset": dataset, "seed_or_split": seed_or_split, "status": status})

    df = pd.DataFrame(rows)
    total = len(df)
    n_ok = int((df["status"] == "OK").sum())
    n_failed = int((df["status"] == "FAILED").sum())
    n_missing = int((df["status"] == "MISSING").sum())

    lines = [
        f"Run summary: {run_name}",
        f"Output root: {output_root}",
        f"Manifest: {manifest_path if manifest_path else '(none given)'}",
        "",
        f"Total expected units: {total}",
        f"Completed (OK):  {n_ok} ({100 * n_ok / total:.1f}%)",
        f"Failed (in manifest): {n_failed}",
        f"Missing (not complete, not in manifest - still running or lost): {n_missing}",
        "",
        "FINISHED" if n_ok == total else ("STILL RUNNING / INCOMPLETE" if n_missing > 0 else "FINISHED WITH FAILURES"),
        "",
        "Per unit (OK / FAILED / MISSING):",
        df.groupby("unit")["status"].value_counts().unstack(fill_value=0).to_string(),
        "",
        "Per dataset (OK / FAILED / MISSING):",
        df.groupby("dataset")["status"].value_counts().unstack(fill_value=0).to_string(),
    ]
    text = "\n".join(lines)

    if summary_path:
        with open(summary_path, "w") as f:
            f.write(text)
    print(text)
    return df


# ---------------------------------------------------------------------
# Orchestration + CLI wiring for each experiment's own entry-point script
# ---------------------------------------------------------------------

def run(run_name, workers, output_root, manifest):
    """Run one of RUN_SPECS's named runs end to end: build its task
    list, execute it in parallel, then write a completion summary."""
    os.makedirs(output_root, exist_ok=True)
    tasks = build_tasks(run_name, output_root)
    print(f"{run_name}: {len(tasks)} total units, {workers} workers, output -> {output_root}")

    run_parallel(tasks, workers, manifest, skip_existing=True)

    summarize(run_name, output_root, manifest, os.path.join(output_root, f"{run_name}_summary.txt"))


def cli(allowed_runs, prog_description):
    """Shared argparse wiring for an entry-point script scoped to a
    subset of RUN_SPECS's run names (allowed_runs)."""
    p = argparse.ArgumentParser(description=prog_description)
    if len(allowed_runs) > 1:
        p.add_argument("run", choices=allowed_runs)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--output-root", required=True)
    p.add_argument("--manifest", required=True)
    args = p.parse_args()
    run_name = args.run if len(allowed_runs) > 1 else allowed_runs[0]
    run(run_name, args.workers, args.output_root, args.manifest)

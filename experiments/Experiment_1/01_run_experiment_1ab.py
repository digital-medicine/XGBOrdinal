"""
Entry point for Experiments 1a and 1b.

Both share one underlying run: XGBOrdinalV2 (and the other ORCA-side
methods) are fit once on the ORCA benchmark, then reported against two
different comparison sets - 1a (direct, ordinal alternatives) and 1b
(direct, other XGBoost wrappers). That single run is executed here;
02_aggregate_experiment_1ab.py splits its output into the
experiment_1a_results.csv / experiment_1b_results.csv tables that this
folder's other scripts build from.

Experiment 1c is not run from here: it needs no model run of its own,
only XGBOrdinalV2's numbers (reused from experiment_1b_results.csv) and
a comparison against ../../data/ORCA/DetailedResultsREVIEW/Real/csv/ -
see 04_analyze_experiment_1c.py, which does that comparison and is 1c's
actual entry point.

Usage:
  python3 01_run_experiment_1ab.py --workers N \
      --output-root raw_results/orca --manifest raw_results/orca_manifest.csv

Safe to re-run: completed (dataset, method, seed) units are never redone.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "utils"))
from run_engine import cli  # noqa: E402

if __name__ == "__main__":
    cli(allowed_runs=["orca"], prog_description=__doc__)

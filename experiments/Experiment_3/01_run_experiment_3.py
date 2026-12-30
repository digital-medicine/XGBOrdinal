"""
Entry point for Experiment 3 (the ablation).

Fits XGBOrdinalV2's six alpha/alignment arms (alpha in {0,1,2} x
alignment in {monotonic, normalized}, each fixed rather than searched)
on the 22 TOC-UCO datasets, through the exact same TOC-UCO-protocol
engine as Experiment 2a (../utils/tocuco_runner.py), just with a
different unit list. 02_aggregate_experiment_3.py then turns this run's
raw per-unit output into experiment_3_results.csv.

Usage:
  python3 01_run_experiment_3.py --workers N \
      --output-root raw_results/ablation --manifest raw_results/ablation_manifest.csv

Safe to re-run: completed (dataset, arm, seed) units are never redone.
Needs TOC-UCO data downloaded locally first - see the top-level README.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "utils"))
from run_engine import cli  # noqa: E402

if __name__ == "__main__":
    cli(allowed_runs=["ablation"], prog_description=__doc__)

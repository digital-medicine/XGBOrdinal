"""
Entry point for Experiment 2a (TOC-UCO, direct comparison).

Fits XGBOrdinalV2 (tuned) plus the four ordinal alternatives (OGBoost,
ordinalgbt, ordinal decision tree, OEAB) on the 22 TOC-UCO datasets.
02_aggregate_experiment_2a.py then turns this run's raw per-unit output
into experiment_2a_results.csv.

Usage:
  python3 01_run_experiment_2a.py --workers N \
      --output-root raw_results/tocuco_experiment_2a --manifest raw_results/tocuco_experiment_2a_manifest.csv

Safe to re-run: completed (dataset, method, seed) units are never redone.
Needs TOC-UCO data downloaded locally first - see the top-level README.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "utils"))
from run_engine import cli  # noqa: E402

if __name__ == "__main__":
    cli(allowed_runs=["tocuco_experiment_2a"], prog_description=__doc__)

"""
Aggregation over the "ablation" raw run output. Prediction-loading and
metric-computation logic lives in ../utils/tocuco_aggregation_common.py.

No selection-frequency table is produced here: every ablation arm
fixes alpha/alignment rather than searching them, so there is nothing
to tally a selection frequency over.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "utils"))
from aggregation_common import load_manifest_failures  # noqa: E402
from dataset_lists import ABLATION_UNITS, TOC_UCO_22  # noqa: E402
from tocuco_aggregation_common import build_result_table, make_n_classes_cache  # noqa: E402

ABLATION_ROOT = os.path.join(os.path.dirname(__file__), "raw_results", "ablation")
ABLATION_MANIFEST = os.path.join(os.path.dirname(__file__), "raw_results", "ablation_manifest.csv")
EXPERIMENT_3_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "Experiment_3")
TOCUCO_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "TOC-UCO", "TOC-UCO")

SEEDS = list(range(30))  # 0-based, matches tocuco_runner.py directly


def main():
    os.makedirs(EXPERIMENT_3_DIR, exist_ok=True)
    ablation_failures = load_manifest_failures(ABLATION_MANIFEST)
    print(f"Loaded {len(ablation_failures)} ablation failures")

    n_classes_for = make_n_classes_cache(TOCUCO_ROOT)
    print("Building Experiment 3 (ablation)...")
    experiment_3, n_padded = build_result_table(
        ABLATION_ROOT, ABLATION_UNITS, TOC_UCO_22, SEEDS, ablation_failures, n_classes_for,
    )
    experiment_3.to_csv(os.path.join(EXPERIMENT_3_DIR, "experiment_3_results.csv"), index=False)
    print(f"Experiment 3 table: {experiment_3.shape[0]} rows")
    print(f"\n{n_padded} proba loads were padded (see aggregation_common.py's docstring for why this can happen).")

    unexplained = experiment_3[experiment_3["missing_reasons"].str.contains("UNEXPLAINED", na=False)]
    if not unexplained.empty:
        print(f"\n*** experiment_3: {len(unexplained)} UNEXPLAINED missing cells - see rows below ***")
        print(unexplained[["unit", "dataset", "missing_reasons"]].to_string(index=False))


if __name__ == "__main__":
    main()

"""
Aggregation over the "tocuco_experiment_2a" raw run output (Experiment
2a only). Prediction-loading and metric-computation logic lives in
../utils/tocuco_aggregation_common.py.

Also produces the XGBOrdinalV2 alpha/alignment selection-frequency
table. TOC-UCO base-grid frequencies are not persisted - unused
downstream.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "utils"))
from aggregation_common import load_manifest_failures  # noqa: E402
from dataset_lists import TOC_UCO_22, TOCUCO_EXPERIMENT_2A_UNITS  # noqa: E402
from tocuco_aggregation_common import (  # noqa: E402
    build_result_table,
    build_selection_frequency_table,
    make_n_classes_cache,
)

EXPERIMENT_2A_ROOT = os.path.join(os.path.dirname(__file__), "raw_results", "tocuco_experiment_2a")
EXPERIMENT_2A_MANIFEST = os.path.join(os.path.dirname(__file__), "raw_results", "tocuco_experiment_2a_manifest.csv")
EXPERIMENT_2A_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "Experiment_2a")
HYPERPARAM_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "Hyperparameter_Selection")
TOCUCO_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "TOC-UCO", "TOC-UCO")

SEEDS = list(range(30))  # 0-based, matches tocuco_runner.py directly


def main():
    os.makedirs(EXPERIMENT_2A_DIR, exist_ok=True)
    os.makedirs(HYPERPARAM_DIR, exist_ok=True)
    experiment_2a_failures = load_manifest_failures(EXPERIMENT_2A_MANIFEST)
    print(f"Loaded {len(experiment_2a_failures)} Experiment 2a failures")

    n_classes_for = make_n_classes_cache(TOCUCO_ROOT)
    print("Building Experiment 2a (TOC-UCO comparison)...")
    experiment_2a, n_padded = build_result_table(
        EXPERIMENT_2A_ROOT, TOCUCO_EXPERIMENT_2A_UNITS, TOC_UCO_22, SEEDS, experiment_2a_failures, n_classes_for,
    )
    experiment_2a.to_csv(os.path.join(EXPERIMENT_2A_DIR, "experiment_2a_results.csv"), index=False)
    print(f"Experiment 2a table: {experiment_2a.shape[0]} rows")
    print(f"\n{n_padded} proba loads were padded (see aggregation_common.py's docstring for why this can happen).")

    unexplained = experiment_2a[experiment_2a["missing_reasons"].str.contains("UNEXPLAINED", na=False)]
    if not unexplained.empty:
        print(f"\n*** experiment_2a: {len(unexplained)} UNEXPLAINED missing cells - see rows below ***")
        print(unexplained[["unit", "dataset", "missing_reasons"]].to_string(index=False))

    print("\nBuilding XGBOrdinalV2 alpha/alignment selection-frequency table...")
    freq = build_selection_frequency_table(EXPERIMENT_2A_ROOT, TOCUCO_EXPERIMENT_2A_UNITS, TOC_UCO_22, SEEDS)
    alpha_alignment = freq[
        (freq["unit"] == "xgbordinalv2") & (freq["hyperparameter"].isin(["alpha", "alignment"]))
    ]
    alpha_alignment.to_csv(os.path.join(HYPERPARAM_DIR, "xgbordinalv2_alpha_alignment_frequency.csv"), index=False)
    print(f"XGBOrdinalV2 alpha/alignment table: {alpha_alignment.shape[0]} rows")
    print(alpha_alignment.to_string(index=False))


if __name__ == "__main__":
    main()

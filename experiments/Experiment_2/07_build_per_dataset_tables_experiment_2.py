"""
Appendix per-dataset breakdown tables of XGBOrdinalV2 for Experiment 2a
and Experiment 2b: one row per dataset (not per method, unlike every
other camera-ready table in this project), showing XGBOrdinalV2's own
value and its rank among the experiment's method pool, alongside the
dataset's K. Rendering itself lives in ../utils/latex_table_common.py,
shared with Experiment_1's own version of this script.

Every rank is computed within its own experiment's method pool and
dataset collection, exactly as 03_build_results_table_experiment_2a.py
does it for the aggregate tables.
"""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "utils"))
from metric_groups import METRIC_GROUPS  # noqa: E402
from latex_table_common import (  # noqa: E402
    dataset_characteristics,
    per_dataset_value_rank,
    render_per_dataset_table,
)

EXPERIMENT_2A_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "Experiment_2a")
EXPERIMENT_2B_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "Experiment_2b")
DATASET_CHAR_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "Dataset_Characteristics")


def _strip_oc_prefix(dataset):
    """TOC-UCO's own dataset names carry an "ocNN_" prefix encoding Q
    (e.g. "oc03_balanceScale") - stripped here for display only; rows
    are still sorted (in render_per_dataset_table) by the raw,
    prefixed name, matching the manuscript's own K-then-alphabetical
    row order."""
    return dataset.split("_", 1)[1]


def main():
    # --- experiment_2a (Experiment 2a) ---
    experiment_2a = pd.read_csv(os.path.join(EXPERIMENT_2A_DIR, "experiment_2a_results.csv"))
    per_metric5 = per_dataset_value_rank(experiment_2a, "xgbordinalv2", [m for _, ms in METRIC_GROUPS for m in ms])
    k_tocuco = dataset_characteristics(DATASET_CHAR_DIR, "tocuco")
    for group_key, metrics in METRIC_GROUPS:
        label = f"tab:perdataset-2a-{group_key}"
        caption = (
            f"Experiment 2a (TOC-UCO, direct comparison), {group_key} results for XGBOrdinalV2 "
            f"($K$: number of input features; 1 = best rank, 5 = worst rank)."
        )
        print(f"\n%% ===== Experiment 2a {group_key} ({label}) =====")
        print(render_per_dataset_table(metrics, per_metric5, k_tocuco, caption, label, dataset_display=_strip_oc_prefix))

    # --- experiment_2a-secondary (Experiment 2b) ---
    primary = pd.read_csv(os.path.join(EXPERIMENT_2A_DIR, "experiment_2a_results.csv"))
    primary = primary[primary["unit"] == "xgbordinalv2"]
    secondary = pd.read_csv(os.path.join(EXPERIMENT_2B_DIR, "experiment_2b_results.csv"))
    all_metrics_5b = [m for _, ms in METRIC_GROUPS for m in ms]
    keep_cols = ["unit", "dataset"] + [f"{m}_mean" for m in all_metrics_5b] + [f"{m}_std" for m in all_metrics_5b]
    pooled_full = pd.concat([primary[keep_cols], secondary[keep_cols]], ignore_index=True)
    per_metric5b = per_dataset_value_rank(pooled_full, "xgbordinalv2", all_metrics_5b)
    for group_key, metrics in METRIC_GROUPS:
        label = f"tab:perdataset-2b-{group_key}"
        caption = (
            f"Experiment 2b (TOC-UCO, indirect comparison), {group_key} results for XGBOrdinalV2 "
            f"($K$: number of input features; 1 = best rank, 9 = worst rank)."
        )
        print(f"\n%% ===== Experiment 2b {group_key} ({label}) =====")
        print(render_per_dataset_table(metrics, per_metric5b, k_tocuco, caption, label, dataset_display=_strip_oc_prefix))


if __name__ == "__main__":
    main()

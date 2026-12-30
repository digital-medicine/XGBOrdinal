"""
Manuscript Experiment 2a (experiment_2a, TOC-UCO direct comparison):
computes the camera-ready summary (mean/std/rank/best-rank-share per
metric, see ../utils/camera_ready_common.py) and renders it as the
manuscript's LaTeX Results-section table bodies in one pass.

Each cell merges value, rank, and best-rank share into one string:
"mean+-std; rank; best%". Rendering itself lives in
../utils/latex_table_common.py, shared with Experiment_1's and
Experiment_3's own versions of this script.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "utils"))
from camera_ready_common import summarize_experiment, wide_camera_ready  # noqa: E402
from metric_groups import METRIC_GROUPS as _METRIC_GROUPS  # noqa: E402
from latex_table_common import load_camera_ready_wide, render_results_table  # noqa: E402

AGG_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "Experiment_2a")

# _METRIC_GROUPS is lowercase; the wide CSV's own columns are uppercase.
METRIC_GROUPS = [(category, [m.upper() for m in metrics]) for category, metrics in _METRIC_GROUPS]

METHOD_LABELS = {
    "xgbordinalv2": "XGBOrdinalV2",
    "ogboost": "OGBoost",
    "ordinalgbt": "ordinalgbt",
    "ordinal_dt": "Ordinal DT",
    "oeab": "OEAB",
}


def compute_summary_table():
    os.makedirs(AGG_DIR, exist_ok=True)
    long_summary = summarize_experiment("experiment_2a", "experiment_2a_results.csv", AGG_DIR)

    wide = wide_camera_ready(long_summary, "experiment_2a")
    wide.to_csv(os.path.join(AGG_DIR, "experiment_2a_camera_ready_wide.csv"), index=False)
    print("Saved: experiment_2a_camera_ready_wide.csv")


def build_results_table():
    df = load_camera_ready_wide(AGG_DIR, "experiment_2a")
    for group_key, metrics in METRIC_GROUPS:
        print(f"\n%% ===== Experiment 2a: {group_key} metrics =====")
        caption = (
            f"Experiment 2a (TOC-UCO, direct comparison), {group_key} metrics: Each cell reports "
            f"mean $\\pm$ std; mean rank; and best-rank share. 1 = best rank, 5 = worst "
            f"rank; best value per column in bold; best-rank share is the proportion of datasets "
            f"on which the method achieves the best value, ties counted for every tied method."
        )
        print(render_results_table(df, metrics, METHOD_LABELS, caption, f"tab:experiment_2a-{group_key}"))


def main():
    compute_summary_table()
    build_results_table()


if __name__ == "__main__":
    main()

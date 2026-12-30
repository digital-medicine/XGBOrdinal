"""
Experiments 1a (ORCA, direct comparison against ordinal alternatives)
and 1b (ORCA, direct comparison against other XGBoost wrappers):
computes the camera-ready summary (mean/std/rank/best-rank-share per
metric, see ../utils/camera_ready_common.py) and renders it as LaTeX
table bodies in one pass, so the intermediate CSV and the table
regenerate together.

Each cell merges value, rank, and best-rank share into one string:
"mean+-std; rank; best%". Rendering itself lives in
../utils/latex_table_common.py, shared with Experiment_2's and
Experiment_3's own versions of this script.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "utils"))
from camera_ready_common import summarize_experiment, wide_camera_ready  # noqa: E402
from metric_groups import METRIC_GROUPS as _METRIC_GROUPS  # noqa: E402
from latex_table_common import load_camera_ready_wide, render_results_table  # noqa: E402

EXPERIMENT_DIRS = {
    "experiment_1b": os.path.join(os.path.dirname(__file__), "..", "..", "results", "Experiment_1b"),
    "experiment_1a": os.path.join(os.path.dirname(__file__), "..", "..", "results", "Experiment_1a"),
}
EXPERIMENT_FILES = {
    "experiment_1b": "experiment_1b_results.csv",  # Experiment 1b
    "experiment_1a": "experiment_1a_results.csv",  # Experiment 1a
}

# _METRIC_GROUPS is lowercase; the wide CSV's own columns are uppercase.
METRIC_GROUPS = [(category, [m.upper() for m in metrics]) for category, metrics in _METRIC_GROUPS]

METHOD_LABELS = {
    "xgbordinalv2": "XGBOrdinalV2",
    "xgbordinalv1": "XGBOrdinalV1",
    "xgbclassifier": "XGBClassifier",
    "xgbregressor": "XGBRegressor",
    "ogboost": "OGBoost",
    "ordinalgbt": "ordinalgbt",
    "ordinal_dt": "Ordinal DT",
    "oeab": "OEAB",
}


def compute_summary_tables():
    for exp_key, results_csv in EXPERIMENT_FILES.items():
        agg_dir = EXPERIMENT_DIRS[exp_key]
        os.makedirs(agg_dir, exist_ok=True)
        long_summary = summarize_experiment(exp_key, results_csv, agg_dir)

        wide = wide_camera_ready(long_summary, exp_key)
        wide.to_csv(os.path.join(agg_dir, f"{exp_key}_camera_ready_wide.csv"), index=False)
        print(f"Saved: {exp_key}_camera_ready_wide.csv")


def build_results_tables():
    specs = [
        ("experiment_1b", "1b", "(ORCA, direct comparison)", 4, "tab:experiment_1b"),
        ("experiment_1a", "1a", "(ORCA, direct comparison)", 5, "tab:experiment_1a"),
    ]
    for exp_key, experiment_number, recap, n_methods, label_prefix in specs:
        df = load_camera_ready_wide(EXPERIMENT_DIRS[exp_key], exp_key)
        for group_key, metrics in METRIC_GROUPS:
            print(f"\n%% ===== Experiment {experiment_number}: {group_key} metrics =====")
            caption = (
                f"Experiment {experiment_number} {recap}, {group_key} metrics: Each cell reports "
                f"mean $\\pm$ std; mean rank; and best-rank share. 1 = best rank, {n_methods} = worst "
                f"rank; best value per column in bold; best-rank share is the proportion of datasets "
                f"on which the method achieves the best value, ties counted for every tied method."
            )
            print(render_results_table(df, metrics, METHOD_LABELS, caption, f"{label_prefix}-{group_key}"))


def main():
    compute_summary_tables()
    build_results_tables()


if __name__ == "__main__":
    main()

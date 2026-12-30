"""
Experiment 2b: camera-ready descriptive summary, LaTeX results table,
over the pooled 9-method set - XGBOrdinalV2
(from Experiment 2a) plus the 8 precomputed TOC-UCO baselines
(04_compute_experiment_2b_baseline_metrics.py's output) - across the 22
TOC-UCO real-ordinal datasets.

Descriptive only: mean, std, and mean rank (1 = best) per metric, ranks
computed only over datasets every one of the 9 methods has (all 22
here). No Friedman/post hoc test - an indirect comparison against
baselines computed in another environment isn't a fair significance
test. Each results-table cell merges value, rank, and best-rank share
into one string: "mean+-std; rank; best%".

Ranks here are computed only within this 9-method pool (XGBOrdinalV2 +
the 8 TOC-UCO baselines) - never mixed with Experiment 2a's own
5-method ranking over the same datasets; a rank of 3 of 9 and a rank of
3 of 5 are different quantities.
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "utils"))
from camera_ready_common import HIGHER_IS_BETTER, METRICS, load_pooled_experiment_2b  # noqa: E402
from metric_groups import METRIC_GROUPS as _METRIC_GROUPS  # noqa: E402
from latex_table_common import load_camera_ready_wide, render_results_table  # noqa: E402

AGG_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "Experiment_2b")
EXPERIMENT_2A_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "Experiment_2a")
EXP_LABEL = "Experiment 2b (TOC-UCO precomputed baselines, indirect)"

# _METRIC_GROUPS is lowercase; the wide CSV's own columns are uppercase.
METRIC_GROUPS = [(category, [m.upper() for m in metrics]) for category, metrics in _METRIC_GROUPS]

METHOD_LABELS = {
    "xgbordinalv2": "XGBOrdinalV2",
}


def summarize(pooled):
    units = pooled["unit"].unique().tolist()
    rows = []
    for metric in METRICS:
        matrix = pooled.pivot(index="unit", columns="dataset", values=f"{metric}_mean")
        usable_cols = matrix.columns[matrix.notna().all(axis=0)]
        ascending = metric not in HIGHER_IS_BETTER
        ranks = matrix[usable_cols].rank(axis=0, ascending=ascending)
        mean_rank = ranks.mean(axis=1)
        best_per_col = matrix[usable_cols].min(axis=0) if ascending else matrix[usable_cols].max(axis=0)
        is_best = matrix[usable_cols].eq(best_per_col, axis=1)
        best_share = is_best.mean(axis=1)
        for unit in units:
            row_vals = matrix.loc[unit] if unit in matrix.index else pd.Series(dtype=float)
            rows.append(
                {
                    "unit": unit,
                    "metric": metric,
                    "mean": row_vals.mean(skipna=True),
                    "std": row_vals.std(skipna=True, ddof=0),
                    "mean_rank": mean_rank.get(unit, np.nan),
                    "best_rank_share": best_share.get(unit, np.nan),
                    "n_datasets_ranked": len(usable_cols),
                }
            )
    return pd.DataFrame(rows)


def wide_camera_ready(summary_df):
    """One row per method, columns = 'METRIC (mean+-std)' + 'METRIC rank'."""
    rows = []
    for unit in summary_df["unit"].unique():
        row = {"Method": unit}
        sub = summary_df[summary_df["unit"] == unit]
        for _, r in sub.iterrows():
            if pd.isna(r["mean"]):
                row[r["metric"].upper()] = "-"
                row[f"{r['metric'].upper()} rank"] = "-"
                row[f"{r['metric'].upper()} best%"] = "-"
            else:
                row[r["metric"].upper()] = f"{r['mean']:.3f} +/- {r['std']:.3f}"
                row[f"{r['metric'].upper()} rank"] = f"{r['mean_rank']:.2f}"
                row[f"{r['metric'].upper()} best%"] = f"{r['best_rank_share']*100:.0f}%"
        rows.append(row)
    return pd.DataFrame(rows)


def compute_summary_table(pooled):
    os.makedirs(AGG_DIR, exist_ok=True)
    long_summary = summarize(pooled)
    print(f"Computed long_summary: {long_summary.shape[0]} rows ({pooled['unit'].nunique()} methods x {METRICS})")
    print(long_summary.to_string(index=False))

    wide = wide_camera_ready(long_summary)
    wide_path = os.path.join(AGG_DIR, "experiment_2b_camera_ready_wide.csv")
    wide.to_csv(wide_path, index=False)
    print(f"\nSaved {wide_path}")


def build_results_table():
    df = load_camera_ready_wide(AGG_DIR, "experiment_2b")
    for group_key, metrics in METRIC_GROUPS:
        print(f"\n%% ===== Experiment 2b: {group_key} metrics =====")
        caption = (
            f"Experiment 2b (TOC-UCO, indirect comparison), {group_key} metrics: Each cell reports "
            f"mean $\\pm$ std; mean rank; and best-rank share. 1 = best rank, 9 = worst "
            f"rank; best value per column in bold; best-rank share is the proportion of datasets "
            f"on which the method achieves the best value, ties counted for every tied method. "
            f"This table is descriptive only -- the 8 baselines were produced in another "
            f"environment and are not part of any significance test in this paper (see Section "
            f"Experimental Design); no claim in this paper rests on the ranks or shares shown here."
        )
        print(render_results_table(df, metrics, METHOD_LABELS, caption, f"tab:experiment_2b-{group_key}"))


def main():
    pooled = load_pooled_experiment_2b(EXPERIMENT_2A_DIR, AGG_DIR)
    compute_summary_table(pooled)
    build_results_table()


if __name__ == "__main__":
    main()

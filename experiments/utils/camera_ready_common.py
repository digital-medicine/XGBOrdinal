"""
Shared machinery behind every experiment's camera-ready summary table
(one row per method, mean/std/rank/best-rank-share per metric).

Every summary row carries both the metric's mean value AND its mean rank
(1 = best) within that experiment, never rank alone - a rank of 3 out of
17 and a rank of 3 out of 4 are different quantities, so the absolute
value must always be reported alongside it.

One table per experiment: mean rank is computed within that experiment's
own method set and dataset collection only. A unit missing a dataset
(e.g. ordinalgbt on some fragile ORCA datasets) is excluded from that
dataset's ranking for every method, not just its own row - ranks must be
computed from the datasets ALL methods in the experiment actually have,
or they aren't comparable ranks at all.
"""

import os

import numpy as np
import pandas as pd

from metric_groups import METRICS, HIGHER_IS_BETTER  # noqa: E402


def load_pooled_experiment_2b(experiment_2a_dir, experiment_2b_dir, primary_unit="xgbordinalv2"):
    """The Experiment 2b pooled 9-method set: XGBOrdinalV2 (from
    Experiment 2a's own primary results, not rerun) plus the 8
    precomputed TOC-UCO baselines
    (04_compute_experiment_2b_baseline_metrics.py's output)."""
    primary = pd.read_csv(os.path.join(experiment_2a_dir, "experiment_2a_results.csv"))
    primary = primary[primary["unit"] == primary_unit]
    secondary = pd.read_csv(os.path.join(experiment_2b_dir, "experiment_2b_results.csv"))
    keep_cols = ["unit", "dataset"] + [f"{metric}_mean" for metric in METRICS]
    return pd.concat([primary[keep_cols], secondary[keep_cols]], ignore_index=True)


def summarize_experiment(exp_key, results_csv, agg_dir):
    """agg_dir: the calling experiment's own results folder, never a shared one."""
    df = pd.read_csv(os.path.join(agg_dir, results_csv))
    units = df["unit"].unique().tolist()
    rows = []

    for metric in METRICS:
        matrix = df.pivot(index="unit", columns="dataset", values=f"{metric}_mean")
        # ranks computed only over datasets EVERY unit in this experiment has
        # (a comparison needs paired, complete data)
        usable_cols = matrix.columns[matrix.notna().all(axis=0)]
        ascending = metric not in HIGHER_IS_BETTER  # 1 = best, direction depends on the metric
        ranks = matrix[usable_cols].rank(axis=0, ascending=ascending)
        mean_rank = ranks.mean(axis=1)
        # Best-rank share: the proportion of datasets on which a unit
        # achieves the best value for this metric. Computed from the
        # raw values (min/max per column, matching `ascending`), not
        # from `ranks == 1` - pandas' default rank() gives ties a
        # fractional rank (e.g. 1.5 for a 2-way tie), which would never
        # equal 1 and so would silently drop every tied-best unit from
        # its own share.
        best_per_col = matrix[usable_cols].min(axis=0) if ascending else matrix[usable_cols].max(axis=0)
        is_best = matrix[usable_cols].eq(best_per_col, axis=1)
        best_share = is_best.mean(axis=1)

        for unit in units:
            row_vals = matrix.loc[unit] if unit in matrix.index else pd.Series(dtype=float)
            n_ok = row_vals.notna().sum()
            rows.append(
                {
                    "unit": unit,
                    "metric": metric,
                    "n_datasets_used": n_ok,
                    "n_datasets_total": matrix.shape[1],
                    "mean": row_vals.mean(skipna=True),
                    "std": row_vals.std(skipna=True, ddof=0),
                    "mean_rank": mean_rank.get(unit, np.nan),
                    "best_rank_share": best_share.get(unit, np.nan),
                    "n_datasets_ranked": len(usable_cols),
                }
            )
    return pd.DataFrame(rows)


def wide_camera_ready(summary_df, exp_label):
    """One row per method, columns = 'metric (mean+-std)' + 'metric rank' -
    the actual manuscript-table layout."""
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
                decimals = 3
                row[r["metric"].upper()] = f"{r['mean']:.{decimals}f} +/- {r['std']:.{decimals}f}"
                row[f"{r['metric'].upper()} rank"] = f"{r['mean_rank']:.2f}"
                row[f"{r['metric'].upper()} best%"] = f"{r['best_rank_share']*100:.0f}%"
        rows.append(row)
    wide = pd.DataFrame(rows)
    print(f"\n=== {exp_label}: camera-ready summary ===")
    print(wide.to_string(index=False))
    return wide

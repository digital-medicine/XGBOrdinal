"""
Shared statistics machinery (Friedman test, Holm-corrected Wilcoxon post
hoc) behind every experiment's own statistics
script.

Every function below runs within ONE experiment at a time; nothing here
ever compares a number from one experiment against a number from
another.
"""

import os

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

from metric_groups import METRICS, HIGHER_IS_BETTER  # noqa: E402


def holm_correction(pvals):
    """Manual Holm step-down correction. Returns adjusted p-values in
    the ORIGINAL order of `pvals`."""
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)
    order = np.argsort(pvals)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = (m - rank) * pvals[idx]
        running_max = max(running_max, adj)
        adjusted[idx] = min(running_max, 1.0)
    return adjusted


def rank_biserial(x, y):
    """Rank-biserial correlation for a Wilcoxon signed-rank pair,
    computed from the signed ranks directly (scipy does not return
    it)."""
    d = np.asarray(x) - np.asarray(y)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    ranks = pd.Series(np.abs(d)).rank().to_numpy()
    pos = ranks[d > 0].sum()
    neg = ranks[d < 0].sum()
    total = pos + neg
    return (pos - neg) / total if total > 0 else 0.0


def _pivot(df, metric):
    """units x datasets matrix of one metric's mean value."""
    return df.pivot(index="unit", columns="dataset", values=f"{metric}_mean")


def friedman_and_posthoc(matrix, pairs, exp_label, metric):
    usable_cols = matrix.columns[matrix.notna().all(axis=0)]
    dropped = [c for c in matrix.columns if c not in usable_cols]
    m = matrix[usable_cols]

    result = {"experiment": exp_label, "metric": metric, "n_datasets_used": len(usable_cols), "datasets_dropped": dropped}

    values = [m.loc[u].to_numpy() for u in m.index if u in m.index]
    try:
        stat, p = friedmanchisquare(*values)
        result["friedman_stat"] = stat
        result["friedman_p"] = p
    except ValueError as e:
        result["friedman_stat"] = None
        result["friedman_p"] = None
        result["friedman_error"] = str(e)

    posthoc_rows = []
    raw_pvals = []
    for unit_a, unit_b in pairs:
        if unit_a not in m.index or unit_b not in m.index:
            continue
        a = m.loc[unit_a].to_numpy()
        b = m.loc[unit_b].to_numpy()
        try:
            stat, p = wilcoxon(a, b)
        except ValueError:
            stat, p = np.nan, 1.0
        raw_pvals.append(p)
        posthoc_rows.append(
            {"unit_a": unit_a, "unit_b": unit_b, "wilcoxon_stat": stat, "p_raw": p, "rank_biserial": rank_biserial(a, b)}
        )
    posthoc_df = pd.DataFrame(posthoc_rows)
    if len(posthoc_df):
        posthoc_df["p_holm"] = holm_correction(posthoc_df["p_raw"].to_numpy())
    return result, posthoc_df, m


def run_experiment(exp_label, df, pairs_by_family, out_prefix, agg_dir):
    """pairs_by_family: {family_name: [(unit_a, unit_b), ...]} - each
    family gets its own Holm correction, since they answer different
    questions (control-vs-rest is one family per experiment; the ablation
    additionally splits into an alpha family and an alignment family).
    agg_dir: the calling experiment's own results folder, never a shared
    one."""
    os.makedirs(agg_dir, exist_ok=True)

    friedman_rows = []
    all_posthoc = []

    for metric in METRICS:
        matrix = _pivot(df, metric)
        for family_name, pairs in pairs_by_family.items():
            result, posthoc_df, usable_matrix = friedman_and_posthoc(matrix, pairs, exp_label, metric)
            result["family"] = family_name
            friedman_rows.append(result)
            if len(posthoc_df):
                posthoc_df.insert(0, "family", family_name)
                posthoc_df.insert(0, "metric", metric)
                posthoc_df.insert(0, "experiment", exp_label)
                all_posthoc.append(posthoc_df)

    friedman_df = pd.DataFrame(friedman_rows)
    friedman_df.to_csv(os.path.join(agg_dir, f"{out_prefix}_friedman.csv"), index=False)

    posthoc_all = pd.concat(all_posthoc, ignore_index=True) if all_posthoc else pd.DataFrame()
    posthoc_all.to_csv(os.path.join(agg_dir, f"{out_prefix}_posthoc.csv"), index=False)

    print(f"{exp_label}: {len(friedman_df)} Friedman rows, {len(posthoc_all)} post-hoc rows -> {out_prefix}_*.csv")
    return friedman_df, posthoc_all

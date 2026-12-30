"""
Experiment 1c: XGBOrdinalV2 vs the 16 ORCA precomputed baseline methods
of Gutierrez et al. (2015), MZE/MAE only - an indirect comparison. Fits
no model and needs no run engine: both inputs are already on disk:

  - the 16 baseline methods' own published per-partition MZE/MAE, at
    ../../data/ORCA/DetailedResultsREVIEW/Real/csv/Results-*.csv - one
    file per method, 30 rows (partitions) x 17 datasets x
    {MZE, MAE, Time}. Filenames match Gutierrez et al.'s method
    abbreviations exactly (CSSVC, ELMOP, GPOR, KDLOR, NNOP, NNPOM,
    ORBALL, POM, REDSVM, SCV1V1, SVC1VA, SVMOP, SVOREX, SVORIM,
    SVORIMLin, SVR - 16 files, 16 methods).
  - XGBOrdinalV2's own MZE/MAE, already aggregated as part of
    Experiment 1b (experiment_1b_results.csv) - not rerun here.

Format quirk in the raw files: row 0 holds each dataset name once
followed by two blank cells (each dataset spans 3 data columns: MZE,
MAE, Time); row 1 repeats MZE,MAE,Time once per dataset block; every
data row has a trailing empty column from a trailing comma. All 16
files share an identical 17-dataset column layout, in the same order,
and 30 data rows each - identical, by name, to this project's own 17
ORCA datasets, so no name mapping is needed.

Only MZE and MAE are read - that's what those methods have published.
The Time column is 2015-era hardware, not comparable to this project's
own runtime/memory study (Experiment 4) - parsed for a row-count sanity
check only, never used past that.

Builds the results table, the camera-ready summary, and the LaTeX table (tab:experiment_1c) in one pass, passing
the results DataFrame between steps in memory rather than through an
intermediate CSV: pandas' default CSV float parser differs from the
written value at the ~1e-16 level, close enough to matter nowhere else
but enough to flip a near-tied rank in this specific 17-method,
2-metric pool.

Analysis: descriptive only, restricted to MZE/MAE - the only metrics the
baseline methods publish. No Friedman/post hoc test: an indirect
comparison against numbers computed in another environment isn't a fair
significance test, same as Experiment 2b.

Experiment 1c's ranks are computed only within its own 17-method pool
(XGBOrdinalV2 + the 16 baseline methods), never mixed with Experiment
1a's or 1b's own rankings over the same datasets.
"""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "utils"))
from latex_table_common import render_results_table  # noqa: E402

AGG_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "Experiment_1c")
EXPERIMENT_1B_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "Experiment_1b")
BASELINE_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "data", "ORCA", "DetailedResultsREVIEW", "Real", "csv",
)
BASELINE_METHODS = [
    "CSSVC", "ELMOP", "GPOR", "KDLOR", "NNOP", "NNPOM", "ORBALL", "POM",
    "REDSVM", "SCV1V1", "SVC1VA", "SVMOP", "SVOREX", "SVORIM", "SVORIMLin", "SVR",
]
METRICS = ["mze", "mae"]
CONTROL = "xgbordinalv2"
EXP_LABEL = "Experiment 1c (precomputed baseline comparison, indirect)"

METHOD_LABELS = {
    "xgbordinalv2": "XGBOrdinalV2",
    "SCV1V1": "SVC1V1",
    "SVORIMLin": "SVORLin",
}


def parse_baseline_file(method):
    fp = os.path.join(BASELINE_DIR, f"Results-{method}.csv")
    with open(fp) as f:
        lines = f.readlines()
    header_datasets = [tok for tok in lines[0].rstrip("\n").split(",") if tok != ""]
    submetrics = lines[1].rstrip("\n").split(",")
    assert len(submetrics) == len(header_datasets) * 3, (
        f"{method}: expected {len(header_datasets) * 3} submetric columns, got {len(submetrics)}"
    )
    columns = [(header_datasets[j // 3], submetrics[j]) for j in range(len(submetrics))]

    data_rows = []
    for line in lines[2:]:
        fields = line.rstrip("\n").split(",")
        fields = fields[: len(columns)]  # drop the trailing empty field from the trailing comma
        data_rows.append([float(x) for x in fields])
    df = pd.DataFrame(data_rows, columns=pd.MultiIndex.from_tuples(columns))
    assert df.shape[0] == 30, f"{method}: expected 30 partitions, got {df.shape[0]}"
    return df


def build_experiment_1c_results():
    rows = []
    for method in BASELINE_METHODS:
        df = parse_baseline_file(method)
        datasets = sorted({c[0] for c in df.columns})
        for dataset in datasets:
            mze = df[(dataset, "MZE")]
            mae = df[(dataset, "MAE")]
            rows.append(
                {
                    "unit": method, "dataset": dataset, "n_partitions": len(mze),
                    "mze_mean": mze.mean(), "mze_std": mze.std(ddof=0),
                    "mae_mean": mae.mean(), "mae_std": mae.std(ddof=0),
                }
            )
    baseline_df = pd.DataFrame(rows)

    xgb = pd.read_csv(os.path.join(EXPERIMENT_1B_DIR, "experiment_1b_results.csv"))
    xgb = xgb[xgb["unit"] == CONTROL][["unit", "dataset", "n_splits_ok", "mze_mean", "mze_std", "mae_mean", "mae_std"]]
    xgb = xgb.rename(columns={"n_splits_ok": "n_partitions"})

    out = pd.concat([xgb, baseline_df], ignore_index=True, sort=False)
    out = out[["unit", "dataset", "n_partitions", "mze_mean", "mze_std", "mae_mean", "mae_std"]]
    os.makedirs(AGG_DIR, exist_ok=True)
    out.to_csv(os.path.join(AGG_DIR, "experiment_1c_results.csv"), index=False)
    print(f"experiment_1c_results.csv: {out.shape[0]} rows, {out['unit'].nunique()} units x {out['dataset'].nunique()} datasets")
    return out


def build_camera_ready(df):
    """Same summary layout as 03_build_results_tables_experiment_1ab.py
    (mean +/- std across datasets, plus mean rank, computed only over
    datasets every one of the 17 methods has - all 17 have all 17
    datasets here, so the restriction removes nothing and the ranking
    rule stays identical to the other experiments)."""
    long_rows = []
    units = df["unit"].unique().tolist()
    for metric in METRICS:
        matrix = df.pivot(index="unit", columns="dataset", values=f"{metric}_mean")
        usable_cols = matrix.columns[matrix.notna().all(axis=0)]
        ranks = matrix[usable_cols].rank(axis=0, ascending=True)
        mean_rank = ranks.mean(axis=1)
        best_per_col = matrix[usable_cols].min(axis=0)
        is_best = matrix[usable_cols].eq(best_per_col, axis=1)
        best_share = is_best.mean(axis=1)
        for unit in units:
            row_vals = matrix.loc[unit]
            long_rows.append(
                {
                    "unit": unit, "metric": metric,
                    "n_datasets_used": row_vals.notna().sum(), "n_datasets_total": matrix.shape[1],
                    "mean": row_vals.mean(skipna=True), "std": row_vals.std(skipna=True, ddof=0),
                    "mean_rank": mean_rank.get(unit), "best_rank_share": best_share.get(unit),
                    "n_datasets_ranked": len(usable_cols),
                }
            )
    long_df = pd.DataFrame(long_rows)

    wide_rows = []
    for unit in units:
        row = {"Method": unit}
        sub = long_df[long_df["unit"] == unit]
        for _, r in sub.iterrows():
            row[r["metric"].upper()] = f"{r['mean']:.3f} +/- {r['std']:.3f}"
            row[f"{r['metric'].upper()} rank"] = f"{r['mean_rank']:.2f}"
            row[f"{r['metric'].upper()} best%"] = f"{r['best_rank_share']*100:.0f}%"
        wide_rows.append(row)
    wide_df = pd.DataFrame(wide_rows).sort_values(
        by=[c for c in ["MZE rank"] if c], key=lambda s: s.astype(float)
    ) if wide_rows else pd.DataFrame(wide_rows)
    wide_df.to_csv(os.path.join(AGG_DIR, "experiment_1c_camera_ready_wide.csv"), index=False)
    print("Saved: experiment_1c_camera_ready_wide.csv")
    return wide_df


def build_results_table(wide_df):
    # render_results_table() expects the " rank" columns as plain floats
    # (normally arriving via load_camera_ready_wide()'s CSV round-trip) -
    # cast explicitly here since this script never writes-then-rereads
    # its own wide_df.
    df = wide_df.copy()
    for metric in METRICS:
        df[f"{metric.upper()} rank"] = df[f"{metric.upper()} rank"].astype(float)
    df = df.set_index("Method")
    caption = (
        "Experiment 1c (ORCA, indirect comparison), MZE and MAE: Each cell reports "
        "mean $\\pm$ std; mean rank; and best-rank share. 1 = best rank, 17 = worst "
        "rank; best value per column in bold; best-rank share is the proportion of "
        "datasets on which the method achieves the best value, ties counted for "
        "every tied method."
    )
    return render_results_table(df, ["MZE", "MAE"], METHOD_LABELS, caption, "tab:experiment_1c")


def main():
    df = build_experiment_1c_results()
    wide_df = build_camera_ready(df)
    print(wide_df.to_string(index=False))
    print("\n%% ===== Table: Experiment 1c results (tab:experiment_1c) =====")
    print(build_results_table(wide_df))


if __name__ == "__main__":
    main()

"""
Summary table and figure for Experiment 4 (runtime and memory), from
`results/Experiment_4/experiment_4_synthetic_q_sweep.csv` (produced by
01_run_experiment_4.py).

Per method and number of ordinal classes Q (N=1000, K=20 held fixed, 30
seeds): mean and std of fit time, mean predict time, and mean and std of
the process's peak resident memory. Because N and K are fixed, any trend
in Q is a property of the method itself - the real datasets can't
separate the two, since Q correlates with N and K there.

Peak memory is the whole process's peak, so it includes the method's own
library imports, not just the fit.

Every figure here traces to Experiment 4's own output file only, never
to the benchmark run's per-unit timings, which are measured under
parallel contention.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

AGG_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "Experiment_4")

METHOD_ORDER = ["xgbordinalv2", "xgbordinalv1", "xgbclassifier", "xgbregressor", "ogboost", "ordinalgbt", "ordinal_dt", "oeab"]
METHOD_LABELS = {
    "xgbordinalv2": "XGBOrdinalV2", "xgbordinalv1": "XGBOrdinalV1", "xgbclassifier": "XGBClassifier",
    "xgbregressor": "XGBRegressor", "ogboost": "OGBoost", "ordinalgbt": "ordinalgbt",
    "ordinal_dt": "Ordinal DT", "oeab": "OEAB",
}


def build_summary():
    df = pd.read_csv(os.path.join(AGG_DIR, "experiment_4_synthetic_q_sweep.csv"))
    summary = df.groupby(["method", "n_classes"]).agg(
        n_seeds=("seed", "count"),
        fit_time_s_mean=("fit_time_s", "mean"),
        fit_time_s_std=("fit_time_s", "std"),
        predict_time_s_mean=("predict_time_s", "mean"),
        peak_rss_mb_mean=("peak_rss_kb", lambda x: x.mean() / 1024),
        peak_rss_mb_std=("peak_rss_kb", lambda x: x.std() / 1024),
    ).reset_index()
    summary = summary.rename(columns={"n_classes": "Q"})
    summary.to_csv(os.path.join(AGG_DIR, "experiment_4_synthetic_summary.csv"), index=False)
    print(f"experiment_4_synthetic_summary.csv: {summary.shape[0]} rows ({summary['method'].nunique()} methods x {summary['Q'].nunique()} Q values)")
    return summary


def plot_scalability(summary):
    # Font sizes set explicitly (not matplotlib's defaults) for
    # legibility once embedded at \textwidth in the two-column manuscript.
    LABEL_FS, TITLE_FS, TICK_FS, LEGEND_FS = 13, 13, 11, 11

    n_seeds = int(summary["n_seeds"].iloc[0])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8))
    for method in METHOD_ORDER:
        sub = summary[summary["method"] == method].sort_values("Q")
        if sub.empty:
            continue
        label = METHOD_LABELS[method]
        axes[0].errorbar(sub["Q"], sub["fit_time_s_mean"], yerr=sub["fit_time_s_std"], marker="o", label=label, markersize=5, capsize=3, linewidth=1.8)
        axes[1].plot(sub["Q"], sub["peak_rss_mb_mean"], marker="o", label=label, markersize=5, linewidth=1.8)

    axes[0].set_xlabel("Number of ordinal classes (Q)", fontsize=LABEL_FS)
    axes[0].set_ylabel("Time per fit (s)", fontsize=LABEL_FS)
    axes[0].set_yscale("log")
    axes[0].set_title(f"Synthetic Q-scalability: fit time\n(N=1000, K=20 fixed, mean +/- std over {n_seeds} seeds)", fontsize=TITLE_FS)
    axes[0].tick_params(axis="both", labelsize=TICK_FS)
    axes[0].grid(True, which="both", alpha=0.3)

    axes[1].set_xlabel("Number of ordinal classes (Q)", fontsize=LABEL_FS)
    axes[1].set_ylabel("Peak RSS (MB)", fontsize=LABEL_FS)
    axes[1].set_title("Synthetic Q-scalability: peak memory\n(N=1000, K=20 fixed)", fontsize=TITLE_FS)
    axes[1].tick_params(axis="both", labelsize=TICK_FS)
    axes[1].grid(True, alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=LEGEND_FS, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    os.makedirs(AGG_DIR, exist_ok=True)
    out_path = os.path.join(AGG_DIR, "experiment_4_synthetic_scalability.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_path}")


def main():
    os.makedirs(AGG_DIR, exist_ok=True)
    summary = build_summary()
    plot_scalability(summary)

    print("\n=== Summary, Q=3 and Q=10 (endpoints) ===")
    print(summary[summary["Q"].isin([3, 10])][["method", "Q", "fit_time_s_mean", "peak_rss_mb_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()

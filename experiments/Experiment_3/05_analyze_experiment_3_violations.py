"""
Pre-alignment violation statistics and TVD, computed from the raw
pre-alignment vectors persisted for every ablation unit. A diagnostics
table, never a scored arm - Experiment 3 only.

Missing-file handling is included even though the full 22 datasets x 30
seeds run typically completes with zero failures, for the same reason
02_aggregate_experiment_3.py includes it.

render_violations_table() renders the aggregated output as Table
tab:violations directly, the same self-contained compute-and-render
pattern Experiment_4/02_report_experiment_4.py uses - this diagnostic
has no other consumer, so a separate build script would just add
indirection.
"""

import ast
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "utils"))
import metrics as m  # noqa: E402
from aggregation_common import load_manifest_failures, missing_reason  # noqa: E402
from dataset_lists import ABLATION_UNITS, TOC_UCO_22  # noqa: E402

RESULTS_ROOT = os.path.join(os.path.dirname(__file__), "raw_results", "ablation")
MANIFEST_PATH = os.path.join(os.path.dirname(__file__), "raw_results", "ablation_manifest.csv")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "Experiment_3")

DATASETS = TOC_UCO_22
SEEDS = list(range(30))


def _parse_proba(cell):
    return np.array(ast.literal_eval(cell.replace(", ", ",")))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    manifest_failures = load_manifest_failures(MANIFEST_PATH)

    rows = []
    n_missing = 0
    for unit in ABLATION_UNITS:
        for dataset in DATASETS:
            for seed in SEEDS:
                base = os.path.join(
                    RESULTS_ROOT, unit, dataset, "predictions_by_seed", f"seed_{seed}", "test"
                )
                raw_path = os.path.join(base, "raw_pre_alignment.npy")
                pred_path = os.path.join(base, "predictions.csv")
                if not (os.path.exists(raw_path) and os.path.exists(pred_path)):
                    n_missing += 1
                    rows.append(
                        {
                            "unit": unit, "dataset": dataset, "seed": seed,
                            "status": "MISSING",
                            "reason": missing_reason(unit, dataset, seed, manifest_failures),
                        }
                    )
                    continue

                raw = np.load(raw_path)
                df = pd.read_csv(pred_path)
                aligned = np.vstack([_parse_proba(c) for c in df["Prediction probabilities"]])

                stats = m.pre_alignment_violation_stats(raw)
                tvd_mean, _ = m.total_variation_distance(raw, aligned)
                dev = m.assert_unit_mass(raw)

                rows.append(
                    {
                        "unit": unit, "dataset": dataset, "seed": seed, "status": "OK",
                        "unit_mass_max_dev": dev,
                        **stats,
                        "tvd_mean": tvd_mean,
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "experiment_3_violation_stats_per_unit.csv"), index=False)
    print(f"Per-unit table: {df.shape[0]} rows ({n_missing} missing)")

    if "reason" in df.columns:
        unexplained = df[(df["status"] == "MISSING") & df["reason"].str.contains("UNEXPLAINED", na=False)]
        if not unexplained.empty:
            print(f"\n*** {len(unexplained)} UNEXPLAINED missing cells - see rows below ***")
            print(unexplained[["unit", "dataset", "seed", "reason"]].to_string(index=False))

    ok = df[df["status"] == "OK"]
    agg = ok.groupby("unit").agg(
        n_ok=("status", "count"),
        proportion_with_violation_mean=("proportion_with_violation", "mean"),
        magnitude_mean_mean=("magnitude_mean", "mean"),
        # magnitude_p95: the distribution of the most-negative outcome
        # per instance - mean, 95th percentile, max.
        magnitude_p95_mean=("magnitude_p95", "mean"),
        magnitude_max_max=("magnitude_max", "max"),
        tvd_mean_mean=("tvd_mean", "mean"),
        unit_mass_max_dev_max=("unit_mass_max_dev", "max"),
    ).reset_index()
    agg.to_csv(os.path.join(OUT_DIR, "experiment_3_violation_stats_aggregated.csv"), index=False)

    print(agg.to_string(index=False))
    print(f"\nSaved: {os.path.join(OUT_DIR, 'experiment_3_violation_stats_per_unit.csv')}")
    print(f"Saved: {os.path.join(OUT_DIR, 'experiment_3_violation_stats_aggregated.csv')}")

    print(render_violations_table(agg))


ARM_LABELS = {
    "ablation_a0_monotonic": r"$\alpha=0$, Mono.",
    "ablation_a0_normalized": r"$\alpha=0$, Norm.",
    "ablation_a1_monotonic": r"$\alpha=1$, Mono.",
    "ablation_a1_normalized": r"$\alpha=1$, Norm.",
    "ablation_a2_monotonic": r"$\alpha=2$, Mono.",
    "ablation_a2_normalized": r"$\alpha=2$, Norm.",
}


def render_violations_table(agg):
    """LaTeX rendering for manuscript Table tab:violations, straight from
    this script's own aggregated output - agg is indexed by unit in
    alphabetical order (groupby's default), which already matches the
    manuscript's own alpha-then-alignment row order."""
    lines = [
        r"\begin{table*}[h]",
        r"    \centering",
        r"    \footnotesize",
        r"    \setlength{\tabcolsep}{1.5mm}",
        r"    \begin{tabular}{lccccc}",
        r"        \toprule",
        r"        Arm & \% with violation & Magnitude (mean) & Magnitude (95th pct.) & Magnitude (max) & TVD (mean) \\",
        r"        \midrule",
    ]
    for _, row in agg.iterrows():
        arm = ARM_LABELS[row["unit"]]
        lines.append(
            f"        {arm} & {row['proportion_with_violation_mean'] * 100:.1f}\\% & "
            f"{row['magnitude_mean_mean']:.4f} & {row['magnitude_p95_mean']:.4f} & "
            f"{row['magnitude_max_max']:.3f} & {row['tvd_mean_mean']:.4f} \\\\"
        )
    lines += [
        r"        \bottomrule",
        r"    \end{tabular}",
        r"    \caption{Pre-alignment violation statistics, aggregated across the 22 TOC-UCO "
        r"datasets and 30 seeds (660 units per arm). ``\% with violation'' is the proportion of "
        r"test instances with at least one negative raw threshold-probability outcome, "
        r"equivalently a non-monotonic raw threshold vector. Magnitude is the most-negative "
        r"outcome per instance where a violation occurs. TVD is the total variation distance "
        r"between the raw and the aligned probability vector, averaged over test instances; "
        r"monotonicity and normalization alignment differ only slightly in every column at a "
        r"given $\alpha$.}",
        r"    \label{tab:violations}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()

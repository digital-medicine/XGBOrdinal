"""
Appendix tables for Experiments 1a and 1b: computes the underlying
statistics (Friedman test, Holm-corrected post hoc - see
../utils/stats_common.py) and renders every appendix table that depends
on them - the per-dataset breakdown of XGBOrdinalV2 (1a, 1b and, from
Experiment 1c's own results, 1c), the Friedman-statistic table, and the
post hoc effect-size table - in one pass. Rendering
itself lives in ../utils/latex_table_common.py, shared with
Experiment_2's and Experiment_3's own versions of these tables.

Hypotheses: does XGBOrdinalV2 (control) outperform each alternative?
H0: no rank difference between XGBOrdinalV2 and each alternative,
across datasets. Experiment 1b's alternatives are XGBOrdinalV1/
XGBClassifier/XGBRegressor; Experiment 1a's are OGBoost/ordinalgbt/
ordinal decision tree/OEAB - different method sets, never compared across
experiments. All 8 metrics tested: MZE, MAE, AMAE, QWK, RPS, log loss,
Brier, unimodality proportion.

Every call below runs within ONE experiment at a time - ranks and
statistics are never pooled across experiments.

Sign convention (post hoc): signed_effect = -rank_biserial if the
metric is lower-is-better, +rank_biserial if higher-is-better (QWK,
unimodality), so that positive always means "XGBOrdinalV2 is better",
independent of each metric's own direction.
"""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "utils"))
from stats_common import run_experiment  # noqa: E402
from metric_groups import METRIC_GROUPS, METRICS  # noqa: E402
from latex_table_common import (  # noqa: E402
    dataset_characteristics,
    per_dataset_value_rank,
    render_per_dataset_table,
    render_friedman_table,
    render_posthoc_table,
)

EXPERIMENT_1A_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "Experiment_1a")
EXPERIMENT_1B_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "Experiment_1b")
EXPERIMENT_1C_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "Experiment_1c")
DATASET_CHAR_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "Dataset_Characteristics")

EXPERIMENT_1B_CONTROL = "xgbordinalv2"
EXPERIMENT_1B_ALTERNATIVES = ["xgbordinalv1", "xgbclassifier", "xgbregressor"]
EXPERIMENT_1A_CONTROL = "xgbordinalv2"
EXPERIMENT_1A_ALTERNATIVES = ["ogboost", "ordinalgbt", "ordinal_dt", "oeab"]

ALTERNATIVE_LABELS = {
    "xgbordinalv1": "XGBOrdinalV1", "xgbclassifier": "XGBClassifier", "xgbregressor": "XGBRegressor",
    "ogboost": "OGBoost", "ordinalgbt": "ordinalgbt", "ordinal_dt": "Ordinal DT", "oeab": "OEAB",
}

_NUMBER_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def _common_datasets(df):
    """Number of datasets on which every unit has a result - the ones the
    rank and test statistics are computed over."""
    return int(df.pivot(index="unit", columns="dataset", values="mze_mean").notna().all(axis=0).sum())


def compute_statistics():
    experiment_1b = pd.read_csv(os.path.join(EXPERIMENT_1B_DIR, "experiment_1b_results.csv"))
    experiment_1a = pd.read_csv(os.path.join(EXPERIMENT_1A_DIR, "experiment_1a_results.csv"))

    run_experiment(
        "Experiment 1b (ORCA XGBoost wrappers)", experiment_1b,
        {"xgbordinalv2_vs_rest": [(EXPERIMENT_1B_CONTROL, c) for c in EXPERIMENT_1B_ALTERNATIVES]},
        "experiment_1b", EXPERIMENT_1B_DIR,
    )
    run_experiment(
        "Experiment 1a (ORCA alternatives)", experiment_1a,
        {"xgbordinalv2_vs_rest": [(EXPERIMENT_1A_CONTROL, c) for c in EXPERIMENT_1A_ALTERNATIVES]},
        "experiment_1a", EXPERIMENT_1A_DIR,
    )


def build_per_dataset_tables():
    """experiment_1c (Gutierrez et al.'s 16 ORCA precomputed baseline
    methods) only reports MZE and MAE: they published only point
    predictions (no probability distributions), so RPS/log loss/Brier/
    QWK/unimodality are not computable for that pool at all.

    Every rank is computed within its own experiment's method pool and
    dataset collection, never pooled across experiments.
    """
    k_orca = dataset_characteristics(DATASET_CHAR_DIR, "orca")

    # float_precision='round_trip': pandas' default C float parser isn't
    # exact, which can flip a near-tied rank in this specific 17-method,
    # 2-metric pool (see 04_analyze_experiment_1c.py).
    experiment_1c = pd.read_csv(os.path.join(EXPERIMENT_1C_DIR, "experiment_1c_results.csv"), float_precision="round_trip")
    experiment_1c["unit"] = experiment_1c["unit"].replace({"SCV1V1": "SVC1V1", "SVORIMLin": "SVORLin"})
    per_metric = per_dataset_value_rank(experiment_1c, "xgbordinalv2", ["mze", "mae"])

    experiment_1a = pd.read_csv(os.path.join(EXPERIMENT_1A_DIR, "experiment_1a_results.csv"))
    n_common, n_units = _common_datasets(experiment_1a), experiment_1a["unit"].nunique()
    per_metric4 = per_dataset_value_rank(experiment_1a, "xgbordinalv2", [m for _, ms in METRIC_GROUPS for m in ms])
    for group_key, metrics in METRIC_GROUPS:
        label = f"tab:perdataset-1a-{group_key}"
        caption = (
            f"Experiment 1a (ORCA, direct comparison), {group_key} results for XGBOrdinalV2, "
            f"restricted to the {n_common} datasets common to all {_NUMBER_WORDS[n_units]} methods ($K$: number of input "
            f"features; 1 = best rank, {n_units} = worst rank)."
        )
        print(f"\n%% ===== Experiment 1a {group_key} ({label}) =====")
        print(render_per_dataset_table(metrics, per_metric4, k_orca, caption, label))

    experiment_1b = pd.read_csv(os.path.join(EXPERIMENT_1B_DIR, "experiment_1b_results.csv"))
    n_units_1b = experiment_1b["unit"].nunique()
    per_metric_1b = per_dataset_value_rank(experiment_1b, "xgbordinalv2", [m for _, ms in METRIC_GROUPS for m in ms])
    for group_key, metrics in METRIC_GROUPS:
        label = f"tab:perdataset-1b-{group_key}"
        caption = (
            f"Experiment 1b (ORCA, direct comparison), {group_key} results for XGBOrdinalV2 "
            f"($K$: number of input features; 1 = best rank, {n_units_1b} = worst rank)."
        )
        print(f"\n%% ===== Experiment 1b {group_key} ({label}) =====")
        print(render_per_dataset_table(metrics, per_metric_1b, k_orca, caption, label))

    print("\n%% ===== Experiment 1c (tab:perdataset-1c) =====")
    print(render_per_dataset_table(
        ["mze", "mae"], per_metric, k_orca,
        "Experiment 1c (ORCA, indirect comparison), MZE and MAE results for XGBOrdinalV2 "
        "($K$: number of input features; 1 = best rank, 17 = worst rank).",
        "tab:perdataset-1c", fontsize="scriptsize",
    ))


def build_friedman_tables():
    experiment_dirs = {"experiment_1b": EXPERIMENT_1B_DIR, "experiment_1a": EXPERIMENT_1A_DIR}
    experiment_1a = pd.read_csv(os.path.join(EXPERIMENT_1A_DIR, "experiment_1a_results.csv"))
    scope_1a = f"{_common_datasets(experiment_1a)} datasets common to all {_NUMBER_WORDS[experiment_1a['unit'].nunique()]} methods."
    specs = [
        ("experiment_1b", "1b", "(ORCA, direct comparison)", "tab:experiment_1b-friedman", "17 datasets."),
        ("experiment_1a", "1a", "(ORCA, direct comparison)", "tab:experiment_1a-friedman", scope_1a),
    ]
    for exp_key, exp_num, recap, label, scope_note in specs:
        caption = (
            f"Experiment {exp_num} {recap}: Friedman test statistic and $p$-value per metric, across "
            f"{scope_note}"
        )
        print(f"\n%% ===== Experiment {exp_num}: Friedman =====")
        print(render_friedman_table(experiment_dirs[exp_key], exp_key, METRICS, caption, label))


def build_posthoc_tables():
    experiment_1a = pd.read_csv(os.path.join(EXPERIMENT_1A_DIR, "experiment_1a_results.csv"))
    n_common, n_units = _common_datasets(experiment_1a), experiment_1a["unit"].nunique()
    print("\n%% ===== Table: Experiment 1a post hoc (experiment_1a) =====")
    print(render_posthoc_table(
        EXPERIMENT_1A_DIR, "experiment_1a", METRICS, EXPERIMENT_1A_ALTERNATIVES, ALTERNATIVE_LABELS,
        "Experiment 1a (ORCA, direct comparison): Holm-corrected Wilcoxon post hoc effect sizes "
        "(rank-biserial correlation, XGBOrdinalV2 vs.\\ each alternative) for the comparisons narrated "
        f"in Section Experiment 1a, computed over the {n_common} datasets common to all {_NUMBER_WORDS[n_units]} methods. Positive "
        "always means XGBOrdinalV2 is better, accounting for whether each metric is higher-is-better "
        "(QWK, unimodality) or lower-is-better (all others). $^{*}p_{\\text{Holm}}<0.05$, "
        "$^{**}p_{\\text{Holm}}<0.01$; unmarked cells did not reach significance.",
        "tab:experiment_1a-posthoc",
    ))
    print("\n%% ===== Table: Experiment 1b post hoc (experiment_1b) =====")
    print(render_posthoc_table(
        EXPERIMENT_1B_DIR, "experiment_1b", METRICS, ["xgbordinalv1", "xgbclassifier", "xgbregressor"], ALTERNATIVE_LABELS,
        "Experiment 1b (ORCA, direct comparison): Holm-corrected Wilcoxon post hoc effect sizes "
        "(rank-biserial correlation, XGBOrdinalV2 vs.\\ each alternative) for the comparisons narrated "
        "in Appendix A, Section Experiment 1b. Positive always means XGBOrdinalV2 is better, "
        "accounting for whether each metric is higher-is-better (QWK, unimodality) or lower-is-better "
        "(all others). $^{*}p_{\\text{Holm}}<0.05$, $^{**}p_{\\text{Holm}}<0.01$; unmarked cells did "
        "not reach significance.",
        "tab:experiment_1b-posthoc",
    ))


def main():
    compute_statistics()
    build_per_dataset_tables()
    build_friedman_tables()
    build_posthoc_tables()


if __name__ == "__main__":
    main()

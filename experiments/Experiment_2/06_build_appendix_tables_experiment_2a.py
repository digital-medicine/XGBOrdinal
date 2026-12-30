"""
Appendix tables for Experiment 2a: computes the underlying statistics
(Friedman test, Holm-corrected post hoc - see ../utils/stats_common.py)
and renders the Friedman-statistic table and
post hoc effect-size table that depend on them, in one pass. Rendering
itself lives in ../utils/latex_table_common.py, shared with
Experiment_1's and Experiment_3's own versions of these tables.

Hypothesis: does XGBOrdinalV2 (control) outperform each alternative?
H0: no rank difference between XGBOrdinalV2 and each of
OGBoost/ordinalgbt/ordinal decision tree/OEAB, across datasets. All 8
metrics tested: MZE, MAE, AMAE, QWK, RPS, log loss, Brier, unimodality
proportion. Never mixed with Experiment 3's own statistics.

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
from metric_groups import METRICS  # noqa: E402
from latex_table_common import render_friedman_table, render_posthoc_table  # noqa: E402

EXPERIMENT_2A_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "Experiment_2a")

EXPERIMENT_2A_CONTROL = "xgbordinalv2"
EXPERIMENT_2A_ALTERNATIVES = ["ogboost", "ordinalgbt", "ordinal_dt", "oeab"]

ALTERNATIVE_LABELS = {
    "ogboost": "OGBoost", "ordinalgbt": "ordinalgbt", "ordinal_dt": "Ordinal DT", "oeab": "OEAB",
}


def compute_statistics():
    experiment_2a = pd.read_csv(os.path.join(EXPERIMENT_2A_DIR, "experiment_2a_results.csv"))

    run_experiment(
        "Experiment 2a (TOC-UCO comparison)", experiment_2a,
        {"xgbordinalv2_vs_rest": [(EXPERIMENT_2A_CONTROL, c) for c in EXPERIMENT_2A_ALTERNATIVES]},
        "experiment_2a", EXPERIMENT_2A_DIR,
    )


def build_friedman_table():
    caption = (
        "Experiment 2a (TOC-UCO, direct comparison): Friedman test statistic and $p$-value per "
        "metric, across 22 datasets."
    )
    print("\n%% ===== Experiment 2a: Friedman =====")
    print(render_friedman_table(EXPERIMENT_2A_DIR, "experiment_2a", METRICS, caption, "tab:experiment_2a-friedman"))


def build_posthoc_table():
    print("\n%% ===== Table: Experiment 2a post hoc (experiment_2a) =====")
    print(render_posthoc_table(
        EXPERIMENT_2A_DIR, "experiment_2a", METRICS, EXPERIMENT_2A_ALTERNATIVES, ALTERNATIVE_LABELS,
        "Experiment 2a (TOC-UCO, direct comparison): Holm-corrected Wilcoxon post hoc effect sizes "
        "(rank-biserial correlation, XGBOrdinalV2 vs.\\ each alternative) for the comparisons narrated "
        "in Section Experiment 2a. Positive always means XGBOrdinalV2 is better, accounting for "
        "whether each metric is higher-is-better (QWK, unimodality) or lower-is-better (all others). "
        "$^{*}p_{\\text{Holm}}<0.05$, $^{**}p_{\\text{Holm}}<0.01$; unmarked cells did not reach significance.",
        "tab:experiment_2a-posthoc",
    ))


def main():
    compute_statistics()
    build_friedman_table()
    build_posthoc_table()


if __name__ == "__main__":
    main()

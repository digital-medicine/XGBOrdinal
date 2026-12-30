"""
Appendix table for Experiment 3: computes the underlying statistics
(Friedman test, Holm-corrected post hoc - see ../utils/stats_common.py)
and renders the Friedman-statistic table that depends on them, in one
pass. Rendering itself lives in
../utils/latex_table_common.py, shared with Experiment_1's and
Experiment_2's own versions of this table.

Hypotheses: alpha axis - does the DWMO loss (alpha in {1,2}) improve on
plain logistic loss (alpha=0), within each alignment? H0: no rank
difference between an alpha>0 arm and its matching-alignment alpha=0
arm, across datasets. Alignment axis - does alignment strategy matter
on its own? H0: no rank difference between the monotonicity and
normalization arm at each matching alpha value (3 pairs), corrected as
its own family. All 8 metrics tested: MZE, MAE, AMAE, QWK, RPS, log
loss, Brier, unimodality proportion. Never mixed with Experiment 2a's
own statistics.

experiment_3 carries each metric twice in its own Friedman CSV (once
per post hoc family, "alpha_vs_alpha0" and "alignment_vs_alignment")
with identical stat/p in both rows, since a single omnibus Friedman
test across all six arms gates both post hoc families, not two separate
tests - render_friedman_table deduplicates to one row per metric
(drop_duplicates on "metric").

Experiment 3's post hoc table has a different shape from every other
post hoc table - separate alpha-effect and alignment-effect column
families - and is rendered by render_ablation_posthoc_table.
"""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "utils"))
from stats_common import run_experiment  # noqa: E402
from metric_groups import METRICS  # noqa: E402
from latex_table_common import render_ablation_posthoc_table, render_friedman_table  # noqa: E402

EXPERIMENT_3_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "Experiment_3")

EXPERIMENT_3_ALPHA_PAIRS = [
    ("ablation_a1_monotonic", "ablation_a0_monotonic"),
    ("ablation_a2_monotonic", "ablation_a0_monotonic"),
    ("ablation_a1_normalized", "ablation_a0_normalized"),
    ("ablation_a2_normalized", "ablation_a0_normalized"),
]
EXPERIMENT_3_ALIGNMENT_PAIRS = [
    ("ablation_a0_monotonic", "ablation_a0_normalized"),
    ("ablation_a1_monotonic", "ablation_a1_normalized"),
    ("ablation_a2_monotonic", "ablation_a2_normalized"),
]


def compute_statistics():
    experiment_3 = pd.read_csv(os.path.join(EXPERIMENT_3_DIR, "experiment_3_results.csv"))

    run_experiment(
        "Experiment 3 (ablation)", experiment_3,
        {"alpha_vs_alpha0": EXPERIMENT_3_ALPHA_PAIRS, "alignment_vs_alignment": EXPERIMENT_3_ALIGNMENT_PAIRS},
        "experiment_3", EXPERIMENT_3_DIR,
    )


def build_friedman_table():
    caption = (
        "Experiment 3 (TOC-UCO, ablation): Friedman test statistic and $p$-value per metric, across "
        "22 datasets, one omnibus test per metric across all 6 arms; this single test gates both post "
        "hoc families (Table~\\ref{tab:experiment_3-posthoc})."
    )
    print("\n%% ===== Experiment 3: Friedman =====")
    print(render_friedman_table(EXPERIMENT_3_DIR, "experiment_3", METRICS, caption, "tab:experiment_3-friedman"))


def build_posthoc_table():
    caption = (
        "Experiment 3 (TOC-UCO, ablation): Holm-corrected Wilcoxon post hoc effect sizes "
        "(rank-biserial correlation) for the same comparisons narrated in Section Experiment 3. "
        "Sign convention: for the $\\alpha$-effect columns, positive means the $\\alpha>0$ arm "
        "(column header) improves that metric relative to $\\alpha=0$; for the alignment columns, "
        "positive means monotonicity alignment improves that metric relative to normalization "
        "alignment at the given $\\alpha$. Signs are oriented so that positive always means "
        "``better'', accounting for whether each metric is higher-is-better (QWK) or lower-is-better "
        "(all others). $^{*}p_{\\text{Holm}}<0.05$, $^{**}p_{\\text{Holm}}<0.01$; unmarked cells did "
        "not reach significance. M = monotonicity alignment, N = normalization alignment."
    )
    print("\n%% ===== Experiment 3: post hoc =====")
    print(render_ablation_posthoc_table(
        EXPERIMENT_3_DIR, "experiment_3", METRICS,
        EXPERIMENT_3_ALPHA_PAIRS, EXPERIMENT_3_ALIGNMENT_PAIRS, caption, "tab:experiment_3-posthoc",
    ))


def main():
    compute_statistics()
    build_friedman_table()
    build_posthoc_table()


if __name__ == "__main__":
    main()

"""
Appendix Hyperparameter Selection tables (tab:selection-alpha-alignment,
tab:selection-base-grid). Reads the CSVs Experiment_1/02_aggregate_experiment_1ab.py
and Experiment_2/02_aggregate_experiment_2a.py already produce in
results/Hyperparameter_Selection/ - lives here, not in either
Experiment_N folder, since its content spans both runs.

The 8 methods do not share one parameterization of the base grid.
OGBoost's tree-depth parameter is called "base_learner_max_depth" (not
"max_depth"), OGBoost/ordinalgbt's learning_rate grid is {0.05, 0.1} and
OEAB's {0.001, 0.005} rather than the XGBoost-family's {0.15, 0.3}, and
OEAB has no max_depth. HYPERPARAM_ALIASES below is the one, explicit
per-unit name mapping; the table takes the smaller value of each grid.
"""

import os

import pandas as pd

HYPERPARAM_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "Hyperparameter_Selection")

UNITS = [
    ("xgbordinalv2", "XGBOrdinalV2"), ("xgbordinalv1", "XGBOrdinalV1"),
    ("xgbclassifier", "XGBClassifier"), ("xgbregressor", "XGBRegressor"),
    ("ogboost", "OGBoost"), ("ordinalgbt", "ordinalgbt"), ("ordinal_dt", "Ordinal DT"),
    ("oeab", "OEAB"),
]
BASE_GRID_HPS = ["n_estimators", "max_depth", "learning_rate"]
HYPERPARAM_ALIASES = {("ogboost", "max_depth"): "base_learner_max_depth"}


def _pct(df, hyperparameter, value):
    row = df[(df["hyperparameter"] == hyperparameter) & (df["value"].astype(str) == str(value))]
    if row.empty:
        return None
    return row["proportion"].iloc[0] * 100


def render_alpha_alignment_table():
    orca = pd.read_csv(os.path.join(HYPERPARAM_DIR, "orca_xgbordinalv2_alpha_alignment_frequency.csv"))
    tocuco = pd.read_csv(os.path.join(HYPERPARAM_DIR, "xgbordinalv2_alpha_alignment_frequency.csv"))

    rows = [("ORCA (Experiments 1a, 1b, 1c)", 510, orca), ("TOC-UCO (Experiment 2a)", 660, tocuco)]
    lines = [
        r"\begin{table}[h]",
        r"    \centering",
        r"    \begin{tabular}{lcccc}",
        r"        \toprule",
        r"        Run & $\alpha=1$ & $\alpha=2$ & Monotonic & Normalized \\",
        r"        \midrule",
    ]
    for label, n, df in rows:
        a1, a2 = _pct(df, "alpha", 1), _pct(df, "alpha", 2)
        mono, norm = _pct(df, "alignment", "monotonic"), _pct(df, "alignment", "normalized")
        lines.append(f"        {label}, $n={n}$ & {a1:.1f}\\% & {a2:.1f}\\% & {mono:.1f}\\% & {norm:.1f}\\% \\\\")
    lines += [
        r"        \bottomrule",
        r"    \end{tabular}",
        r"    \caption{XGBOrdinalV2's $\alpha$ and alignment selection frequency, as a proportion "
        r"of (dataset, seed) units. $n$ is the number of units (datasets $\times$ 30 seeds) "
        r"contributing to each row.}",
        r"    \label{tab:selection-alpha-alignment}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def render_base_grid_table():
    freq = pd.read_csv(os.path.join(HYPERPARAM_DIR, "orca_selection_frequency.csv"))
    lines = [
        r"\begin{table}[h]",
        r"    \centering",
        r"    \begin{tabular}{lccc}",
        r"        \toprule",
        r"        Method & n\_estimators (50 vs.\ 100) & max\_depth (3 vs.\ 6) & "
        r"learning\_rate (smaller vs.\ 0.3) \\",
        r"        \midrule",
    ]
    for unit, label in UNITS:
        df = freq[freq["unit"] == unit]
        cells = []
        for hp in BASE_GRID_HPS:
            actual_hp = HYPERPARAM_ALIASES.get((unit, hp), hp)
            sub = df[df["hyperparameter"] == actual_hp].copy()
            if sub.empty:
                cells.append(r"---")
                continue
            sub["value"] = pd.to_numeric(sub["value"])
            smaller = sub.loc[sub["value"].idxmin()]
            cells.append(f"{smaller['proportion'] * 100:.1f}\\%")
        lines.append(f"        {label} & {cells[0]} & {cells[1]} & {cells[2]} \\\\")
    lines += [
        r"        \bottomrule",
        r"    \end{tabular}",
        r"    \caption{Proportion of (dataset, seed) units selecting the smaller (first-listed) "
        r"of the two grid values for each shared hyperparameter (17 ORCA datasets $\times$ 30 "
        r"seeds, or 12 $\times$ 30 for ordinalgbt; see above). learning\_rate's smaller value is "
        r"0.15 for the XGBoost-family methods, 0.05 for OGBoost/ordinalgbt, and 0.001 for OEAB, "
        r"whose n\_estimators values are 10 and 30 (not 50 and 100). The ordinal "
        r"decision tree has neither n\_estimators nor learning\_rate, being a single tree rather "
        r"than an ensemble, and OEAB has no max\_depth (its hidden-layer width is tuned instead).}",
        r"    \label{tab:selection-base-grid}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def main():
    print("\n%% ===== Table: Hyperparameter selection, alpha/alignment (tab:selection-alpha-alignment) =====")
    print(render_alpha_alignment_table())
    print("\n%% ===== Table: Hyperparameter selection, base grid (tab:selection-base-grid) =====")
    print(render_base_grid_table())


if __name__ == "__main__":
    main()

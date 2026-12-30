"""
Shared LaTeX table rendering for the manuscript's Results-section and
Appendix tables - each experiment builds its own table shapes from its
own aggregated CSVs (camera_ready_common.py's summary tables,
stats_common.py's Friedman/post hoc output), with the
rendering logic held once here instead of once per experiment.

Metric display labels: acronyms (MZE, MAE, AMAE, QWK, RPS) stay
all-caps; multi-word or proper-noun labels ("Log Loss", "Brier",
"Unimodality") use title case, matching how they read in running prose.
"""

import os

import pandas as pd

from metric_groups import HIGHER_IS_BETTER

METRIC_LABELS = {
    "mze": "MZE", "mae": "MAE", "amae": "AMAE", "qwk": "QWK", "rps": "RPS",
    "log_loss": "Log Loss", "brier": "Brier", "unimodality_proportion": "Unimodality",
}


# ---------------------------------------------------------------------
# Results-section / Appendix A "Supplementary Comparisons" tables
# (mean+-std; rank; best% per method, from *_camera_ready_wide.csv)
# ---------------------------------------------------------------------

def load_camera_ready_wide(agg_dir, exp_key):
    return pd.read_csv(os.path.join(agg_dir, f"{exp_key}_camera_ready_wide.csv")).set_index("Method")


def _bold_best_rank(df, metrics):
    return {m: df[f"{m} rank"].astype(float).idxmin() for m in metrics}


def _bold_best_share(df, metrics):
    best = {}
    for m in metrics:
        shares = df[f"{m} best%"].astype(str).str.rstrip("%").replace("-", "-1").astype(float)
        best[m] = shares.idxmax()
    return best


def _fmt_val(val):
    return str(val).replace(" +/- ", r"$\pm$")


def _fmt_pct(val):
    return str(val).replace("%", r"\%")


def render_results_table(df, metrics, method_labels, caption, label):
    """metrics here are UPPERCASE, matching *_camera_ready_wide.csv's own
    columns (see camera_ready_common.py's wide_camera_ready)."""
    best_rank = _bold_best_rank(df, metrics)
    best_share = _bold_best_share(df, metrics)

    header = " & ".join(METRIC_LABELS.get(m.lower(), m) for m in metrics)
    lines = [
        r"\begin{table*}[h]",
        r"    \centering",
        r"    \footnotesize",
        r"    \setlength{\tabcolsep}{1.5mm}",
        r"    \begin{tabular}{l" + "c" * len(metrics) + "}",
        r"        \toprule",
        f"        Method & {header} \\\\",
        r"        \midrule",
    ]
    for method in df.index:
        label_str = method_labels.get(method, method)
        cells = [label_str]
        for m in metrics:
            val = _fmt_val(df.loc[method, m])
            rank = df.loc[method, f"{m} rank"]
            share = _fmt_pct(df.loc[method, f"{m} best%"])
            value_rank = f"{val}; {rank}"
            if best_rank[m] == method:
                value_rank = f"\\textbf{{{value_rank}}}"
            share_str = f"\\textbf{{{share}}}" if best_share[m] == method else share
            cells.append(f"{value_rank}; {share_str}")
        lines.append("        " + " & ".join(str(c) for c in cells) + r" \\")
    lines += [
        r"        \bottomrule",
        r"    \end{tabular}",
        f"    \\caption{{{caption}}}",
        f"    \\label{{{label}}}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------
# Appendix B "Post Hoc Statistical Tests" - Friedman table
# ---------------------------------------------------------------------

def fmt_friedman_p(p):
    return "$<0.001$" if p < 0.001 else f"${p:.3f}$"


def render_friedman_table(agg_dir, exp_key, metrics, caption, label):
    df = pd.read_csv(os.path.join(agg_dir, f"{exp_key}_friedman.csv"))
    df = df.drop_duplicates(subset="metric", keep="first")
    lines = [
        r"\begin{table*}[h]",
        r"    \centering",
        r"    \footnotesize",
        r"    \begin{tabular}{lcc}",
        r"        \toprule",
        r"        Metric & $\chi^2$ & $p$ \\",
        r"        \midrule",
    ]
    for m in metrics:
        row = df[df["metric"] == m].iloc[0]
        lines.append(f"        {METRIC_LABELS[m]} & {row['friedman_stat']:.2f} & {fmt_friedman_p(row['friedman_p'])} \\\\")
    lines += [
        r"        \bottomrule",
        r"    \end{tabular}",
        f"    \\caption{{{caption}}}",
        f"    \\label{{{label}}}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------
# Appendix B - Holm-corrected Wilcoxon post hoc effect-size table
# ---------------------------------------------------------------------

def _signed(row):
    val = row["rank_biserial"]
    if row["metric"] not in HIGHER_IS_BETTER:
        val = -val
    return val


def _stars(p_holm):
    if p_holm < 0.01:
        return "^{**}"
    if p_holm < 0.05:
        return "^{*}"
    return ""


def _fmt_effect(val, p_holm):
    sign = "+" if val >= 0 else "-"
    return f"${sign}{abs(val):.2f}{_stars(p_holm)}$"


def render_posthoc_table(agg_dir, exp_key, metrics, alternatives, alternative_labels, caption, label):
    """Control-vs-rest shape: one family (control vs each alternative),
    one column per alternative. Experiment 3's post hoc table has a
    different shape (separate alpha-effect/alignment-effect column
    families) and is rendered by render_ablation_posthoc_table."""
    df = pd.read_csv(os.path.join(agg_dir, f"{exp_key}_posthoc.csv"))
    df["signed"] = df.apply(_signed, axis=1)

    header = " & ".join(alternative_labels.get(c, c) for c in alternatives)
    lines = [
        r"\begin{table*}[h]",
        r"    \centering",
        r"    \footnotesize",
        r"    \begin{tabular}{l" + "c" * len(alternatives) + "}",
        r"        \toprule",
        f"        Metric & {header} \\\\",
        r"        \midrule",
    ]
    for metric in metrics:
        cells = [METRIC_LABELS[metric]]
        for comp in alternatives:
            sub = df[(df.metric == metric) & (df.unit_b == comp)]
            if len(sub) == 0:
                cells.append("--")
                continue
            r = sub.iloc[0]
            cells.append(_fmt_effect(r["signed"], r["p_holm"]))
        lines.append("        " + " & ".join(cells) + r" \\")
    lines += [
        r"        \bottomrule",
        r"    \end{tabular}",
        f"    \\caption{{{caption}}}",
        f"    \\label{{{label}}}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


def render_ablation_posthoc_table(agg_dir, exp_key, metrics, alpha_pairs, alignment_pairs, caption, label):
    """Experiment 3's two post hoc families side by side: alpha effect
    (each alpha>0 arm vs its matching-alignment alpha=0 arm, one column
    per pair, headed "<alpha>,<M|N>" for monotonic/normalized) and
    alignment effect (monotonic minus normalized at each alpha). Positive
    always means the first-listed arm is better on that metric."""
    df = pd.read_csv(os.path.join(agg_dir, f"{exp_key}_posthoc.csv")).drop_duplicates()
    df["signed"] = df.apply(_signed, axis=1)

    def alpha_of(unit):
        return unit.split("_")[1][1:]

    def alignment_letter(unit):
        return "M" if unit.endswith("monotonic") else "N"

    alpha_heads = [f"{alpha_of(a)},{alignment_letter(a)}" for a, _ in alpha_pairs]
    align_heads = [f"$\\alpha={alpha_of(a)}$" for a, _ in alignment_pairs]
    n_alpha, n_align = len(alpha_pairs), len(alignment_pairs)
    lines = [
        r"\begin{table*}[h]",
        r"    \centering",
        r"    \scriptsize",
        r"    \setlength{\tabcolsep}{1.3mm}",
        r"    \begin{tabular}{l" + "c" * (n_alpha + n_align) + "}",
        r"        \toprule",
        f"        & \\multicolumn{{{n_alpha}}}{{c}}{{$\\alpha$ effect (vs.\\ $\\alpha=0$)}} "
        f"& \\multicolumn{{{n_align}}}{{c}}{{Alignment effect (Mono. $-$ Norm.)}} \\\\",
        f"        \\cmidrule(lr){{2-{1 + n_alpha}}} \\cmidrule(lr){{{2 + n_alpha}-{1 + n_alpha + n_align}}}",
        "        Metric & " + " & ".join(alpha_heads + align_heads) + " \\\\",
        r"        \midrule",
    ]
    for metric in metrics:
        cells = [METRIC_LABELS[metric]]
        for unit_a, unit_b in list(alpha_pairs) + list(alignment_pairs):
            r = df[(df.metric == metric) & (df.unit_a == unit_a) & (df.unit_b == unit_b)].iloc[0]
            cells.append(_fmt_effect(r["signed"], r["p_holm"]))
        lines.append("        " + " & ".join(cells) + r" \\")
    lines += [
        r"        \bottomrule",
        r"    \end{tabular}",
        f"    \\caption{{{caption}}}",
        f"    \\label{{{label}}}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------
# Appendix A per-dataset breakdown tables of XGBOrdinalV2
# ---------------------------------------------------------------------

def dataset_characteristics(dataset_char_dir, name):
    return pd.read_csv(os.path.join(dataset_char_dir, f"dataset_characteristics_{name}.csv")).set_index("Dataset")["K"]


def per_dataset_value_rank(df, target_unit, metrics):
    """{metric: {dataset: (mean, std, rank)}} for `target_unit`, rank
    computed within the experiment's own usable (all-units-present) datasets
    only - identical convention to camera_ready_common.py."""
    out = {}
    for metric in metrics:
        mean_mat = df.pivot(index="unit", columns="dataset", values=f"{metric}_mean")
        std_mat = df.pivot(index="unit", columns="dataset", values=f"{metric}_std")
        usable = mean_mat.columns[mean_mat.notna().all(axis=0)]
        ascending = metric not in HIGHER_IS_BETTER
        ranks = mean_mat[usable].rank(axis=0, ascending=ascending)
        out[metric] = {
            ds: (mean_mat.loc[target_unit, ds], std_mat.loc[target_unit, ds], ranks.loc[target_unit, ds])
            for ds in usable
        }
    return out


def _fmt_per_dataset(mean, std):
    return f"{mean:.4f}$\\pm${std:.4f}"


def _fmt_per_dataset_rank(rank):
    return f"{rank:g}"


def render_per_dataset_table(metrics, per_metric, k_series, caption, label, fontsize="footnotesize", dataset_display=None):
    """fontsize: \\scriptsize for a 17-row table that needs to fit,
    \\footnotesize otherwise. dataset_display: optional dataset-name ->
    display-name callable (identity by default); TOC-UCO's own dataset
    names carry an "ocNN_" prefix that display strips, while sorting
    (below) still uses the raw name."""
    dataset_display = dataset_display or (lambda d: d)
    header = " & ".join(["Dataset", "$K$"] + [METRIC_LABELS.get(m, m.upper()) for m in metrics])
    datasets = sorted(next(iter(per_metric.values())).keys())
    lines = [
        r"\begin{table*}[h]",
        r"    \centering",
        f"    \\{fontsize}",
        r"    \setlength{\tabcolsep}{1.5mm}",
        r"    \begin{tabular}{l" + "c" * (1 + len(metrics)) + "}",
        r"        \toprule",
        f"        {header} \\\\",
        r"        \midrule",
    ]
    for ds in datasets:
        cells = [dataset_display(ds).replace("_", r"\_"), str(int(k_series[ds]))]
        for m in metrics:
            mean, std, rank = per_metric[m][ds]
            cells.append(f"{_fmt_per_dataset(mean, std)}; {_fmt_per_dataset_rank(rank)}")
        lines.append("        " + " & ".join(cells) + r" \\")
    lines += [
        r"        \bottomrule",
        r"    \end{tabular}",
        f"    \\caption{{{caption}}}",
        f"    \\label{{{label}}}",
        r"\end{table*}",
    ]
    return "\n".join(lines)

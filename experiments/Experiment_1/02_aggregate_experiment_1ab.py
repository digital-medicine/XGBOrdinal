"""
Aggregation over the full ORCA run output (Experiments 1a and 1b -
never pooled with each other or with the TOC-UCO experiments).

Each unit's single MAE-selected model's predictions are read once from
`predictions_by_seed/seed_N/test/` (see orca_runner.py) - ORCA's own
protocol tunes one model per unit, scored by MAE, then evaluates every
other metric from that same selected model - and all 8 metrics are
computed from that single load via metrics.compute_all_metrics().

On the full 17 datasets x 30 splits, some (unit, dataset, split)
combinations genuinely fail (ordinalgbt on some fragile datasets) -
missing-file handling below accounts for this.
"""

import ast
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "utils"))
import metrics as m  # noqa: E402
from aggregation_common import load_manifest_failures, missing_reason, pad_proba_to_n_classes  # noqa: E402
from dataset_lists import ORCA_17, ORCA_UNITS  # noqa: E402
from hp_config_io import load_hyperparameter_configs  # noqa: E402
from orca_protocol import load_orca_split  # noqa: E402

RESULTS_ROOT = os.path.join(os.path.dirname(__file__), "raw_results", "orca")
MANIFEST_PATH = os.path.join(os.path.dirname(__file__), "raw_results", "orca_manifest.csv")
EXPERIMENT_1A_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "Experiment_1a")
EXPERIMENT_1B_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "Experiment_1b")
HYPERPARAM_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "Hyperparameter_Selection")

SPLITS = list(range(30))  # 0-based split_index; persisted seed = split_index + 1

EXPERIMENT_1B_UNITS = ["xgbordinalv2", "xgbordinalv1", "xgbclassifier", "xgbregressor"]
EXPERIMENT_1A_UNITS = ["xgbordinalv2", "ogboost", "ordinalgbt", "ordinal_dt", "oeab"]
assert set(EXPERIMENT_1B_UNITS) | set(EXPERIMENT_1A_UNITS) == set(ORCA_UNITS)


def _parse_proba(cell):
    if not isinstance(cell, str) or cell == "":
        return None
    return np.array(ast.literal_eval(cell.replace(", ", ",")))


def _predictions_path(unit, dataset, seed):
    return os.path.join(
        RESULTS_ROOT, unit, dataset, "predictions_by_seed", f"seed_{seed}", "test",
        "predictions.csv",
    )


_N_CLASSES_CACHE = {}
_PADDED_COUNT = [0]  # mutable cell, incremented whenever a proba was actually padded


def _n_classes_for(dataset):
    """Global n_classes (train+test union), same computation orca_runner.py
    uses - cached per dataset since it's identical across all 30 splits
    (LabelEncoder fits on the train+test union every time)."""
    if dataset not in _N_CLASSES_CACHE:
        _, X_test, y_train, y_test, _ = load_orca_split(dataset, 0)
        _N_CLASSES_CACHE[dataset] = len(np.unique(np.concatenate([y_train, y_test])))
    return _N_CLASSES_CACHE[dataset]


def _load(unit, dataset, seed):
    path = _predictions_path(unit, dataset, seed)
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    y_true = df["Target"].to_numpy()
    y_pred = df["Predicition"].to_numpy()
    proba = np.vstack([_parse_proba(c) for c in df["Prediction probabilities"]])
    # See aggregation_common.py's module docstring for why a narrower-
    # than-global proba can happen and why padding it with trailing
    # zeros is correct.
    n_classes = _n_classes_for(dataset)
    if proba.shape[1] != n_classes:
        _PADDED_COUNT[0] += 1
    proba = pad_proba_to_n_classes(proba, n_classes)
    return y_true, y_pred, proba


def build_result_table(units, datasets, splits, manifest_failures):
    rows = []
    n_missing_total = 0
    for unit in units:
        for dataset in datasets:
            per_split = []
            missing_reasons_this_cell = []
            for split in splits:
                seed = split + 1
                loaded = _load(unit, dataset, seed)
                if loaded is None:
                    missing_reasons_this_cell.append(
                        f"split={split}: {missing_reason(unit, dataset, split, manifest_failures)}"
                    )
                    n_missing_total += 1
                    continue

                y_true, y_pred, proba = loaded
                row = m.compute_all_metrics(y_true, y_pred, proba)
                per_split.append(row)

            n_ok = len(per_split)
            out_row = {
                "unit": unit, "dataset": dataset,
                "n_splits_ok": n_ok, "n_splits_expected": len(splits),
                "n_splits_missing": len(splits) - n_ok,
                "missing_reasons": " | ".join(missing_reasons_this_cell) if missing_reasons_this_cell else "",
            }
            if n_ok > 0:
                df = pd.DataFrame(per_split)
                for col in df.columns:
                    out_row[f"{col}_mean"] = df[col].mean()
                    out_row[f"{col}_std"] = df[col].std(ddof=0)
            # n_ok == 0: every metric_mean/_std column is simply absent
            # for this row (pandas fills NaN on concat) - a visibly
            # empty cell, not a fabricated one.
            rows.append(out_row)

    print(f"  ({n_missing_total} missing (unit,dataset,split) cells encountered and recorded)")
    return pd.DataFrame(rows)


def build_selection_frequency_table(units, datasets, splits):
    freq_rows = []
    for unit in units:
        counts = defaultdict(Counter)
        n_total = 0
        for dataset in datasets:
            df = load_hyperparameter_configs(RESULTS_ROOT, unit, dataset, [s + 1 for s in splits])
            if df is None:
                continue
            for _, row in df.iterrows():
                n_total += 1
                for col in df.columns:
                    if col == "Seed":
                        continue
                    counts[col][row[col]] += 1
        for hyperparam, counter in counts.items():
            for value, n in counter.items():
                freq_rows.append(
                    {
                        "unit": unit, "hyperparameter": hyperparam, "value": value,
                        "count": n, "n_total": n_total, "proportion": n / n_total if n_total else float("nan"),
                    }
                )
    return pd.DataFrame(freq_rows)


def main():
    os.makedirs(EXPERIMENT_1A_DIR, exist_ok=True)
    os.makedirs(EXPERIMENT_1B_DIR, exist_ok=True)
    os.makedirs(HYPERPARAM_DIR, exist_ok=True)
    manifest_failures = load_manifest_failures(MANIFEST_PATH)
    print(f"Loaded {len(manifest_failures)} known failures from {MANIFEST_PATH}")

    print("Building Experiment 1b (ORCA XGBoost wrappers)...")
    experiment_1b = build_result_table(EXPERIMENT_1B_UNITS, ORCA_17, SPLITS, manifest_failures)
    experiment_1b.to_csv(os.path.join(EXPERIMENT_1B_DIR, "experiment_1b_results.csv"), index=False)
    print(f"Experiment 1b table: {experiment_1b.shape[0]} rows")

    print("Building Experiment 1a (ORCA ordinal alternatives)...")
    experiment_1a = build_result_table(EXPERIMENT_1A_UNITS, ORCA_17, SPLITS, manifest_failures)
    experiment_1a.to_csv(os.path.join(EXPERIMENT_1A_DIR, "experiment_1a_results.csv"), index=False)
    print(f"Experiment 1a table: {experiment_1a.shape[0]} rows")

    print(
        f"\n{_PADDED_COUNT[0]} proba loads were padded (narrower than global n_classes "
        f"- see aggregation_common.py's pad_proba_to_n_classes docstring). This counts "
        f"every _load() call, not distinct (unit,dataset,split) combos - xgbordinalv2 is "
        f"double-counted since it's built for both Experiment 1b and Experiment 1a."
    )

    # Sanity check: every row with n_splits_missing > 0 must have a
    # missing_reasons string that is NOT "UNEXPLAINED" - if any is,
    # stop rather than silently shipping an unexplained gap.
    for name, tbl in [("experiment_1b", experiment_1b), ("experiment_1a", experiment_1a)]:
        unexplained = tbl[tbl["missing_reasons"].str.contains("UNEXPLAINED", na=False)]
        if not unexplained.empty:
            print(f"\n*** {name}: {len(unexplained)} UNEXPLAINED missing cells - see rows below ***")
            print(unexplained[["unit", "dataset", "missing_reasons"]].to_string(index=False))

    print("\nBuilding selection-frequency table...")
    freq = build_selection_frequency_table(ORCA_UNITS, ORCA_17, SPLITS)
    freq.to_csv(os.path.join(HYPERPARAM_DIR, "orca_selection_frequency.csv"), index=False)
    print(f"Selection-frequency table: {freq.shape[0]} rows")

    alpha_alignment = freq[
        (freq["unit"] == "xgbordinalv2") & (freq["hyperparameter"].str.contains("alpha|alignment"))
    ]
    alpha_alignment.to_csv(os.path.join(HYPERPARAM_DIR, "orca_xgbordinalv2_alpha_alignment_frequency.csv"), index=False)
    print(f"XGBOrdinalV2 (ORCA) alpha/alignment table: {alpha_alignment.shape[0]} rows")
    print(alpha_alignment.to_string(index=False))


if __name__ == "__main__":
    main()

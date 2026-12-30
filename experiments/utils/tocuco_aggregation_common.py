"""
Shared TOC-UCO-protocol aggregation logic behind Experiment 2's
(Experiment_2/02_aggregate_experiment_2a.py) and Experiment 3's
(Experiment_3/02_aggregate_experiment_3.py) own aggregation scripts -
both read predictions in the identical tocuco_runner.py-produced
layout and compute the same metrics from them, just over a different
raw run root and unit list. Mirrors Experiment_1/02_aggregate_experiment_1ab.py's
own logic.
"""

import ast
import os
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from aggregation_common import missing_reason, pad_proba_to_n_classes  # noqa: E402
from hp_config_io import load_hyperparameter_configs  # noqa: E402
from metrics import compute_all_metrics  # noqa: E402
from tocuco_protocol import load_tocuco_dataset  # noqa: E402


def make_n_classes_cache(tocuco_root):
    """Returns a `n_classes_for(dataset)` closure, cached per dataset -
    global n_classes (train+test union) is identical across all 30
    seeds (the boolean masks partition one fixed pool, they don't
    resample it)."""
    cache = {}

    def n_classes_for(dataset):
        if dataset not in cache:
            _, _, y_train, y_test = load_tocuco_dataset(tocuco_root, dataset, 0)
            cache[dataset] = len(np.unique(np.concatenate([y_train, y_test])))
        return cache[dataset]

    return n_classes_for


def _parse_proba(cell):
    return np.array(ast.literal_eval(cell.replace(", ", ",")))


def _predictions_path(results_root, unit, dataset, seed):
    return os.path.join(
        results_root, unit, dataset, "predictions_by_seed", f"seed_{seed}", "test", "predictions.csv",
    )


def load_unit_dataset_seed(results_root, unit, dataset, seed, n_classes_for):
    path = _predictions_path(results_root, unit, dataset, seed)
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    y_true = df["Target"].to_numpy()
    y_pred = df["Predicition"].to_numpy()
    proba = np.vstack([_parse_proba(c) for c in df["Prediction probabilities"]])
    n_classes = n_classes_for(dataset)
    padded = proba.shape[1] != n_classes
    proba = pad_proba_to_n_classes(proba, n_classes)
    return y_true, y_pred, proba, padded


def build_result_table(results_root, units, datasets, seeds, manifest_failures, n_classes_for):
    """Pads any narrower-than-global proba matrix via pad_proba_to_n_classes
    (see aggregation_common.py) - a defensive check that TOC-UCO does not
    trigger, unlike some small ORCA datasets. Returns (result_df, n_padded)."""
    rows = []
    n_missing_total = 0
    n_padded = 0
    for unit in units:
        for dataset in datasets:
            per_seed = []
            missing_reasons_this_cell = []
            for seed in seeds:
                loaded = load_unit_dataset_seed(results_root, unit, dataset, seed, n_classes_for)
                if loaded is None:
                    missing_reasons_this_cell.append(
                        f"seed={seed}: {missing_reason(unit, dataset, seed, manifest_failures)}"
                    )
                    n_missing_total += 1
                    continue
                y_true, y_pred, proba, padded = loaded
                if padded:
                    n_padded += 1
                per_seed.append(compute_all_metrics(y_true, y_pred, proba))

            n_ok = len(per_seed)
            row = {
                "unit": unit, "dataset": dataset,
                "n_seeds_ok": n_ok, "n_seeds_expected": len(seeds),
                "n_seeds_missing": len(seeds) - n_ok,
                "missing_reasons": " | ".join(missing_reasons_this_cell) if missing_reasons_this_cell else "",
            }
            if n_ok > 0:
                df = pd.DataFrame(per_seed)
                for col in df.columns:
                    row[f"{col}_mean"] = df[col].mean()
                    row[f"{col}_std"] = df[col].std(ddof=0)
            rows.append(row)

    print(f"  ({n_missing_total} missing (unit,dataset,seed) cells encountered and recorded)")
    return pd.DataFrame(rows), n_padded


def build_selection_frequency_table(results_root, units, datasets, seeds):
    """Per unit: for each hyperparameter, the distribution of selected
    values across all (dataset x seed) runs."""
    freq_rows = []
    for unit in units:
        counts = defaultdict(Counter)
        n_total = 0
        for dataset in datasets:
            df = load_hyperparameter_configs(results_root, unit, dataset, seeds)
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
                        "unit": unit,
                        "hyperparameter": hyperparam,
                        "value": value,
                        "count": n,
                        "n_total": n_total,
                        "proportion": n / n_total if n_total else float("nan"),
                    }
                )
    return pd.DataFrame(freq_rows)

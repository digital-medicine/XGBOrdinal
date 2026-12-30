"""
Experiment 2b: the 8 TOC-UCO precomputed baselines (Ridge, LogAT,
LogIT, XGB, MLP, MLP-CLM, MLP-T, OEAB) - an indirect comparison, never
mixed into Experiment 2a's own Friedman/post hoc statistics.

Needs the raw precomputed prediction files - a third-party output not
redistributed in this package - downloaded separately into
data/TOC-UCO/tocuco_results/ (see the top-level README). Run by
reproduce_experiment_2.sh once that data is present; without it,
Experiment 2b is not reproduced.

Source: `data/tocuco_results/results_tocuco/{classifier}/{dataset}/
predictions_by_seed/seed_N/{train,test}_predictions.csv` - the same
"Pattern ID, Target, Prediction probabilities, Predicition" format this
project's own runners use, so the same metric functions apply directly.
Different layout though: flat `test_predictions.csv`, not
`test/predictions.csv` in a subdirectory; seeds are 0-indexed folders
`seed_0`..`seed_29` (matching this project's own tocuco_runner.py).

The raw download covers TOC-UCO's full 46 datasets; filtered here to
the 22 real-ordinal ones in scope (TOC_UCO_22).

Descriptive only: no Friedman/post-hoc test is run mixing these with
the primary Experiment 2a methods - that would equate a rank of
3-out-of-12 with a rank of 3-out-of-4/9. Mean rank across all 9 methods
(XGBOrdinalV2 + 8 baselines) is reported as a descriptive summary only.
"""

import ast
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "utils"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "utils"))
import metrics as m  # noqa: E402
from aggregation_common import pad_proba_to_n_classes  # noqa: E402
from dataset_lists import TOC_UCO_22  # noqa: E402
from tocuco_protocol import load_tocuco_dataset  # noqa: E402

BASELINE_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "TOC-UCO", "tocuco_results", "results_tocuco")  # not bundled - see README
TOCUCO_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "TOC-UCO", "TOC-UCO")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "Experiment_2b")
N_SEEDS = 30

BASELINE_DIRS = {
    "Ridge": "ridgeclassifier",
    "LogAT": "logatcwclassifier",
    "LogIT": "logitcwclassifier",
    "XGB": "xgboostclassifier",
    "MLP": "mlpclassifier",
    "MLP-CLM": "mlpclmclassifier",
    "MLP-T": "mlptriangularclassifier",
    "OEAB": "oeabclassifier",
}

_N_CLASSES_CACHE = {}


def _n_classes_for(dataset):
    if dataset not in _N_CLASSES_CACHE:
        _, _, y_train, y_test = load_tocuco_dataset(TOCUCO_ROOT, dataset, seed=0)
        _N_CLASSES_CACHE[dataset] = len(np.unique(np.concatenate([y_train, y_test])))
    return _N_CLASSES_CACHE[dataset]


def _parse_proba(cell):
    if not isinstance(cell, str) or cell == "":
        return None
    return np.array(ast.literal_eval(cell.replace(", ", ",")))


def _load(classifier_dir, dataset, seed):
    path = os.path.join(BASELINE_ROOT, classifier_dir, dataset, "predictions_by_seed", f"seed_{seed}", "test_predictions.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    y_true = df["Target"].to_numpy()
    y_pred = df["Predicition"].to_numpy()
    proba = np.vstack([_parse_proba(c) for c in df["Prediction probabilities"]])
    n_classes = _n_classes_for(dataset)
    if proba.shape[1] != n_classes:
        proba = pad_proba_to_n_classes(proba, n_classes)
    return y_true, y_pred, proba


def build_baseline_results():
    rows = []
    n_missing = 0
    for label, classifier_dir in BASELINE_DIRS.items():
        for dataset in TOC_UCO_22:
            per_seed = []
            for seed in range(N_SEEDS):
                loaded = _load(classifier_dir, dataset, seed)
                if loaded is None:
                    n_missing += 1
                    continue
                y_true, y_pred, proba = loaded
                per_seed.append(m.compute_all_metrics(y_true, y_pred, proba))
            n_ok = len(per_seed)
            out_row = {"unit": label, "dataset": dataset, "n_seeds_ok": n_ok, "n_seeds_expected": N_SEEDS}
            if n_ok > 0:
                sdf = pd.DataFrame(per_seed)
                for metric in sdf.columns:
                    out_row[f"{metric}_mean"] = sdf[metric].mean()
                    out_row[f"{metric}_std"] = sdf[metric].std(ddof=0)
            rows.append(out_row)
        print(f"{label}: done")
    print(f"\n{n_missing} missing (classifier,dataset,seed) cells encountered (expected 0 - these are precomputed, not a live run).")
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = build_baseline_results()
    out_path = os.path.join(OUT_DIR, "experiment_2b_results.csv")
    df.to_csv(out_path, index=False)
    print(f"\nSaved {out_path}: {df.shape[0]} rows ({df['unit'].nunique()} baselines x {df['dataset'].nunique()} datasets)")
    incomplete = df[df["n_seeds_ok"] < N_SEEDS]
    if len(incomplete):
        print(f"\nWARNING: {len(incomplete)} (unit,dataset) rows have fewer than {N_SEEDS} seeds:")
        print(incomplete[["unit", "dataset", "n_seeds_ok"]].to_string(index=False))
    else:
        print(f"\nAll {df.shape[0]} rows have the full {N_SEEDS}/{N_SEEDS} seeds.")


if __name__ == "__main__":
    main()

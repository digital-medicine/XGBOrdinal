"""
Shared aggregation helpers.

pad_proba_to_n_classes exists because a training split can be missing a
class the full dataset has (small/rare-class datasets like `bondrate`),
in which case the fitted model's predict_proba is narrower than the
dataset's global n_classes. Every estimator used here (XGBoost,
ordinal_dt, ogboost) requires 0-based, contiguous classes in its own
training data to fit at all, so a model that fit successfully has
classes_ == [0..k-1] for some k <= n_classes - the shortfall, if any,
can only ever be the trailing (highest) classes, never an interior gap.
The point-label predictions are unaffected (the model genuinely cannot
predict the missing top class), but rps/log_loss/brier need the proba
matrix's width restored to n_classes first via trailing zero-padding.

missing_reason/load_manifest_failures make an aggregation gap visibly
explained (or visibly flagged as unexplained) rather than a silent
blank cell, cross-checked against the run's own failure manifest.
"""

import os

import numpy as np
import pandas as pd


def pad_proba_to_n_classes(proba, n_classes):
    """Pads trailing (highest-class) zero-probability columns onto a
    narrower-than-global proba matrix. See module docstring for why the
    shortfall can only ever be trailing."""
    width = proba.shape[1]
    if width == n_classes:
        return proba
    if width > n_classes:
        raise ValueError(
            f"proba has {width} columns, more than the global n_classes ({n_classes}) - "
            "this means n_classes itself was computed wrong, not a padding case"
        )
    pad = n_classes - width
    return np.pad(proba, ((0, 0), (0, pad)), mode="constant", constant_values=0.0)


def load_manifest_failures(manifest_path):
    """{(unit, dataset, seed_or_split): "error_type: error"} from a
    run_engine.py-style failure manifest. Empty dict if the manifest
    file doesn't exist, meaning that run had zero failures."""
    if not manifest_path or not os.path.exists(manifest_path):
        return {}
    df = pd.read_csv(manifest_path)
    return {
        (row["unit"], row["dataset"], row["seed_or_split"]): f"{row['error_type']}: {row['error']}"
        for _, row in df.iterrows()
    }


def missing_reason(unit, dataset, seed_or_split, manifest_failures):
    """Called only when the expected output file does not exist. Returns
    the manifest's recorded reason, or an explicit UNEXPLAINED flag if
    the gap has no manifest entry - it must never look like a known
    failure in the aggregated table when it isn't one."""
    key = (unit, dataset, seed_or_split)
    if key in manifest_failures:
        return manifest_failures[key]
    return (
        f"UNEXPLAINED MISSING - no manifest entry for ({unit}, {dataset}, "
        f"{seed_or_split}); this is not a known failure, investigate before trusting this table"
    )

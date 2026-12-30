"""
Generic ORCA run-unit (Experiments 1a, 1b, 1c).

A unit is (method, dataset, split), and gets exactly one hyperparameter
search, selected by MAE - ORCA's own canonical default
(github.com/ayrna/orca's paramopt.m). All 7 label/proba-based metrics
are computed from this one model's
predictions, persisted once, not per metric; unimodality proportion
needs the aligned probability vector rather than a scored prediction,
so it's never a selection target and is computed separately from that
same output (see 02_aggregate_experiment_1ab.py). This single-metric
selection applies the same way to every method run here; Experiment 1c's
precomputed baselines, in contrast, were tuned separately for MZE and for
MAE by Gutiérrez et al.

XGBRegressor (mode='reg') has no predict_proba: its one MAE-selected
model's predictions get the one-hot fallback for the 3 probabilistic
metrics, same as any other proba-less unit.
"""

import contextlib
import io
import json
import os
import sys

import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

sys.path.insert(0, os.path.dirname(__file__))
from orca_protocol import (  # noqa: E402
    load_orca_split,
    select_hyperparameters,
)
from timing_utils import measure  # noqa: E402
from alternative_ordinal_methods.ogboost_wrapper import build_estimator as _build_ogboost  # noqa: E402
from alternative_ordinal_methods.ogboost_wrapper import GRID as _OGBOOST_GRID  # noqa: E402
from alternative_ordinal_methods.ordinalgbt_wrapper import build_estimator as _build_ordinalgbt  # noqa: E402
from alternative_ordinal_methods.ordinalgbt_wrapper import GRID as _ORDINALGBT_GRID  # noqa: E402
from alternative_ordinal_methods.ordinal_dt_wrapper import build_estimator as _build_ordinal_dt  # noqa: E402
from alternative_ordinal_methods.ordinal_dt_wrapper import GRID as _ORDINAL_DT_GRID  # noqa: E402
from alternative_ordinal_methods.oeab_wrapper import build_estimator as _build_oeab  # noqa: E402
from alternative_ordinal_methods.oeab_wrapper import GRID as _OEAB_GRID  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "xgbordinal"))
from xgbordinal_v2 import XGBOrdinal as XGBOrdinalV2  # noqa: E402
from xgbordinal import XGBOrdinal as XGBOrdinalV1  # noqa: E402

_BASE_GRID = {"n_estimators": [50, 100], "max_depth": [3, 6], "learning_rate": [0.15, 0.3]}

ORCA_UNIT_SPECS = {
    "xgbordinalv2": {
        "build": lambda params, seed: XGBOrdinalV2(
            objective="ord:distanceweightedlogistic", n_jobs=1, random_state=seed, **params
        ),
        "grid": {**_BASE_GRID, "alpha": [1, 2], "alignment": ["monotonic", "normalized"]},
        "mode": "norm",
        "is_xgbordinal": True,
    },
    "xgbordinalv1": {
        "build": lambda params, seed: XGBOrdinalV1(n_jobs=1, random_state=seed, **params),
        "grid": dict(_BASE_GRID),
        "mode": "norm",
        "is_xgbordinal": False,
    },
    "xgbclassifier": {
        "build": lambda params, seed: XGBClassifier(n_jobs=1, random_state=seed, **params),
        "grid": dict(_BASE_GRID),
        "mode": "norm",
        "is_xgbordinal": False,
    },
    "xgbregressor": {
        "build": lambda params, seed: XGBRegressor(n_jobs=1, random_state=seed, **params),
        "grid": dict(_BASE_GRID),
        "mode": "reg",
        "is_xgbordinal": False,
    },
    "ogboost": {
        "build": lambda params, seed: _build_ogboost(random_state=seed, **params),
        "grid": _OGBOOST_GRID,
        "mode": "norm",
        "is_xgbordinal": False,
    },
    "ordinalgbt": {
        "build": lambda params, seed: _build_ordinalgbt(random_state=seed, **params),
        "grid": _ORDINALGBT_GRID,
        "mode": "norm",
        "is_xgbordinal": False,
    },
    "ordinal_dt": {
        "build": lambda params, seed: _build_ordinal_dt(random_state=seed, **params),
        "grid": _ORDINAL_DT_GRID,
        "mode": "norm",
        "is_xgbordinal": False,
    },
    "oeab": {
        "build": lambda params, seed: _build_oeab(random_state=seed, **params),
        "grid": _OEAB_GRID,
        "mode": "norm",
        "is_xgbordinal": False,
    },
}


def _reg_round(preds, y_min, y_max):
    return np.clip(np.round(preds).astype(int), y_min, y_max)


def _save_predictions(out_dir, pattern_ids, y_true, y_pred, proba, n_classes):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    proba_rows = proba if proba is not None else [None] * len(pattern_ids)
    for pid, yt, yp, p in zip(pattern_ids, y_true, y_pred, proba_rows):
        p_str = "[" + ", ".join(f"{v:.10f}" for v in p) + "]" if p is not None else ""
        rows.append({"Pattern ID": pid, "Target": yt, "Prediction probabilities": p_str, "Predicition": yp})
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "predictions.csv"), index=False)


def _persist_model_outputs(model, out_dir, X_train, y_train, X_test, y_test,
                            n_classes, is_xgbordinal, onehot_fallback, mode="norm"):
    predict_time_s = None
    peak_rss_kb = None
    for split_label, X_split, y_split in [("train", X_train, y_train), ("test", X_test, y_test)]:
        measure_this_call = split_label == "test"
        if onehot_fallback:
            if measure_this_call:
                preds, predict_time_s, peak_rss_kb = measure(model.predict, X_split)
            else:
                preds = model.predict(X_split)
            if mode == "reg":
                preds = _reg_round(preds, y_train.min(), y_train.max())
            proba = np.zeros((len(preds), n_classes))
            proba[np.arange(len(preds)), preds] = 1.0
        else:
            if measure_this_call:
                proba, predict_time_s, peak_rss_kb = measure(model.predict_proba, X_split)
            else:
                proba = model.predict_proba(X_split)
            preds = np.argmax(proba, axis=1)

        split_dir = os.path.join(out_dir, split_label)
        _save_predictions(split_dir, np.arange(len(y_split)), y_split, preds, proba, n_classes)
        if onehot_fallback:
            with open(os.path.join(split_dir, "PROBA_IS_ONEHOT_FALLBACK.flag"), "w") as f:
                f.write(
                    "No predict_proba available for this metric/mode; probabilities "
                    "above are a one-hot placeholder on the predicted label, not a "
                    "real distribution."
                )
        if is_xgbordinal and not onehot_fallback:
            original_alignment = model.alignment
            model.alignment = "none"
            raw_proba = model.predict_proba(X_split)
            model.alignment = original_alignment
            np.save(os.path.join(split_dir, "raw_pre_alignment.npy"), raw_proba)

    return predict_time_s, peak_rss_kb


SELECTION_METRIC = "mae"  # see module docstring - matches ORCA's own paramopt.m default


def run_unit(unit_name, dataset, split_index, output_root, worker_count=1):
    spec = ORCA_UNIT_SPECS[unit_name]
    X_train, X_test, y_train, y_test, split_name = load_orca_split(dataset, split_index)
    n_classes = len(np.unique(np.concatenate([y_train, y_test])))

    seed = split_index + 1  # 1-based split/seed indexing
    out_dir = os.path.join(output_root, unit_name, dataset, "predictions_by_seed", f"seed_{seed}")

    with contextlib.redirect_stdout(io.StringIO()):
        base = spec["build"]({k: v[0] for k, v in spec["grid"].items()}, seed)
        final_params = select_hyperparameters(
            base, spec["grid"], X_train, y_train, metric=SELECTION_METRIC, random_state=seed, mode=spec["mode"]
        )

        model = spec["build"](final_params, seed)
        # Fit time for the final refit only (not the search).
        _, fit_time_s, _ = measure(model.fit, X_train, y_train)

        has_proba = hasattr(model, "predict_proba") and spec["mode"] != "reg"

        predict_time_s, peak_rss_kb = _persist_model_outputs(
            model, out_dir, X_train, y_train, X_test, y_test, n_classes,
            spec["is_xgbordinal"], onehot_fallback=not has_proba, mode=spec["mode"],
        )

    # One output file per seed, so concurrent workers never write the same path.
    unit_dataset_dir = os.path.join(output_root, unit_name, dataset)
    os.makedirs(unit_dataset_dir, exist_ok=True)
    row = {"Seed": seed, **final_params}
    config_path = os.path.join(unit_dataset_dir, f"hyperparameter_configuration_seed_{seed}.csv")
    pd.DataFrame([row]).to_csv(config_path, index=False)

    timing_path = os.path.join(unit_dataset_dir, f"timing_seed_{seed}.json")
    with open(timing_path, "w") as f:
        json.dump(
            {
                "seed": seed, "fit_time_s": fit_time_s, "predict_time_s": predict_time_s,
                "peak_rss_kb": peak_rss_kb, "worker_count": worker_count,
            },
            f,
        )

    return final_params

"""
Generic TOC-UCO protocol run-unit.

A "unit" is one (method-or-arm, dataset, seed): RandomizedSearchCV
(n_iter=20, StratifiedKFold(3), AMAE scoring, n_jobs=1) over that
unit's grid, final refit on the full training split, predictions
persisted on train and test mirroring the TOC-UCO layout so files are
interoperable with the precomputed baselines.

UNIT_SPECS covers 11 units:
  - 6 ablation arms: alpha/alignment fixed per arm, not in the searched
    grid - each arm is its own independent search.
  - XGBOrdinalV2 tuned: alpha in {1,2} and alignment both inside the grid.
  - OGBoost, ordinalgbt, ordinal decision tree, OEAB: grids from
    ../../utils/alternative_ordinal_methods/*_wrapper.py.

For XGBOrdinalV2 units specifically, the raw pre-alignment vector is
also persisted (via alignment='none' - no separate fit needed) for the
pre-alignment diagnostics.
"""

import contextlib
import io
import os
import sys
import json

import numpy as np
import pandas as pd
from sklearn.metrics import make_scorer
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from dlordinal.metrics import amae

sys.path.insert(0, os.path.dirname(__file__))
from tocuco_protocol import load_tocuco_dataset  # noqa: E402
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
from xgbordinal_v2 import XGBOrdinal  # noqa: E402

AMAE_SCORER = make_scorer(amae, greater_is_better=False)
N_ITER = 20
N_FOLDS = 3

# Shared by every arm/tuned-config; same values as the ORCA grid.
_XGB_BASE_GRID = {
    "n_estimators": [50, 100],
    "max_depth": [3, 6],
    "learning_rate": [0.15, 0.3],
}

_ABLATION_ARMS = [
    (alpha, alignment)
    for alpha in (0, 1, 2)
    for alignment in ("monotonic", "normalized")
]


def _build_xgbordinal(alpha, alignment, n_estimators, max_depth, learning_rate, seed):
    return XGBOrdinal(
        objective="ord:distanceweightedlogistic",
        alpha=alpha,
        alignment=alignment,
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        n_jobs=1,
        random_state=seed,
    )


def _make_ablation_spec(alpha, alignment):
    def build(params, seed):
        return _build_xgbordinal(alpha=alpha, alignment=alignment, seed=seed, **params)

    return {
        "build": build,
        "grid": dict(_XGB_BASE_GRID),
        "is_xgbordinal": True,
    }


UNIT_SPECS = {}
for _alpha, _alignment in _ABLATION_ARMS:
    UNIT_SPECS[f"ablation_a{_alpha}_{_alignment}"] = _make_ablation_spec(_alpha, _alignment)

UNIT_SPECS["xgbordinalv2"] = {
    "build": lambda params, seed: _build_xgbordinal(seed=seed, **params),
    "grid": {**_XGB_BASE_GRID, "alpha": [1, 2], "alignment": ["monotonic", "normalized"]},
    "is_xgbordinal": True,
}
UNIT_SPECS["ogboost"] = {
    "build": lambda params, seed: _build_ogboost(random_state=seed, **params),
    "grid": _OGBOOST_GRID,
    "is_xgbordinal": False,
}
UNIT_SPECS["ordinalgbt"] = {
    "build": lambda params, seed: _build_ordinalgbt(random_state=seed, **params),
    "grid": _ORDINALGBT_GRID,
    "is_xgbordinal": False,
}
UNIT_SPECS["ordinal_dt"] = {
    "build": lambda params, seed: _build_ordinal_dt(random_state=seed, **params),
    "grid": _ORDINAL_DT_GRID,
    "is_xgbordinal": False,
}
UNIT_SPECS["oeab"] = {
    "build": lambda params, seed: _build_oeab(random_state=seed, **params),
    "grid": _OEAB_GRID,
    "is_xgbordinal": False,
}


def _save_predictions(out_dir, pattern_ids, y_true, y_pred, proba, n_classes):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for pid, yt, yp, p in zip(pattern_ids, y_true, y_pred, proba):
        rows.append(
            {
                "Pattern ID": pid,
                "Target": yt,
                "Prediction probabilities": "[" + ", ".join(f"{v:.10f}" for v in p) + "]",
                "Predicition": yp,
            }
        )
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "predictions.csv"), index=False)

    cm = np.zeros((n_classes, n_classes), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        cm[int(yt), int(yp)] += 1
    with open(os.path.join(out_dir, "confusion_matrix.txt"), "w") as f:
        f.write(str(cm.tolist()))


def run_unit(unit_name, dataset, seed, tocuco_root, output_root, worker_count=1):
    spec = UNIT_SPECS[unit_name]
    X_train, X_test, y_train, y_test = load_tocuco_dataset(tocuco_root, dataset, seed)
    n_classes = len(np.unique(y_train))

    base_estimator = spec["build"]({k: v[0] for k, v in spec["grid"].items()}, seed)
    search = RandomizedSearchCV(
        base_estimator,
        spec["grid"],
        n_iter=N_ITER,
        scoring=AMAE_SCORER,
        cv=StratifiedKFold(n_splits=N_FOLDS),
        random_state=seed,
        n_jobs=1,
        error_score="raise",
    )
    # The ordinal decision tree package prints unconditionally on every
    # split - suppressed here, not a computation change.
    with contextlib.redirect_stdout(io.StringIO()):
        search.fit(X_train, y_train)

        final_params = dict(search.best_params_)
        final_model = spec["build"](final_params, seed)
        # Timed fit is the final refit only, not the hyperparameter search.
        _, fit_time_s, peak_rss_kb = measure(final_model.fit, X_train, y_train)

    out_dir = os.path.join(output_root, unit_name, dataset, "predictions_by_seed", f"seed_{seed}")

    predict_time_s = None
    for split_name, X_split, y_split in [("train", X_train, y_train), ("test", X_test, y_test)]:
        if split_name == "test":
            proba, predict_time_s, peak_rss_kb = measure(final_model.predict_proba, X_split)
        else:
            proba = final_model.predict_proba(X_split)
        preds = np.argmax(proba, axis=1)
        _save_predictions(
            os.path.join(out_dir, split_name),
            pattern_ids=np.arange(len(y_split)),
            y_true=y_split,
            y_pred=preds,
            proba=proba,
            n_classes=n_classes,
        )

        if spec["is_xgbordinal"]:
            # alignment may be fixed at construction (ablation arms, not in
            # the searched grid) rather than in best_params_, so it's read
            # back from the model rather than assumed to be a search key.
            original_alignment = final_model.alignment
            final_model.alignment = "none"
            raw_proba = final_model.predict_proba(X_split)
            final_model.alignment = original_alignment
            np.save(os.path.join(out_dir, split_name, "raw_pre_alignment.npy"), raw_proba)

    # One file per seed, not a shared read-modify-write CSV: two workers
    # finishing different seeds of the same (unit, dataset) concurrently
    # would otherwise both read the same base file and each overwrite the
    # other's row. A later aggregation step concatenates these.
    unit_dataset_dir = os.path.join(output_root, unit_name, dataset)
    os.makedirs(unit_dataset_dir, exist_ok=True)
    row = {"Seed": seed, **final_params}
    config_path = os.path.join(unit_dataset_dir, f"hyperparameter_configuration_seed_{seed}.csv")
    pd.DataFrame([row]).to_csv(config_path, index=False)

    # Timings recorded here are measured under parallel contention
    # (worker_count is stored alongside) and so aren't comparable across
    # methods; Experiment 4 is the strictly serial timing study.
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

"""
ORCA protocol port.

`select_hyperparameters` follows Gutiérrez et al. 2015 (p.1074): ONE
StratifiedKFold(5) cross-validation over the training set,
minimum-CV-error selection, then refit on the complete training set -
never a second, outer level of splitting. Their "nested" means nested
within each of the 30 train/test partitions, not a two-level CV-of-CVs.
The caller (orca_runner.py) refits the selected params on the complete
training set. n_jobs=1 everywhere: parallelism is across run units,
never inside one search.

ordinalgbt fails to produce a usable model on the smallest ORCA
datasets: with LightGBM's default minimum of 20 instances per leaf,
LightGBM finds no usable feature in the inner training folds, so every
candidate fit fails.
"""

import os
import sys
import numpy as np
from sklearn.metrics import make_scorer, mean_absolute_error, accuracy_score, cohen_kappa_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from dlordinal.metrics import amae as _amae

sys.path.insert(0, os.path.dirname(__file__))
import metrics as _m  # noqa: E402
from metric_groups import DISTANCE_METRICS, CALIBRATION_METRICS  # noqa: E402

ORCA_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "ORCA", "datasets-orreview", "ordinal-regression")

# Unimodality proportion needs the aligned probability vector rather than
# a scored prediction, so it's never a selection target (computed
# separately in 02_aggregate_experiment_1ab.py). The other 7 metrics are
# what a single-metric selection search (SELECTION_METRIC in
# orca_runner.py) can tune by. "reg" mode (XGBRegressor, no predict_proba)
# can only be tuned by the label-based subset (DISTANCE_METRICS + QWK);
# its calibration metrics fall back to a one-hot proba matrix at
# evaluation time instead.


def load_orca_split(dataset, split_index):
    matlab_dir = os.path.join(ORCA_ROOT, dataset, "matlab")
    train_files = sorted(f for f in os.listdir(matlab_dir) if f.startswith("train_"))
    train_fp = os.path.join(matlab_dir, train_files[split_index])
    test_fp = os.path.join(matlab_dir, "test_" + train_files[split_index][len("train_"):])

    data_tr = np.loadtxt(train_fp)
    data_ts = np.loadtxt(test_fp)
    X_tr, y_tr = data_tr[:, :-1].astype(np.float32), data_tr[:, -1].astype(np.int32)
    X_ts, y_ts = data_ts[:, :-1].astype(np.float32), data_ts[:, -1].astype(np.int32)

    le = LabelEncoder().fit(np.concatenate([y_tr, y_ts]))
    y_tr, y_ts = le.transform(y_tr), le.transform(y_ts)
    return X_tr, X_ts, y_tr, y_ts, os.path.basename(train_fp)


def _label_metric_fn(metric, mode):
    """Returns callable(y_true, y_pred_or_raw) -> score (lower=better),
    label-based only (mze, mae, amae, qwk). In 'reg' mode, y_pred is
    the raw continuous regressor output and gets rounded first."""

    def reg_round(preds, y_min, y_max):
        return np.clip(np.round(preds).astype(int), y_min, y_max)

    def wrapped(yt, yp):
        if mode == "reg":
            yp = reg_round(yp, yt.min(), yt.max())
        if metric == "mze":
            return 1 - accuracy_score(yt, yp)
        elif metric == "mae":
            return mean_absolute_error(yt, yp)
        elif metric == "amae":
            return _amae(yt, yp)
        elif metric == "qwk":
            return -cohen_kappa_score(yt, yp, weights="quadratic")  # higher QWK is better -> negate
        else:
            raise ValueError(f"Not a label metric: {metric}")

    return wrapped


def _scorer(metric, mode):
    """mode='reg' (XGBRegressor, no predict_proba) only supports metrics
    computable from a point label alone."""
    if metric in DISTANCE_METRICS or metric == "qwk":
        return make_scorer(_label_metric_fn(metric, mode), greater_is_better=False)

    if mode == "reg":
        raise ValueError(
            f"'{metric}' needs predict_proba and is not a valid selection metric "
            "in regression mode (XGBRegressor has no probability output)."
        )

    if metric == "rps":
        fn = _m.rps
    elif metric == "log_loss":
        fn = _m.log_loss
    elif metric == "brier":
        fn = _m.brier_score
    else:
        raise ValueError(f"Unknown metric: {metric}")

    # Not make_scorer(..., response_method="predict_proba"): sklearn's
    # response-method resolution checks the estimator's TAG, not just its
    # attributes, and refuses to call predict_proba on LGBMOrdinal
    # (ordinalgbt), which is internally tagged as a regressor despite
    # implementing a working predict_proba. A plain callable(estimator, X,
    # y) scorer calls predict_proba directly and sidesteps that check.
    def scorer(estimator, X, y):
        return -fn(y, estimator.predict_proba(X))  # negated: GridSearchCV maximizes

    return scorer


class CVFitError(Exception):
    """The hyperparameter-search cross-validation failed to produce a
    usable selection for this unit: every candidate fit failed. The unit
    leaves an empty cell and a reported failure. Propagates up through
    run_unit to run_engine's generic exception handling, landing as a
    normal manifest entry."""


# A fold's training subset can end up missing one of the dataset's
# classes entirely on small/rare-class datasets - cv.split() itself
# raises ValueError before any candidate is fit in that case
# ("n_splits=5 cannot be greater than the number of members in each
# class"). XGBoost's, ordinal_dt's, and ogboost's own class-contiguity
# checks would independently raise the same error type if a fold's
# labels ever turned out non-contiguous some other way, so this is kept
# as a defensive catch-all rather than a claim that split-level failure
# is the only route to it. IndexError (dlordinal's rps()/this project's
# own log_loss() indexing a predict_proba matrix narrower than the
# global class count) is caught for the same reason.
_FOLD_FAILURE_TYPES = (ValueError, IndexError)


def select_hyperparameters(model, param_grid, X_train, y_train, metric, random_state, mode="norm", n_splits=5):
    """ONE StratifiedKFold(n_splits) cross-validation over the training
    set selects hyperparameters by minimum CV error (best scorer value
    from GridSearchCV); the caller then refits those parameters on the
    complete training set. QWK can return NaN, but GridSearchCV's own
    candidate ranking (rank_test_score_) already treats a NaN mean test
    score as worst, so no manual handling is needed here."""
    scorer = _scorer(metric, mode)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    gs = GridSearchCV(model, param_grid, cv=cv, scoring=scorer, n_jobs=1)
    try:
        gs.fit(X_train, y_train)
    except _FOLD_FAILURE_TYPES as e:
        raise CVFitError(
            f"The {n_splits}-fold cross-validation failed to produce a usable "
            f"hyperparameter selection (every candidate fit failed)."
        ) from e
    return gs.best_params_

"""
Metric functions shared by every experiment.

Every function here operates on ALIGNED output ('normalized' or
'monotonic') EXCEPT `pre_alignment_violation_stats` and
`total_variation_distance`, which characterize the raw, pre-alignment
vector as a diagnostic and are never a scored arm.

y_true must be 0-based, contiguous class indices (0..k-1) matching the
column order of any probability matrix passed alongside it.
`ranked_probability_score` indexes probability columns directly by the
label value, so a non-0-based or non-contiguous label silently produces
a wrong number instead of an error - encode labels with e.g.
sklearn.preprocessing.LabelEncoder before calling anything here.
"""

import warnings

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    cohen_kappa_score,
    brier_score_loss,
)
from dlordinal.metrics import amae as _dlordinal_amae
from dlordinal.metrics import ranked_probability_score as _dlordinal_rps

LOG_LOSS_CLIP = 1e-15  # probabilities are clipped at this value before the logarithm
UNIMODALITY_FLAT_TOL = 1e-12
# Tolerance of the unit-mass check: the raw telescoped vector is float32
# (XGBoost's native dtype), and its summation error reaches about 3e-8
# across real fitted models, without anything being structurally wrong.
# 1e-6 keeps two orders of magnitude of margin above that ceiling while
# still catching a genuinely broken predict_proba (wrong shape, garbage
# values), which would miss by orders of magnitude more than this.
UNIT_MASS_TOL = 1e-6


# ---------------------------------------------------------------------
# Point-prediction metrics
# ---------------------------------------------------------------------

def mze(y_true, y_pred):
    """Mean Zero-one Error = 1 - accuracy."""
    return 1.0 - accuracy_score(y_true, y_pred)


def mae(y_true, y_pred):
    return mean_absolute_error(y_true, y_pred)


def amae(y_true, y_pred):
    return _dlordinal_amae(y_true, y_pred)


def qwk(y_true, y_pred):
    return cohen_kappa_score(y_true, y_pred, weights="quadratic")


# ---------------------------------------------------------------------
# Probabilistic metrics
# ---------------------------------------------------------------------

def rps(y_true, y_proba):
    """Ranked Probability Score (dlordinal)."""
    return _dlordinal_rps(y_true, y_proba)


def log_loss(y_true, y_proba, clip=LOG_LOSS_CLIP):
    # Implemented directly rather than via sklearn.metrics.log_loss: the
    # pinned version (1.7.2) has no eps/clip parameter,
    # and normalized alignment can assign the true class exactly zero
    # mass, which would otherwise make this infinite.
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba, dtype=float)
    p_true = y_proba[np.arange(len(y_true)), y_true]
    p_true_clipped = np.clip(p_true, clip, 1.0)
    return float(-np.mean(np.log(p_true_clipped)))


def brier_score(y_true, y_proba, labels=None):
    """Multiclass Brier score, (1/N) sum_i sum_c (y_ic - p_ic)^2, range [0, 2]."""
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba, dtype=float)
    if labels is None:
        labels = np.arange(y_proba.shape[1])
    # scale_by_half is pinned to False (rather than left at sklearn's "auto"
    # default) so the [0, 2] range stays stable across sklearn versions.
    # The warning below fires on every call otherwise: sklearn's row-sum-to-1
    # check is stricter than this project's own float32 tolerance
    # (UNIT_MASS_TOL, ~1.2e-7 observed vs. its 1e-6), so it's suppressed
    # rather than left to fire at full scale.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="The y_prob values do not sum to one"
        )
        return float(
            brier_score_loss(y_true, y_proba, labels=labels, scale_by_half=False)
        )


# ---------------------------------------------------------------------
# Unimodality
# ---------------------------------------------------------------------

def unimodality_proportion(probas, flat_tol=UNIMODALITY_FLAT_TOL):
    """
    Proportion of predicted distributions that are unimodal: taking first
    differences d_i = p_{i+1} - p_i, a vector is unimodal iff no '-' sign
    is ever followed later by a '+' (a monotone vector, mode at either
    endpoint, counts as unimodal). |d_i| < flat_tol is treated as zero and
    dropped rather than signed, since normalized alignment clips negatives
    to exactly zero and monotonicity alignment creates ties, both of which
    would otherwise misclassify a real plateau as non-unimodal. A vector
    constant across all classes has no signed differences left and counts
    as not unimodal.
    """
    probas = np.asarray(probas, dtype=float)
    diffs = np.diff(probas, axis=1)

    n = probas.shape[0]
    unimodal = np.zeros(n, dtype=bool)
    for i in range(n):
        signs = np.sign(diffs[i])
        signs = signs[np.abs(diffs[i]) >= flat_tol]
        if signs.size == 0:
            continue  # constant vector: stays False
        seen_negative = False
        ok = True
        for s in signs:
            if s < 0:
                seen_negative = True
            elif s > 0 and seen_negative:
                ok = False
                break
        unimodal[i] = ok

    return float(np.mean(unimodal))


# ---------------------------------------------------------------------
# All 8 metrics from one prediction
# ---------------------------------------------------------------------

def compute_all_metrics(y_true, y_pred, proba):
    return {
        "mze": mze(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "amae": amae(y_true, y_pred),
        "qwk": qwk(y_true, y_pred),
        "rps": rps(y_true, proba),
        "log_loss": log_loss(y_true, proba),
        "brier": brier_score(y_true, proba),
        "unimodality_proportion": unimodality_proportion(proba),
    }


# ---------------------------------------------------------------------
# Pre-alignment diagnostics - operate on the RAW vector only
# ---------------------------------------------------------------------

def pre_alignment_violation_stats(raw_probas):
    """A negative entry at index i and non-monotonicity of the underlying
    cumulative vector are the same event - reported once here, not as two
    independent statistics."""
    raw_probas = np.asarray(raw_probas, dtype=float)
    has_violation = np.any(raw_probas < 0, axis=1)
    most_negative = np.min(raw_probas, axis=1)
    magnitudes = -most_negative[has_violation]

    return {
        "proportion_with_violation": float(np.mean(has_violation)),
        "magnitude_mean": float(np.mean(magnitudes)) if magnitudes.size else 0.0,
        "magnitude_p95": float(np.percentile(magnitudes, 95)) if magnitudes.size else 0.0,
        "magnitude_max": float(np.max(magnitudes)) if magnitudes.size else 0.0,
    }


def total_variation_distance(raw_probas, aligned_probas):
    """TVD(raw, aligned) = 0.5 * sum_i |p_i^raw - p_i^aligned| per instance -
    measures how much work alignment is actually doing. Returns
    (mean_tvd, per_instance_tvd)."""
    raw_probas = np.asarray(raw_probas, dtype=float)
    aligned_probas = np.asarray(aligned_probas, dtype=float)
    per_instance = 0.5 * np.sum(np.abs(raw_probas - aligned_probas), axis=1)
    return float(np.mean(per_instance)), per_instance


def assert_unit_mass(raw_probas, tol=UNIT_MASS_TOL):
    # The raw telescoped vector carries exact unit mass by construction
    # (the telescoping identity (1-c_0) + (c_0-c_1) + ... + c_{n-1} = 1
    # holds regardless of monotonicity), so this should never trip. If it
    # does, predict_proba did not return the expected (N, k-1) sigmoid
    # matrix - an environment problem, not a metrics bug.
    raw_probas = np.asarray(raw_probas, dtype=float)
    max_dev = float(np.max(np.abs(np.sum(raw_probas, axis=1) - 1.0)))
    assert max_dev < tol, (
        f"Raw pre-alignment vector does not carry unit mass: "
        f"max |sum-1| = {max_dev} >= {tol}. Environment/XGBoost problem, "
        f"not a metrics bug."
    )
    return max_dev

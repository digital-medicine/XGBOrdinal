"""
===================================================================
Title:          objective_functions.py
Description:    Objective function
Authors:        Fabian Kahl
===================================================================
"""

import numpy as np
from typing import Callable
try:
    import utils
except ImportError:
    from . import utils

def distance_weighted_logloss(alpha: float) -> Callable:
    def loss(y_true: np.ndarray, y_pred: np.ndarray) -> tuple:
        y_true = y_true.reshape(y_pred.shape)
        prob = 1 / (1 + np.exp(-y_pred))

        # diff_factor upweights thresholds farther from the true switch point
        # (normalized by the largest possible distance in the row) and is raised
        # to alpha; alpha=0 recovers plain, unweighted logistic loss.
        switch_points = utils.switch_points(y_true)
        row_indices = np.arange(y_true.shape[1])
        max_distance = np.maximum(switch_points, y_true.shape[1] - switch_points)
        diff_factor = 1 + abs((switch_points[:, np.newaxis] - row_indices) / max_distance[:, np.newaxis])

        grad = (diff_factor ** alpha) * (prob - y_true)

        # diff_factor is treated as a constant weight here rather than re-differentiated,
        # so this is the standard logistic Hessian scaled by that weight, not the exact
        # second derivative of the full distance-weighted loss.
        eps = 1e-16
        hess = np.maximum((diff_factor ** alpha) * prob * (1.0 - prob), eps)

        return grad, hess

    return loss
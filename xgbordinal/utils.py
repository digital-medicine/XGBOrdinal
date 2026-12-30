"""
===================================================================
Title:          utils.py
Description:    Outsourced functions
Authors:        Fabian Kahl
===================================================================
"""

from collections import OrderedDict
import numpy as np
from numpy.typing import ArrayLike

def copy_structure(source):
    if isinstance(source, dict):
        return {key: copy_structure(value) for key, value in source.items()}
    elif isinstance(source, OrderedDict):
        return OrderedDict((key, copy_structure(value)) for key, value in source.items())
    elif isinstance(source, list):
        return []
    else:
        return None

def create_multi_labels(y, number_clfs):
    # Column i is the binary label 1{y > i}.
    return (y[:, None] > np.arange(number_clfs)).astype(int)

def monotonic_predictions(y_proba: ArrayLike) -> np.ndarray:
    """Enforce monotonically decreasing cumulative probabilities column-wise."""
    return np.minimum.accumulate(y_proba, axis=1)

def normalized(probas: ArrayLike) -> np.ndarray:
    probas = np.maximum(0, probas)
    probas = probas / probas.sum(axis=1, keepdims=True)
    return probas

def switch_points(y_true: ArrayLike) -> np.ndarray:
    # The switch point is where the binary threshold labels flip from 1 to 0;
    # argmin(diff()) finds that except in the two all-equal rows, handled below.
    switch_points = np.argmin(np.diff(y_true, axis=1), axis=1)
    switch_points[np.all(y_true == 1, axis=1)] = y_true.shape[1] - 1
    switch_points[np.all(y_true == 0, axis=1)] = -1
    return switch_points
"""
Ordinal decision tree alternative-method wrapper.

`decision_trees_from_scratch.decision_tree_classifier.DTC` - installed
from source (not on PyPI):
`pip install git+https://github.com/ayrna/decision-trees-from-scratch.git@9c64772`.
Already sklearn-compatible, exposes predict_proba natively.

The repo has no license file despite pyproject.toml listing "BSD
License" in its classifiers, so it's excluded from the supplementary
bundle - running it to produce benchmark numbers is fine regardless.

Criterion strings: "gini"/"ig" are non-ordinal and unused here; "ogini"
(Ordinal Gini), "wig" (Weighted Information Gain), and "ri" (Ranking
Impurity) are the ordinal-specific ones, tuned as one hyperparameter of
one method rather than three separate alternative-method entries.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from decision_trees_from_scratch.decision_tree_classifier import DTC
import decision_trees_from_scratch._tree_ as _tree_
import decision_trees_from_scratch._tree_split_ as _tree_split_

# Upstream bug: evaluate_feature()'s early-return path (`if len(target) < 2:
# return best_threshold, best_criterion_value`) returns only 2 values, but
# its caller split() always unpacks 3, raising "ValueError: not enough
# values to unpack" whenever tree growth reaches a near-empty node.
#
# Patched here rather than in the installed package, so requirements.txt's
# pinned-commit install stays exactly as distributed and the patch
# reapplies on a fresh venv. Only pads the already-crashing return path
# with node_impurity=None ("no split was evaluated") - every other path is
# untouched.
_original_evaluate_feature = _tree_split_.evaluate_feature


def _patched_evaluate_feature(*args, **kwargs):
    result = _original_evaluate_feature(*args, **kwargs)
    if len(result) == 2:
        return (*result, None)
    return result


_tree_split_.evaluate_feature = _patched_evaluate_feature


# Second upstream bug: split()'s own diagnostic prints at the end
# unconditionally assume a best split was found (`print("* Best split
# feature =", best[0])`), but `best` stays None whenever no feature
# produces a valid two-sided split at that node. That's not actually an
# error case - _tree_.grow() (split()'s only caller) already handles a
# None result correctly and intentionally, marking the node a leaf. The
# bug is purely that the print statements run before that return and
# crash on None first.
#
# Patched the same way: a full reimplementation of split(), identical to
# upstream except the print block only runs when `best is not None`. The
# selection logic itself is copied verbatim.
#
# _tree_.py imports split via `from ..._tree_split_ import split`, which
# binds its own module-level name at import time - unlike
# evaluate_feature above (looked up dynamically in _tree_split_.py's own
# globals at call time), patching _tree_split_.split alone would not
# affect what Tree.grow() actually calls. Both are patched: _tree_split_
# .split for anyone importing that module directly, _tree_.split because
# that's the name Tree.grow() resolves at call time.
def _patched_split(X, y, criterion, sample_weight, random_state):
    best = None
    node_impurity = None

    for f_name, f_vals in X.items():
        threshold, criterion_val, node_impurity = _tree_split_.evaluate_feature(
            f_vals, y, criterion, sample_weight, random_state
        )

        if threshold is None:
            continue

        if best is None:
            best = [f_name, f_vals, threshold, criterion_val]
        elif criterion_val > best[3]:
            best = [f_name, f_vals, threshold, criterion_val]

    if best is not None:
        print("* Best split feature =", best[0])
        print("* Best split threshold =", best[2])
        print("* Best split criterion_val =", best[3])
    return best, node_impurity


_tree_split_.split = _patched_split
_tree_.split = _patched_split


class OrdinalDecisionTree(BaseEstimator, ClassifierMixin):
    """Adapter around DTC: DTC.fit/predict/predict_proba all require X as
    a pandas DataFrame, not a numpy array (Tree.grow calls
    X.reset_index(drop=True); predict/predict_proba index rows by column
    name via data.iterrows()). This adapter converts X to/from a
    plain-integer-column DataFrame so callers can use numpy arrays like
    every other alternative method, and stacks predict_proba's returned
    list of per-row arrays into a proper (n_samples, n_classes) ndarray."""

    def __init__(self, criterion="ogini", max_depth=5, random_state=None):
        self.criterion = criterion
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X, y):
        self.model_ = DTC(
            criterion=self.criterion, max_depth=self.max_depth, random_state=self.random_state
        )
        self.model_.fit(pd.DataFrame(np.asarray(X)), np.asarray(y))
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return np.asarray(self.model_.predict(pd.DataFrame(np.asarray(X))))

    def predict_proba(self, X):
        return np.vstack(self.model_.predict_proba(pd.DataFrame(np.asarray(X))))


GRID = {
    # A single tree, not an ensemble, so only criterion/max_depth exist to
    # tune - no n_estimators/learning_rate axis to add.
    "criterion": ["ogini", "wig", "ri"],
    "max_depth": [3, 6],  # library default is 5; matches XGBOrdinalV2's own max_depth grid.
}


def build_estimator(criterion, max_depth, random_state=None):
    return OrdinalDecisionTree(criterion=criterion, max_depth=max_depth, random_state=random_state)

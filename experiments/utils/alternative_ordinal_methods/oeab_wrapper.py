"""
OEAB (Ordinal Encoding AdaBoost, Um, Lee & Lee 2023) alternative-method wrapper.

The original PyTorch implementation of OEAB (github.com/in-sung/OEAB) is a set of
plain scripts rather than an installable package, and the repo has no
license file, so it is not bundled: the README's Setup section clones it
at a pinned commit into experiments/third_party/OEAB (override the
location with the OEAB_DIR environment variable). This wrapper puts that
directory on sys.path and drives its `Ordinal_boosting` class
through a scikit-learn-style fit/predict/predict_proba interface.

Their class trains `n_estimators` sequential one-hidden-layer networks
(1000 full-batch Adam epochs each, fixed in ordinal_network_v2.py), takes
torch tensors for X, and returns labels only. Its label rule is
argmax_j [p_j - p_(j-1)], where p_j = sigmoid(2 f_j) estimates the
cumulative probability P(y <= j) from the boosted score f_j. Those
differences are not guaranteed to be non-negative or to sum to one, so
predict_proba clips them at zero and renormalizes; this leaves the
argmax, and therefore the predicted label, exactly as the original
predict() returns it.

y must be contiguous integer labels (0..k-1), as everywhere else in this
project. torch is pinned to one thread: parallelism is across run units,
never inside one. torch and the OEAB sources are imported on first fit,
so importing this module (for GRID) is cheap.
"""

import os
import sys

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

GRID = {
    # The grid the TOC-UCO benchmark's own OEAB baseline is tuned over
    # (github.com/ayrna/tocuco, estimators_internal.py). n_estimators is
    # the number of boosted networks and hidden_node the width of each.
    "n_estimators": [10, 30],
    "hidden_node": [4, 16, 32, 64],
    "learning_rate": [0.001, 0.005],
}

_OEAB_DIR = os.path.abspath(
    os.environ.get("OEAB_DIR")
    or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "third_party", "OEAB")
)
_backend = {}


def _load_backend():
    if not _backend:
        if not os.path.isfile(os.path.join(_OEAB_DIR, "ordinal_boosting_v3.py")):
            raise ImportError(
                f"OEAB source not found at {_OEAB_DIR}. Clone it with:\n"
                f"  git clone https://github.com/in-sung/OEAB.git {_OEAB_DIR}\n"
                f"  git -C {_OEAB_DIR} checkout 1a84d607251315e265b040c5a1c7733b4e78e921"
            )
        import torch

        torch.set_num_threads(1)
        sys.path.insert(0, _OEAB_DIR)
        from ordinal_boosting_v3 import Ordinal_boosting

        _backend["torch"] = torch
        _backend["Ordinal_boosting"] = Ordinal_boosting
    return _backend["torch"], _backend["Ordinal_boosting"]


class OEAB(BaseEstimator, ClassifierMixin):
    """Adapter around the original Ordinal_boosting: converts numpy X to
    the float32 torch tensor it expects and exposes numpy predictions."""

    def __init__(self, n_estimators=10, hidden_node=16, learning_rate=0.005, random_state=None):
        self.n_estimators = n_estimators
        self.hidden_node = hidden_node
        self.learning_rate = learning_rate
        self.random_state = random_state

    def fit(self, X, y):
        torch, Ordinal_boosting = _load_backend()
        if self.random_state is not None:
            torch.manual_seed(self.random_state)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.model_ = Ordinal_boosting(
            n_estimators=self.n_estimators, n_hidden=self.hidden_node, learning_rate=self.learning_rate
        )
        self.model_.fit(torch.tensor(np.asarray(X), dtype=torch.float32), y)
        return self

    def predict_proba(self, X):
        torch, _ = _load_backend()
        m = self.model_
        # Rows of `encodings` are the +/-1 code of each class, in the order
        # the original predict() scores them.
        encodings = np.array([m.enco_y[c] for c in m.enco_y], dtype=np.float64)
        X_t = torch.tensor(np.asarray(X), dtype=torch.float32)
        f = np.zeros((len(X_t), m.n_class))
        with torch.no_grad():
            for net, alpha in zip(m.estimator_list, m.alpha_list):
                scores = net.net(X_t).numpy().astype(np.float64) @ encodings.T
                f += encodings[np.argmax(scores, axis=1)] * alpha
        cumulative = 1.0 / (1.0 + np.exp(-2.0 * f))
        per_class = cumulative.copy()
        per_class[:, 1:] -= cumulative[:, :-1]
        per_class = np.clip(per_class, 0.0, None)
        return per_class / per_class.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def build_estimator(n_estimators, hidden_node, learning_rate, random_state=None):
    return OEAB(
        n_estimators=n_estimators,
        hidden_node=hidden_node,
        learning_rate=learning_rate,
        random_state=random_state,
    )

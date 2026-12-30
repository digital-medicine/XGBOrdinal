"""
===================================================================
Title:          xgbordinal_v2.py
Description:    Ordinal XGBoost classifier v2
Authors:        Fabian Kahl
===================================================================
"""

import numpy as np
from typing import Any, Dict
from numpy.typing import ArrayLike
from xgboost import XGBClassifier
from sklearn.metrics import cohen_kappa_score
try:
    import utils
    import objective_functions
except ImportError:
    from . import utils
    from . import objective_functions

class XGBOrdinal(XGBClassifier):
    def __init__(self, alignment='monotonic', alpha=1, tree_method='hist', multi_strategy='multi_output_tree', objective='ord:distanceweightedlogistic', **extra_params):
        self.alignment = alignment
        self.model_weights = None
        self.tree_method = tree_method
        self.multi_strategy = multi_strategy
        self.objective = objective
        self.alpha = alpha
        self.kwargs = extra_params
        self.kwargs.update({
            'tree_method': self.tree_method,
            'multi_strategy': self.multi_strategy,
            'objective': self.objective
        })
        super().__init__(**self.kwargs)

    def fit(self, X: ArrayLike, y: ArrayLike, **fit_params: Any) -> "XGBOrdinal":
        self.unique_classes = np.unique(y)
        self.n_classes_ = len(self.unique_classes)
        self.number_clfs = self.n_classes_ - 1

        if self.n_classes_ < 3:
            raise ValueError(
                f"XGBOrdinal requires at least 3 ordinal classes, got {self.n_classes_}. "
                "The distance-weighted loss and switch-point computation are undefined "
                "for a single threshold. For binary classification, use XGBClassifier directly."
            )

        if not np.array_equal(self.unique_classes, np.arange(self.n_classes_)):
            raise ValueError(
                f"Labels must be 0-based and contiguous (0..{self.n_classes_ - 1}); "
                f"got {self.unique_classes.tolist()}. Non-0-based labels are silently "
                "mis-encoded by the internal threshold representation rather than raising "
                "an error, so this is checked explicitly here. Re-encode labels with e.g. "
                "sklearn.preprocessing.LabelEncoder before fitting."
            )

        # Encodes y as K-1 binary labels, one per threshold: column i is 1{y > i}.
        y_multi_label = utils.create_multi_labels(y, self.number_clfs)

        kwargs = self.kwargs.copy()
        if kwargs.get('objective') == 'ord:distanceweightedlogistic':
            kwargs.pop('objective', None)
            self.clf = XGBClassifier(objective=objective_functions.distance_weighted_logloss(self.alpha), **kwargs)
        else:
            self.clf = XGBClassifier(**kwargs)
    
        self.eval_set = fit_params.pop('eval_set', None)

        if self.eval_set is not None:
            multi_label_eval_sets = []
            for X_val, y_val in self.eval_set:
                multi_label_eval_set = utils.create_multi_labels(y_val, self.number_clfs)
                multi_label_eval_sets.append((X_val, multi_label_eval_set))
            
            self.clf.fit(X, y_multi_label, eval_set=multi_label_eval_sets, **fit_params)
        else:
            self.clf.fit(X, y_multi_label, **fit_params)
    
        if self.eval_set is not None:
            self.evals_result_ = self.clf.evals_result_
    
        return self
    
    VALID_ALIGNMENTS = ('monotonic', 'normalized', 'none')

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        # 'none' returns the raw, pre-alignment threshold vector for diagnostics;
        # it is not a probability distribution and must never be scored directly.
        if self.alignment not in self.VALID_ALIGNMENTS:
            raise ValueError(
                f"alignment must be one of {self.VALID_ALIGNMENTS}, got "
                f"{self.alignment!r}."
            )

        cumulative_probas = np.array(self.clf.predict_proba(X))

        if self.alignment == 'monotonic':
            cumulative_probas = utils.monotonic_predictions(cumulative_probas)

        # Per-class probability = difference of consecutive cumulative probabilities.
        probas = np.empty((X.shape[0], self.n_classes_), dtype=cumulative_probas.dtype)

        probas[:, 0] = 1.0 - cumulative_probas[:, 0]
        probas[:, 1:-1] = cumulative_probas[:, :-1] - cumulative_probas[:, 1:]
        probas[:, -1] = cumulative_probas[:, -1]

        if self.alignment == 'normalized':
            probas = utils.normalized(probas)

        return probas

    def predict(self, X: ArrayLike) -> ArrayLike:
        probas = self.predict_proba(X)
        return self.unique_classes[np.argmax(probas, axis=1)]

    def get_params(self, deep=True):
        params = super().get_params(deep)
        params.update({
            'alignment': self.alignment,
            'alpha': self.alpha,
        })
        if hasattr(self, "kwargs") and isinstance(self.kwargs, dict):
            params.update(self.kwargs)
        return params

    def set_params(self, **params):
        if 'alignment' in params:
            self.alignment = params.pop('alignment')
        if 'alpha' in params:
            self.alpha = params.pop('alpha')

        # Deferred to self.kwargs rather than applied immediately: fit() rebuilds
        # self.clf from self.kwargs each time, so that's the only place they take effect.
        for key, value in params.items():
            self.kwargs[key] = value
        return self

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        # Linear-weighted Cohen's kappa, not accuracy: it penalizes a prediction
        # in proportion to its ordinal distance from the true class.
        y_pred = self.predict(X)
        return cohen_kappa_score(y, y_pred, weights='linear')

    # XGBOrdinalV1 implements feature_importance() (see xgbordinal.py); not
    # working in XGBClassifier for multi-label data (xgboost 2.0.3):
    # def feature_importance(self, importance_type: str = 'gain') -> dict:
    #     ...
    #     return feature_importance
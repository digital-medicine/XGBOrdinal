"""
===================================================================
Title:          xgbordinal.py
Description:    Ordinal XGBoost classifier
Authors:        Fabian Kahl
===================================================================
"""

import numpy as np
from typing import Any, Dict
from numpy.typing import ArrayLike
from sklearn.base import clone
import copy
from xgboost import XGBClassifier
try:
    import utils
except ImportError:
    from . import utils

class XGBOrdinal(XGBClassifier):
    def __init__(self, aggregation='weighted', norm=True, **extra_params):
        self.clf = XGBClassifier
        self.aggregation = aggregation
        self.norm = norm
        self.model_weights = None
        self.kwargs = extra_params
        super().__init__(**extra_params)

    def set_model_weights(self, y):
        if self.aggregation == 'weighted':
            class_dist = np.bincount(y)
            absolute_model_weights = class_dist[:-1] + class_dist[1:]
            self.model_weights = (absolute_model_weights) / np.sum(absolute_model_weights)
        elif self.aggregation == 'equal':
            self.model_weights = np.full((self.number_clfs,), 1.0 / self.number_clfs)
        else:
            raise NotImplementedError(f"{self.aggregation} is not implemented yet!")

    def fit(self, X: ArrayLike, y: ArrayLike, **fit_params: Any) -> "XGBOrdinal":
        self.unique_classes = np.unique(y)
        self.n_classes_ = len(self.unique_classes)
        self.number_clfs = self.n_classes_ - 1
        self.clfs = {}

        self.eval_set = fit_params.pop('eval_set', None)
        self.set_model_weights(y)

        for i in range(self.number_clfs):
            # Binary label for threshold i: 1{y > class_i}.
            binary_y = (y > self.unique_classes[i]).astype(int)
            self.clfs[i] = clone(self.clf(**self.kwargs))

            if self.eval_set is not None:
                binary_eval_set = [(X_val, (y_val > self.unique_classes[i]).astype(int)) for X_val, y_val in self.eval_set]
                self.clfs[i].fit(X, binary_y, eval_set=binary_eval_set, **fit_params)
            else:
                self.clfs[i].fit(X, binary_y, **fit_params)

        if self.eval_set is not None:
            self.evals_result_ = utils.copy_structure(self.clfs[0].evals_result_)
            for j in self.clfs[0].evals_result_:
                for k in self.clfs[0].evals_result_[j]:
                    max_length = max(len(self.clfs[m].evals_result_[j][k]) for m in self.clfs)
                    errors_mean = np.zeros(max_length)
                    for n in self.clfs:
                        errors = np.array(self.clfs[n].evals_result_[j][k])
                        errors_padded = np.pad(errors, (0, max(0, max_length - len(errors))), 'edge')
                        errors_mean += errors_padded * self.model_weights[n]
                    self.evals_result_[j][k] = errors_mean
        return self
    
    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        cumulative_probas = np.array([self.clfs[i].predict_proba(X)[:, 1] for i in range(self.number_clfs)]).T

        # Per-class probability = difference of consecutive cumulative probabilities.
        probas = np.zeros((X.shape[0], self.n_classes_))

        probas[:, 0] = 1 - cumulative_probas[:, 0]
        probas[:, 1:-1] = cumulative_probas[:, :-1] - cumulative_probas[:, 1:]
        probas[:, -1] = cumulative_probas[:, -1]

        if self.norm:
            # The K-1 classifiers are fit independently, so cumulative_probas is not
            # guaranteed monotonic; differencing it can then produce negative entries.
            probas = np.maximum(0, probas)
            probas = probas / probas.sum(axis=1, keepdims=True)

        return probas

    def predict(self, X: ArrayLike) -> ArrayLike:
        probas = self.predict_proba(X)
        return self.unique_classes[np.argmax(probas, axis=1)]

    def set_params(self, **params: Any) -> "XGBOrdinal":
        # Deferred to self.kwargs rather than applied immediately: fit() rebuilds
        # each self.clfs[i] from self.kwargs each time, so that's the only place they take effect.
        for key, value in params.items():
            self.kwargs[key] = value

        return self

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        params = super().get_params(deep)
        if hasattr(self, "kwargs") and isinstance(self.kwargs, dict):
            params.update(self.kwargs)
        return params

    def feature_importance(self, importance_type: str = 'gain') -> dict:
        # Weighted by self.model_weights (see set_model_weights) rather than a plain
        # mean across the K-1 per-threshold classifiers.
        mean_feature_importance = {}
        for p in range(self.number_clfs):
            feature_importance = self.clfs[p].get_booster().get_score(importance_type=importance_type)
            mean_feature_importance = {key: mean_feature_importance.get(key, 0) + feature_importance.get(key, 0)*self.model_weights[p] for key in set(mean_feature_importance) | set(feature_importance)}
        mean_feature_importance = dict(sorted(mean_feature_importance.items(), key=lambda item: item[1], reverse=True))
        return mean_feature_importance
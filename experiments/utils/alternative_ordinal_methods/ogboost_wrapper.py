"""
OGBoost alternative-method wrapper.

`ogboost.GradientBoostingOrdinal` is already scikit-learn compatible
(BaseEstimator/ClassifierMixin, fit/predict/predict_proba/decision_function).

Its `base_learner` parameter takes a whole estimator object, not a
`max_depth` scalar - so `base_learner_max_depth` isn't a real, settable
parameter of GradientBoostingOrdinal itself, and RandomizedSearchCV's
clone-then-`set_params(**candidate)` cycle fails on that key.
`OGBoostAdapter` below exposes `base_learner_max_depth` as a genuine
constructor parameter and builds the real GradientBoostingOrdinal (with
the corresponding DecisionTreeRegressor base learner) inside `fit()`.

y must be 0-based contiguous integers (0..k-1), matching
GradientBoostingOrdinal's own documented requirement.
"""

from ogboost import GradientBoostingOrdinal  # noqa: F401 - re-exported for a uniform import path

GRID = {
    # Sized to match XGBOrdinalV2's own pre-alpha/alignment grid (8
    # points: n_estimators x max_depth x learning_rate), one axis richer
    # because link_function is OGBoost's closest analogue to
    # XGBOrdinalV2's alignment axis.
    "n_estimators": [50, 100],  # README default is 100; 50 matches XGBOrdinalV2's grid.
    "learning_rate": [0.05, 0.1],  # library default is 0.1; 0.05 is one step down.
    # From the README's generate_heterogeneous_learners example
    # (max_depth_choices = [3, 6, 9, None]); using the same two values as
    # XGBOrdinalV2's own max_depth grid.
    "base_learner_max_depth": [3, 6],
    "link_function": ["probit", "logit"],  # probit is the class default; logit the README's example.
}


from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.tree import DecisionTreeRegressor


class OGBoostAdapter(BaseEstimator, ClassifierMixin):
    """Exposes base_learner_max_depth as a real constructor parameter so
    RandomizedSearchCV's set_params-based cloning works - see module docstring."""

    def __init__(self, n_estimators=100, learning_rate=0.1,
                 base_learner_max_depth=3, link_function="probit",
                 random_state=None):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.base_learner_max_depth = base_learner_max_depth
        self.link_function = link_function
        self.random_state = random_state

    def _build(self):
        return GradientBoostingOrdinal(
            base_learner=DecisionTreeRegressor(
                criterion="friedman_mse", max_depth=self.base_learner_max_depth
            ),
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            link_function=self.link_function,
            random_state=self.random_state,
        )

    def fit(self, X, y):
        self.model_ = self._build()
        self.model_.fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


def build_estimator(n_estimators, learning_rate, base_learner_max_depth, link_function,
                     random_state=None):
    return OGBoostAdapter(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        base_learner_max_depth=base_learner_max_depth,
        link_function=link_function,
        random_state=random_state,
    )

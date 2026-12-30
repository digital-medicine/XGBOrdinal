"""
ordinalgbt alternative-method wrapper.

`ordinalgbt.lgb.LGBMOrdinal` is already scikit-learn compatible
(fit/predict/predict_proba) - no adapter logic needed.

Only one ordinal objective exists ('immediate-thresholds', the
default); the package's own README TODO list marks an
"all-thresholds" loss as unimplemented. So unlike OGBoost's
link_function, there's nothing here analogous to XGBOrdinalV2's
alignment axis to tune.
"""

from ordinalgbt.lgb import LGBMOrdinal  # noqa: F401 - re-exported for a uniform import path

GRID = {
    # No published benchmark grid exists for this package. Anchored on
    # LGBMOrdinal's own defaults (n_estimators=100, learning_rate=0.1),
    # stepping one notch in the regularizing direction, matching
    # XGBOrdinalV2's own grid values for direct comparability.
    "n_estimators": [50, 100],
    "learning_rate": [0.05, 0.1],
    # LightGBM's own default max_depth is -1 (unbounded), unsuitable given
    # ORCA datasets are tens to hundreds of rows; bounded to {3, 6},
    # matching XGBOrdinalV2's own max_depth grid.
    "max_depth": [3, 6],
}
# num_leaves left at the library default (31), not tuned.


def build_estimator(n_estimators, learning_rate, max_depth, random_state=None):
    return LGBMOrdinal(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=1,  # parallelism is across run units, never inside one search
        verbosity=-1,
    )

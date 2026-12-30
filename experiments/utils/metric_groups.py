"""
Metric groups - single source of truth so scripts needing this grouping,
or the full 8-metric list, can't drift from each other.
"""

DISTANCE_METRICS = ["mze", "mae", "amae"]
CALIBRATION_METRICS = ["rps", "log_loss", "brier"]
AGREEMENT_METRICS = ["qwk", "unimodality_proportion"]

# METRICS's order is NOT simply DISTANCE + CALIBRATION + AGREEMENT
# concatenated: QWK is interleaved right after the distance metrics, with
# unimodality proportion (its own AGREEMENT_METRICS sibling) staying
# last. METRIC_GROUPS below is a different, three-way
# distance/calibration/agreement split used to lay out per-metric-group
# table columns, independent of METRICS's flat order.
METRICS = ["mze", "mae", "amae", "qwk", "rps", "log_loss", "brier", "unimodality_proportion"]
METRIC_GROUPS = [
    ("distance", DISTANCE_METRICS),
    ("calibration", CALIBRATION_METRICS),
    ("agreement", AGREEMENT_METRICS),
]

# QWK (Cohen's kappa) and unimodality_proportion are the two metrics
# here where HIGHER is better; every other metric is an error score
# (lower is better).
HIGHER_IS_BETTER = {"qwk", "unimodality_proportion"}

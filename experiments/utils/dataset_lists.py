"""
Canonical dataset id lists - single source of truth for the run engine
(`run_engine.py` and each experiment's own `run_experiment_*.py`), so
task enumeration and status checks can't diverge from what the runners
themselves expect.

TOC_UCO_22: the 22 real-ordinal TOC-UCO datasets, i.e. rows with
`is_oc == True` in `data/TOC-UCO/TOC-UCO/metadata.csv`.

ORCA_17: the 17 ORCA dataset directories under
`data/ORCA/datasets-orreview/ordinal-regression/`.
"""

TOC_UCO_22 = [
    "oc03_balanceScale", "oc03_mammoexp", "oc03_newthyroid", "oc03_tae",
    "oc04_car", "oc04_childrenAnemia", "oc04_gymExerciseTracking", "oc04_heartDisease",
    "oc04_LESTSensors", "oc04_LEVXSensors", "oc04_problematicInternetUsage", "oc04_support",
    "oc04_swd", "oc05_eucalyptus", "oc05_lev", "oc05_nhanes",
    "oc05_vlbw", "oc05_winequalityRed", "oc06_esl", "oc08_studentPerformance",
    "oc09_era", "oc10_melbourneAirbnb",
]
assert len(TOC_UCO_22) == 22

ORCA_17 = [
    "automobile", "balance-scale", "bondrate", "car", "contact-lenses",
    "ERA", "ESL", "eucalyptus", "LEV", "newthyroid",
    "pasture", "squash-stored", "squash-unstored", "SWD", "tae",
    "toy", "winequality-red",
]
assert len(ORCA_17) == 17

# Experiment 3 (ablation): the 6 alpha/alignment arms only.
ABLATION_UNITS = [
    "ablation_a0_monotonic", "ablation_a0_normalized",
    "ablation_a1_monotonic", "ablation_a1_normalized",
    "ablation_a2_monotonic", "ablation_a2_normalized",
]

# Experiment 2a: XGBOrdinalV2 (tuned) plus 4 alternatives.
# "xgbordinalv2" here is the TOC-UCO protocol's own tuned unit (single AMAE
# selection metric) - a different unit from ORCA_UNITS's "xgbordinalv2"
# below (single MAE selection, ORCA protocol). Same model, two protocols;
# disambiguated by the raw per-unit prediction output root each protocol
# writes to at run time - not bundled in this package, created fresh by
# 01_run_experiment_1ab.py/01_run_experiment_2a.py's own --output-root
# argument (Experiment_2/raw_results/tocuco_experiment_2a/ vs
# Experiment_1/raw_results/orca/) - same as ogboost/ordinalgbt/ordinal_dt/oeab.
TOCUCO_EXPERIMENT_2A_UNITS = ["xgbordinalv2", "ogboost", "ordinalgbt", "ordinal_dt", "oeab"]

# Experiments 1a+1b: the 4 XGBoost-family variants plus 4 alternatives.
ORCA_UNITS = [
    "xgbordinalv2", "xgbordinalv1", "xgbclassifier", "xgbregressor",
    "ogboost", "ordinalgbt", "ordinal_dt", "oeab",
]

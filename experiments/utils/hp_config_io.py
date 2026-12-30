"""
Merges the per-seed hyperparameter_configuration_seed_N.csv files
(written one per seed by tocuco_runner.py/orca_runner.py) back into one
dataframe at aggregation time.
"""

import glob
import os

import pandas as pd


def load_hyperparameter_configs(results_root, unit, dataset, seeds=None):
    pattern = os.path.join(results_root, unit, dataset, "hyperparameter_configuration_seed_*.csv")
    paths = sorted(glob.glob(pattern))
    if not paths:
        return None
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    if seeds is not None:
        df = df[df["Seed"].isin(seeds)]
    return df

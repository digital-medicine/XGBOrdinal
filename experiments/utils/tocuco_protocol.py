"""
TOC-UCO protocol port.

Boolean train/test masks in train_masks.pkl, keyed
"{dataset_name}_seed_{seed}", True == train.

Do not generate splits or substitute a different inner CV.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def load_tocuco_dataset(tocuco_root, dataset_name, seed):
    """
    tocuco_root: path to the unpacked TOC-UCO/TOC-UCO directory (contains
    data/, metadata.csv, train_masks.pkl).
    dataset_name: e.g. "oc03_newthyroid" (no .csv extension).
    seed: 0..29.

    Returns X_train, X_test, y_train, y_test as numpy arrays. y is
    NOT re-encoded here - TOC-UCO's own CSVs are already 0-based
    contiguous, so no LabelEncoder step is needed for the gate itself.
    """
    masks_path = os.path.join(tocuco_root, "train_masks.pkl")
    with open(masks_path, "rb") as f:
        train_masks = joblib.load(f)

    csv_path = os.path.join(tocuco_root, "data", f"{dataset_name}.csv")
    df = pd.read_csv(csv_path)

    mask_key = f"{dataset_name}_seed_{seed}"
    if mask_key not in train_masks:
        raise KeyError(f"No train mask for '{mask_key}' in train_masks.pkl")
    train_mask = np.asarray(train_masks[mask_key])

    if train_mask.shape[0] != df.shape[0]:
        raise ValueError(
            f"Mask length {train_mask.shape[0]} != dataset row count "
            f"{df.shape[0]} for {dataset_name} - do not proceed on "
            f"a shape mismatch, it means the wrong mask or wrong CSV."
        )

    train = df.loc[train_mask]
    test = df.loc[~train_mask]

    X_train = train.drop(columns=["y"])
    X_test = test.drop(columns=["y"])
    y_train = train["y"].to_numpy()
    y_test = test["y"].to_numpy()

    # Fit on train only. Not optional preprocessing - part of the protocol;
    # omitting it produces a systematic mismatch against the published
    # Ridge baseline.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test

"""
Dataset characteristics tables for both collections, including
imbalance ratio. No model runs needed - reads already-downloaded
data/metadata directly.

Imbalance ratio is computed directly from the raw labels here
(majority/minority class instance count), the same way for both
collections, rather than trusting TOC-UCO metadata.csv's own
"imbalance_ratio" column, whose formula doesn't reproduce against real
rows when checked. TOC-UCO's class pool is identical across all 30
seeds (the boolean masks partition one fixed pool, not resampled), so
seed=0's train+test union is the complete, seed-independent label set.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from tocuco_protocol import load_tocuco_dataset  # noqa: E402

TOCUCO_METADATA = os.path.join(os.path.dirname(__file__), "..", "..", "data", "TOC-UCO", "TOC-UCO", "metadata.csv")
TOCUCO_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "TOC-UCO", "TOC-UCO")
ORCA_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "ORCA", "datasets-orreview", "ordinal-regression")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "Dataset_Characteristics")


def _imbalance_ratio(y):
    counts = np.bincount(y.astype(int))
    counts = counts[counts > 0]  # a class with 0 instances can't happen for a real label but guard anyway
    return float(counts.max() / counts.min())


def tocuco_table():
    df = pd.read_csv(TOCUCO_METADATA)
    real_ordinal = df[df["is_oc"] == True].copy()  # noqa: E712
    real_ordinal = real_ordinal.rename(
        columns={
            "dataset": "Dataset",
            "n_patterns_train": "N_train",
            "n_patterns_test": "N_test",
            "n_features": "K",
            "n_classes": "Q",
        }
    )
    real_ordinal["N"] = real_ordinal["N_train"] + real_ordinal["N_test"]

    imbalance = []
    for dataset in real_ordinal["Dataset"]:
        _, _, y_train, y_test = load_tocuco_dataset(TOCUCO_ROOT, dataset, seed=0)
        y_full = np.concatenate([y_train, y_test])
        imbalance.append(_imbalance_ratio(y_full))
    real_ordinal["Imbalance ratio"] = imbalance

    real_ordinal = real_ordinal[["Dataset", "N", "N_train", "N_test", "K", "Q", "Imbalance ratio"]]
    real_ordinal = real_ordinal.sort_values("Dataset").reset_index(drop=True)
    assert len(real_ordinal) == 22, f"expected 22 real-ordinal TOC-UCO datasets, got {len(real_ordinal)}"
    return real_ordinal


def orca_table():
    rows = []
    for dataset in sorted(os.listdir(ORCA_ROOT)):
        matlab_dir = os.path.join(ORCA_ROOT, dataset, "matlab")
        if not os.path.isdir(matlab_dir):
            continue
        train_files = sorted(f for f in os.listdir(matlab_dir) if f.startswith("train_"))
        if not train_files:
            continue
        train_fp = os.path.join(matlab_dir, train_files[0])
        test_fp = os.path.join(matlab_dir, "test_" + train_files[0][len("train_"):])
        data_tr = np.loadtxt(train_fp)
        data_ts = np.loadtxt(test_fp)
        n_train, n_test = data_tr.shape[0], data_ts.shape[0]
        k = data_tr.shape[1] - 1
        y_full = np.concatenate([data_tr[:, -1], data_ts[:, -1]])
        # ORCA labels are 1-based/non-contiguous in the raw files for
        # some datasets (LabelEncoder is applied in load_orca_split,
        # not here) - bincount needs 0-based integer labels, so encode
        # locally just for the count, not for anything downstream.
        _, y_encoded = np.unique(y_full, return_inverse=True)
        q = len(np.unique(y_full))
        rows.append(
            {
                "Dataset": dataset,
                "N": n_train + n_test,
                "N_train": n_train,
                "N_test": n_test,
                "K": k,
                "Q": q,
                "Imbalance ratio": _imbalance_ratio(y_encoded),
            }
        )
    df = pd.DataFrame(rows).sort_values("Dataset").reset_index(drop=True)
    assert len(df) == 17, f"expected 17 ORCA datasets, got {len(df)}"
    return df


def render_dataset_table(df, display_names, n_datasets, collection, caption_suffix, label):
    """LaTeX rendering for manuscript Tables 1/2 (tab:dataset-orca,
    tab:dataset-tocuco) - both share this exact shape, differing only in
    which collection's characteristics.csv feeds it and how a raw
    Dataset value maps to its displayed name."""
    lines = [
        r"\begin{table*}[h]",
        r"    \centering",
        r"    \footnotesize",
        r"    \setlength{\tabcolsep}{2mm}",
        r"    \begin{tabular}{lrrrrrr}",
        r"        \toprule",
        r"        Dataset & $N$ & $N_{\text{train}}$ & $N_{\text{test}}$ & $K$ & $Q$ & Imbalance ratio \\",
        r"        \midrule",
    ]
    for _, row in df.iterrows():
        name = display_names(row["Dataset"])
        lines.append(
            f"        {name} & {row['N']} & {row['N_train']} & {row['N_test']} & "
            f"{row['K']} & {row['Q']} & {row['Imbalance ratio']:.2f} \\\\"
        )
    lines += [
        r"        \bottomrule",
        r"    \end{tabular}",
        f"    \\caption{{Dataset characteristics for the {n_datasets}-dataset real-ordinal "
        f"subset of {collection}. {caption_suffix}}}",
        f"    \\label{{{label}}}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


CAPTION_SUFFIX = (
    r"$N$ is the total sample size (train + test), $K$ the number of input features, $Q$ the "
    r"number of ordinal classes, and Imbalance ratio the majority-class to minority-class "
    r"instance count ratio, computed from the raw labels."
)


def _do_tocuco():
    tu = tocuco_table()
    tu.to_csv(os.path.join(OUT_DIR, "dataset_characteristics_tocuco.csv"), index=False)
    print(f"TOC-UCO (22 real-ordinal): {tu.shape[0]} rows")
    print(tu.to_string(index=False))

    print("\n%% ===== Table 2: TOC-UCO dataset characteristics (tab:dataset-tocuco) =====")
    # TOC-UCO's own dataset names carry an "ocNN_" prefix encoding Q
    # (e.g. "oc03_balanceScale") - stripped here for display only, the
    # bundled CSV itself keeps the raw, unambiguous name.
    print(render_dataset_table(
        tu, lambda d: d.split("_", 1)[1], 22, "TOC-UCO", CAPTION_SUFFIX, "tab:dataset-tocuco",
    ))


def _do_orca():
    orca = orca_table()
    orca.to_csv(os.path.join(OUT_DIR, "dataset_characteristics_orca.csv"), index=False)
    print(f"ORCA (17): {orca.shape[0]} rows")
    print(orca.to_string(index=False))

    print("\n%% ===== Table 1: ORCA dataset characteristics (tab:dataset-orca) =====")
    print(render_dataset_table(orca, lambda d: d, 17, "ORCA", CAPTION_SUFFIX, "tab:dataset-orca"))


def main():
    # --orca/--tocuco: independent collections, each usable with only that
    # collection's own data present. Default (neither flag) runs both.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orca", action="store_true", help="Only Table 1 (ORCA).")
    parser.add_argument("--tocuco", action="store_true", help="Only Table 2 (TOC-UCO).")
    args = parser.parse_args()
    do_orca = args.orca or not (args.orca or args.tocuco)
    do_tocuco = args.tocuco or not (args.orca or args.tocuco)

    os.makedirs(OUT_DIR, exist_ok=True)
    if do_tocuco:
        _do_tocuco()
    if do_orca:
        print()
        _do_orca()


if __name__ == "__main__":
    main()

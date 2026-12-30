"""
Experiment 4 (runtime and memory): serial timing study.

For each of the eight methods and each number of ordinal classes
Q = 3..10, one model is fitted in a fixed configuration on synthetic
data (synthetic_q_generator.py, in utils/ next to this file; N and K held
fixed so only Q varies), over 30 seeds. Recorded per fit: fit time,
predict time, and the process's peak resident memory.

There is no hyperparameter search: the study measures the cost of one fit
in one configuration, so that the effect of Q isn't mixed with which
hyperparameters a search happens to select. METHOD_CONFIGS below defines
that configuration for every method.

Strictly serial: units run one at a time, each in a fresh subprocess
(peak RSS is a watermark over a process's whole lifetime, so a shared
process would hand every method the previous method's peak), with every
library restricted to one thread. This is meant to run on an
otherwise-idle machine; nothing here enforces that machine state, only
the code's own single-threadedness.

Usage:
  python3 01_run_experiment_4.py
"""

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "utils"))
sys.path.insert(0, os.path.join(HERE, "..", "utils"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "xgbordinal"))
from timing_utils import measure  # noqa: E402
from synthetic_q_generator import generate_synthetic_ordinal  # noqa: E402

OUT_DIR = os.path.join(HERE, "..", "..", "results", "Experiment_4")

N_SAMPLES = 1000
N_FEATURES = 20
Q_VALUES = list(range(3, 11))
SEEDS = list(range(30))


# One fixed configuration per method. Libraries are imported inside each
# builder so a unit's process (and its peak memory) only carries the
# libraries its own method needs.
def _build_xgbordinalv2(seed):
    from xgbordinal_v2 import XGBOrdinal
    return XGBOrdinal(
        objective="ord:distanceweightedlogistic", alpha=1, alignment="monotonic",
        n_estimators=100, max_depth=6, learning_rate=0.3, n_jobs=1, random_state=seed,
    )


def _build_xgbordinalv1(seed):
    from xgbordinal import XGBOrdinal
    return XGBOrdinal(n_estimators=100, max_depth=6, learning_rate=0.3, n_jobs=1, random_state=seed)


def _build_xgbclassifier(seed):
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.3, n_jobs=1, random_state=seed)


def _build_xgbregressor(seed):
    from xgboost import XGBRegressor
    return XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.3, n_jobs=1, random_state=seed)


def _build_ogboost(seed):
    from alternative_ordinal_methods.ogboost_wrapper import build_estimator
    return build_estimator(
        n_estimators=100, learning_rate=0.1, base_learner_max_depth=6,
        link_function="probit", random_state=seed,
    )


def _build_ordinalgbt(seed):
    from alternative_ordinal_methods.ordinalgbt_wrapper import build_estimator
    return build_estimator(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=seed)


def _build_ordinal_dt(seed):
    from alternative_ordinal_methods.ordinal_dt_wrapper import build_estimator
    return build_estimator(criterion="ogini", max_depth=6, random_state=seed)


def _build_oeab(seed):
    from alternative_ordinal_methods.oeab_wrapper import build_estimator
    return build_estimator(n_estimators=10, hidden_node=16, learning_rate=0.005, random_state=seed)


METHOD_CONFIGS = {
    "xgbordinalv2": _build_xgbordinalv2,
    "xgbordinalv1": _build_xgbordinalv1,
    "xgbclassifier": _build_xgbclassifier,
    "xgbregressor": _build_xgbregressor,
    "ogboost": _build_ogboost,
    "ordinalgbt": _build_ordinalgbt,
    "ordinal_dt": _build_ordinal_dt,
    "oeab": _build_oeab,
}


def run_unit(method, n_samples, n_features, n_classes, seed):
    X, y = generate_synthetic_ordinal(n_samples, n_features, n_classes, random_state=seed)
    # 75/25 split, matching the train/test proportion of the real protocols.
    n_train = int(0.75 * n_samples)
    idx = np.random.RandomState(seed).permutation(n_samples)
    train_idx, test_idx = idx[:n_train], idx[n_train:]
    X_train, X_test, y_train = X[train_idx], X[test_idx], y[train_idx]

    model = METHOD_CONFIGS[method](seed)
    # Some packages print on every split/epoch; suppressed, not a computation change.
    with contextlib.redirect_stdout(io.StringIO()):
        _, fit_time_s, _ = measure(model.fit, X_train, y_train)
        _, predict_time_s, peak_rss_kb = measure(model.predict, X_test)
    return {
        "method": method, "n_samples": n_samples, "n_features": n_features,
        "n_classes": n_classes, "seed": seed, "fit_time_s": fit_time_s,
        "predict_time_s": predict_time_s, "peak_rss_kb": peak_rss_kb,
    }


def _run_isolated(method, n_samples, n_features, n_classes, seed):
    cmd = [
        sys.executable, os.path.abspath(__file__), "--unit",
        method, str(n_samples), str(n_features), str(n_classes), str(seed),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"Experiment 4 unit {method} Q={n_classes} seed={seed} failed (exit {result.returncode}):\n"
            f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
        )
    lines = [ln for ln in result.stdout.strip().splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError(f"Experiment 4 unit {method} Q={n_classes} seed={seed} produced no output:\n{result.stderr}")
    return json.loads(lines[-1])


def run_study(n_samples, n_features, q_values, seeds, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    rows = []
    # Methods are interleaved within each (seed, Q) so slow drift in the
    # machine's state can't bias any one method.
    for seed in seeds:
        for q in q_values:
            for method in METHOD_CONFIGS:
                row = _run_isolated(method, n_samples, n_features, q, seed)
                rows.append(row)
                print(f"{method} Q={q} seed={seed}: fit {row['fit_time_s']:.3f}s, "
                      f"predict {row['predict_time_s']:.3f}s, {row['peak_rss_kb'] / 1024:.1f}MB", flush=True)
        # Rewritten after every seed so a crash late in the run keeps what was measured.
        pd.DataFrame(rows).to_csv(out_path, index=False)
    df = pd.DataFrame(rows)
    print(f"\nSaved: {out_path}")
    print(df.groupby(["method", "n_classes"])[["fit_time_s", "predict_time_s", "peak_rss_kb"]].mean())
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--unit", nargs=5, metavar=("METHOD", "N", "K", "Q", "SEED"), help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.unit:
        method, n, k, q, seed = args.unit
        print(json.dumps(run_unit(method, int(n), int(k), int(q), int(seed))))
        return

    run_study(N_SAMPLES, N_FEATURES, Q_VALUES, SEEDS, os.path.join(OUT_DIR, "experiment_4_synthetic_q_sweep.csv"))


if __name__ == "__main__":
    main()

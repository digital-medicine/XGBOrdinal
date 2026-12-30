# XGBOrdinal

XGBOrdinal is a classifier for ordinal data: classes with a natural order, such as disease severity or school grades. It extends [XGBoost](https://xgboost.readthedocs.io) and follows the scikit-learn interface (`fit`, `predict`, `predict_proba`).

**You are looking at version 2.** It trains one XGBoost model with multi-output trees for all class thresholds. Its loss gives errors more weight the further they are from the true class.

> **Looking for version 1 from the MIE 2025 paper?** Its code, documentation, and experiments are in [release v1.0.1](https://github.com/digital-medicine/XGBOrdinal/tree/v1.0.1). To install it, run `pip install xgbordinal==1.0.1`.

## Installation

```bash
pip install xgbordinal
```

Alternatively, to install from source:

```bash
git clone https://github.com/digital-medicine/XGBOrdinal.git
cd XGBOrdinal
pip install .
```

XGBOrdinal needs Python 3.10 to 3.14, XGBoost 2.1.2 or newer, and scikit-learn 1.3 to 1.7.

## Quick start

```python
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from xgbordinal import XGBOrdinal

# Example data: disease progression, divided into five ordered classes (0 to 4)
X, y = load_diabetes(return_X_y=True)
y = pd.qcut(y, q=5, labels=False)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = XGBOrdinal()
model.fit(X_train, y_train)

classes = model.predict(X_test)
probabilities = model.predict_proba(X_test)
```

[demo.py](https://github.com/digital-medicine/XGBOrdinal/blob/main/demo.py) and [demo.ipynb](https://github.com/digital-medicine/XGBOrdinal/blob/main/demo.ipynb) also show a grid search.

## Class labels

`y` must be a NumPy array with the integers 0, 1, 2, ... in the order of your classes, and there must be at least three classes. If your labels are text, set the order yourself:

```python
order = {"low": 0, "medium": 1, "high": 2}
y = df["severity"].map(order).to_numpy()
```

## Parameters

`XGBOrdinal(alignment='monotonic', alpha=1, **extra_params)`

| Parameter | Default | Meaning |
|---|---|---|
| `alignment` | `'monotonic'` | How the class probabilities are kept valid. `'monotonic'`: no threshold probability may exceed the previous one. `'normalized'`: negative class probabilities are set to zero, and the rest is rescaled to sum to 1. `'none'`: raw values without alignment, for diagnostics only. |
| `alpha` | `1` | Strength of the distance weighting in the loss. `0` turns it off. For XGBoost's own L1 penalty, use `reg_alpha`. |
| `**extra_params` | | Parameters of `XGBClassifier`, for example `n_estimators`, `max_depth`, or `learning_rate`. |

## Methods

| Method | Result |
|---|---|
| `fit(X, y)` | Trains the model. Accepts `eval_set` like `XGBClassifier`. |
| `predict(X)` | The most probable class of each sample. |
| `predict_proba(X)` | One probability per class for each sample. |
| `score(X, y)` | Linear-weighted Cohen's kappa, not accuracy. `GridSearchCV` uses it unless you set `scoring`. |

## Versions

| You need | Use |
|---|---|
| Version 2 (default) | `from xgbordinal import XGBOrdinal` |
| Version 1 | `from xgbordinal import XGBOrdinalV1` |
| The original version 1 of the MIE 2025 paper | `pip install xgbordinal==1.0.1` (package) or [release v1.0.1](https://github.com/digital-medicine/XGBOrdinal/tree/v1.0.1) (code and experiments) |

`XGBOrdinalV2` is a second name for `XGBOrdinal`, as used in the PeerJ paper.

**Upgrading from version 1:** `aggregation`, `norm`, and `feature_importance()` belong to version 1. If your code uses them, import `XGBOrdinalV1`.

## Folders

| Folder | Content |
|---|---|
| [xgbordinal](https://github.com/digital-medicine/XGBOrdinal/tree/main/xgbordinal) | The library: version 2 and version 1 |
| [data](https://github.com/digital-medicine/XGBOrdinal/tree/main/data) | How to get the datasets of the PeerJ paper |
| [experiments](https://github.com/digital-medicine/XGBOrdinal/tree/main/experiments) | The code of the experiments in the PeerJ paper |
| [results](https://github.com/digital-medicine/XGBOrdinal/tree/main/results) | The results behind the tables and figures of the PeerJ paper |

## Reproduce everything from scratch

The PeerJ paper contains four experiments:

| Experiment | Content | Data |
|---|---|---|
| 1a, 1b, 1c | Comparisons on the ORCA benchmark | ORCA |
| 2a, 2b | Comparisons on the TOC-UCO benchmark | TOC-UCO |
| 3 | Ablation study | TOC-UCO |
| 4 | Runtime and memory | Synthetic, no download |

Experiments 1 to 3 run several thousand hyperparameter searches. The results in the paper were produced with 32 parallel workers on a machine with 32 threads.

### Setup

The paper used Python 3.11.4 and the package versions in [requirements.txt](https://github.com/digital-medicine/XGBOrdinal/blob/main/requirements.txt). Experiment 4 measures time and memory, which also depend on the Python version. With conda, you get exactly this version:

```bash
git clone --branch v2.0.0 https://github.com/digital-medicine/XGBOrdinal.git
cd XGBOrdinal
conda create -n xgbordinalv2 python=3.11.4 -y
conda activate xgbordinalv2
pip install -r requirements.txt
pip install git+https://github.com/ayrna/decision-trees-from-scratch.git@9c64772e41edbb78d2017796ee03b6a3999822b4
git clone https://github.com/in-sung/OEAB.git experiments/third_party/OEAB
git -C experiments/third_party/OEAB checkout 1a84d607251315e265b040c5a1c7733b4e78e921
```

The last three commands get two compared methods that have no PyPI release: the ordinal decision tree and OEAB. They are not included here because their repositories have no license file.

### Data

The datasets are not included either. [HOW_TO_GET_THE_DATA.md](https://github.com/digital-medicine/XGBOrdinal/blob/main/data/HOW_TO_GET_THE_DATA.md) explains how to get them.

### Run

```bash
./reproduce_from_scratch.sh
```

This runs all models, prints the tables of the paper as LaTeX code, and saves the figure in `results/Experiment_4/`. It uses all CPU cores. To use fewer, add a number, for example `./reproduce_from_scratch.sh 8`.

Finish the setup and the data download first. At the start, the script moves `results/` to `results_old/` and deletes an older `results_old/`.

To run only some of the experiments:

```bash
./reproduce_from_scratch.sh --experiments 1,3
```

## Citation

Version 2 is accepted for publication in PeerJ Computer Science:

```bibtex
@article{kahl2026xgbordinalv2,
  title={XGBOrdinalV2: A Unified Cumulative Link Classifier with Distance-Weighted Loss for Ordinal Classification on Tabular Data},
  author={Kahl, Fabian and Jonas, Stephan M},
  journal={PeerJ Computer Science},
  note={Accepted for publication}
}
```

Version 1 is published in the proceedings of MIE 2025 ([doi.org/10.3233/shti250380](https://doi.org/10.3233/shti250380)):

```bibtex
@incollection{kahl2025xgbordinal,
  title={XGBOrdinal: An XGBoost Extension for Ordinal Data},
  author={Kahl, Fabian and Kahl, Iris and Jonas, Stephan M},
  booktitle={Intelligent Health Systems -- From Technology to Data and Knowledge: Proceedings of MIE 2025},
  pages={462--466},
  year={2025},
  publisher={IOS Press}
}
```

## License

XGBOrdinal is free for non-commercial use, see [LICENSE.txt](https://github.com/digital-medicine/XGBOrdinal/blob/main/LICENSE.txt).

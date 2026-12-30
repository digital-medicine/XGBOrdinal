# Changelog

All notable changes to this project will be documented in this file.

## [2.0.0] - 2026-12-30

Version 2 of XGBOrdinal, as used in the paper _**XGBOrdinalV2: A Unified Cumulative Link Classifier with Distance-Weighted Loss for Ordinal Classification on Tabular Data**_ (accepted for publication in PeerJ Computer Science).

### Changed

- `XGBOrdinal` is now version 2: one XGBoost model with multi-output trees for all class thresholds, trained with the distance-weighted multi-output (DWMO) logistic loss. Its options are `alignment` and `alpha`.
- `y` must be a NumPy array with the integers 0, 1, 2, ... and at least three classes.
- `score` returns the linear-weighted Cohen's kappa instead of the accuracy.

### Added

- `XGBOrdinalV1`: version 1, unchanged.
- `XGBOrdinalV2`: a second name for `XGBOrdinal`, as used in the paper.
- `experiments/` and `results/`: code and results of the PeerJ paper.
- `data/`: how to get the datasets of the PeerJ paper.

### Removed

- The experiments of the MIE 2025 paper. They need version 1 under the name `XGBOrdinal` and remain available in [release v1.0.1](https://github.com/digital-medicine/XGBOrdinal/tree/v1.0.1).

## [1.0.1] - 2025-06-06

### Added

- Prints in demos and fixes a minor bug in demo.py.

## [1.0.0] - 2025-05-29

### Added
- Public release of the version used in the paper [_**XGBOrdinal: An XGBoost Extension for Ordinal Data**_](https://doi.org/10.3233/shti250380).
- Documentation and usage examples in `README.md`.

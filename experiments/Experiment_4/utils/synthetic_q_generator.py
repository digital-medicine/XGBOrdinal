"""
Synthetic Q-scalability generator.

Breaks the N/K/Q confound present in the real 22 datasets (Q correlates
with N and K there) by holding N and K fixed and varying only Q.
Measures cost, never accuracy.

Construction: a linear latent score
    z_i = X_i . beta + eps_i,   X_i ~ N(0, I_K),  eps_i ~ N(0, sigma^2)
is cut into Q ordinal classes at the Q-1 empirical quantiles of z
(np.quantile on the realized sample, not the theoretical Gaussian
quantiles) - this keeps classes approximately balanced regardless of Q,
which a fixed-width cut would not (a fixed-width grid over a Gaussian's
tails would starve the outer classes as Q grows, confounding Q with
class imbalance instead of removing the confound). beta and eps are
resampled per (Q, seed) with a fixed random_state for reproducibility;
N, K, and sigma are held fixed across the whole Q sweep.
"""

import numpy as np


def generate_synthetic_ordinal(n_samples, n_features, n_classes, random_state, noise_scale=0.5):
    if n_classes < 2:
        raise ValueError(f"n_classes must be >= 2, got {n_classes}")
    rng = np.random.RandomState(random_state)
    X = rng.normal(size=(n_samples, n_features))
    beta = rng.normal(size=n_features)
    latent = X @ beta + rng.normal(scale=noise_scale, size=n_samples)

    quantiles = np.linspace(0, 1, n_classes + 1)[1:-1]
    cut_points = np.quantile(latent, quantiles)
    y = np.searchsorted(cut_points, latent, side="right")
    # searchsorted with duplicate cut_points (degenerate for very small
    # n_samples/n_classes ratios) can still leave y in [0, n_classes-1];
    # clip defensively so a downstream consumer never sees an
    # out-of-range label from a pathological corner case.
    y = np.clip(y, 0, n_classes - 1)
    return X.astype(np.float32), y.astype(np.int32)

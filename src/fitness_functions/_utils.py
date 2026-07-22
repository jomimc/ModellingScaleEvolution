"""Small numerical helpers shared by the fitness-function kernels."""
from __future__ import annotations

import numpy as np


def basic_timbre(interval, f1=440.0, n=10, rho=3.0):
    """Spectra for two complex tones separated by `interval` cents.

    Returns (partials, weights):
      partials.shape = (len(interval), 2 * n)  (or (2*n,) for scalar interval)
      weights.shape  = same
    Weights for the n-th partial follow a `10**(-rho * log2(n) / 20)` rolloff.
    """
    series = np.arange(1, n + 1)

    if isinstance(interval, (float, int)):
        f2 = f1 * 2 ** (interval / 1200)
        partial1 = series * f1
        partial2 = series * f2
        weight = 10 ** (-rho * np.log2(series) / 20)
        partials = np.concatenate([partial1, partial2])
        weights = np.concatenate([weight, weight])
    else:
        interval = np.asarray(interval)
        f2 = f1 * 2 ** (interval / 1200)
        partial1 = series.reshape(1, -1) * np.full((len(interval), 1), f1)
        partial2 = series.reshape(1, -1) * f2.reshape(-1, 1)
        weight = np.tile(10 ** (-rho * np.log2(series) / 20), (len(interval), 1))
        partials = np.concatenate([partial1, partial2], axis=1)
        weights = np.concatenate([weight, weight], axis=1)

    return partials, weights

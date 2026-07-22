"""Interference (sensory dissonance) interval-table kernels.

Each kernel returns a 1-D `float` array of length `imax` giving the
**negative** dissonance at each integer-cent interval, so that the rest of
the pipeline can treat it like a harmonicity score (higher = better).

Models:
  - `hutchinson_knopoff`       (I_HK)
  - `sethares`                 (I_SE)
  - `berezovsky_interference`  (I_BE) 

Ported from `ModellingScaleEvolution/Src/cost_functions.py`.
"""
from __future__ import annotations

import numpy as np

from ._utils import basic_timbre
from .base import register_kernel


# --- Hutchinson-Knopoff -----------------------------------------------------

def _critical_bandwidth_hk(f1, f0):
    return np.abs(f1 - f0) / (1.72 * ((f1 + f0) / 2) ** 0.65)


def _diss_hk(f1, f0):
    bw = _critical_bandwidth_hk(f1, f0)
    bw = np.where(bw > 1.2, 0, bw)
    return (4 * bw * np.exp(1 - 4 * bw)) ** 2


def _diss_sethares(f1, f0, b1=3.5, b2=5.75, dstar=0.24, s1=0.021, s2=19.0):
    x = np.abs(f1 - f0)
    fmin = np.minimum(f1, f0)
    s = dstar / (s1 * fmin + s2)
    return np.exp(-b1 * s * x) - np.exp(-b2 * s * x)


def _diss_berezovsky(f1, f0):
    """Berezovsky interference."""
    interval = np.abs(np.log2(np.asarray(f1) / np.asarray(f0)))
    fmin = np.minimum(f1, f0)
    wc = 5.5 * fmin ** (-0.68)
    # Suppress divide-by-zero warning at interval==0; result is masked below.
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.exp(-(np.log(interval / wc)) ** 2) / wc
    return np.where(np.isfinite(out), out, 0.0)


def _avg_pairwise_dissonance(diss_fn, f0: float, n_partials: int, rho: float, imax: int, weight_kind: str) -> np.ndarray:
    """Average pairwise partial-dissonance over an integer-cent interval grid."""
    ints = np.arange(imax).astype(float)
    partials, weights = basic_timbre(ints, f1=f0, n=n_partials, rho=rho)
    w_row = weights[0]
    i_idx, j_idx = np.triu_indices(partials.shape[1], 1)

    # Single call vectorized over (imax, n_pairs) — no Python pair loop.
    diss = diss_fn(partials[:, i_idx], partials[:, j_idx])

    if weight_kind == "hk":
        w = np.outer(w_row, w_row)[i_idx, j_idx] / np.sum(w_row ** 2)
    elif weight_kind == "sethares":
        w = np.minimum(w_row[i_idx], w_row[j_idx])
    elif weight_kind == "berezovsky":
        w = w_row[i_idx] ** 0.606
    else:
        raise ValueError(weight_kind)

    return np.average(diss, weights=w, axis=1)


# Sign convention: negative dissonance so larger = more "harmonic"
@register_kernel("hutchinson_knopoff")
def hutchinson_knopoff(
    imax: int, n_partials: int = 10, rho: float = 3.0, f0: float = 440.0,
) -> np.ndarray:
    """Hutchinson-Knopoff sensory dissonance model (negated for fitness).

    Returns negative dissonance (so higher values indicate less dissonance,
    i.e., more harmonic). Dissonance is based on critical bandwidth and
    relative frequency. Parameters: n_partials (harmonics), rho (decay rate),
    f0 (reference frequency in Hz, default A4 = 440 Hz).
    """
    return -_avg_pairwise_dissonance(_diss_hk, f0, n_partials, rho, imax, "hk")


@register_kernel("sethares")
def sethares(
    imax: int, n_partials: int = 10, rho: float = 3.0, f0: float = 440.0,
) -> np.ndarray:
    """Sethares sensory dissonance model (negated for fitness).

    Returns negative dissonance (so higher values indicate less dissonance).
    Dissonance is based on a smooth, parametrised function of frequency
    difference and harmonic content. Parameters: n_partials (harmonics),
    rho (decay rate), f0 (reference frequency in Hz, default 440 Hz).
    """
    return -_avg_pairwise_dissonance(_diss_sethares, f0, n_partials, rho, imax, "sethares")


@register_kernel("berezovsky_interference")
def berezovsky_interference(
    imax: int, n_partials: int = 10, rho: float = 3.0, f0: float = 440.0,
) -> np.ndarray:
    """Berezovsky sensory dissonance model (negated for fitness).

    Returns negative dissonance (so higher values indicate less dissonance).
    Dissonance is based on frequency-dependent bandwidth and exponential decay.
    Parameters: n_partials (harmonics), rho (decay rate), f0 (reference
    frequency in Hz, default 440 Hz).
    """
    return -_avg_pairwise_dissonance(
        _diss_berezovsky, f0, n_partials, rho, imax, "berezovsky"
    )

"""Harmonicity-style interval-table kernels.

Each kernel takes `(imax, **params)` and returns a 1-D `float` array of
length `imax` giving the harmonicity score at each integer-cent interval
in `[0, imax)`.  Higher = more harmonic.

Fitness = +score (averaged over scale intervals): higher harmonicity is
higher fitness.  The pure-Python aggregation keeps the sign (fitness_sign=+1);
the C++ backend keeps the equivalent energy form (fitness_sign=-1,
exp(-β·energy) ≡ exp(+β·fitness) — see src/NAMES.md).  The sign is applied in
the aggregation step, not here.

Models:
  - `gill_purves`         (H_GP) — window-of-best integer-ratio
  - `window_fifth`        (H_WFIF), `window_octave` (H_WOCT), `window_oct_fifth` (H_WFO)
  - `gauss_fifth`         (H_GFIF), `gauss_octave`  (H_GOCT), `gauss_oct_fifth`  (H_GFO)
  - `harrison_pearce`     (H_HP)
"""
from __future__ import annotations

import numpy as np

from ._utils import basic_timbre
from .base import register_kernel


# --- Gill-Purves ------------------------------------------------------------

@register_kernel("gill_purves")
def gill_purves(imax: int, w: float = 10.0) -> np.ndarray:
    """H_GP: max integer-ratio harmonicity within `w` cents of each interval."""
    i_grid, j_grid = np.meshgrid(np.arange(1, 200), np.arange(1, 200))
    cents_mat = 1200 * np.log2(i_grid / j_grid)
    score_mat = (i_grid + j_grid - 1) / (i_grid * j_grid)

    out = np.zeros(imax)
    for c in range(imax):
        mask = np.abs(cents_mat - c) <= w
        if np.any(mask):
            out[c] = np.max(score_mat[mask])
    return out


# --- Window FIF / OCT (binary indicator) ------------------------------------

@register_kernel("window_fifth")
def window_fifth(imax: int, w: float = 10.0) -> np.ndarray:
    """Binary window (0/1) around the perfect fifth (702 cents).

    Returns 1.0 for intervals within ±w cents of 702, else 0.0.
    Parameter w (default 10 cents) sets the acceptance window width.
    """
    ints = np.arange(imax)
    return (np.abs(ints - 702) <= w).astype(float)


@register_kernel("window_octave")
def window_octave(imax: int, w: float = 10.0) -> np.ndarray:
    """Binary window (0/1) around the octave (1200 cents).

    Returns 1.0 for intervals within ±w cents of 1200, else 0.0.
    Parameter w (default 10 cents) sets the acceptance window width.
    """
    ints = np.arange(imax)
    return (np.abs(ints - 1200) <= w).astype(float)


@register_kernel("window_oct_fifth")
def window_oct_fifth(imax: int, w: float = 10.0) -> np.ndarray:
    """Binary window around both the perfect fifth and octave.

    Sum of window_fifth and window_octave: returns 1.0 if the interval is
    within ±w cents of either 702 or 1200, else 0.0. Can reach 2.0 at the
    overlap (very rare).
    """
    return window_fifth(imax, w) + window_octave(imax, w)


# --- Gaussian FIF / OCT -----------------------------------------------------

@register_kernel("gauss_fifth")
def gauss_fifth(imax: int, w: float = 10.0) -> np.ndarray:
    """Gaussian window around the perfect fifth (702 cents).

    Returns a normalised Gaussian with mean 702 and standard deviation w.
    Parameter w (default 10 cents) controls the width.
    """
    ints = np.arange(imax)
    return np.exp(-((ints - 702) / w) ** 2 / 2) / (w * (2 * np.pi) ** 0.5)


@register_kernel("gauss_octave")
def gauss_octave(imax: int, w: float = 10.0) -> np.ndarray:
    """Gaussian window around the octave (1200 cents).

    Returns a normalised Gaussian with mean 1200 and standard deviation w.
    Parameter w (default 10 cents) controls the width.
    """
    ints = np.arange(imax)
    return np.exp(-((ints - 1200) / w) ** 2 / 2) / (w * (2 * np.pi) ** 0.5)


@register_kernel("gauss_oct_fifth")
def gauss_oct_fifth(imax: int, w: float = 10.0) -> np.ndarray:
    """Gaussian windows around both the perfect fifth and octave.

    Sum of gauss_fifth and gauss_octave: returns the sum of two normalised
    Gaussians centred at 702 and 1200 cents, each with standard deviation w.
    """
    return gauss_fifth(imax, w) + gauss_octave(imax, w)


# --- Harrison-Pearce --------------------------------------------------------

@register_kernel("harrison_pearce")
def harrison_pearce(
    imax: int,
    n_partials: int = 10,
    rho: float = 3.0,
    sigma: float = 6.83,
) -> np.ndarray:
    """KL divergence of virtual-pitch-class spectrum from uniform.

    Vectorized over the integer-cent grid: lower-tone PC spectrum is
    constant across intervals (lower tone is anchored at f0), so it's
    built once; the upper-tone contribution is assembled as a single
    `(imax, 1200)` matrix via fancy-indexed rolls of `spec0`; the
    circular convolution `(dyad * spec1)` becomes a matmul against a
    circulant matrix from the (constant) `spec1`.
    """
    L = 1200
    f0 = 440.0
    ints = np.arange(imax).astype(float)
    partials, weights = basic_timbre(ints, n=n_partials, rho=rho)
    w_row = weights[0]

    # PC index of each partial, modulo the octave
    pc_set = np.round((np.log2(partials / f0) % 1) * L).astype(int) % L

    # PC smoothing kernel (Gaussian on the [0, 1200)-cent circle)
    X = np.arange(L)
    dist = np.minimum(X, L - X)
    spec0 = np.exp(-(dist / sigma) ** 2 / 2) / (sigma * (2 * np.pi) ** 0.5)

    # Lower-tone PC spectrum: sum_k w_k * roll(spec0, pc_lower[k])
    # Lower-tone partials are series*f0 — constant across intervals.
    spec1 = np.zeros(L)
    for k in range(n_partials):
        spec1 += w_row[k] * np.roll(spec0, pc_set[0, k])

    # Upper-tone PC spectrum per cent, via fancy-indexed rolls of spec0.
    upper = np.zeros((imax, L))
    arange_L = np.arange(L)
    for k in range(n_partials, 2 * n_partials):
        pc_col = pc_set[:, k]
        idx = (arange_L[None, :] - pc_col[:, None]) % L
        upper += w_row[k] * spec0[idx]

    dyad = spec1[None, :] + upper

    # Circular conv (dyad * spec1) per cent, matching `np.dot(dyad, np.roll(spec1, k))`:
    # conv[c, k] = sum_m dyad[c, m] * spec1[(m - k) % L].
    shifts = (arange_L[None, :] - arange_L[:, None]) % L
    C = spec1[shifts]
    conv = dyad @ C.T

    # Normalize and KL-divergence-from-uniform per cent.
    vpc = conv / (np.linalg.norm(spec1) * np.linalg.norm(dyad, axis=1, keepdims=True))
    vpc = vpc / vpc.sum(axis=1, keepdims=True)
    return np.sum(vpc * np.log(vpc * L), axis=1)

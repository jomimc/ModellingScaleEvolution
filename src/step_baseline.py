"""Closed-form baseline step-size PMF for the IS sampler reference measure.

The IS sampler draws scales from ``uniform_simplex_constrained``: a uniform
draw on Δ_R = {s ∈ ℝⁿ : sᵢ > 0, Σsᵢ = R} for n = N intervals and R either
fixed at 1200 (Theory) or drawn from the empirical bootstrap pool (Vocal /
Instrumental).

The marginal distribution of any single coordinate s₁ under uniform on Δ_R
is Beta(1, n-1) scaled to mass R:

    p(s ; R, n) = (n-1)/R · (1 - s/R)^(n-2),  s ∈ [0, R]

The baseline PMF is this marginal — or a mixture over R for V/I —
evaluated on the integer cent grid [bin_min, bin_max] and renormalised.

At β=0 the IS reweighting collapses to the proposal, so the step_density
PMF at β=0 for any fitness-based hypothesis should match this baseline within
MC noise.  Use that as a smoke-check for the evaluator.
"""
from __future__ import annotations

import numpy as np


def baseline_pmf(
    n_ints: int,
    scale_type: str,
    *,
    bin_min: int = 1,
    bin_max: int = 899,
) -> np.ndarray:
    """IS-sampler reference-measure marginal PMF on the integer cent grid.

    Parameters
    ----------
    n_ints : int
        Number of step intervals (≥ 2).
    scale_type : str
        One of ``'Vocal'``, ``'Instrumental'``, or ``'Theory'``.
        Theory uses R=1200 (fixed); Vocal/Instrumental use an empirical
        R mixture from the regional bootstrap pool.
    bin_min, bin_max : int
        Inclusive integer cent range.  Default 1–899 matches the step_density
        histograms which silently truncate steps to [1, 899].

    Returns
    -------
    pmf : (bin_max - bin_min + 1,) float64 ndarray
        Normalised PMF summing to 1 on ``[bin_min, bin_max]``.

    Raises
    ------
    NotImplementedError
        If ``n_ints < 2`` (degenerate scale; never occurs in this project).
    ValueError
        If the PMF has zero total mass on ``[bin_min, bin_max]`` (would
        happen only for extreme n_ints or a severely truncated bin range).
    """
    if n_ints < 2:
        raise NotImplementedError("baseline_pmf requires n_ints >= 2")

    n = n_ints
    s = np.arange(bin_min, bin_max + 1, dtype=np.float64)  # (n_bins,)

    if scale_type == "Theory":
        R = 1200.0
        # Beta(1, n-1) marginal scaled to [0, R]; zero outside.
        pmf = (n - 1) / R * (1 - s / R) ** (n - 2)
        pmf = np.maximum(pmf, 0.0)  # clips bins where s >= R
    else:
        from R_pool import R_bootstrap_pool
        R_values, probs = R_bootstrap_pool(n_ints, scale_type, 20)
        pmf = np.zeros(len(s), dtype=np.float64)
        for R_int, prob in zip(R_values, probs):
            R = float(R_int)
            # The marginal is zero for s >= R; only accumulate where s < R.
            valid = s < R
            if not valid.any():
                continue
            contrib = np.zeros(len(s), dtype=np.float64)
            contrib[valid] = (n - 1) / R * (1 - s[valid] / R) ** (n - 2)
            pmf += prob * contrib

    total = pmf.sum()
    if total <= 0.0:
        raise ValueError(
            f"baseline_pmf: zero mass on [{bin_min}, {bin_max}] "
            f"for n_ints={n_ints}, scale_type={scale_type!r}"
        )
    return (pmf / total).astype(np.float64)

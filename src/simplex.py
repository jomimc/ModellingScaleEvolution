"""Geometry of the truncated simplex used by H_only / H_IS / M_only.

The reference measure shared by H_only, H_IS, and M_only is "uniform on
the simplex ``{S : sum(S) = R}``", with R drawn from the empirical
``R | N`` bootstrap pool (V/I) or fixed at 1200 cents (Theory). The
volume of that simplex, ``V(R, N_I, c)``, shows up in the per-scale
log-likelihood-ratio derivation (see ``paper/methodology_audit.md``
§F.4).

This module exposes only ``log_simplex_volume`` — a small analytic
helper. Lives at the src/ top level rather than inside
``normalization/`` because stage 6 (model comparison) also needs it
when forming the LR.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
from scipy.special import logsumexp


def log_simplex_volume(
    n_ints: int,
    R: Optional[float] = None,
    c: float = 0.0,
    *,
    R_pool: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> float:
    """``log V(R, c, N_I) = (N_I - 1) log(R - N_I c) - log((N_I - 1)!)``.

    Projected Lebesgue measure on the (N_I − 1)-simplex
    ``{S ∈ R^N_I : S_i ≥ c, Σ S_i = R}``.

    Two modes:

    - **Single R**: analytic log-volume. Raises if the truncated
      simplex is infeasible (``R − N_I c ≤ 0``).
    - **R_pool**: returns ``log E_R[V(R, c, N_I)]`` over the discrete
      bootstrap pool ``(R_values, probs)``. Infeasible R values
      contribute zero to the expectation. Used for V/I cells where R
      is bootstrapped from ``R_pool.R_bootstrap_pool``.

    Parameters
    ----------
    n_ints : int
        Number of intervals (scale degrees minus one).
    R : float, optional
        Scale range in cents. Pass either ``R`` or ``R_pool``, not both.
    c : float, default 0.0
        Per-step floor. Always 0 in production; kept as a parameter for
        derivation completeness.
    R_pool : (R_values, probs), optional
        Discrete bootstrap pool over R. ``probs`` must sum to 1.
    """
    if R_pool is not None:
        if R is not None:
            raise ValueError("pass either R or R_pool, not both")
        R_values, probs = R_pool
        R_values = np.asarray(R_values, dtype=float)
        probs = np.asarray(probs, dtype=float)
        reduced = R_values - n_ints * c
        feasible = reduced > 0
        if not feasible.any():
            raise ValueError(
                f"no feasible R in pool for n_ints={n_ints}, c={c}: "
                f"max reduced = {reduced.max():g}"
            )
        log_V = np.full(R_values.shape, -np.inf)
        log_V[feasible] = (
            (n_ints - 1) * np.log(reduced[feasible]) - math.lgamma(n_ints)
        )
        with np.errstate(divide="ignore"):
            log_p = np.log(probs)
        return float(logsumexp(log_p + log_V))

    if R is None:
        raise ValueError("must pass R or R_pool")
    reduced = R - n_ints * c
    if reduced <= 0:
        raise ValueError(
            f"infeasible simplex: R={R}, N_I={n_ints}, c={c} → reduced={reduced}"
        )
    return (n_ints - 1) * math.log(reduced) - math.lgamma(n_ints)

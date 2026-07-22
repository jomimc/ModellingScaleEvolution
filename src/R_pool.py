"""Empirical R | N bootstrap pool.

The truncated-simplex scale-space samplers (used by H_only, M_only and
H_IS) need a distribution over the total scale range R given the number
of intervals N. Empirically, R | N is well-modelled by the observed
scale ranges in the dataset at that N, region-weighted so that
over-sampled regions don't dominate.

The pool is built once per ``(n_ints, scale_type, nmax)`` and re-used
across every MC rep and batch. The draw itself (with an RNG) is
performed elsewhere — this module exposes only the deterministic pool
construction so it is trivially cacheable.
"""
from __future__ import annotations

import functools
from typing import Optional, Tuple

import numpy as np


@functools.lru_cache(maxsize=None)
def R_bootstrap_pool(
    n_ints: int,
    scale_type: Optional[str],
    nmax: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build the regional-weighted empirical R | N bootstrap pool.

    Parameters
    ----------
    n_ints : int
        Number of intervals (scale degrees minus one) to filter on.
    scale_type : str or None
        ScaleType filter. One of ``"Vocal"``, ``"Instrumental"``,
        ``"Theory"``, or ``"All"`` / ``None`` for no filter.
    nmax : int
        Regional sample cap. Each region's contribution is scaled by
        ``min(count, nmax) / count`` so over-represented regions don't
        dominate the empirical R distribution.

    Returns
    -------
    R_values : (n_scales,) int64 ndarray
        Empirical scale ranges (sum of intervals) for the matched
        subset of scales.
    probs : (n_scales,) float ndarray
        Region-weighted draw probabilities, normalised to sum to 1.

    Notes
    -----
    See methodology_audit §B.2 for the bootstrap-pool derivation.
    """
    # Deferred import: keeps the module-load surface light and avoids
    # any future circular dependency if `scales.py` ever needs to pull
    # in this module.
    from scales import load_all_scales

    df = load_all_scales()
    mask = (df["n_ints"] == n_ints).values
    if scale_type is not None and scale_type != "All":
        mask = mask & (df["ScaleType"] == scale_type).values

    sub = df.loc[mask]
    if len(sub) == 0:
        raise ValueError(
            f"No empirical scales with n_ints={n_ints}"
            + (f" and ScaleType={scale_type}" if scale_type else "")
        )

    # R is the total scale range = sum of step intervals (cents).
    R_values = np.array(
        [int(np.sum(ints)) for ints in sub["Ints"]], dtype=np.int64,
    )

    # Region cap: every region contributes at most `nmax` worth of weight,
    # so a region with 60 scales and nmax=20 has each scale weighted by
    # 20/60 = 1/3. Regions with fewer than nmax scales contribute fully.
    region_counts = sub["Region"].value_counts().to_dict()
    region_factor = {r: min(c, nmax) / c for r, c in region_counts.items()}
    weights = np.asarray(
        sub["Region"].map(region_factor).values, dtype=float,
    )

    probs = weights / weights.sum()
    return R_values, probs

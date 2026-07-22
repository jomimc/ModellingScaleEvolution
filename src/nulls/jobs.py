"""Pool specification enumeration for the null-distribution stage.

A *pool* is the natural unit of computation: one
``(comparison_family, scale_type, region|"all")`` combination.  Within
a pool the six fitness functions share the same pseudo-scales; scoring is
done once per fitness function.

Families
--------
- ``"m_vs_mh"``: 3 scale types × (1 "all" + up to 11 single-region).
  Sampler: ``pE_step_octave`` (Theory) or ``pE_step`` (V/I).
- ``"harmony"``: 3 scale types × "all" only.  Same pseudo-scales scored
  under both ``H_only_*`` (for m_vs_h) and ``H_IS_*`` (for m_vs_his).
  Sampler: ``uniform_simplex_constrained``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from config import scale_type_names
from scales import load_all_scales
from weights import regional_weights

# A region is included for single-region null runs only when it has at
# least this many empirical scales of the given scale type.
MIN_SCALES_FOR_REGION = 10


@dataclass
class PoolSpec:
    """Empirical structure of one null-distribution pool.

    Slots 0..k-1 are aligned with the filtered empirical scale list
    (filtered by scale_type and, for single-region pools, by region).
    ``weights[i]`` is the regional-capped weight for slot i; for
    single-region pools the weights are uniform (1 each) so the
    weighted mean reduces to a plain mean.
    """
    comparison_family: str      # "m_vs_mh" or "harmony"
    scale_type: str             # "Vocal", "Instrumental", or "Theory"
    region: Optional[str]       # None = pooled across all regions
    k: int                      # total slot count
    n_ints_slots: np.ndarray    # (k,) n_ints value for each slot (int)
    weights: np.ndarray         # (k,) omega_i (unnormalised; WM = sum_i ω_i ell_i / Σω_i)
    slots_by_n: Dict[int, List[int]] = field(default_factory=dict)
    # slots_by_n[n] = list of slot indices with n_ints == n


def _build_pool_spec(
    comparison_family: str,
    scale_type: str,
    region: Optional[str],
    df,
    w_all: np.ndarray,
) -> Optional["PoolSpec"]:
    """Construct a PoolSpec or return None if the pool is too small.

    For "all" pools, ``w_all`` carries the regional-capped weights from
    ``regional_weights``.  For single-region pools the weights are
    uniform (1 per scale) — the regional cap is irrelevant when only one
    region is present.
    """
    if region is None:
        mask = (df["ScaleType"] == scale_type).to_numpy() & (w_all > 0)
    else:
        mask = (
            (df["ScaleType"] == scale_type).to_numpy()
            & (df["Region"] == region).to_numpy()
        )

    k = int(mask.sum())
    if k == 0:
        return None
    if region is not None and k < MIN_SCALES_FOR_REGION:
        return None

    sub = df[mask]
    n_ints_arr = sub["n_ints"].to_numpy(dtype=int)
    pool_weights = w_all[mask] if region is None else np.ones(k, dtype=float)

    slots_by_n: Dict[int, List[int]] = {}
    for i, n in enumerate(n_ints_arr):
        slots_by_n.setdefault(int(n), []).append(i)

    return PoolSpec(
        comparison_family=comparison_family,
        scale_type=scale_type,
        region=region,
        k=k,
        n_ints_slots=n_ints_arr,
        weights=pool_weights,
        slots_by_n=slots_by_n,
    )


def list_pool_specs(
    mode: str = "all",
    *,
    comparison_filter: Optional[List[str]] = None,
    scale_type_filter: Optional[List[str]] = None,
) -> List[PoolSpec]:
    """Return all pool specs matching the requested mode and filters.

    Parameters
    ----------
    mode : {"all", "regions"}
        "all"     — the 3 m_vs_mh "all" pools + 3 harmony "all" pools
                    (6 pools total, 54 null distributions when scored
                    under 6 fitnesses with 2 comparisons for harmony).
        "regions" — the per-region m_vs_mh pools only (up to 21 pools
                    for regions with ≥10 scales of the given scale type).
                    Harmony has no region-specific runs.
    comparison_filter : list of {"m_vs_mh", "m_vs_h", "m_vs_his"}, optional
        Keep only pools belonging to the requested comparisons.  "m_vs_h"
        and "m_vs_his" both map to the "harmony" family at the pool level.
    scale_type_filter : list of {"Vocal", "Instrumental", "Theory"}, optional
        Keep only pools for the listed scale types.
    """
    df = load_all_scales()

    scale_types = list(scale_type_names())
    if scale_type_filter:
        scale_types = [st for st in scale_types if st in scale_type_filter]

    want_m_vs_mh = True
    want_harmony = True
    if comparison_filter:
        want_m_vs_mh = "m_vs_mh" in comparison_filter
        want_harmony = any(c in comparison_filter for c in ("m_vs_h", "m_vs_his"))

    pools: List[PoolSpec] = []

    for st in scale_types:
        w = regional_weights(df, st, nmax=20)

        if mode == "all":
            if want_m_vs_mh:
                spec = _build_pool_spec("m_vs_mh", st, None, df, w)
                if spec is not None:
                    pools.append(spec)
            if want_harmony:
                spec = _build_pool_spec("harmony", st, None, df, w)
                if spec is not None:
                    pools.append(spec)

        elif mode == "regions":
            if not want_m_vs_mh:
                continue
            # Harmony has no region-level runs.
            regions = sorted(df.loc[df["ScaleType"] == st, "Region"].unique())
            for reg in regions:
                spec = _build_pool_spec("m_vs_mh", st, reg, df, w)
                if spec is not None:
                    pools.append(spec)

        else:
            raise ValueError(f"mode must be 'all' or 'regions'; got {mode!r}")

    return pools

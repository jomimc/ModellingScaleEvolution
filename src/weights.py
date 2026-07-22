"""Weighted-sampling utilities for empirical scales.

General-purpose weighting machinery used across stages: regional sample
caps, multi-axis weight grids consumed by figure code, scale-ID
exclusion masks for known-pathological scales, and a region-weighted
scale-degree KDE for figure 3.

API surface
-----------
``regional_weights(df, scale_type, nmax=20)``
    Per-scale weight vector aligned with ``df``. Primary entry; used by
    ``aggregate.model_log_lr``.

``get_sample_weights(df, nmax, xcat='Region')``
    Lower-level primitive. Returns ``min(count, nmax) / count`` over
    groups in ``xcat`` (default: Region).

``get_weighted_scales(df, nmax, scale_type)``
    Like ``get_sample_weights`` but restricted to one ScaleType (other
    rows get weight 0).

``get_weights_by_region(df)``
    Dict keyed by ``n_ints`` ∈ [2, 25]. Each entry is an array of shape
    ``(n_scale_types, n_nmax, n_scales_at_n_ints)`` with
    ``scale_types = ['', 'Vocal', 'Instrumental', 'Theory']`` and
    ``nmax ∈ range(0, 105, 5)``. Drives the nmax sweep in figures S15
    and S16.

``get_weights_within_regions(df)``
    Dict keyed by ``n_ints``. Each entry has shape
    ``(n_scale_types, n_regions, n_scales_at_n_ints)`` and is a region
    *mask* rather than a region *cap*. Drives fig3e and S26/S28.

``get_weights_by_region_overall(df)``
    Pooled across ``n_ints``: shape
    ``(n_scale_types, n_nmax, n_scales)``. Drives the main-text
    aggregation.

``get_weighted_kde(df, st, n, nmax, xmin, xmax, dx)``
    Smoothed scale-degree probability density for one
    ``(ScaleType, n_ints)`` slice with region-cap weights. Direct
    dependency of fig3a.

``fix_weights(weights)``
    Zero-weight a handful of scales known to corrupt the legacy
    analysis (see *Known exclusions* below). Applied as the final step
    of the three grid-builders above. Idempotent.

Known exclusions
----------------
Three scales are zero-weighted everywhere. The legacy module did this in
both a dict-shape branch and a pooled-array branch; this port resolves
both from a single ScaleID list.

- ``M0025`` ("Bapere horn", Aerophone, DR Congo, n_ints=5). Stored
  values are 4+ octaves of step intervals — implausible without
  assuming they are tonic intervals instead of steps. Dropped rather
  than rescued via that assumption.
- ``M0222`` (n_ints=8, Instrumental). Duplicate of another scale.
- ``M0413`` ("Chinese gong", n_ints=9, Instrumental, EA). I think this
  is a case where the grouping/order of historical gongs was not clear.
  It was left out in an earlier analysis, and I can't fully recall the reason.
  But re-running the full analysis for one extra scale is not worth it.

Note: ``empirical.load._INTS_ERRATA`` still rewrites M0025's Ints under
the tonic-interval assumption. Since M0025 is zero-weighted everywhere
``fix_weights`` is applied, the errata is effectively dead code for
weighted outputs but still mutates the dataframe — flag for cleanup.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde


# ---------------------------------------------------------------------------
# Scale-ID exclusion list
# ---------------------------------------------------------------------------
#
# Single canonical list of scales to zero-weight, shared by both the
# dict-shaped and pooled-array grid builders. See module docstring for
# rationale on each.
_EXCLUDED_SCALE_IDS: tuple[str, ...] = ("M0025", "M0222", "M0413")


# ---------------------------------------------------------------------------
# Primitive weights
# ---------------------------------------------------------------------------

def get_sample_weights(
    df: pd.DataFrame, nmax: int, xcat: str = "Region",
) -> np.ndarray:
    """Per-scale weight ``min(count, nmax) / count`` over groups in ``xcat``."""
    counts = df[xcat].value_counts().to_dict()
    factor = {k: min(v, nmax) / v for k, v in counts.items()}
    return df[xcat].map(factor).to_numpy(dtype=float)


def get_weighted_scales(
    df: pd.DataFrame, nmax: int, scale_type: str = "",
) -> np.ndarray:
    """Region-cap weights restricted to ``scale_type`` (empty string = all)."""
    weights = np.zeros(len(df), dtype=float)
    if scale_type:
        idx = (df["ScaleType"] == scale_type).to_numpy()
    else:
        idx = np.ones(len(df), dtype=bool)
    if not idx.any():
        return weights
    sub = df.loc[idx]
    weights[idx] = get_sample_weights(sub, nmax)
    return weights


def regional_weights(
    df: pd.DataFrame, scale_type: str, nmax: int = 20,
) -> np.ndarray:
    """Per-scale region-capped weights for one ScaleType.

    Back-compat alias matching the previous ``aggregate.regional_weights``.
    ``scale_type='All'`` → no ScaleType filter (treated as empty string).
    """
    return get_weighted_scales(
        df, nmax, scale_type="" if scale_type == "All" else scale_type,
    )


# ---------------------------------------------------------------------------
# Grid builders
# ---------------------------------------------------------------------------

_SCALE_TYPES_GRID = ("", "Vocal", "Instrumental", "Theory")
_NMAX_RANGE = np.arange(0, 105, 5)
_N_INTS_RANGE = np.arange(2, 26)


def get_weights_by_region(df: pd.DataFrame) -> Dict[int, np.ndarray]:
    """Region-cap weights as a dict keyed by ``n_ints``.

    Each entry has shape
    ``(len(_SCALE_TYPES_GRID), len(_NMAX_RANGE), n_scales_at_n_ints)``.
    Within-n_ints positional indexing.
    """
    out: Dict[int, np.ndarray] = {}
    for ni in _N_INTS_RANGE:
        sub = df.loc[df["n_ints"] == ni]
        rows = []
        for st in _SCALE_TYPES_GRID:
            rows.append([get_weighted_scales(sub, nm, st) for nm in _NMAX_RANGE])
        out[int(ni)] = np.array(rows)
    return fix_weights_dict(out, df)


def get_weights_within_regions(df: pd.DataFrame) -> Dict[int, np.ndarray]:
    """Per-region mask (1.0 inside region else 0.0), grouped by ``n_ints``.

    Each entry has shape
    ``(len(_SCALE_TYPES_GRID), n_regions, n_scales_at_n_ints)``.
    Regions are taken in sorted order.
    """
    regions = np.array(sorted(df["Region"].unique()))
    out: Dict[int, np.ndarray] = {}
    for ni in _N_INTS_RANGE:
        sub = df.loc[df["n_ints"] == ni]
        rows = []
        for st in _SCALE_TYPES_GRID:
            if st:
                rows.append([
                    ((sub["ScaleType"] == st) & (sub["Region"] == r))
                    .to_numpy(dtype=float)
                    for r in regions
                ])
            else:
                rows.append([
                    (sub["Region"] == r).to_numpy(dtype=float)
                    for r in regions
                ])
        out[int(ni)] = np.array(rows)
    return fix_weights_dict(out, df)


def get_weights_by_region_overall(df: pd.DataFrame) -> np.ndarray:
    """Region-cap weights pooled across ``n_ints``.

    Shape: ``(len(_SCALE_TYPES_GRID), len(_NMAX_RANGE), len(df))``.
    """
    rows = []
    for st in _SCALE_TYPES_GRID:
        rows.append([get_weighted_scales(df, nm, st) for nm in _NMAX_RANGE])
    weights = np.array(rows)
    return fix_weights_pooled(weights, df)


# ---------------------------------------------------------------------------
# Exclusion helpers
# ---------------------------------------------------------------------------

def fix_weights_dict(
    weights: Dict[int, np.ndarray], df: pd.DataFrame,
) -> Dict[int, np.ndarray]:
    """Zero out excluded ScaleIDs in a dict-of-weights grid (keyed by n_ints)."""
    excluded = df.loc[df["ScaleID"].isin(_EXCLUDED_SCALE_IDS)]
    for ni in excluded["n_ints"].unique():
        ni_int = int(ni)
        if ni_int not in weights:
            continue
        sub = df.loc[df["n_ints"] == ni_int].reset_index(drop=True)
        positions = sub.index[sub["ScaleID"].isin(_EXCLUDED_SCALE_IDS)].to_numpy()
        if positions.size:
            weights[ni_int][:, :, positions] = 0.0
    return weights


def fix_weights_pooled(weights: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    """Zero out excluded ScaleIDs in a pooled (global-index) weight grid."""
    df_reset = df.reset_index(drop=True)
    positions = df_reset.index[df_reset["ScaleID"].isin(_EXCLUDED_SCALE_IDS)].to_numpy()
    if positions.size:
        weights[:, :, positions] = 0.0
    return weights


def fix_weights(weights, df: pd.DataFrame):
    """Dispatch on shape to apply the right exclusion set.

    The dict branch and the pooled-array branch address the *same* three
    excluded scales via different input shapes (keyed by n_ints vs by
    global row index).
    """
    if isinstance(weights, dict):
        return fix_weights_dict(weights, df)
    return fix_weights_pooled(weights, df)


# ---------------------------------------------------------------------------
# Scale-degree KDE
# ---------------------------------------------------------------------------

def get_weighted_kde(
    df: pd.DataFrame,
    st: str = "Vocal",
    n: int = 2,
    nmax: int = 25,
    xmin: int = 50,
    xmax: int = 1250,
    dx: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Smoothed scale-degree probability density for one ``(ScaleType, n_ints)`` slice.

    Returns ``(X, density)`` where ``X = np.arange(xmin, xmax + dx, dx)``.
    Direct port of the *second* ``get_weighted_kde`` definition in legacy
    ``weighted_sampling.py`` (line 141); the earlier definition at line 41
    was shadowed at import time and is unused by the active figure code.
    """
    sub = df.loc[(df["ScaleType"] == st) & (df["n_ints"] == n)]
    if len(sub) == 0:
        return np.arange(xmin, xmax + dx, dx), np.zeros(0)
    scales = np.array([np.cumsum(x) for x in sub["Ints"]])
    weights = np.tile(get_sample_weights(sub, nmax)[:, None], (1, n))
    X = np.arange(xmin, xmax + dx, dx)
    return X, gaussian_kde(scales.ravel(), bw_method=0.05, weights=weights.ravel())(X)

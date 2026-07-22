"""Scale-complexity fitness functions.

These do **not** fit the interval-table mold (they need the whole set of
intervals, not a per-interval lookup), so they register as `scale_fn`
kernels.  Each takes `(scale_intervals, **params) -> float`.

Models:
  - `template_complexity`     (C_CI) — error of best-fit integer-ratio template
  - `number_unique_intervals` (C_NI) — count of distinct interval clusters

Ported from `ModellingScaleEvolution/Src/cost_functions.py`.
"""
from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from .base import register_kernel


# Reference constants from the cleaned fitness_functions.py
TEMP_MIN = 90.0
TEMP_MAX = 300.0
N_TRIALS = 200
TEMP_LOW_MARGIN = 0.50


@register_kernel("template_complexity", kind="scale")
def template_complexity(
    intervals: np.ndarray, M: float = 1.0, RA: str = "rel"
) -> float:
    """Best-fit deviation from an integer-multiple-of-base-step template.

    `intervals`: 1-D array of interval sizes (cents) — typically all
    pairwise scale intervals.  Sweeps over `N_TRIALS` candidate base steps
    in a sensible range and returns the minimum mean deviation^M.
    """
    intervals = np.asarray(intervals).ravel()
    mi = max(TEMP_MIN, TEMP_LOW_MARGIN * float(intervals.min()))
    ma = TEMP_MAX
    base = np.linspace(mi, ma, N_TRIALS).reshape(-1, 1)
    ratio = intervals.reshape(1, -1) / base
    if RA == "rel":
        err = np.abs(np.round(ratio) - ratio)
    elif RA == "abs":
        err = np.abs(np.round(ratio) * base - intervals.reshape(1, -1)) / 100
    else:
        raise ValueError(f"RA must be 'rel' or 'abs', got {RA!r}")
    return float(np.mean(err ** M, axis=1).min())


@register_kernel("number_unique_intervals", kind="scale")
def number_unique_intervals(intervals: np.ndarray, W: float = 10.0) -> float:
    """Smallest cluster count whose max within-cluster std is below `W`.

    Uses Ward's method on the 1-D interval array.  Returns a float so the
    likelihood machinery (which exponentiates fitnesses) treats it like the
    other fitness functions.
    """
    intervals = np.asarray(intervals).ravel()
    if intervals.size <= 1:
        return float(intervals.size)

    li = linkage(intervals.reshape(-1, 1), method="ward", metric="euclidean")
    thresholds = list(li[:, 2][::-1]) + [0.0]
    max_var = []
    for thr in thresholds:
        clust = fcluster(li, thr, criterion="distance")
        max_var.append(max(np.std(intervals[clust == c]) for c in np.unique(clust)))
    max_var = np.array(max_var)
    where = np.where(max_var < W)[0]
    if where.size == 0:
        return float(len(thresholds))
    return float(where[0] + 1)

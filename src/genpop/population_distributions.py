"""Derive figure observables from cached annealed-SMC populations (stage 6).

One pooled population of scales (`population_cache.pool_population`, shape
``(M, n_ints)`` int16) yields all three prediction-figure observables, so the
step / scale-degree / interval distributions a figure shows are guaranteed
mutually consistent (same scales, one sampler) — replacing the three separate
per-observable density caches.

Observables
-----------
* **steps**           — every step of every scale (flatten).
* **scale degrees**   — the interior cumulative positions ``cumsum(S)[:, :-1]``
  (the final position equals the range R and is dropped).
* **scale intervals** — the I_A pushforward: all pairwise intervals via
  `fitness_functions.get_all_ints` (``circular`` excludes the octave for octave
  scales; ``first`` for non-octave) — matches how the empirical interval
  distribution is built.

Mixing over n_ints
------------------
A figure shows one distribution per (fitness, hyp, ScaleType), mixed across n_ints.
This module is **weighting-agnostic**: the caller passes ``n_weights`` (the
per-n mixture weights it already computes — region_scale for steps,
region-only for degrees; see the fit-fig modules), so the mixing here matches
the empirical aggregation exactly and genpop never depends on the figure code.
n_ints<2 cells contribute no steps/degrees/intervals and are dropped (their
weight is renormalised away), matching the step/degree LLR which is undefined
for n<2.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from fitness_functions import FitnessModel, get_all_ints

from cache import stage_dir
# NB: imports from .population_cache are done lazily inside functions to avoid
# an import cycle (population_cache imports `histogram_population` from here).


# Default integer-cent grids per observable (inclusive bounds).  Steps live on
# the [1, 899] grid the step LLR uses; degrees / intervals on the wider cache
# grid.  Callers may override (e.g. Theory degrees only reach ~1250).
GRID_BOUNDS: Dict[str, Tuple[int, int]] = {
    "steps": (1, 899),
    "degrees": (1, 1950),
    "intervals": (1, 2400),
}


# ---------------------------------------------------------------------------
# Observable extractors (pure; operate on one (M, n_ints) int population)
# ---------------------------------------------------------------------------

def steps_from_population(ints: np.ndarray) -> np.ndarray:
    """Every step of every scale, flattened to 1-D int64."""
    a = np.asarray(ints)
    if a.ndim != 2 or a.shape[0] == 0:
        return np.empty(0, dtype=np.int64)
    return a.astype(np.int64).ravel()


def scale_degrees_from_population(ints: np.ndarray) -> np.ndarray:
    """Interior scale degrees ``cumsum(S)[:, :-1]`` flattened to 1-D int64.

    The last cumulative position equals the range R (constant per scale) and
    is dropped — it is not a degree.  Scales with <2 steps contribute nothing.
    """
    a = np.asarray(ints)
    if a.ndim != 2 or a.shape[1] < 2 or a.shape[0] == 0:
        return np.empty(0, dtype=np.int64)
    return np.cumsum(a.astype(np.int64), axis=1)[:, :-1].ravel()


def scale_intervals_from_population(ints: np.ndarray, alg: str) -> np.ndarray:
    """All pairwise intervals (I_A pushforward) flattened to 1-D int64.

    ``alg`` is the model's `interval_alg` (``circular`` for octave scales —
    which excludes the octave itself — or ``first`` for non-octave).  NaNs
    (out-of-range placeholders from `get_all_ints`) are dropped.
    """
    a = np.asarray(ints)
    if a.ndim != 2 or a.shape[1] < 2 or a.shape[0] == 0:
        return np.empty(0, dtype=np.int64)
    allints = get_all_ints(a.astype(float), alg).ravel()
    allints = allints[np.isfinite(allints)]
    return np.rint(allints).astype(np.int64)


_EXTRACTORS: Dict[str, Callable] = {
    "steps": steps_from_population,
    "degrees": scale_degrees_from_population,
    "intervals": scale_intervals_from_population,  # needs alg (handled below)
}

OBSERVABLES = ("steps", "degrees", "intervals")


def histogram_population(
    ints: np.ndarray, alg: str, bins: Optional[Dict[str, Tuple[int, int]]] = None,
) -> Dict[str, np.ndarray]:
    """Integer-cent count histograms of one population for all 3 observables.

    Returns ``{observable: int64 counts}`` on each observable's ``GRID_BOUNDS``
    grid.  This is the reduction that lets the default cache store ~1-2 MB of
    *distributions* per cell instead of the full int16 populations (the memory
    fix): counts are additive, so pooling batches is summing histograms.
    """
    if bins is None:
        bins = GRID_BOUNDS
    out: Dict[str, np.ndarray] = {}
    for obs in OBSERVABLES:
        lo, hi = bins[obs]
        if obs == "intervals":
            vals = scale_intervals_from_population(ints, alg)
        else:
            vals = _EXTRACTORS[obs](ints)
        h, _ = np.histogram(vals, bins=np.arange(lo, hi + 2))
        out[obs] = h.astype(np.int64)
    return out


def pmf_on_grid(values: np.ndarray, lo: int, hi: int) -> Tuple[np.ndarray, np.ndarray]:
    """Normalised histogram of integer-cent ``values`` on ``[lo, hi]``.

    Returns ``(grid, pmf)`` with ``grid = arange(lo, hi+1)``.  Values outside
    ``[lo, hi]`` are ignored (out of the figure window); an all-empty input
    yields an all-zero pmf.
    """
    grid = np.arange(lo, hi + 1)
    h, _ = np.histogram(values, bins=np.arange(lo, hi + 2))
    s = h.sum()
    return grid, (h / s if s > 0 else h.astype(float))


# ---------------------------------------------------------------------------
# Mixed model PMF (the figure layer's entry point)
# ---------------------------------------------------------------------------

def mixed_model_pmf(
    *,
    observable: str,
    model: FitnessModel,
    params: dict,
    n_weights: Dict[int, float],
    beta_index: int,
    cache_root: Optional[Path] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], List[int]]:
    """Per-n distributions mixed over n_ints with ``n_weights`` → one figure PMF.

    Reads the precomputed per-cell distribution cache (``dist.npz`` written by
    `build_population_cache`): for every ``n_ints`` with positive weight, takes
    the ``observable``'s count histogram at ``beta_index`` (one best-fit β per
    (fitness, hyp, ScaleType)), normalises it to a PMF, and accumulates
    ``W_n · pmf_n``.  Cells with no distribution at that β (never generated or
    all chains early-stopped below it) are dropped and their weight
    renormalised away.

    Returns ``(grid, pmf, dropped_n)`` on the observable's ``GRID_BOUNDS`` grid;
    ``pmf`` is ``None`` if every cell was missing.
    """
    from .population_cache import _cell_dir, read_dist_counts

    if observable not in OBSERVABLES:
        raise ValueError(f"unknown observable {observable!r}; expected {OBSERVABLES}")
    lo, hi = GRID_BOUNDS[observable]
    grid = np.arange(lo, hi + 1)
    accum = np.zeros(grid.size, dtype=float)
    kept_w = 0.0
    dropped: List[int] = []
    root = Path(cache_root) if cache_root is not None else stage_dir("genpop_pop")

    for n, W in n_weights.items():
        if W <= 0:
            continue
        cell = _cell_dir(root, model, params, int(n))
        counts = read_dist_counts(cell, observable, int(beta_index))
        if counts is None or counts.sum() <= 0:
            dropped.append(int(n))
            continue
        pmf = counts.astype(float) / counts.sum()
        accum += float(W) * pmf
        kept_w += float(W)

    if kept_w <= 0:
        return grid, None, dropped
    return grid, accum / accum.sum(), dropped

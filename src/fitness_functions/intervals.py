"""Helpers for turning a scale (step-interval array) into the set of
intervals consumed by the fitness-function aggregator.

Ported from `ModellingScaleEvolution/Src/cost_functions.py::get_all_ints`.
"""
from __future__ import annotations

import numpy as np


def get_all_ints(ints: np.ndarray, alg: str = "circular") -> np.ndarray:
    """Build the interval set used by harmonicity / interference scoring.

    Input `ints` is a scale represented as step intervals (1-D for a single
    scale, 2-D `(n_scales, n_steps)` for a batch).  Two algorithms:

    - `circular`: all `N*(N-1)` pairwise intervals (excluding the octave),
      i.e. cumulative sums of every cyclic rotation truncated by one.
      Used by Theory (octave) scales.
    - `first`:    all `N*(N+1)/2` intervals starting from the first note,
      i.e. cumulative sums of every suffix.  Used by Vocal / Instrumental.
    """
    if ints.ndim == 1:
        if alg == "circular":
            return np.concatenate(
                [np.cumsum(np.roll(ints, i)[:-1]) for i in range(ints.size)]
            )
        if alg == "first":
            return np.concatenate([np.cumsum(ints[i:]) for i in range(len(ints))])

    if ints.ndim == 2:
        if alg == "circular":
            return np.concatenate(
                [
                    np.cumsum(np.roll(ints, i, axis=1)[:, :-1], axis=1)
                    for i in range(ints.shape[1])
                ],
                axis=1,
            )
        if alg == "first":
            return np.concatenate(
                [np.cumsum(ints[:, i:], axis=1) for i in range(ints.shape[1])],
                axis=1,
            )

    raise ValueError(f"unsupported alg={alg!r} for ndim={ints.ndim}")


def lookup_table(table: np.ndarray, ints: np.ndarray, imax: int) -> np.ndarray:
    """Look up per-interval scores from a precomputed table.

    `table` is shape `(imax,)`.  `ints` is an integer-cent interval array
    (any shape).  Intervals at or above `imax` get NaN and are ignored by
    `np.nanmean` / `np.nansum` aggregators.
    """
    out_of_range = ints >= imax
    safe = np.where(out_of_range, 0, ints).astype(int)
    scores = table[safe].astype(float)
    scores[out_of_range] = np.nan
    return scores

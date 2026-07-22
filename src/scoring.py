"""Fitness-evaluation helpers shared by `normalization` and `empirical`.

Given an interval-table model (with a precomputed `(*param_shape, imax)`
table) and a batch of scales, compute one fitness per (param-combo, scale).

For scale-direct models, evaluate the kernel on each scale and broadcast.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from fitness_functions import FitnessModel, get_all_ints, lookup_table


def fitness_from_table(
    table: np.ndarray,
    scales: np.ndarray,
    *,
    aggregator: str = "mean",
    interval_alg: str = "circular",
    imax: Optional[int] = None,
    fitness_sign: float = +1.0,
) -> np.ndarray:
    """Compute fitnesses for each (param-combo, scale).

    `table` has shape `(*param_shape, imax)`.
    `scales` has shape `(n_scales, n_ints)` (integer cents).
    Returns an array of shape `(*param_shape, n_scales)`.

    `fitness_sign=+1` keeps a "harmonicity" score as fitness (higher = better).
    Higher harmonicity -> higher fitness; the pipeline exponentiates
    `+β fitness`, i.e. `exp(+β harmonicity)` in the harmony case.
    """
    if imax is None:
        imax = table.shape[-1]

    all_ints = get_all_ints(scales, interval_alg).astype(int)
    # Mask out-of-range
    out_of_range = all_ints >= imax
    safe = np.where(out_of_range, 0, all_ints)
    # Look up scores: shape (n_scales, K) -> table[..., safe] gives (*param_shape, n_scales, K)
    scores = table[..., safe]
    if out_of_range.any():
        scores = np.where(out_of_range, np.nan, scores)

    if aggregator == "mean":
        per_scale = np.nanmean(scores, axis=-1)
    elif aggregator == "sum":
        per_scale = np.nansum(scores, axis=-1)
    else:
        raise ValueError(f"unknown aggregator {aggregator!r}")

    return fitness_sign * per_scale


def fitness_from_scale_fn(
    model: FitnessModel, scales: np.ndarray, interval_alg: str = "circular",
) -> np.ndarray:
    """Compute fitnesses for scale-direct models (e.g. C_NI, C_CI).

    Returns an array of shape `(*param_shape, n_scales)`.  The raw scale_fn
    returns a cost-like penalty (lower = simpler / more parsimonious), so we
    negate it to a fitness (higher = better) for the `exp(+β fitness)` pipeline.
    """
    if model.scale_fn is None:
        raise ValueError(f"model {model.name!r} has no scale_fn")

    n_scales = scales.shape[0]
    combos = list(model.param_combos())
    out = np.empty((len(combos), n_scales))
    for c_idx, params in enumerate(combos):
        for s_idx in range(n_scales):
            ints = scales[s_idx]
            all_ints = get_all_ints(ints, interval_alg)
            out[c_idx, s_idx] = model.scale_fn(all_ints, **params)
    return -out.reshape(*model.param_shape, n_scales)

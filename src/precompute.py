"""Build per-interval fitness tables (one per fitness function).

A fitness table is the fitness-kernel evaluated on the integer-cent grid
``np.arange(imax)``: shape ``(p1, p2, ..., imax)`` where ``p_i`` are
the kernel's parameter-grid sizes.  Downstream code (per-scale fitness,
Z' MC) indexes into the table by interval value and reduces over each
scale's intervals — much faster than re-evaluating the kernel for
every scale.

Two things to know:

1. **Tables depend on fitness function only.**  Two hypotheses sharing the
   same fitness function (e.g. MH_default and H_only_Vocal both use H_HP)
   look up the same table.  Octave vs non-octave is a downstream
   distinction — which intervals are summed when scoring a scale —
   not a property of the table itself.  ``cmd_precompute`` (in
   ``pipeline.py``) iterates one table per fitness.

2. **Scale-direct fitness functions return None.**  ``C_NI`` and ``C_CI``
   need the whole scale at once (no per-interval kernel), so they
   don't precompute.  Z' / per-scale evidence call ``fitness_from_scale_fn``
   directly when they see ``model.interval_kernel is None``.

Per-row normalisation (``_normalize_per_row``) rescales each
parameter-row to ``min=0, std=1`` along the interval axis.  Without it
β has incomparable physical meaning across fitness functions because the
raw kernel scales differ wildly.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from cache import load_or_compute
from config import IMAX, load_defaults
from fitness_functions import FitnessModel, MODEL_REGISTRY
from log import progress, stage


def _normalize_per_row(arr: np.ndarray) -> np.ndarray:
    """Rescale every kernel-parameter row to min=0, std=1 along the interval axis.

    Mirrors `normalize_models` in `MinimalFigs/Src/cost_functions.py`.
    Without this, β grids are not comparable across kernels: raw kernels
    have wildly different scales, so a single β has different physical
    meaning per (fitness, params).
    """
    rmin = arr.min(axis=-1, keepdims=True)
    rstd = arr.std(axis=-1, keepdims=True)
    safe = np.where(rstd > 0, rstd, 1.0)
    return (arr - rmin) / safe


def _build_table_inner(model: FitnessModel, imax: int) -> np.ndarray:
    kernel = MODEL_REGISTRY[model.fn]["interval_kernel"]
    combos = list(model.param_combos())
    label = model.fitness_name or model.name

    rows = [
        kernel(imax, **p)
        for p in progress(combos, label=f"{label} kernels",
                          every=max(1, len(combos) // 20))
    ]

    arr = np.array(rows, dtype=float).reshape(*model.param_shape, imax)
    return _normalize_per_row(arr)


def build_table(
    model: FitnessModel,
    *,
    redo: bool = False,
    imax: int = IMAX,
    jobs: int = 1,  # kept for CLI compatibility; kernels now vectorize internally
    dtype: Optional[str] = None,
) -> Optional[np.ndarray]:
    """Build (and cache) the fitness table for one model."""
    if dtype is None:
        dtype = load_defaults().cache_dtype

    if model.interval_kernel is None:
        return None

    fitness_label = model.fitness_name or model.name
    key = f"{fitness_label}"

    with stage(f"precompute[{fitness_label}]"):
        return load_or_compute(
            "precompute", key,
            lambda: _build_table_inner(model, imax),
            redo=redo, dtype=dtype, ext="npy",
        )

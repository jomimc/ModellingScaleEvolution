"""Stage 3: fitness (and hence log-likelihood) for each empirical scale.

We cache the **fitness** (not the likelihood) per (model, scale) — the β
sweep is cheap to recompute downstream and storing log-likelihoods would
be n_β times larger.

Output cache shape per model:
  fitnesses:           (n_emp_scales, *param_shape)
  scale_meta:      (n_emp_scales,) dict-array with ScaleID / ScaleType / Region / n_ints
                   (saved as a separate pickle alongside the fitness npy).
"""
from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from cache import load_or_compute
from config import IMAX, load_defaults
from fitness_functions import FitnessModel
from scales import load_all_scales
from log import progress, stage
from precompute import build_table
from scoring import fitness_from_scale_fn, fitness_from_table


def _fitness_for_one_scale(model: FitnessModel, table: np.ndarray | None,
                        ints: np.ndarray, interval_alg: str) -> np.ndarray:
    ints = np.asarray(ints).reshape(1, -1)
    if table is not None:
        c = fitness_from_table(
            table, ints,
            aggregator=(model.aggregator if model.aggregator != "identity" else "mean"),
            interval_alg=interval_alg,
        )
        # c shape: (*param_shape, 1) -> drop the n_scales axis
        return c[..., 0]
    # scale-direct
    c = fitness_from_scale_fn(model, ints, interval_alg=interval_alg)
    return c[..., 0]


def empirical_fitness(
    model: FitnessModel,
    *,
    redo: bool = False,
    jobs: int = 1,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Return `(fitnesses, scale_meta)` for one model across all empirical scales.

    `fitnesses` shape: `(n_emp_scales, *param_shape)`.
    `scale_meta` is a DataFrame with ScaleID / ScaleType / Region / n_ints,
    indexed in the same order as the rows of `fitnesses`.
    """
    defaults = load_defaults()
    df = load_all_scales()
    table = build_table(model, redo=False, jobs=jobs)
    if table is not None:
        table = table.astype(float)

    interval_alg = model.interval_alg

    def _run() -> np.ndarray:
        out = np.empty((len(df), *model.param_shape), dtype=float)
        for i, ints in enumerate(progress(df["Ints"].values,
                                          label=f"emp[{model.name}]",
                                          every=max(1, len(df) // 20))):
            out[i] = _fitness_for_one_scale(model, table, np.asarray(ints), interval_alg)
        return out

    key = f"{model.name}"
    with stage(f"score[{model.name}]"):
        fitnesses = load_or_compute(
            "score", key, _run,
            redo=redo, dtype=defaults.cache_dtype, ext="npy",
        )

    meta = df[["ScaleID", "ScaleType", "Region", "n_ints"]].copy().reset_index(drop=True)
    return fitnesses, meta

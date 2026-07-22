"""Stage 4: weighted log-likelihood-ratio per (β, params, n_ints) for each model.

MIGRATION (post-restructure archive sweep):
    This module is part of the legacy Flow-A LR pipeline. The
    equivalent in the rewrite is ``src/compare/flow_a.py``:

        legacy                                  new
        ──────                                  ───
        aggregate.model_log_lr(model)       →   compare.flow_a.compare_flow_a(cost_name)
        (returns {st: (n_β, *params)})      →   result["by_scale_type"][st]["weighted_mean_log_lr"]

    Only consumer left is ``src/optimize.py`` (the BYO-cost entry
    point); when that retires or rewires to ``compare/``, archive
    this file to ``src/old_modules/``.
"""

The pipeline computes:

    log P_M(scale | β, params)  =  -β · cost_emp(scale, params)  -  logZ(β, params, n_ints[scale])
    log_LR(scale)               =  log P_M(scale)  -  log P_baseline(scale)

For the baseline we use the **uniform** scale prior (`exp(-β·0)/Z_uniform`),
i.e. the baseline log-likelihood of a scale is `-logZ(β=0, n_ints)`.
Because `logZ(β=0, ·) = log(mean(exp(0))) = 0`, the baseline reduces to 0
and `log_LR == log P_M`.  This matches the convention of the cleaned
reference pipeline.

The Monte-Carlo SE on `log Z'` is treated as a convergence diagnostic at
the normalize stage — see `normalization.estimate_Z`.  Once the normalize
warning is silent (i.e. log Z' is sufficiently precise across the (β,
params) grid), the aggregate log-LR can be quoted without uncertainty.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from cache import load_or_compute
from config import load_defaults
from cost_functions import CostModel
from per_scale_costs import empirical_costs
from scales import load_all_scales
from log import info, stage
from weights import regional_weights
from z_source import load_log_z


SCALE_TYPES = ("All", "Vocal", "Instrumental", "Theory")


__all__ = ["model_log_lr", "regional_weights"]


# --- Weighted log-LR -------------------------------------------------------

def model_log_lr(
    model: CostModel,
    *,
    sampler: str | None = None,
    n_ints_list: List[int] | None = None,
    nrep: int | None = None,         # accepted for back-compat; unused
    n_scales: int | None = None,     # accepted for back-compat; unused
    n_batches: int | None = None,    # accepted for back-compat; unused
    redo: bool = False,
    jobs: int = 1,
    nmax: int = 20,
    z_source: str = "legacy",
) -> Dict[str, np.ndarray]:
    """Compute weighted mean log-LR per (β, params) for each ScaleType.

    Returns `{scale_type: array}` where `array.shape == (n_β, *param_shape)`.
    Scales whose `n_ints` lies outside `n_ints_list` are dropped.

    log Z is loaded via `z_source.load_log_z`; the default `'legacy'`
    reads the HPC-shipped cache under `MinimalFigs/Precompute/CostFn/
    AverageLikeNorm_Model/`.  The Python MC cache under `_cache/Z/` is
    not used unless `z_source='python'` is passed.

    The cache is now read-fast: if `_cache/aggregate/{model.name}__
    {param_hash}.pkl` exists and `redo=False`, it is loaded verbatim and
    no computation runs.
    """
    defaults = load_defaults()
    n_ints_list = n_ints_list if n_ints_list is not None else defaults.n_ints
    key = f"{model.name}__{model.param_hash}"
    if nrep is not None or n_scales is not None or n_batches is not None:
        info(
            "model_log_lr: nrep/n_scales/n_batches are ignored "
            "(log Z is loaded via z_source, not recomputed)."
        )

    def _compute() -> Dict[str, np.ndarray]:
        df = load_all_scales()
        costs, meta = empirical_costs(model, redo=False, jobs=jobs)
        beta_grid = defaults.beta_grid()

        logZ_by_n: Dict[int, np.ndarray] = {
            n: load_log_z(model, n, source=z_source) for n in n_ints_list
        }

        in_range = meta["n_ints"].isin(n_ints_list).values
        if not in_range.any():
            raise RuntimeError(
                "no empirical scales fall within configured n_ints range"
            )

        out: Dict[str, np.ndarray] = {}
        with stage(f"aggregate[{model.name}]"):
            for st in SCALE_TYPES:
                if (
                    model.target_scale_type is not None
                    and st != model.target_scale_type
                ):
                    out[st] = np.full(
                        (len(beta_grid), *model.param_shape), np.nan,
                    )
                    continue
                w = regional_weights(df, st, nmax=nmax) * in_range
                if w.sum() == 0:
                    out[st] = np.full(
                        (len(beta_grid), *model.param_shape), np.nan,
                    )
                    continue
                w = w / w.sum()

                acc = np.zeros(
                    (len(beta_grid), *model.param_shape), dtype=float,
                )
                for i, n_i in enumerate(meta["n_ints"].values):
                    if w[i] == 0:
                        continue
                    cost_i = costs[i]
                    if np.isnan(cost_i).any():
                        continue
                    beta_shaped = beta_grid.reshape(
                        (-1,) + (1,) * cost_i.ndim,
                    )
                    log_p = -beta_shaped * cost_i - logZ_by_n[n_i]
                    acc += w[i] * log_p

                out[st] = acc
        info(f"saved aggregate {key} with {len(out)} ScaleType slices")
        return out

    return load_or_compute(
        "aggregate", key, _compute, redo=redo, ext="pkl",
    )

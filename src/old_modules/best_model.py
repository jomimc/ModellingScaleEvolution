"""Stage 5: pick the best (β, params) per model.

MIGRATION (post-restructure archive sweep):
    Legacy. The rewrite collapses "best (β, params)" into
    ``src/compare/_aggregate.py::aggregate_by_scale_type``:

        legacy                                          new
        ──────                                          ───
        best_model.best_for_model(...)              →   result["by_scale_type"][st]["best"]
        best_model.per_scale_log_lr_at_best(...)    →   result["log_lr_per_scale"]
                                                         [:, beta_idx, *param_idx]

    Only consumer left is ``src/optimize.py``; archive once that
    rewires or retires.
"""

Given the weighted log-LR arrays from `aggregate.model_log_lr`, this
module finds the maximum and reports the parameter combination that
achieved it for each ScaleType.

Two outputs:

* `best_for_model` — small JSON, just the argmax indices per ScaleType.
* `per_scale_log_lr_at_best` — per-empirical-scale log-LR at the (β,
  params) returned by `best_for_model`.  Feeds fig4 panel B (the LLR
  bar / per-scale boxen) and the regional drill-downs in panel D.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from cache import load_or_compute
from config import load_defaults
from cost_functions import CostModel
from per_scale_costs import empirical_costs
from scales import load_all_scales
from log import info, stage
from weights import regional_weights
from z_source import load_log_z


def _argmax_unravel(arr: np.ndarray) -> tuple[int, ...]:
    if np.all(np.isnan(arr)):
        return tuple([-1] * arr.ndim)
    flat = np.nanargmax(arr)
    return tuple(int(x) for x in np.unravel_index(flat, arr.shape))


def best_for_model(
    model: CostModel, log_lr_by_st: Dict[str, np.ndarray], *, redo: bool = False,
) -> Dict[str, dict]:
    """For each ScaleType, return `{best_log_lr, beta_idx, beta, param_idx, params}`.

    `log_lr_by_st[st].shape == (n_β, *model.param_shape)`.
    """
    defaults = load_defaults()
    beta_grid = defaults.beta_grid()
    param_keys = model.param_names
    param_values = list(model.params.values())

    out: Dict[str, dict] = {}
    with stage(f"best[{model.name}]"):
        for st, arr in log_lr_by_st.items():
            best = _argmax_unravel(arr)
            if best[0] < 0:
                out[st] = {"best_log_lr": None, "reason": "all-nan"}
                continue
            beta_idx = best[0]
            param_idx = best[1:]
            params = {
                name: param_values[i][param_idx[i]]
                for i, name in enumerate(param_keys)
            }
            out[st] = {
                "best_log_lr": float(arr[best]),
                "beta_idx": beta_idx,
                "beta": float(beta_grid[beta_idx]),
                "param_idx": list(param_idx),
                "params": params,
            }
            info(f"  {st:>13s}  log-LR={out[st]['best_log_lr']:.4f}  β={out[st]['beta']:.3g}  {params}")

    load_or_compute(
        "best", model.name, lambda: out, redo=True, ext="json",
    )
    return out


def per_scale_log_lr_at_best(
    model: CostModel,
    *,
    sampler: str | None = None,
    n_ints_list: List[int] | None = None,
    nmax: int = 20,
    redo: bool = False,
    jobs: int = 1,
    z_source: str = "legacy",
) -> Dict[str, dict]:
    """Per-empirical-scale log-LR at the best (β, params) for each ScaleType.

    For each `ScaleType` `st` we:

      1. Look up the best `(β, params)` via `best_for_model` — i.e. the
         argmax of the weighted-mean log-LR returned by
         `aggregate.model_log_lr` (which uses `regional_weights(df, st,
         nmax)` for the mean).
      2. For every empirical scale `i`, evaluate
         ``log_LR_i = -β · cost_i(params) − log Z(β, params, n_ints_i)``
         using the cached `empirical_costs` and `estimate_Z` arrays.

    Returns ``{st: {
        'log_lr':      np.ndarray (n_scales,)  — full array, with NaN
                                                 outside `n_ints_list` or
                                                 where the cost lookup is
                                                 out-of-range.
        'weight':      np.ndarray (n_scales,)  — `regional_weights(df, st)`.
        'beta_idx':    int
        'beta':        float
        'param_idx':   List[int]
        'params':      dict (param_name -> value)
        'best_log_lr': float                   — weighted mean (matches
                                                 best_for_model output).
    }}``.

    The full result is pickled to `_cache/best/{model.name}__per_scale.pkl`.
    """
    from aggregate import model_log_lr  # local import: avoid circular dep

    defaults = load_defaults()
    n_ints_list = (
        n_ints_list if n_ints_list is not None else list(defaults.n_ints)
    )

    key = f"{model.name}__per_scale"

    def _compute() -> Dict[str, dict]:
        df = load_all_scales()
        costs, meta = empirical_costs(model, redo=False, jobs=jobs)
        beta_grid = defaults.beta_grid()

        logZ_by_n: Dict[int, np.ndarray] = {
            n: load_log_z(model, n, source=z_source) for n in n_ints_list
        }

        log_lr_by_st = model_log_lr(
            model, n_ints_list=n_ints_list,
            nmax=nmax, redo=False, jobs=jobs, z_source=z_source,
        )
        best = best_for_model(model, log_lr_by_st)

        in_range = meta["n_ints"].isin(n_ints_list).to_numpy()
        n_ints_arr = meta["n_ints"].to_numpy()

        out: Dict[str, dict] = {}
        with stage(f"per_scale[{model.name}]"):
            for st, info_dict in best.items():
                if info_dict.get("best_log_lr") is None:
                    out[st] = dict(info_dict)
                    continue
                beta_idx = int(info_dict["beta_idx"])
                param_idx = tuple(int(i) for i in info_dict["param_idx"])
                beta = float(beta_grid[beta_idx])

                cost_at_best = costs[(slice(None),) + param_idx]
                log_lr = np.full(len(df), np.nan, dtype=float)
                for i in range(len(df)):
                    if not in_range[i]:
                        continue
                    ci = cost_at_best[i]
                    if not np.isfinite(ci):
                        continue
                    n_i = int(n_ints_arr[i])
                    if n_i not in logZ_by_n:
                        continue
                    logZ_i = float(logZ_by_n[n_i][(beta_idx,) + param_idx])
                    log_lr[i] = -beta * ci - logZ_i

                weight = regional_weights(df, st, nmax=nmax) * in_range

                out[st] = {
                    "log_lr": log_lr,
                    "weight": weight,
                    "beta_idx": beta_idx,
                    "beta": beta,
                    "param_idx": list(param_idx),
                    "params": info_dict["params"],
                    "best_log_lr": float(info_dict["best_log_lr"]),
                }
                n_eff = int(np.count_nonzero(weight))
                info(
                    f"  {st:>13s}  n_scales(w>0)={n_eff:4d}  "
                    f"β={beta:.3g}  weighted mean log-LR="
                    f"{info_dict['best_log_lr']:.4f}"
                )
        return out

    return load_or_compute(
        "best", key, _compute, redo=redo, ext="pkl",
    )

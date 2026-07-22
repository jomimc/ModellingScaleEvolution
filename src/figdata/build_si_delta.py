"""SI aggregation: δ log P (LLR vs the uniform-simplex null) grouped by
region or by scale size (n_ints), instead of collapsed to a single
ScaleType-level mean.

`compare/_aggregate.py::aggregate_by_scale_type` (and everything built on
top of it, `compare/summary.py`) always collapses the per-scale δ log P
down to a single regionally-weighted mean per ScaleType — it never
returns the per-scale values themselves.  This module reconstructs that
per-scale vector (exactly the same arithmetic `compare/summary` uses:
per_scale_evidence + log V, sliced at the fitness's already-fitted best
(β, params) cell) and re-groups it by region (B1, NS-G) or by n_ints (B2,
S15), instead of throwing the per-scale detail away.

No new modelling: this is pure re-aggregation of cached
`per_scale_evidence` / `compare/summary` output.  Fitness-independent models
(M_only, IS_only) have no β/param grid to slice — their per-scale δ log P
is just evidence + log V, directly.  Fitness-dependent models (H_only, H_IS,
MH_simplex) are sliced at the (β, params) cell `compare/summary` already
picked as the per-ScaleType best fit, so the region/n_ints breakdown
describes the *same* fitted model the headline number quotes.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from scales import load_all_scales
from weights import regional_weights

_FITNESS_DEP_KEY = {
    "H_only":     "H_only_vs_uniform",
    "H_IS":       "H_IS_vs_uniform",
    "MH_simplex": "MH_simplex_vs_uniform",
}
_FITNESS_INDEP_SOURCE = {
    "M_only":  None,          # uses m_only_source as given
    "IS_only": "canonical_is",
}


def _best_cell(fitness: str, model: str, st: str, m_only_source: str) -> Optional[Tuple[int, tuple]]:
    """(beta_idx, param_idx) at compare/summary's cached best fit for one cell.

    Returns None if that (fitness, model, ScaleType) cell has no fit
    (``best_beta_idx < 0``, e.g. no in-scope scales).
    """
    from compare.summary import summary_for_fitness

    res = summary_for_fitness(fitness, m_only_source=m_only_source, z_policy="default", redo=False)
    entry = res["by_scale_type"][st][_FITNESS_DEP_KEY[model]]
    beta_idx = int(entry.get("best_beta_idx", -1))
    if beta_idx < 0:
        return None
    param_idx = tuple(int(i) for i in entry.get("best_param_idx", ()))
    return beta_idx, param_idx


def per_scale_delta_logp(
    model: str, st: str, *, fitness: Optional[str] = None,
    m_only_source: str = "canonical", nmax: int = 20, redo: bool = False,
) -> np.ndarray:
    """(n_emp,) per-scale δ log P vs uniform for ``model``, NaN out of scope.

    ``model`` one of ``M_only``, ``IS_only``, ``H_only``, ``H_IS``,
    ``MH_simplex``.  ``fitness`` is required for the three fitness-dependent
    models (an H/I fitness code, e.g. ``"H_GP"``); the per-scale vector is
    sliced at that fitness's already-fitted best (β, params) cell for
    ``st`` (from `compare/summary`, not re-optimised here).

    The result is a small, fixed-length (n_emp,) vector, so we cache it on
    disk at float32 (stage ``figdata``) keyed by
    (model, fitness, ScaleType, m_only_source, nmax).  This is what lets the
    SI figures regroup the same per-scale δ log P by region / by n_ints /
    across fitnesses without re-running the expensive ``compare/summary`` slice
    (``summary_for_fitness`` + ``_load_merged_evidence``) every time.  The
    cache does not fingerprint upstream state, so re-run figures with
    ``--redo`` after regenerating ``compare``/``summary``; ``redo=True``
    overwrites the vector in place (it never deletes).
    """
    # Validate up front so bad input fails immediately (and never writes a
    # cache file for a nonsense key).
    if model not in _FITNESS_INDEP_SOURCE and model not in _FITNESS_DEP_KEY:
        raise ValueError(f"unknown model {model!r}; expected one of "
                         f"{list(_FITNESS_INDEP_SOURCE) + list(_FITNESS_DEP_KEY)}")
    if model in _FITNESS_DEP_KEY and fitness is None:
        raise ValueError(f"model={model!r} is fitness-dependent; `fitness` is required")

    from cache import load_or_compute

    key = (f"per_scale_delta__{model}__{fitness or 'none'}__{st}"
           f"__{m_only_source}__nmax{nmax}")

    def _compute() -> np.ndarray:
        from compare.summary import _build_log_v_per_scale

        df = load_all_scales()
        log_v = _build_log_v_per_scale(df, nmax=nmax)

        if model in _FITNESS_INDEP_SOURCE:
            from per_scale_evidence.e_m_only import per_scale_evidence_M_only

            source = _FITNESS_INDEP_SOURCE[model] or m_only_source
            e, _ = per_scale_evidence_M_only(source=source, redo=False, nmax=nmax, return_se=True)
            return e.astype(np.float64) + log_v

        from compare.summary import _load_merged_evidence

        cell = _best_cell(fitness, model, st, m_only_source)
        if cell is None:
            return np.full(len(df), np.nan)
        beta_idx, param_idx = cell

        e, _, _, _, _, _ = _load_merged_evidence(
            model, fitness, z_policy="default", jobs=1, nmax=nmax,
        )
        log_v_b = log_v.reshape((-1,) + (1,) * (e.ndim - 1))
        llr = e + log_v_b
        idx = (slice(None), beta_idx) + param_idx
        return llr[idx].astype(np.float64)

    return load_or_compute("figdata", key, _compute, redo=redo, dtype="float32")


def _grouped_mean(
    values: np.ndarray, group: np.ndarray, weight: np.ndarray,
) -> pd.DataFrame:
    """Regionally-weighted mean of ``values`` per distinct ``group`` label.

    ``weight`` is the scope mask x regional weight (as `_aggregate_scalar_lr`
    uses); scales with zero weight or non-finite ``values`` don't
    contribute.  Returns a DataFrame with columns
    ``[group_key, mean_delta_logp, n_eff, weight_sum]``.
    """
    finite = np.isfinite(values) & np.isfinite(weight) & (weight > 0)
    df = pd.DataFrame({"group": group[finite], "value": values[finite], "w": weight[finite]})
    if df.empty:
        return pd.DataFrame(columns=["group", "mean_delta_logp", "n_eff", "weight_sum"])

    def _agg(sub: pd.DataFrame) -> pd.Series:
        w = sub["w"].to_numpy()
        v = sub["value"].to_numpy()
        return pd.Series({
            "mean_delta_logp": float(np.sum(w * v) / np.sum(w)),
            "n_eff": int(len(sub)),
            "weight_sum": float(w.sum()),
        })

    out = df.groupby("group", sort=False).apply(_agg, include_groups=False).reset_index()
    return out


def delta_logp_by_region(
    model: str, st: str, *, fitness: Optional[str] = None,
    m_only_source: str = "canonical", nmax: int = 20, redo: bool = False,
) -> pd.DataFrame:
    """Region-grouped δ log P vs uniform for one (model, ScaleType[, fitness]).

    Uses the same `weights.regional_weights` scope mask `compare/_aggregate`
    uses (so a scale only counts if it's in-scope and finite for ``st``),
    then groups the per-scale δ log P by ``Region`` (unweighted mean within
    each region — the region-level weighting is what's being examined here,
    so it would be circular to reapply the regional cap within a region).

    Returns columns ``[Region, mean_delta_logp, n_eff, weight_sum]``.
    """
    df = load_all_scales()
    values = per_scale_delta_logp(model, st, fitness=fitness, m_only_source=m_only_source,
                                  nmax=nmax, redo=redo)
    w = regional_weights(df, st, nmax=nmax)
    # Region-level breakdown: only the in/out-of-scope mask matters here
    # (not the within-region regional cap, which would suppress exactly
    # the per-region variation this figure is trying to show) — so binarise
    # the weight to a scope mask.
    scope = (w > 0).astype(np.float64)
    out = _grouped_mean(values, df["Region"].to_numpy(), scope)
    return out.rename(columns={"group": "Region"}).sort_values(
        "mean_delta_logp", ascending=False, ignore_index=True,
    )


def delta_logp_by_nints(
    model: str, st: str, *, fitness: Optional[str] = None,
    m_only_source: str = "canonical", nmax: int = 20, redo: bool = False,
) -> pd.DataFrame:
    """n_ints-grouped δ log P vs uniform for one (model, ScaleType[, fitness]).

    Same per-scale reconstruction as `delta_logp_by_region`, grouped by
    `n_ints` (scale size) with the full regional weighting applied (unlike
    the by-region breakdown, reweighting within each n_ints group by
    region is exactly what the headline ScaleType-level mean does, so
    keeping it here makes each n_ints row a "slice" of that same mean).

    Returns columns ``[n_ints, mean_delta_logp, n_eff, weight_sum]``.
    """
    df = load_all_scales()
    values = per_scale_delta_logp(model, st, fitness=fitness, m_only_source=m_only_source,
                                  nmax=nmax, redo=redo)
    w = regional_weights(df, st, nmax=nmax)
    out = _grouped_mean(values, df["n_ints"].to_numpy(), w)
    return out.rename(columns={"group": "n_ints"}).sort_values(
        "n_ints", ignore_index=True,
    )

# ARCHIVED 2026-07-15 — figs/figdata restructure.  NOT LIVE CODE.
# Nothing imports this module; it is kept for provenance only.
# Plan: docs/figs_restructure_plan_2026-07-15.md
#
# MIGRATION:
#     Archived: fully orphaned — nothing imported it. Superseded by
#         `nulls/random_fitness.py`, which `figs/si_tables.make_table_random_fitness`
#         actually calls. It also imported *backwards* (`from figs.new_fig5 import
#         ...`), which is why the layering rule "figdata must not import figs" now
#         exists.

"""SI (NS-E, L835): significance threshold under a random-fitness null.

Every δ log P vs uniform in the paper is a regionally-weighted mean over
scales.  Under the null that a model's per-scale fitness is pure noise
(mean 0, i.e. no real predictive signal), the weighted mean is
asymptotically normal with variance ``1 / W`` where ``W`` is the summed
effective weight (`weights.regional_weights(df, st).sum()`, the same `W`
`compare/_aggregate.aggregate_by_scale_type` already uses for its
``p_legacy`` field — see that function's docstring).  So:

    p < 0.05  <=>  |δ log P| * sqrt(W) > 1.95996...  (two-sided z, ~2)
              <=>  |δ log P| > ~2 / sqrt(W)

This module just evaluates that closed form (and the exact normal
two-sided p-value) for every already-cached model/cost/ScaleType cell in
`compare/summary`, so the reported "everything is significant at these
sample sizes" claim has actual numbers behind it.  No new modelling, no
Monte Carlo — a MC re-estimate would only be needed if the asymptotic
normal approximation were in question, which it isn't at these W (tens to
hundreds of effective scales).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import norm

from scales import load_all_scales
from weights import regional_weights

_Z_05 = float(norm.isf(0.025))   # ~1.95996, two-sided z at alpha=0.05

_COST_INDEP = ("M_only", "IS_only")
_COST_DEP_KEY = {
    "H_only":     "H_only_vs_uniform",
    "H_IS":       "H_IS_vs_uniform",
    "MH_simplex": "MH_simplex_vs_uniform",
}
_COST_INDEP_KEY = {
    "M_only":  "M_only_vs_uniform",
    "IS_only": "IS_only_vs_uniform",
}


def random_fitness_threshold(W: float) -> float:
    """δ log P magnitude at which p=0.05 under the random-fitness null."""
    if not np.isfinite(W) or W <= 0:
        return float("nan")
    return _Z_05 / np.sqrt(W)


def random_fitness_pvalue(delta_logp: float, W: float) -> float:
    """Two-sided normal p-value of ``delta_logp`` under the random-fitness null."""
    if not np.isfinite(delta_logp) or not np.isfinite(W) or W <= 0:
        return float("nan")
    return float(2.0 * norm.sf(abs(delta_logp) * np.sqrt(W)))


def random_fitness_report(
    costs: Optional[tuple] = None, m_only_source: str = "canonical",
) -> pd.DataFrame:
    """Table of δ log P, W, the p=0.05 threshold, and p-value per cell.

    Rows: every (model, ScaleType) for the two cost-independent models
    (M_only, IS_only), plus every (model, cost, ScaleType) for the three
    cost-dependent models, at `compare/summary`'s already-fitted best cell.
    Reads only cached `compare/summary` results — no new compute.
    """
    from compare.summary import summary_for_cost
    from figs.new_fig5 import COSTS as _ALL_COSTS, SCALE_TYPES as _ALL_ST

    costs = tuple(costs) if costs is not None else _ALL_COSTS
    df = load_all_scales()
    w_by_st = {st: float(regional_weights(df, st, nmax=20).sum()) for st in _ALL_ST}

    rows = []
    # Cost-independent models: read once, from any available cost's pickle
    # (their block is identical across costs).
    base = None
    for c in costs:
        try:
            base = summary_for_cost(c, m_only_source=m_only_source, z_policy="default", redo=False)
            break
        except FileNotFoundError:
            continue
    if base is not None:
        for model in _COST_INDEP:
            for st in _ALL_ST:
                entry = base["by_scale_type"][st][_COST_INDEP_KEY[model]]
                lr = float(entry.get("mean_lr", np.nan))
                W = w_by_st[st]
                rows.append({
                    "model": model, "cost": None, "scale_type": st,
                    "delta_logp": lr, "W": W,
                    "threshold_p05": random_fitness_threshold(W),
                    "p_value": random_fitness_pvalue(lr, W),
                })

    for c in costs:
        try:
            res = summary_for_cost(c, m_only_source=m_only_source, z_policy="default", redo=False)
        except FileNotFoundError:
            continue
        for model, key in _COST_DEP_KEY.items():
            for st in _ALL_ST:
                entry = res["by_scale_type"][st][key]
                lr = float(entry.get("mean_lr", np.nan))
                W = w_by_st[st]
                rows.append({
                    "model": model, "cost": c, "scale_type": st,
                    "delta_logp": lr, "W": W,
                    "threshold_p05": random_fitness_threshold(W),
                    "p_value": random_fitness_pvalue(lr, W),
                })

    return pd.DataFrame(rows)

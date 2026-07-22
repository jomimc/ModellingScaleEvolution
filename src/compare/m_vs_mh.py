"""M vs MH: direct-ratio log-likelihood comparison.

For the M-vs-MH comparison the per-scale LR collapses to MH's
per-scale evidence::

    log LR(S; β, params) = log p_MH(S) − log p_M_only(S)
                         = (−β · C(S, params) − log Z_MH(β, params, N_S))
                           − (−log Z_M_under_MH_ref(β=0, ...))
                         = −β · C(S, params) − log Z_MH(β, params, N_S)

because under the MH (= M + H) framing the M_only "model" with β = 0
is the reference distribution itself (the step KDE), so its
normaliser is identically 1 and its log is 0.  This is the same
formula the legacy ``aggregate.model_log_lr`` implemented; the
rewrite reuses ``per_scale_evidence_MH`` to avoid repeating it.

Each fitness gets a pair of MH models — one per hypothesis
``(MH_default, MH_octave)`` — and the comparison merges them per
scale by the scale's own octave-ness: V/I scales use the non-octave
LR; Theory scales use the octave one.  Out-of-scope cells are NaN.

For each ScaleType in ``("All", "Vocal", "Instrumental", "Theory")``
we compute a regionally-weighted mean LR over the β × params grid,
locate the argmax, and report the best (β, params) plus a BIC
delta.  The output dict is described in detail in
``compare_m_vs_mh``'s docstring.
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional

import numpy as np

from cache import load_or_compute
from config import build_model, load_fitnesses, load_defaults, load_hypotheses
from log import info, stage
from per_scale_evidence.e_mh import per_scale_evidence_MH
from scales import load_all_scales

from ._aggregate import (
    SCALE_TYPES as _SCALE_TYPES,
    aggregate_by_scale_type,
    free_param_count,
)


def compare_m_vs_mh(
    fitness_name: str,
    *,
    z_policy: str = "default",
    redo: bool = False,
    jobs: int = 1,
    nmax: int = 20,
) -> Dict:
    """Run the M-vs-MH comparison for one fitness; return + cache the result.

    Result schema (clean rewrite — not legacy-compatible)::

        {
            "kind":          "direct_ratio",
            "comparison":    "m_vs_mh",
            "numerator":     "MH",
            "denominator":   "M_only",
            "fitness_name":     str,
            "param_names":   list[str],
            "param_values":  list[list],
            "beta_grid":     ndarray (n_β,),
            "scale_types":   tuple[str],
            "log_lr_per_scale":   ndarray (n_emp_scales, n_β, *param_shape),
                                  NaN outside model scope,
            "n_free_params": int   (BIC's k),
            "by_scale_type": {st: {...}},
        }

    Cached at ``Cache/compare/<fitness_name>__m_vs_mh__<z_policy>.pkl``.
    The z_policy enters the cache key because changing the policy
    changes which Z source per_scale_evidence reads from, which in
    turn changes the per-scale LR values.
    """
    key = f"{fitness_name}__m_vs_mh__{z_policy}"

    def _compute() -> Dict:
        defaults = load_defaults()
        fitnesses_yaml = load_fitnesses(include_disabled=False)
        if fitness_name not in fitnesses_yaml:
            raise KeyError(
                f"unknown / disabled fitness {fitness_name!r}; available: "
                f"{sorted(fitnesses_yaml)}"
            )
        fitness_spec = fitnesses_yaml[fitness_name]

        # The two MH hypotheses we need.  Both have to exist in
        # the yaml — both are shipped by default.
        hyps = load_hypotheses(include_disabled=False)
        for need in ("MH_default", "MH_octave"):
            if need not in hyps:
                raise KeyError(f"hypothesis {need!r} missing from models.yaml")

        model_nonoct = build_model(fitness_spec, hyps["MH_default"])
        model_oct = build_model(fitness_spec, hyps["MH_octave"])

        with stage(f"m_vs_mh[{fitness_name}]: per-scale evidence (z_policy={z_policy})"):
            ev_nonoct_mean, ev_nonoct_se = per_scale_evidence_MH(
                model_nonoct, z_policy=z_policy, redo=redo, jobs=jobs,
                return_se=True,
            )
            ev_oct_mean, ev_oct_se = per_scale_evidence_MH(
                model_oct, z_policy=z_policy, redo=redo, jobs=jobs,
                return_se=True,
            )

        # Merge the two evidence arrays per scale by ScaleType.  The
        # arrays have identical (n_emp, n_β, *param_shape) shape and
        # are NaN-disjoint by construction (per_scale_evidence_MH
        # NaNs scales whose octave-ness doesn't match the model).
        df = load_all_scales()
        is_theory = (df["ScaleType"] == "Theory").to_numpy()
        log_lr = ev_nonoct_mean.astype(np.float64, copy=True)
        log_lr[is_theory] = ev_oct_mean[is_theory]

        # SE merge: same canvas pattern.  None unless BOTH models have
        # SE (under default z_policy with MH+legacy, both are None).
        log_lr_se = None
        if ev_nonoct_se is not None and ev_oct_se is not None:
            log_lr_se = ev_nonoct_se.astype(np.float64, copy=True)
            log_lr_se[is_theory] = ev_oct_se[is_theory]

        beta_grid = defaults.beta_grid()
        param_shape = tuple(model_nonoct.param_shape)
        param_names = list(model_nonoct.params.keys())
        param_values = [list(v) for v in model_nonoct.params.values()]
        n_free = free_param_count(param_values)

        with stage(f"m_vs_mh[{fitness_name}]: weighted mean + best"):
            by_st = aggregate_by_scale_type(
                log_lr, beta_grid, param_shape,
                param_names, param_values, n_free, nmax=nmax,
                log_lr_per_scale_se=log_lr_se,
            )

        return {
            "kind":              "direct_ratio",
            "comparison":        "m_vs_mh",
            "numerator":         "MH",
            "denominator":       "M_only",
            "fitness_name":         fitness_name,
            "param_names":       param_names,
            "param_values":      param_values,
            "beta_grid":         beta_grid.astype(np.float32),
            "scale_types":       _SCALE_TYPES,
            "log_lr_per_scale":  log_lr.astype(np.float32),
            "n_free_params":     n_free,
            "by_scale_type":     by_st,
        }

    # Always recompute the aggregation: per_scale_evidence is cached
    # separately and the aggregation step is cheap, so re-running keeps
    # the printed metrics live and any newly-added result fields
    # (p_legacy, etc.) populated.  The pickle is still written so
    # downstream consumers can read it.
    result = load_or_compute("compare", key, _compute, redo=True, ext="pkl")

    # Half-vs-full QC: rebuild the two MH models (cheap dict packaging)
    # and attach |mean_LR(full) − mean_LR(half)| per ScaleType.  In-memory
    # only — the cache pickle stays untouched.
    from ._half_qc import attach_log_lr_half_qc
    fitnesses_yaml = load_fitnesses(include_disabled=False)
    fitness_spec = fitnesses_yaml[fitness_name]
    hyps = load_hypotheses(include_disabled=False)
    model_nonoct = build_model(fitness_spec, hyps["MH_default"])
    model_oct    = build_model(fitness_spec, hyps["MH_octave"])
    attach_log_lr_half_qc(
        result,
        {"Vocal": model_nonoct, "Instrumental": model_nonoct, "Theory": model_oct},
        z_policy=z_policy,
    )

    from ._summary import print_summary
    print_summary(result)
    return result


def run_m_vs_mh(
    *,
    only: Optional[Iterable[str]] = None,
    z_policy: str = "default",
    redo: bool = False,
    jobs: int = 1,
    nmax: int = 20,
) -> Dict[str, Dict]:
    """Run M-vs-MH for every enabled fitness (or the ``only`` subset).

    Returns ``{fitness_name: result_dict}`` and writes one pickle per
    fitness as ``Cache/compare/<fitness>__m_vs_mh__<z_policy>.pkl``.
    """
    fitnesses = load_fitnesses(include_disabled=False)
    if only is not None:
        only_set = set(only)
        unknown = sorted(only_set - fitnesses.keys())
        if unknown:
            raise KeyError(
                f"unknown fitness(s): {unknown}; known: {sorted(fitnesses)}"
            )
        fitnesses = {k: v for k, v in fitnesses.items() if k in only_set}

    out = {}
    for name in fitnesses:
        out[name] = compare_m_vs_mh(
            name, z_policy=z_policy, redo=redo, jobs=jobs, nmax=nmax,
        )
    return out

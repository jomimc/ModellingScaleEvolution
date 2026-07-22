"""Shared machinery for decomposed H-vs-M log-likelihood ratios.

Three comparisons share this skeleton — only the numerator differs:

- **m_vs_h** (``H_only`` vs ``M_only``). Each fitness is paired with the
  three ``H_only_*`` hypotheses (one per ScaleType). The per-scale
  LR is ``log p_H_only(S) − log p_M_only(S)``; the simplex volume V
  appears in both terms and cancels exactly because they share the
  uniform-on-truncated-simplex reference.
- **m_vs_his** (``H_IS`` vs ``M_only``). Same shape with ``H_IS_*``
  hypotheses; the IS likelihood factor remains in the numerator.
- **m_vs_mh_simplex** (``MH_simplex`` vs ``M_only``). Uses the
  uniform-on-simplex reference shared with M_only's canonical source,
  so the simplex volume cancels exactly.

The public entry points live in ``compare/m_vs_h.py``,
``compare/m_vs_his.py``, and ``compare/m_vs_mh_simplex.py``; this
module exposes ``compare_decomposed`` and ``run_decomposed`` which
all of them thinly wrap.

Decomposed-LR construction
--------------------------
For each empirical scale ``S_i`` with ``ScaleType T_i``:

1. Three numerator models per fitness: ``fitness × <H>_Vocal``,
   ``fitness × <H>_Instrumental``, ``fitness × <H>_Theory`` (where
   ``<H>`` ∈ {``H_only``, ``H_IS``}).
2. Per-scale evidence for each numerator model — finite only for
   scales whose ScaleType matches.
3. Merge per scale by ``T_i``: take the matching numerator-model's
   evidence row.
4. Subtract the M_only per-scale evidence (one scalar per scale,
   broadcast over (β, params)).
5. Aggregate via ``_aggregate.aggregate_by_scale_type``.

Steps 1–3 mirror the M-vs-MH two-MH-model merge (just with three
models keyed by ScaleType instead of two by octave-ness).

M_only source
-------------
Defaults to ``"kde"`` for parity with the legacy ``estimate_log_Z_q``
output. Pass ``m_only_source="canonical"`` once the canonical Melody
fit is trusted enough to be the production reference.
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional

import numpy as np

from cache import load_or_compute
from config import build_model, load_fitnesses, load_defaults, load_hypotheses
from log import info, stage
from per_scale_evidence.e_h_only import per_scale_evidence_H_only
from per_scale_evidence.e_h_is import per_scale_evidence_H_IS
from per_scale_evidence.e_m_only import per_scale_evidence_M_only
from per_scale_evidence.e_mh_simplex import per_scale_evidence_MH_simplex
from scales import load_all_scales
from weights import regional_weights

from ._aggregate import (
    SCALE_TYPES as _SCALE_TYPES,
    aggregate_by_scale_type,
    free_param_count,
    _pool_1d_se,
)


# Numerator name → comparison cache-key tag.
_NUMERATOR_TO_TAG = {"H_only": "m_vs_h", "H_IS": "m_vs_his", "MH_simplex": "m_vs_mh_simplex"}
_NUMERATOR_HYPS = {
    "H_only": ("H_only_Vocal", "H_only_Instrumental", "H_only_Theory"),
    "H_IS":   ("H_IS_Vocal",   "H_IS_Instrumental",   "H_IS_Theory"),
    "MH_simplex": ("MH_simplex_Vocal", "MH_simplex_Instrumental", "MH_simplex_Theory"),
}


def _attach_component_means(
    by_st: dict, df, *,
    log_lr_num: np.ndarray,                          # (n_emp, n_β, *param_shape)
    ev_m_only: np.ndarray,                           # (n_emp,)
    log_lr_num_se: Optional[np.ndarray] = None,      # (n_emp, n_β, *param_shape) or None
    ev_m_only_se: Optional[np.ndarray] = None,       # (n_emp,) or None
    nmax: int = 20,
) -> None:
    """Fill in per-ScaleType numerator/denominator means at best (β, params).

    Modifies ``by_st`` in place, adding to each ``best`` block:
      - ``mean_log_e_num``:     regionally-weighted mean of the numerator
        per-scale evidence at the best (β, params).
      - ``mean_log_e_denom``:   regionally-weighted mean of the M_only
        per-scale evidence (no β/params dependence).
      - ``mean_log_e_num_se``:  pooled SE for the numerator component mean
        (None if ``log_lr_num_se`` not provided).
      - ``mean_log_e_denom_se``: pooled SE for the M_only component mean
        (None if ``ev_m_only_se`` not provided).

    Uses the same weighting that ``aggregate_by_scale_type`` used to
    pick (β*, params*), so ``mean_log_e_num − mean_log_e_denom`` equals
    the reported ``best.log_lr`` exactly (modulo per-scale-mask
    differences across the two arrays, which we recompute below).

    SE is pooled via ``_pool_1d_se``: scales sharing the same ``n_ints``
    share the same log Z_se, so their contributions are perfectly
    correlated and variance groups by n_ints (Σ (W_n/W)² σ_n²).
    """
    n_ints_arr = df["n_ints"].to_numpy()
    for st, st_block in by_st.items():
        best = st_block["best"]
        beta_idx = int(best.get("beta_idx", -1))
        if beta_idx < 0:
            # Empty / dropped ScaleType.
            best["mean_log_e_num"]       = float("nan")
            best["mean_log_e_denom"]     = float("nan")
            best["mean_log_e_num_se"]    = None
            best["mean_log_e_denom_se"]  = None
            continue
        param_idx = tuple(int(i) for i in best["param_idx"])
        # log_lr_num value at best (β, params) per scale.
        num_at_best = log_lr_num[(slice(None), beta_idx) + param_idx]  # (n_emp,)
        # Re-derive the effective weights the aggregator used: regional
        # weights × per-scale finiteness on the LR array at this cell.
        w = regional_weights(df, st, nmax=nmax).astype(np.float64)
        finite = np.isfinite(num_at_best) & np.isfinite(ev_m_only)
        effective_w = w * finite
        W = float(effective_w.sum())
        if W <= 0.0:
            best["mean_log_e_num"]       = float("nan")
            best["mean_log_e_denom"]     = float("nan")
            best["mean_log_e_num_se"]    = None
            best["mean_log_e_denom_se"]  = None
            continue
        w_norm = effective_w / W
        best["mean_log_e_num"]   = float(np.nansum(w_norm * num_at_best))
        best["mean_log_e_denom"] = float(np.nansum(w_norm * ev_m_only))

        # SE for the numerator component: slice log_lr_num_se at best cell.
        if log_lr_num_se is not None:
            num_se_at_best = log_lr_num_se[(slice(None), beta_idx) + param_idx]
            best["mean_log_e_num_se"] = _pool_1d_se(
                num_se_at_best, effective_w, n_ints_arr,
            )
        else:
            best["mean_log_e_num_se"] = None

        # SE for the M_only component: ev_m_only_se is already (n_emp,).
        if ev_m_only_se is not None:
            best["mean_log_e_denom_se"] = _pool_1d_se(
                ev_m_only_se, effective_w, n_ints_arr,
            )
        else:
            best["mean_log_e_denom_se"] = None


def _per_scale_evidence_for_numerator(numerator: str, model, z_policy, jobs, redo=False):
    """Dispatch to the right per_scale_evidence wrapper.

    Always returns ``(mean, se)``. ``se`` is the SE arising from the
    cell-level log Z uncertainty (fitness / log V / IS factor are all
    deterministic) — None if the resolved z_source has no SE.
    """
    if numerator == "H_only":
        return per_scale_evidence_H_only(
            model, z_policy=z_policy, redo=redo, jobs=jobs, return_se=True,
        )
    if numerator == "H_IS":
        return per_scale_evidence_H_IS(
            model, z_policy=z_policy, redo=redo, jobs=jobs, return_se=True,
        )
    if numerator == "MH_simplex":
        return per_scale_evidence_MH_simplex(
            model, z_policy=z_policy, redo=redo, jobs=jobs, return_se=True,
        )
    raise ValueError(f"unknown numerator {numerator!r}")


def compare_decomposed(
    fitness_name: str,
    *,
    numerator: str,
    m_only_source: str = "kde",
    z_policy: str = "default",
    redo: bool = False,
    jobs: int = 1,
    nmax: int = 20,
) -> Dict:
    """Run a decomposed comparison (``numerator`` vs M_only) for one fitness.

    Per-scale LR is ``e_<numerator>(S) − e_M_only(S)`` with the V
    term cancelling exactly.

    Result schema::

        {
            "kind":            "decomposed",
            "comparison":      "m_vs_h" | "m_vs_his",
            "numerator":       "H_only" | "H_IS",
            "denominator":     "M_only",
            "m_only_source":   "kde" | "canonical",
            "fitness_name":       str,
            "param_names":     [str],
            "param_values":    [list],
            "beta_grid":       ndarray (n_β,),
            "scale_types":     ("All", "Vocal", "Instrumental", "Theory"),
            "log_lr_per_scale": ndarray (n_emp, n_β, *param_shape),
            "n_free_params":   int,
            "by_scale_type":   {st: {
                "weighted_mean_log_lr": ndarray,
                "weighted_mean_log_lr_se": ndarray | None,
                "best": {"log_lr", "log_lr_se", "beta", "params",
                         "n_used", "frac_log_lr_gt0", "bic_delta", ...},
            }},
        }

    SE is always populated for the decomposed comparisons (numerator
    sources are cpp/python — both produce SE; M_only is python —
    produces SE).

    Cached at
    ``Cache/compare/<fitness>__<tag>__<m_only_source>__<z_policy>.pkl``
    where ``<tag>`` is ``m_vs_h`` or ``m_vs_his``.
    """
    if numerator not in _NUMERATOR_TO_TAG:
        raise ValueError(
            f"numerator must be one of {sorted(_NUMERATOR_TO_TAG)}; "
            f"got {numerator!r}"
        )
    tag = _NUMERATOR_TO_TAG[numerator]
    key = f"{fitness_name}__{tag}__{m_only_source}__{z_policy}"

    def _compute() -> Dict:
        defaults = load_defaults()
        fitnesses_yaml = load_fitnesses(include_disabled=False)
        if fitness_name not in fitnesses_yaml:
            raise KeyError(
                f"unknown / disabled fitness {fitness_name!r}; available: "
                f"{sorted(fitnesses_yaml)}"
            )
        fitness_spec = fitnesses_yaml[fitness_name]

        hyps = load_hypotheses(include_disabled=False)
        hyp_names = _NUMERATOR_HYPS[numerator]
        for need in hyp_names:
            if need not in hyps:
                raise KeyError(f"hypothesis {need!r} missing from models.yaml")

        # Three numerator models — one per ScaleType.
        models = {h: build_model(fitness_spec, hyps[h]) for h in hyp_names}

        with stage(f"{tag}[{fitness_name}]: numerator per-scale evidence"):
            ev_by_hyp: dict = {}
            ev_se_by_hyp: dict = {}
            for h, m in models.items():
                mean, se = _per_scale_evidence_for_numerator(
                    numerator, m, z_policy, jobs, redo=redo,
                )
                ev_by_hyp[h] = mean
                ev_se_by_hyp[h] = se

        with stage(f"{tag}[{fitness_name}]: M_only per-scale evidence"):
            ev_m_only_mean, ev_m_only_se = per_scale_evidence_M_only(
                source=m_only_source, redo=redo, nmax=nmax, return_se=True,
            )                                                       # both (n_emp,)

        # Merge numerator evidence per scale by ScaleType. All three
        # numerator arrays have the same shape (n_emp, n_β, *params);
        # picking by ScaleType selects the row that's finite.
        df = load_all_scales()
        # Start from the Vocal model's array as the canvas, then
        # overwrite Instrumental and Theory rows. (All three share
        # the same out-of-scope NaN structure, so the initial canvas
        # has NaN where it doesn't matter.)
        canvas_hyp = hyp_names[0]                                   # *_Vocal
        log_lr_num = ev_by_hyp[canvas_hyp].astype(np.float64, copy=True)
        for h, st in [
            (hyp_names[1], "Instrumental"),
            (hyp_names[2], "Theory"),
        ]:
            mask = (df["ScaleType"] == st).to_numpy()
            log_lr_num[mask] = ev_by_hyp[h][mask]

        # Build merged SE whenever any sibling has SE; sibling positions
        # where SE is missing stay NaN. _pool_se_within_cells skips cells
        # with non-finite SE per ScaleType, so partial coverage yields SE
        # on ScaleTypes that have it instead of blanking the column.
        any_num_se = any(s is not None for s in ev_se_by_hyp.values())
        log_lr_num_se = None
        if any_num_se:
            log_lr_num_se = np.full_like(log_lr_num, np.nan)
            canvas_se = ev_se_by_hyp.get(canvas_hyp)
            if canvas_se is not None:
                log_lr_num_se[:] = canvas_se.astype(np.float64, copy=False)
            for h, st in [
                (hyp_names[1], "Instrumental"),
                (hyp_names[2], "Theory"),
            ]:
                mask = (df["ScaleType"] == st).to_numpy()
                se_h = ev_se_by_hyp.get(h)
                if se_h is not None:
                    log_lr_num_se[mask] = se_h[mask]

        # Subtract M_only's per-scale (scalar) evidence, broadcast
        # over (β, *params). e_m_only is (n_emp,), so reshape to
        # (n_emp, 1, *(1,)*len(param_shape)) for broadcast.
        param_shape = tuple(models[canvas_hyp].param_shape)
        m_only_b = ev_m_only_mean.astype(np.float64).reshape(
            (-1, 1) + (1,) * len(param_shape)
        )
        log_lr = log_lr_num - m_only_b                              # (n_emp, n_β, *params)

        # SE of the difference: numerator and M_only are independent
        # (separate MC runs), so variances add:
        #     SE_LR² = SE_num² + SE_M²
        # SE_M is per-scale (scalar) — broadcast over (β, params).
        log_lr_se = None
        if log_lr_num_se is not None and ev_m_only_se is not None:
            m_se_b = ev_m_only_se.astype(np.float64).reshape(
                (-1, 1) + (1,) * len(param_shape)
            )
            log_lr_se = np.sqrt(log_lr_num_se ** 2 + m_se_b ** 2)

        beta_grid = defaults.beta_grid()
        param_names = list(models[canvas_hyp].params.keys())
        param_values = [list(v) for v in models[canvas_hyp].params.values()]
        n_free = free_param_count(param_values)

        with stage(f"{tag}[{fitness_name}]: weighted mean + best"):
            by_st = aggregate_by_scale_type(
                log_lr, beta_grid, param_shape,
                param_names, param_values, n_free, nmax=nmax,
                log_lr_per_scale_se=log_lr_se,
            )
            # Attach per-ScaleType numerator/denominator component means at
            # the best (β, params) so downstream reporting can show the
            # H_only (or H_IS) and M_only contributions separately.  The
            # weights match the regional weighting used by
            # ``aggregate_by_scale_type`` so:
            #   mean(log_lr_num at best) − mean(M_only) == mean LR at best
            # exactly.
            _attach_component_means(
                by_st, df,
                log_lr_num=log_lr_num,
                ev_m_only=ev_m_only_mean.astype(np.float64),
                log_lr_num_se=log_lr_num_se,
                ev_m_only_se=(
                    ev_m_only_se.astype(np.float64)
                    if ev_m_only_se is not None else None
                ),
                nmax=nmax,
            )

        return {
            "kind":             "decomposed",
            "comparison":       tag,
            "numerator":        numerator,
            "denominator":      "M_only",
            "m_only_source":    m_only_source,
            "fitness_name":        fitness_name,
            "param_names":      param_names,
            "param_values":     param_values,
            "beta_grid":        beta_grid.astype(np.float32),
            "scale_types":      _SCALE_TYPES,
            "log_lr_per_scale": log_lr.astype(np.float32),
            "n_free_params":    n_free,
            "by_scale_type":    by_st,
        }

    # Always recompute the aggregation: per_scale_evidence is cached
    # separately and the aggregation step is cheap, so re-running keeps
    # the printed metrics live and any newly-added result fields
    # (p_legacy, mean_log_e_num, etc.) populated.  The pickle is still
    # written so downstream consumers can read it.
    result = load_or_compute("compare", key, _compute, redo=redo, ext="pkl")

    # Half-vs-full QC: rebuild the three numerator models (cheap dict
    # packaging) and attach |mean_LR(full) − mean_LR(half)| per
    # ScaleType.  Only the numerator's Z' is batched (M_only is KDE), so
    # the half-vs-full delta on the LR collapses to the half-vs-full
    # delta on the numerator's log Z — see ``compare._half_qc``.
    from ._half_qc import attach_log_lr_half_qc
    fitnesses_yaml_qc = load_fitnesses(include_disabled=False)
    fitness_spec_qc = fitnesses_yaml_qc[fitness_name]
    hyps_qc = load_hypotheses(include_disabled=False)
    hyp_names_qc = _NUMERATOR_HYPS[numerator]
    attach_log_lr_half_qc(
        result,
        {
            "Vocal":        build_model(fitness_spec_qc, hyps_qc[hyp_names_qc[0]]),
            "Instrumental": build_model(fitness_spec_qc, hyps_qc[hyp_names_qc[1]]),
            "Theory":       build_model(fitness_spec_qc, hyps_qc[hyp_names_qc[2]]),
        },
        z_policy=z_policy,
    )

    from ._summary import print_summary
    print_summary(result)
    return result


def run_decomposed(
    numerator: str,
    *,
    only: Optional[Iterable[str]] = None,
    m_only_source: str = "kde",
    z_policy: str = "default",
    redo: bool = False,
    jobs: int = 1,
    nmax: int = 20,
) -> Dict[str, Dict]:
    """Run a decomposed comparison for every enabled fitness (or ``only``)."""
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
        out[name] = compare_decomposed(
            name,
            numerator=numerator,
            m_only_source=m_only_source,
            z_policy=z_policy,
            redo=redo, jobs=jobs, nmax=nmax,
        )
    return out

"""Per-fitness summary: all seven models vs the uniform reference (schema v2).

For each fitness function this module reports the regionally-weighted mean
LLR-vs-uniform for each of the seven models side by side, per ScaleType:

    M_only      — Melody step density alone; no β, no fitness params.
    IS_only     — IS factor alone (sum-normalised); no β, no fitness params.
    MC_only     — MC factor alone (sum-normalised); no β, no fitness params.
    H_only      — Harmony fitness alone; grid over (β, params).
    H_IS        — Harmony + IS Melody; grid over (β, params).
    MH          — Melody + Harmony (direct ratio); option (b) approximation:
                  LLR(MH vs uniform) ≈ LLR(MH vs M_only) + LLR(M_only vs uniform)
    MH_simplex  — Melody + Harmony on uniform simplex; exact LLR vs uniform.

IS_only + MC_only ≈ M_only (additive decomposition of the Melody contribution,
modulo the constant from normalising each factor separately vs jointly).
MH_simplex is the exact analogue of ρ from the companion effect-size doc.

Schema change from v1 → v2: three new keys in ``by_scale_type[st]``:
``IS_only_vs_uniform``, ``MC_only_vs_uniform``, ``MH_simplex_vs_uniform``.

``log V_cell`` arithmetic
-------------------------
Every cached per-scale evidence array already has ``−log V_cell``
subtracted::

    e_m_only   = Σ log P_E − log V − log Z_M
    e_h_only   = −β·C − log V − log Z_H
    e_h_is     = −β·C + Σ log L_IS − log V − log Z_HIS

The uniform reference density is exactly ``−log V_cell``.  Therefore::

    LLR(model vs uniform)(S) = e_model(S) − (−log V) = e_model(S) + log V

The same identity holds for all three models — no special-casing needed.
We compute ``log V`` once per (ScaleType, n_ints) cell and add it back.

Prerequisite
------------
The ``m_vs_mh`` compare pickle must exist for the requested fitness before
calling ``summary_for_fitness``.  This stage does **not** trigger upstream
recomputation; it fails loudly if the pickle is absent.

Cache
-----
``Cache/summary/<fitness>__<m_only_source>__<z_policy>.pkl``.
Always recomputed (cheap aggregation; pickle kept for downstream).
"""
from __future__ import annotations

import pickle
from typing import Dict, Iterable, Optional

import numpy as np

from cache import cache_path, load_or_compute
from config import build_model, load_fitnesses, load_defaults, load_hypotheses
from log import info, stage
from per_scale_evidence.e_h_is import per_scale_evidence_H_IS
from per_scale_evidence.e_h_only import _log_V_for_cell, per_scale_evidence_H_only
from per_scale_evidence.e_m_only import per_scale_evidence_M_only
from per_scale_evidence.e_mh_simplex import per_scale_evidence_MH_simplex
from scales import load_all_scales
from weights import regional_weights

from ._aggregate import (
    SCALE_TYPES as _SCALE_TYPES,
    _pool_1d_se,
    aggregate_by_scale_type,
    free_param_count,
)

_NUMERATOR_HYPS = {
    "H_only":     ("H_only_Vocal",     "H_only_Instrumental",     "H_only_Theory"),
    "H_IS":       ("H_IS_Vocal",       "H_IS_Instrumental",       "H_IS_Theory"),
    "MH_simplex": ("MH_simplex_Vocal", "MH_simplex_Instrumental", "MH_simplex_Theory"),
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_log_v_per_scale(df, nmax: int = 20) -> np.ndarray:
    """log V_cell(ScaleType, n_ints) for each empirical scale.

    Returns (n_emp,) float64 with NaN for out-of-scope ScaleTypes.
    Each (ScaleType, n_ints) cell is computed once and cached locally.
    """
    scale_types = df["ScaleType"].to_numpy()
    n_ints_arr = df["n_ints"].to_numpy()
    cell_cache: dict = {}
    log_v = np.full(len(df), np.nan, dtype=np.float64)
    for i in range(len(df)):
        st = str(scale_types[i])
        if st not in ("Vocal", "Instrumental", "Theory"):
            continue
        n = int(n_ints_arr[i])
        k = (st, n)
        if k not in cell_cache:
            cell_cache[k] = _log_V_for_cell(st, n, nmax=nmax)
        log_v[i] = cell_cache[k]
    return log_v


def _load_m_vs_mh_result(fitness_name: str, z_policy: str) -> dict:
    """Load the m_vs_mh compare pickle; raise clearly if absent."""
    path = cache_path("compare", f"{fitness_name}__m_vs_mh__{z_policy}", ext="pkl")
    if not path.exists():
        raise FileNotFoundError(
            f"m_vs_mh pickle missing for fitness={fitness_name!r}, "
            f"z_policy={z_policy!r}.\n"
            f"Run first:  python pipeline.py compare --comparison m_vs_mh "
            f"[--only {fitness_name}]"
        )
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _load_merged_evidence(
    numerator: str,
    fitness_name: str,
    *,
    z_policy: str,
    jobs: int,
    nmax: int,
    redo: bool = False,
) -> tuple:
    """Load and merge H_only or H_IS evidence across the three ScaleType models.

    Mirrors the merge step in ``compare/_decomposed.py``: the three
    ScaleType-specific models are loaded from cache and merged per scale
    so each empirical scale carries the evidence from its own model.

    Returns
    -------
    e_merged      : (n_emp, n_β, *param_shape) float64 — evidence per scale
    e_se_merged   : same shape or None — per-scale SE from log Z MC
    beta_grid     : (n_β,) float32
    param_names   : list[str]
    param_values  : list[list]
    param_shape   : tuple[int, ...]
    """
    defaults = load_defaults()
    fitnesses_yaml = load_fitnesses(include_disabled=False)
    hyps = load_hypotheses(include_disabled=False)
    hyp_names = _NUMERATOR_HYPS[numerator]
    fitness_spec = fitnesses_yaml[fitness_name]
    models = {h: build_model(fitness_spec, hyps[h]) for h in hyp_names}

    ev_by_hyp: dict = {}
    ev_se_by_hyp: dict = {}
    for h, m in models.items():
        if numerator == "H_only":
            mean, se = per_scale_evidence_H_only(
                m, z_policy=z_policy, redo=redo, jobs=jobs, nmax=nmax, return_se=True,
            )
        elif numerator == "H_IS":
            mean, se = per_scale_evidence_H_IS(
                m, z_policy=z_policy, redo=redo, jobs=jobs, nmax=nmax, return_se=True,
            )
        else:  # MH_simplex
            mean, se = per_scale_evidence_MH_simplex(
                m, z_policy=z_policy, redo=redo, jobs=jobs, nmax=nmax, return_se=True,
            )
        ev_by_hyp[h] = mean
        ev_se_by_hyp[h] = se

    df = load_all_scales()
    canvas_hyp = hyp_names[0]  # *_Vocal — shapes all agree; use as canvas
    e_merged = ev_by_hyp[canvas_hyp].astype(np.float64, copy=True)
    for h, st in [(hyp_names[1], "Instrumental"), (hyp_names[2], "Theory")]:
        mask = (df["ScaleType"] == st).to_numpy()
        e_merged[mask] = ev_by_hyp[h][mask]

    # Build merged SE whenever any sibling has SE; sibling positions
    # where SE is missing stay NaN. _pool_se_within_cells skips cells
    # with non-finite SE per ScaleType, so partial coverage yields SE
    # for the ScaleTypes that have it instead of blanking all three.
    any_se = any(s is not None for s in ev_se_by_hyp.values())
    e_se_merged: Optional[np.ndarray] = None
    if any_se:
        e_se_merged = np.full_like(e_merged, np.nan)
        canvas_se = ev_se_by_hyp.get(canvas_hyp)
        if canvas_se is not None:
            e_se_merged[:] = canvas_se.astype(np.float64, copy=False)
        for h, st in [(hyp_names[1], "Instrumental"), (hyp_names[2], "Theory")]:
            mask = (df["ScaleType"] == st).to_numpy()
            se_h = ev_se_by_hyp.get(h)
            if se_h is not None:
                e_se_merged[mask] = se_h[mask]

    beta_grid = defaults.beta_grid()
    canvas_model = models[canvas_hyp]
    param_names = list(canvas_model.params.keys())
    param_values = [list(v) for v in canvas_model.params.values()]
    param_shape = tuple(canvas_model.param_shape)
    return e_merged, e_se_merged, beta_grid, param_names, param_values, param_shape


def _aggregate_scalar_lr(
    llr: np.ndarray,
    se: Optional[np.ndarray],
    df,
    n_ints_arr: np.ndarray,
    nmax: int = 20,
) -> dict:
    """Regional-weighted mean per ScaleType for a 1D (no β/params) LLR array.

    Returns ``{st: {"mean_lr", "mean_lr_se", "frac_gt0", "n_eff"}}`` for
    each ScaleType in ``_SCALE_TYPES``.  SE pooled via ``_pool_1d_se``
    (groups by n_ints to handle correlated log Z contributions).
    """
    result: dict = {}
    for st in _SCALE_TYPES:
        w = regional_weights(df, st, nmax=nmax)
        finite_mask = np.isfinite(llr)
        effective_w = (w * finite_mask).astype(np.float64)
        W = float(effective_w.sum())
        if W == 0:
            result[st] = {
                "mean_lr": float("nan"), "mean_lr_se": None,
                "frac_gt0": float("nan"), "n_eff": 0,
            }
            continue
        w_norm = effective_w / W
        mean_lr = float(np.nansum(w_norm * llr))
        in_use = (effective_w > 0) & finite_mask
        n_eff = int(in_use.sum())
        frac_gt0 = float((llr[in_use] > 0).sum() / n_eff) if n_eff > 0 else float("nan")
        mean_lr_se = None
        if se is not None:
            v = _pool_1d_se(se.astype(np.float64), effective_w, n_ints_arr)
            mean_lr_se = float(v) if np.isfinite(v) else None
        result[st] = {
            "mean_lr": mean_lr, "mean_lr_se": mean_lr_se,
            "frac_gt0": frac_gt0, "n_eff": n_eff,
        }
    return result


def _extract_grid_entry(by_st: dict) -> dict:
    """Convert ``aggregate_by_scale_type`` output into the summary result schema.

    Extracts the best-cell scalars from each ScaleType block into the
    plan's flat dict: ``{"mean_lr", "mean_lr_se", "frac_gt0",
    "best_beta", "best_beta_idx", "best_params", "best_param_idx", "n_eff"}``.
    ``best_beta_idx`` and ``best_param_idx`` are preserved so that
    ``run_summary --write-best-params`` can reconstruct the flat index
    into the param table without re-running the aggregation.
    """
    out: dict = {}
    for st in _SCALE_TYPES:
        best = by_st.get(st, {}).get("best", {})
        out[st] = {
            "mean_lr":       best.get("log_lr", float("nan")),
            "mean_lr_se":    best.get("log_lr_se"),
            "frac_gt0":      best.get("frac_log_lr_gt0", float("nan")),
            "best_beta":     best.get("beta", float("nan")),
            "best_beta_idx": best.get("beta_idx", -1),
            "best_params":   dict(best.get("params", {})),
            "best_param_idx": list(best.get("param_idx", ())),
            "n_eff":         best.get("n_used", 0),
        }
    return out


def _aggregate_mh_vs_uniform(
    log_lr_mh_vs_m: np.ndarray,
    llr_m_only: np.ndarray,
    mh_result: dict,
    df,
    nmax: int = 20,
) -> dict:
    """Per ScaleType: mean LLR(MH vs uniform) at MH's existing best (β, params).

    Option (b) approximation::

        LLR(MH vs uniform) ≈ LLR(MH vs M_only) + LLR(M_only vs uniform)

    The two terms use different scale-space measures (pE_step vs uniform-
    simplex), so the identity is approximate.  MH is evaluated at its own
    best (β, params) from the m_vs_mh comparison so that the ratio
    ρ = mean_LLR(MH) / mean_LLR(M_only) − 1 is interpretable.

    SE is set to None: the approximation error dominates the MC SE, and
    per-scale MH-vs-M SE is not stored in the compare pickle.
    """
    result: dict = {}
    for st in _SCALE_TYPES:
        mh_best = mh_result.get("by_scale_type", {}).get(st, {}).get("best", {})
        beta_idx = int(mh_best.get("beta_idx", -1))
        if beta_idx < 0:
            result[st] = {
                "mean_lr": float("nan"), "mean_lr_se": None,
                "frac_gt0": float("nan"),
                "best_beta": float("nan"), "best_params": {},
                "n_eff": 0,
                "approximation": "MH_vs_M + M_vs_uniform",
            }
            continue
        param_idx = tuple(int(i) for i in mh_best.get("param_idx", ()))
        idx = (slice(None), beta_idx) + param_idx
        llr_mh_vs_m_at_best = log_lr_mh_vs_m[idx]           # (n_emp,)
        llr_mh_vs_unif = llr_mh_vs_m_at_best + llr_m_only  # (n_emp,) approx

        w = regional_weights(df, st, nmax=nmax)
        finite_mask = np.isfinite(llr_mh_vs_unif)
        effective_w = (w * finite_mask).astype(np.float64)
        W = float(effective_w.sum())
        if W == 0:
            result[st] = {
                "mean_lr": float("nan"), "mean_lr_se": None,
                "frac_gt0": float("nan"),
                "best_beta": float(mh_best.get("beta", float("nan"))),
                "best_params": dict(mh_best.get("params", {})),
                "n_eff": 0,
                "approximation": "MH_vs_M + M_vs_uniform",
            }
            continue
        w_norm = effective_w / W
        mean_lr = float(np.nansum(w_norm * llr_mh_vs_unif))
        in_use = (effective_w > 0) & finite_mask
        n_eff = int(in_use.sum())
        frac_gt0 = (
            float((llr_mh_vs_unif[in_use] > 0).sum() / n_eff)
            if n_eff > 0 else float("nan")
        )
        result[st] = {
            "mean_lr":    mean_lr,
            "mean_lr_se": None,
            "frac_gt0":   frac_gt0,
            "best_beta":  float(mh_best.get("beta", float("nan"))),
            "best_params": dict(mh_best.get("params", {})),
            "n_eff":      n_eff,
            "approximation": "MH_vs_M + M_vs_uniform",
        }
    return result


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

def _fmt_se(se) -> str:
    if se is None or not np.isfinite(float(se)):
        return "         "
    return f" ±{float(se):.4f}"


def _fmt_params(params: dict) -> str:
    if not params:
        return ""
    return "  " + ", ".join(f"{k}={v}" for k, v in params.items())


def print_summary(result: dict) -> None:
    """Log one per-ScaleType table for all four vs-uniform models.

    Four rows per ScaleType (one per model), columns:
    mean LR, ±SE, frac>0, n_eff, best β, best params (where applicable).
    """
    fitness_name = result.get("fitness_name", "?")
    info(f"[summary] {fitness_name}  (m_only_source={result.get('m_only_source','?')})")
    header = (
        f"  {'model':<26s}  {'mean LR':>8s}  {'±SE':>8s}  "
        f"{'frac>0':>6s}  {'n_eff':>5s}  {'β':>6s}  params"
    )
    for st in result.get("scale_types", _SCALE_TYPES):
        blk = result.get("by_scale_type", {}).get(st)
        if blk is None:
            continue
        info(f"  {st}:")
        info(header)

        def _row(label: str, entry: dict, has_beta: bool) -> None:
            lr     = entry.get("mean_lr", float("nan"))
            se_str = _fmt_se(entry.get("mean_lr_se"))
            frac   = entry.get("frac_gt0", float("nan"))
            n_eff  = entry.get("n_eff", 0)
            lr_str = f"{lr:+.4f}" if np.isfinite(lr) else "    nan "
            frac_str = f"{frac:.3f}" if np.isfinite(frac) else "   nan"
            if has_beta:
                beta = entry.get("best_beta", float("nan"))
                beta_str = f"{beta:.3g}" if np.isfinite(beta) else "  nan"
                params_str = _fmt_params(entry.get("best_params", {}))
            else:
                beta_str = "      "
                params_str = ""
            info(
                f"  {label:<26s}  {lr_str}  {se_str}  "
                f"{frac_str}  {n_eff:5d}  {beta_str:>6s}{params_str}"
            )

        _row("M_only vs uniform",        blk["M_only_vs_uniform"],     has_beta=False)
        _row("IS_only vs uniform",       blk.get("IS_only_vs_uniform",   {}), has_beta=False)
        _row("MC_only vs uniform",       blk.get("MC_only_vs_uniform",   {}), has_beta=False)
        _row("H_only vs uniform",        blk["H_only_vs_uniform"],      has_beta=True)
        _row("H_IS vs uniform",          blk["H_IS_vs_uniform"],        has_beta=True)
        _row("MH vs uniform (≈)",        blk["MH_vs_uniform"],          has_beta=True)
        _row("MH_simplex vs uniform",    blk.get("MH_simplex_vs_uniform", {}), has_beta=True)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

# Process-level memo: the vs-uniform aggregation for a given
# (fitness, m_only_source, z_policy, nmax) is identical for the life of a
# process (no upstream Z/evidence is regenerated during a `figs` run), yet
# many SI figures request the same fitness repeatedly.  Caching it in memory
# turns dozens of recomputes into one per fitness.  `redo=True` refreshes it.
_SUMMARY_MEMO: dict = {}


def summary_for_fitness(
    fitness_name: str,
    *,
    m_only_source: str = "canonical",
    z_policy: str = "default",
    redo: bool = False,
    jobs: int = 1,
    nmax: int = 20,
) -> dict:
    """Run all four vs-uniform summaries for one fitness.

    Loads cached per-scale evidence for each model, adds back ``log V``
    to convert to LLR-vs-uniform, and aggregates per ScaleType.  MH uses
    the option-(b) approximation (LLR_MH ≈ LLR_MH_vs_M + LLR_M_vs_unif).

    The m_vs_mh compare pickle must already exist; this stage does not
    trigger upstream recomputation.  Run
    ``pipeline.py compare --comparison m_vs_mh`` first if needed.

    Parameters
    ----------
    fitness_name      : must match an enabled fitness in models.yaml
    m_only_source  : ``"canonical"`` (default) or ``"kde"``
    z_policy       : Z-source routing policy (default: ``"default"``)
    redo           : force a recompute and refresh the in-process memo. The
                     aggregation is otherwise computed once per process for a
                     given (fitness, source, policy, nmax) and memoised in memory
    jobs, nmax     : forwarded to per_scale_evidence loaders

    Returns
    -------
    Summary result dict (schema documented in ``run_summary``).
    """
    memo_key = (fitness_name, m_only_source, z_policy, nmax)
    if not redo and memo_key in _SUMMARY_MEMO:
        return _SUMMARY_MEMO[memo_key]

    key = f"{fitness_name}__{m_only_source}__{z_policy}"

    def _compute() -> dict:
        mh_pkl = _load_m_vs_mh_result(fitness_name, z_policy)

        df = load_all_scales()
        n_ints_arr = df["n_ints"].to_numpy()

        with stage(f"summary[{fitness_name}]: log V per scale"):
            log_v = _build_log_v_per_scale(df, nmax=nmax)

        # ---- M_only vs uniform ----------------------------------------
        with stage(f"summary[{fitness_name}]: M_only vs uniform"):
            e_m, e_m_se = per_scale_evidence_M_only(
                source=m_only_source, redo=False, nmax=nmax, return_se=True,
            )
        llr_m_only = e_m.astype(np.float64) + log_v              # (n_emp,)
        by_st_m_only = _aggregate_scalar_lr(
            llr_m_only, e_m_se, df, n_ints_arr, nmax=nmax,
        )

        # ---- IS_only vs uniform ---------------------------------------
        # Always recompute (redo=True): cheap, and Z may have been generated
        # after a first summary run that wrote an all-NaN cache.
        with stage(f"summary[{fitness_name}]: IS_only vs uniform"):
            e_is_only, e_is_only_se = per_scale_evidence_M_only(
                source="canonical_is", redo=True, nmax=nmax, return_se=True,
            )
        llr_is_only = e_is_only.astype(np.float64) + log_v
        by_st_is_only = _aggregate_scalar_lr(
            llr_is_only, e_is_only_se, df, n_ints_arr, nmax=nmax,
        )

        # ---- MC_only vs uniform ---------------------------------------
        with stage(f"summary[{fitness_name}]: MC_only vs uniform"):
            e_mc_only, e_mc_only_se = per_scale_evidence_M_only(
                source="canonical_mc", redo=True, nmax=nmax, return_se=True,
            )
        llr_mc_only = e_mc_only.astype(np.float64) + log_v
        by_st_mc_only = _aggregate_scalar_lr(
            llr_mc_only, e_mc_only_se, df, n_ints_arr, nmax=nmax,
        )

        # ---- H_only vs uniform ----------------------------------------
        with stage(f"summary[{fitness_name}]: H_only vs uniform"):
            e_h, e_h_se, beta_grid, h_pnames, h_pvals, h_pshape = \
                _load_merged_evidence(
                    "H_only", fitness_name, z_policy=z_policy, jobs=jobs, nmax=nmax,
                    redo=redo,
                )
        # LLR vs uniform = evidence + log V; V is deterministic so SE unchanged.
        n_extra_dims = e_h.ndim - 1  # n_β + len(param_shape) axes
        log_v_b = log_v.reshape((-1,) + (1,) * n_extra_dims)
        llr_h_only = e_h + log_v_b
        by_st_h_raw = aggregate_by_scale_type(
            llr_h_only, beta_grid, h_pshape,
            h_pnames, h_pvals, free_param_count(h_pvals),
            nmax=nmax, log_lr_per_scale_se=e_h_se,
        )
        by_st_h_only = _extract_grid_entry(by_st_h_raw)

        # ---- H_IS vs uniform ------------------------------------------
        with stage(f"summary[{fitness_name}]: H_IS vs uniform"):
            e_his, e_his_se, _, his_pnames, his_pvals, his_pshape = \
                _load_merged_evidence(
                    "H_IS", fitness_name, z_policy=z_policy, jobs=jobs, nmax=nmax,
                    redo=redo,
                )
        n_extra_dims_his = e_his.ndim - 1
        log_v_b_his = log_v.reshape((-1,) + (1,) * n_extra_dims_his)
        llr_h_is = e_his + log_v_b_his
        by_st_his_raw = aggregate_by_scale_type(
            llr_h_is, beta_grid, his_pshape,
            his_pnames, his_pvals, free_param_count(his_pvals),
            nmax=nmax, log_lr_per_scale_se=e_his_se,
        )
        by_st_h_is = _extract_grid_entry(by_st_his_raw)

        # ---- MH_simplex vs uniform (exact) ----------------------------
        with stage(f"summary[{fitness_name}]: MH_simplex vs uniform"):
            e_mhs, e_mhs_se, _, mhs_pnames, mhs_pvals, mhs_pshape = \
                _load_merged_evidence(
                    "MH_simplex", fitness_name, z_policy=z_policy, jobs=jobs, nmax=nmax,
                    redo=redo,
                )
        n_extra_dims_mhs = e_mhs.ndim - 1
        log_v_b_mhs = log_v.reshape((-1,) + (1,) * n_extra_dims_mhs)
        llr_mhs = e_mhs + log_v_b_mhs
        by_st_mhs_raw = aggregate_by_scale_type(
            llr_mhs, beta_grid, mhs_pshape,
            mhs_pnames, mhs_pvals, free_param_count(mhs_pvals),
            nmax=nmax, log_lr_per_scale_se=e_mhs_se,
        )
        by_st_mh_simplex = _extract_grid_entry(by_st_mhs_raw)

        # ---- MH vs uniform (option-b approximation) --------------------
        log_lr_mh_vs_m = mh_pkl["log_lr_per_scale"].astype(np.float64)
        by_st_mh = _aggregate_mh_vs_uniform(
            log_lr_mh_vs_m, llr_m_only, mh_pkl, df, nmax=nmax,
        )

        # Build final per-ScaleType block (schema v2: three new keys).
        by_scale_type: dict = {
            st: {
                "M_only_vs_uniform":     by_st_m_only[st],
                "IS_only_vs_uniform":    by_st_is_only[st],
                "MC_only_vs_uniform":    by_st_mc_only[st],
                "H_only_vs_uniform":     by_st_h_only[st],
                "H_IS_vs_uniform":       by_st_h_is[st],
                "MH_vs_uniform":         by_st_mh[st],
                "MH_simplex_vs_uniform": by_st_mh_simplex[st],
            }
            for st in _SCALE_TYPES
        }

        return {
            "fitness_name":     fitness_name,
            "m_only_source": m_only_source,
            "z_policy":      z_policy,
            "scale_types":   _SCALE_TYPES,
            "by_scale_type": by_scale_type,
            # Param meta for write_best_params: one entry per fitness-based hyp family.
            # Prefixed with '_' to signal internal use; not part of the public schema.
            "_h_only_meta":    {"param_shape": h_pshape, "param_names": h_pnames, "param_values": h_pvals},
            "_h_is_meta":      {"param_shape": his_pshape, "param_names": his_pnames, "param_values": his_pvals},
            "_mh_simplex_meta": {"param_shape": mhs_pshape, "param_names": mhs_pnames, "param_values": mhs_pvals},
        }

    # Always recompute the aggregation (cheap; keeps metrics current).
    result = load_or_compute("summary", key, _compute, redo=True, ext="pkl")
    print_summary(result)
    _SUMMARY_MEMO[memo_key] = result
    return result


_BEST_PARAMS_HYP_FAMILIES = ("H_only", "H_IS", "MH_simplex")
_BEST_PARAMS_HYP_META_KEY = {
    "H_only":     "_h_only_meta",
    "H_IS":       "_h_is_meta",
    "MH_simplex": "_mh_simplex_meta",
}
_BEST_PARAMS_VS_UNIFORM_KEY = {
    "H_only":     "H_only_vs_uniform",
    "H_IS":       "H_IS_vs_uniform",
    "MH_simplex": "MH_simplex_vs_uniform",
}


def _write_best_params_yaml(all_results: Dict[str, dict]) -> None:
    """Write `Cache/summary/best_params.yaml` from the aggregated summary results.

    For each (ScaleType, fitness, hyp_family) extracts the best-fit
    (beta_index, beta_value, params, params_shape_indices, params_flat_index, llr)
    from the summary result dict.  M_only entries carry null for all param
    fields since it has no β sweep.  NaN numerics serialise as `.nan`.
    """
    import yaml
    from cache import cache_path

    _PHYS_SCALE_TYPES = ("Vocal", "Instrumental", "Theory")

    out: dict = {}
    for st in _PHYS_SCALE_TYPES:
        out[st] = {}
        for fitness_name, result in all_results.items():
            out[st][fitness_name] = {}
            by_st = result.get("by_scale_type", {})

            for hyp in _BEST_PARAMS_HYP_FAMILIES:
                meta = result.get(_BEST_PARAMS_HYP_META_KEY[hyp], {})
                param_shape = meta.get("param_shape", ())
                param_names = meta.get("param_names", [])
                param_values = meta.get("param_values", [])
                vs_key = _BEST_PARAMS_VS_UNIFORM_KEY[hyp]
                entry = by_st.get(st, {}).get(vs_key, {})

                beta_idx = int(entry.get("best_beta_idx", -1))
                param_idx = list(entry.get("best_param_idx", []))
                beta_val  = float(entry.get("best_beta", float("nan")))
                params    = dict(entry.get("best_params", {}))
                llr       = float(entry.get("mean_lr", float("nan")))

                if beta_idx < 0:
                    # No data for this cell.
                    out[st][fitness_name][hyp] = {
                        "beta_index": None, "beta_value": None,
                        "params": None, "params_shape_indices": None,
                        "params_flat_index": None,
                        "llr": float("nan"),
                    }
                    continue

                if param_shape:
                    params_flat = int(np.ravel_multi_index(param_idx, param_shape))
                else:
                    params_flat = 0

                # Coerce param values to native Python floats for yaml serialisation.
                params_native = {k: float(v) for k, v in params.items()}

                out[st][fitness_name][hyp] = {
                    "beta_index":         beta_idx,
                    "beta_value":         beta_val,
                    "params":             params_native,
                    "params_shape_indices": param_idx,
                    "params_flat_index":  params_flat,
                    "llr":                llr,
                }

            # M_only: no β, no fitness params.
            m_entry = by_st.get(st, {}).get("M_only_vs_uniform", {})
            m_llr   = float(m_entry.get("mean_lr", float("nan")))
            out[st][fitness_name]["M_only"] = {
                "beta_index": None, "beta_value": None,
                "params": None, "params_shape_indices": None,
                "params_flat_index": None,
                "llr": m_llr,
            }

    path = cache_path("summary", "best_params", ext="yaml")
    with open(path, "w") as fh:
        yaml.safe_dump(out, fh, default_flow_style=False, allow_unicode=True)
    info(f"[summary] wrote best_params → {path}")


def run_summary(
    *,
    only: Optional[Iterable[str]] = None,
    m_only_source: str = "canonical",
    z_policy: str = "default",
    redo: bool = False,
    jobs: int = 1,
    nmax: int = 20,
    write_best_params: bool = False,
) -> Dict[str, dict]:
    """Run ``summary_for_fitness`` for every enabled fitness (or the ``only`` subset).

    Returns ``{fitness_name: result_dict}`` and writes one pickle per fitness
    under ``Cache/summary/``.

    Result schema (per fitness, schema v2)::

        {
            "fitness_name":     str,
            "m_only_source": str,
            "z_policy":      str,
            "scale_types":   ("All", "Vocal", "Instrumental", "Theory"),
            "by_scale_type": {
                st: {
                    "M_only_vs_uniform": {
                        "mean_lr": float, "mean_lr_se": float | None,
                        "frac_gt0": float, "n_eff": int,
                    },
                    "IS_only_vs_uniform":  {# same shape as M_only},
                    "MC_only_vs_uniform":  {# same shape as M_only},
                    "H_only_vs_uniform": {
                        "mean_lr": float, "mean_lr_se": float | None,
                        "frac_gt0": float, "best_beta": float,
                        "best_params": dict, "n_eff": int,
                    },
                    "H_IS_vs_uniform":       {# same shape as H_only},
                    "MH_vs_uniform":         {# same shape as H_only,
                                              "approximation": "MH_vs_M + M_vs_uniform"},
                    "MH_simplex_vs_uniform": {# same shape as H_only; exact},
                }
            }
        }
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

    out: Dict[str, dict] = {}
    for name in fitnesses:
        out[name] = summary_for_fitness(
            name,
            m_only_source=m_only_source,
            z_policy=z_policy,
            redo=redo,
            jobs=jobs,
            nmax=nmax,
        )

    if write_best_params:
        _write_best_params_yaml(out)

    return out

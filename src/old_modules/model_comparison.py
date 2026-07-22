"""One-shot model comparison across every enabled cost function.

MIGRATION (post-restructure archive sweep):
    Legacy. Replaced by ``src/compare/`` (Flow A, Flow B, Flow C):

        legacy                                  new
        ──────                                  ───
        reference='mh'                      →   compare.flow_a.compare_flow_a
        reference='h_only'                  →   compare.decomposed.compare_flow_b
        reference='h_vs_m'                  →   compare.decomposed.compare_flow_b (same)
        (no legacy equivalent)              →   compare.decomposed.compare_flow_c

    Result schema is cleaner — see
    ``src/compare/SCHEMA_CHANGES_FOR_FIGURES.md`` for the key map.

    Remaining consumers:
      - ``src/figs/paper_figs.py`` (fig4 panels B, D — see their
        own MIGRATION blocks).
      - ``src/pipeline.py`` ``model_comparison`` subcommand
        (``cmd_model_comparison``).

    Archive once both consumers migrate to ``compare/``.

Once Z' has been estimated (or shipped via the legacy artifacts), this
module is the rest of the pipeline.  For every enabled cost it:

1. Loads the per-scale empirical cost under both interval algorithms
   (``first`` for Vocal/Instrumental, ``circular`` for Theory).
2. Loads log Z' for the hypothesis routed to each ScaleType (see
   ``reference`` below).  The source (legacy / cpp) is resolved per
   (cost, hypothesis) by ``z_source.resolve_z_source`` from the
   selected ``z_policy``.
3. Forms

       log_LR(scale, β, params) = -β·cost(scale, params) - log Z(β, params, n_ints)

   routed per scale to the matching hypothesis.
4. Aggregates with regional weights to a `(n_β, *param_shape)` array
   per ScaleType, picks `argmax`, and dumps per-scale log-LR at that
   best (β, params).

Hypothesis routing depends on ``reference``:

* ``reference='mh'`` (default) — Melody+Harmony reference measure.
  Vocal/Instrumental scales route to ``MH_default``; Theory scales
  route to ``MH_octave``.  Reports LR of MH against M_only.
* ``reference='h_only'`` — Harmony-only reference measure.  Each
  ScaleType routes to its scale-type-specific H_only hypothesis
  (``H_only_Vocal``, ``H_only_Instrumental``, ``H_only_Theory``)
  because the R | N bootstrap pool is scale-type-specific (see
  ``paper/methodology_audit.md`` §B).  Reports H_only against the
  uniform-on-truncated-simplex reference.
* ``reference='h_vs_m'`` — Same H_only_* hypothesis routing as
  ``h_only``, post-processed by subtracting per-scale
  ``log V + log p_M(S)`` to yield an H_only-over-M_only LR.
  ``log p_M(S)`` comes from melody_density's option B
  (product-on-simplex) cache for every empirical scale; Theory cells
  use single R=1200, V/I cells use the V-tilted bootstrap-pool
  importance sampler so M_only sits on the same support as H_only.
  See ``paper/methodology_audit.md`` §F for the c-truncation caveat
  (we hard-code ``c = 0``).

Output (one pickle per (cost, reference), under
``_cache/model_comparison/``):

    {cost_name}__{reference}.pkl  →  {
        'reference':       'mh' | 'h_only',
        'param_names':      [str],
        'param_values':     [list],
        'beta_grid':        ndarray (n_β,),
        'scale_types':      ('All', 'Vocal', 'Instrumental', 'Theory'),
        'log_lr_grid':      {scale_type: ndarray (n_β, *param_shape)},
        'log_lr_se_grid':   {scale_type: ndarray (n_β, *param_shape)} | None,
        'se_available':     bool,
        'n_free_params':    int   (count of varied params + 1 for β; used in BIC),
        'best':             {scale_type: {
            'best_log_lr', 'best_log_lr_se',
            'beta_idx', 'beta', 'param_idx', 'params',
            'log_lr',     # (n_scales,) per-scale LR at best (β, params)
            'log_lr_se',  # (n_scales,) per-scale SE   (= cell SE; None if unavailable)
            'weight',     # (n_scales,) regional weights used in the mean
            'n_used', 'n_log_lr_gt0', 'frac_log_lr_gt0',
            'n_log_lr_gt_se', 'frac_log_lr_gt_se',
            'bic_delta', 'n_free_params',
        }},
    }

SE propagation is enabled automatically when every loaded ``(ScaleType,
n_ints)`` cell carries a batch-pooled SE (i.e. when the Z source is
``cpp`` or ``python``).  The legacy artifact has no SE, so an
``always-old`` policy yields ``se_available=False`` and the SE-derived
columns are left as ``NaN``/``None``.
"""
from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np
from scipy.stats import norm

from cache import load_or_compute
from config import (
    CostFnSpec, compose, load_costs, load_defaults, load_hypotheses,
)
from cost_functions import CostModel
from per_scale_costs import empirical_costs
from scales import load_all_scales
from log import info, stage
from weights import regional_weights
from z_source import load_log_z_with_se, resolve_z_source


SCALE_TYPES: Tuple[str, ...] = ("All", "Vocal", "Instrumental", "Theory")

# Per-ScaleType hypothesis routing.  "All" is excluded — it's an
# aggregate over the other three and uses each scale's own routing.
_PER_TYPE: Tuple[str, ...] = ("Vocal", "Instrumental", "Theory")

_REFERENCES = ("mh", "h_only", "h_vs_m")
_HYP_BY_REFERENCE: Dict[str, Dict[str, str]] = {
    "mh": {
        "Vocal":        "MH_default",
        "Instrumental": "MH_default",
        "Theory":       "MH_octave",
    },
    "h_only": {
        "Vocal":        "H_only_Vocal",
        "Instrumental": "H_only_Instrumental",
        "Theory":       "H_only_Theory",
    },
    # h_vs_m: H_only / M_only LR.  Same H_only_* hypothesis routing as
    # `h_only`, post-processed by subtracting log V + log p_M(S) per scale.
    # See paper/methodology_audit.md §F for the c-truncation caveat.
    "h_vs_m": {
        "Vocal":        "H_only_Vocal",
        "Instrumental": "H_only_Instrumental",
        "Theory":       "H_only_Theory",
    },
}


# --- Public API ------------------------------------------------------------

def run_model_comparison(
    *,
    only: Iterable[str] | None = None,
    redo: bool = False,
    jobs: int = 1,
    reference: str = "mh",
    z_policy: str = "default",
    nmax: int = 20,
) -> Dict[str, dict]:
    """Run model comparison for every enabled cost (or the ``only`` subset).

    Returns ``{cost_name: result_dict}`` and writes one pickle per cost
    keyed ``<cost>__<reference>.pkl``.
    """
    if reference not in _REFERENCES:
        raise ValueError(
            f"reference must be one of {_REFERENCES}; got {reference!r}"
        )

    costs = load_costs(include_disabled=False)
    if only is not None:
        only_set = set(only)
        unknown = sorted(only_set - costs.keys())
        if unknown:
            raise KeyError(
                f"unknown cost(s): {unknown}; known: {sorted(costs)}"
            )
        costs = {k: v for k, v in costs.items() if k in only_set}

    hyps = load_hypotheses(include_disabled=True)
    routing = _HYP_BY_REFERENCE[reference]
    missing = [h for h in routing.values() if h not in hyps]
    if missing:
        raise KeyError(
            f"models.yaml must define hypothesis/-es {missing} for "
            f"reference={reference!r}"
        )

    out: Dict[str, dict] = {}
    for name, spec in costs.items():
        hyp_by_st = {st: hyps[routing[st]] for st in _PER_TYPE}
        out[name] = compare_one(
            spec,
            hyp_by_st=hyp_by_st,
            reference=reference,
            redo=redo, jobs=jobs, z_policy=z_policy, nmax=nmax,
        )
    return out


def load_cost_arrays(
    cost_spec: CostFnSpec,
    *,
    hyp_by_st: Dict[str, object],
    jobs: int = 1,
    z_policy: str = "default",
) -> dict:
    """Load every per-scale array needed to evaluate one cost function.

    ``hyp_by_st`` maps each per-type ScaleType (``Vocal``, ``Instrumental``,
    ``Theory``) to its ``HypothesisSpec``.  Two hypotheses may share the
    same octave-ness (e.g. under ``reference='h_only'`` Vocal and
    Instrumental are both non-octave but pull from different reference
    pools).  Empirical costs depend only on octave-ness, so they are
    deduplicated; log Z is loaded per ScaleType.

    The Z source is resolved per (cost, hypothesis) from ``z_policy``
    via ``z_source.resolve_z_source``.
    """
    defaults = load_defaults()
    n_ints_list = list(defaults.n_ints)
    beta_grid = defaults.beta_grid()

    models_by_st: Dict[str, CostModel] = {
        st: compose(cost_spec, hyp_by_st[st]) for st in _PER_TYPE
    }
    # Empirical costs depend only on octave-ness; pick one representative
    # model per octave bucket so we don't recompute identical arrays.
    rep_by_octave: Dict[bool, CostModel] = {}
    for st in _PER_TYPE:
        rep_by_octave.setdefault(bool(models_by_st[st].octave), models_by_st[st])

    df = load_all_scales()
    costs_by_octave: Dict[bool, np.ndarray] = {}
    meta = None
    for octave, model in rep_by_octave.items():
        costs_arr, meta_one = empirical_costs(model, redo=False, jobs=jobs)
        costs_by_octave[octave] = costs_arr
        if meta is None:
            meta = meta_one

    # log Z per ScaleType (its own hypothesis -> resolve source per-call).
    # Skip (st, n) pairs with no empirical scales -- e.g. Vocal at n_ints=11.
    # `export_for_cpp.py` skips the same cells, so the cpp cache will not
    # have artifacts for them; loading would raise FileNotFoundError.  The
    # downstream loops in `weighted_log_lr_grid` and the per-scale LR loop
    # never index logZ_by_st[st][n] for an (st, n) with zero scales, so
    # omitting these keys is safe.
    #
    # Lenient mode: if the cpp Z cache for a present (st, n) cell is
    # missing entirely (FileNotFoundError from `load_log_z`), we skip
    # that cell and continue.  Scales falling in skipped cells get
    # excluded from the weighted-mean LLR via `has_z_per_scale` (folded
    # into `in_range` below).  A complete / partial / none summary is
    # printed per (cost, ScaleType).
    logZ_by_st: Dict[str, Dict[int, np.ndarray]] = {}
    # Per-cell SE, parallel to logZ_by_st.  Entry is None if the source has
    # no batch-pooled SE (currently only `legacy`).  When *any* loaded cell
    # is None, downstream code falls back to mean-only reporting.
    logZ_se_by_st: Dict[str, Dict[int, "np.ndarray | None"]] = {}
    sources_used: Dict[str, str] = {}
    missing_z: Dict[str, list] = {}
    n_present_by_st: Dict[str, set] = {
        st: {
            n for n in n_ints_list
            if int(((df["ScaleType"] == st) & (df["n_ints"] == n)).sum()) > 0
        }
        for st in _PER_TYPE
    }
    for st in _PER_TYPE:
        model = models_by_st[st]
        src = resolve_z_source(
            cost_name=model.cost_name,
            hypothesis_name=model.hypothesis_name,
            policy=z_policy,
        )
        sources_used[st] = src
        logZ_by_st[st] = {}
        logZ_se_by_st[st] = {}
        miss: list = []
        for n in n_ints_list:
            if n not in n_present_by_st[st]:
                continue
            try:
                mean, se = load_log_z_with_se(model, n, source=src)
            except FileNotFoundError:
                miss.append(n)
                continue
            logZ_by_st[st][n] = mean
            logZ_se_by_st[st][n] = se
        if miss:
            missing_z[st] = sorted(miss)

    info("z sources:")
    for st in _PER_TYPE:
        info(f"  {st:<13s} {hyp_by_st[st].name} -> {sources_used[st]}")

    if missing_z:
        info("Z cache: PARTIAL (running on the subset of scales with Z available)")
        for st in _PER_TYPE:
            present_n = sorted(n_present_by_st[st])
            miss_n = missing_z.get(st, [])
            if not miss_n:
                info(f"  {st:<13s} complete ({len(present_n)} n_ints)")
            elif set(miss_n) == set(present_n):
                info(
                    f"  {st:<13s} NONE found "
                    f"(all {len(present_n)} n_ints missing: {miss_n}) "
                    f"-- ScaleType will be dropped"
                )
            else:
                info(
                    f"  {st:<13s} partial -- "
                    f"{len(present_n) - len(miss_n)}/{len(present_n)} n_ints "
                    f"present, missing n={miss_n}"
                )
    else:
        info("Z cache: complete (all (ScaleType, n_ints) cells)")

    n_ints_arr = meta["n_ints"].to_numpy().astype(int)
    scale_type_arr = meta["ScaleType"].to_numpy()
    octave_by_st = {st: bool(models_by_st[st].octave) for st in _PER_TYPE}

    in_range = np.isin(n_ints_arr, n_ints_list)
    # Drop scales whose (ScaleType, n_ints) cell has no Z available so they
    # never enter the weighted mean or the per-scale LR loop.
    has_z_per_scale = np.zeros(len(meta), dtype=bool)
    for i in range(len(meta)):
        st_i = scale_type_arr[i]
        if st_i not in _PER_TYPE:
            continue
        n_i = int(n_ints_arr[i])
        if n_i in logZ_by_st.get(st_i, {}):
            has_z_per_scale[i] = True
    in_range = in_range & has_z_per_scale

    # SE-aware reporting requires every loaded (st, n) cell to carry an SE.
    # Any None entry (legacy source) disables SE propagation cleanly.
    se_available = all(
        logZ_se_by_st[st][n] is not None
        for st in _PER_TYPE
        for n in logZ_se_by_st[st]
    ) and any(logZ_se_by_st[st] for st in _PER_TYPE)

    return {
        "cost_spec": cost_spec,
        "df": df,
        "meta": meta,
        "costs_by_octave": costs_by_octave,
        "logZ_by_st": logZ_by_st,
        "logZ_se_by_st": logZ_se_by_st,
        "se_available": se_available,
        "beta_grid": beta_grid,
        "n_ints_list": n_ints_list,
        "param_shape": tuple(next(iter(models_by_st.values())).param_shape),
        "scale_type_arr": scale_type_arr,
        "n_ints_arr": n_ints_arr,
        "in_range": in_range,
        "octave_by_st": octave_by_st,
        "sources_used": sources_used,
        "missing_z": missing_z,
        "n_present_by_st": {st: sorted(v) for st, v in n_present_by_st.items()},
    }


def weighted_log_lr_grid(bundle: dict, weight: np.ndarray) -> np.ndarray:
    """Weighted-mean log-LR per (β, params) under an arbitrary per-scale weight.

    `weight[i]` is a non-negative number per empirical scale.  Scales
    whose `n_ints` lies outside the configured grid are dropped (their
    weight is treated as zero).  Each scale pulls its cost from the
    octave bucket matching its ScaleType's hypothesis and its log Z
    from the ScaleType-specific reference.

    Returns an array of shape `(n_β, *param_shape)`.  All-NaN if the
    total weight is zero.

    The math:
        weighted_mean log-LR  =  Σ_i w_i (-β·c_i - logZ_{n_i}) / Σ_i w_i
    is collapsed per (n_ints, ScaleType) into a single tensordot so the
    cost is O(n_scales · n_params + n_ints · n_β · n_params · |ST|).
    """
    beta_grid = bundle["beta_grid"]
    param_shape = bundle["param_shape"]
    grid_shape = (beta_grid.size,) + param_shape

    weight = np.asarray(weight, dtype=float) * bundle["in_range"]
    w_sum_total = float(weight.sum())
    if w_sum_total == 0.0:
        return np.full(grid_shape, np.nan)

    w_norm = weight / w_sum_total
    n_ints_arr = bundle["n_ints_arr"]
    scale_type_arr = bundle["scale_type_arr"]
    octave_by_st = bundle["octave_by_st"]
    beta_shaped = beta_grid.reshape((-1,) + (1,) * len(param_shape))

    acc = np.zeros(grid_shape, dtype=float)
    for n in bundle["n_ints_list"]:
        for st in _PER_TYPE:
            mask = (n_ints_arr == n) & (scale_type_arr == st) & (w_norm > 0)
            if not mask.any():
                continue
            costs_arr = bundle["costs_by_octave"][octave_by_st[st]][mask]
            valid = ~np.isnan(costs_arr).reshape(costs_arr.shape[0], -1).any(axis=1)
            if not valid.any():
                continue
            costs_arr = costs_arr[valid]
            w_sub = w_norm[mask][valid]

            cost_weighted_sum = np.tensordot(w_sub, costs_arr, axes=(0, 0))
            w_sub_sum = float(w_sub.sum())

            logZ = bundle["logZ_by_st"][st][n]
            acc += -beta_shaped * cost_weighted_sum - w_sub_sum * logZ
    return acc


def weighted_log_lr_se_grid(bundle: dict, weight: np.ndarray) -> np.ndarray:
    """Per-(β, params) SE on the weighted-mean log-LR.

    log Z' noise is shared across every empirical scale that falls in the
    same (ScaleType, n_ints) cell, so the mean-LLR variance is

        Var(mean_LLR) = Σ_cells (W_cell / W_total)² · SE(log Z'_cell)²

    *not* Var(mean_LLR) = SE² / n_scales.  Adding scales inside a cell
    does not reduce the cell's contribution to the variance; only spreading
    weight across more cells does.

    Returns ``sqrt(Var)`` of shape ``(n_β, *param_shape)``.  All-NaN if
    SE is unavailable (legacy source) or no weight falls on any cell.
    """
    if not bundle.get("se_available", False):
        beta_grid = bundle["beta_grid"]
        param_shape = bundle["param_shape"]
        return np.full((beta_grid.size,) + param_shape, np.nan)

    beta_grid = bundle["beta_grid"]
    param_shape = bundle["param_shape"]
    grid_shape = (beta_grid.size,) + param_shape

    weight = np.asarray(weight, dtype=float) * bundle["in_range"]
    w_sum_total = float(weight.sum())
    if w_sum_total == 0.0:
        return np.full(grid_shape, np.nan)

    w_norm = weight / w_sum_total
    n_ints_arr = bundle["n_ints_arr"]
    scale_type_arr = bundle["scale_type_arr"]
    octave_by_st = bundle["octave_by_st"]
    costs_by_octave = bundle["costs_by_octave"]
    logZ_se_by_st = bundle["logZ_se_by_st"]

    var = np.zeros(grid_shape, dtype=float)
    for n in bundle["n_ints_list"]:
        for st in _PER_TYPE:
            mask = (n_ints_arr == n) & (scale_type_arr == st) & (w_norm > 0)
            if not mask.any():
                continue
            costs_arr = costs_by_octave[octave_by_st[st]][mask]
            valid = ~np.isnan(costs_arr).reshape(costs_arr.shape[0], -1).any(axis=1)
            if not valid.any():
                continue
            w_sub_sum = float(w_norm[mask][valid].sum())
            se_cell = logZ_se_by_st[st][n]
            var += (w_sub_sum ** 2) * (se_cell ** 2)
    return np.sqrt(var)


# Option B cache name parts.  Must match the cache key written by
# `cmd_melody_density` in `pipeline.py`.  If you regenerate option B with
# different MC settings, bump these and rerun.
_OPTION_B_NS = 1000
_OPTION_B_NB = 200


def _h_vs_m_corrections(
    df,
    n_ints_arr: np.ndarray,
    scale_type_arr: np.ndarray,
    in_range: np.ndarray,
    *,
    nmax: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-scale H_only-over-M_only offsets: ``log V`` and ``log p_M(S)``.

    M_only density via option B (product-on-simplex ``q_I``), loaded
    from ``_cache/melody_density/option_B_all__ns{...}__nb{...}__nmax{...}.pkl``.
    The pickle holds per-scale ``log q_I`` for every empirical scale
    (Vocal+Instrumental+Theory); we look up by ScaleID.

    For each empirical scale ``i`` with ``in_range[i] == True``:

    * ``Theory``: ``log V = log V(R=1200, c=0, N_I)`` analytic.
    * ``Vocal`` / ``Instrumental``: ``log V = log E_R[V(R, c=0, N_I)]``
      over the cached ``R_bootstrap_pool``.

    ``log p_M(S)`` comes from the option-B pickle in both cases.

    Returns ``(log_V, log_p_M, correction)`` of length ``len(df)``.
    ``correction = log_V + log_p_M``; entries are ``NaN`` for scales
    outside ``in_range`` and ``-inf`` for scales whose ``log p_M`` is
    ``-inf`` (e.g. an interval outside the support of ``P_E``).  Note
    that under option B the ``log V`` factor cancels analytically inside
    ``log p_M`` (which contains ``-log Z_q`` with ``Z_q`` proportional to
    V); the explicit ``log V + log p_M`` form is kept here for parity
    with the existing reporting block.

    See paper/methodology_audit.md §F for the c-truncation caveat —
    we hard-code ``c = 0`` here.
    """
    import pickle
    from pathlib import Path

    from melody_density import log_simplex_volume
    from R_pool import R_bootstrap_pool

    n = len(df)
    log_V = np.full(n, np.nan)
    log_pM = np.full(n, np.nan)

    cache_name = (
        f"option_B_all__ns{_OPTION_B_NS}__nb{_OPTION_B_NB}__nmax{nmax}.pkl"
    )
    cache_path = (
        Path(__file__).resolve().parent / "_cache" / "melody_density" / cache_name
    )
    sid_to_log_pM: Dict[str, float] = {}
    if cache_path.exists():
        with open(cache_path, "rb") as f:
            pkl = pickle.load(f)
        sid_to_log_pM = {
            str(sid): float(lp)
            for sid, lp in zip(pkl["ScaleID"], pkl["log_density"])
        }
    else:
        info(
            f"WARNING: h_vs_m: missing {cache_name} -- "
            "every scale's log p_M will be NaN. "
            "Run `pipeline.py melody_density --only B` first."
        )

    logV_cache_theory: Dict[int, float] = {}
    logV_cache_vi: Dict[Tuple[int, str], float] = {}
    scale_ids = df["ScaleID"].to_numpy() if "ScaleID" in df.columns else None

    for i in range(n):
        if not in_range[i]:
            continue
        st = scale_type_arr[i]
        n_i = int(n_ints_arr[i])
        if st == "Theory":
            lv = logV_cache_theory.get(n_i)
            if lv is None:
                lv = log_simplex_volume(n_i, R=1200.0, c=0.0)
                logV_cache_theory[n_i] = lv
            log_V[i] = lv
        elif st in ("Vocal", "Instrumental"):
            key = (n_i, st)
            lv = logV_cache_vi.get(key)
            if lv is None:
                R_values, probs = R_bootstrap_pool(n_i, st, nmax)
                lv = log_simplex_volume(
                    n_i, c=0.0, R_pool=(R_values, probs),
                )
                logV_cache_vi[key] = lv
            log_V[i] = lv
        else:
            continue
        sid = str(scale_ids[i]) if scale_ids is not None else None
        log_pM[i] = sid_to_log_pM.get(sid, float("-inf"))

    correction = log_V + log_pM
    return log_V, log_pM, correction


def compare_one(
    cost_spec: CostFnSpec,
    *,
    hyp_by_st: Dict[str, object],
    reference: str,
    redo: bool = False,
    jobs: int = 1,
    z_policy: str = "default",
    nmax: int = 20,
) -> dict:
    """Score one cost function and pick the best (β, params) per ScaleType."""

    def _compute() -> dict:
        with stage(f"model_comparison[{cost_spec.name}/{reference}]"):
            bundle = load_cost_arrays(
                cost_spec,
                hyp_by_st=hyp_by_st,
                jobs=jobs, z_policy=z_policy,
            )
            df = bundle["df"]
            beta_grid = bundle["beta_grid"]
            param_shape = bundle["param_shape"]
            costs_by_octave = bundle["costs_by_octave"]
            logZ_by_st = bundle["logZ_by_st"]
            logZ_se_by_st = bundle["logZ_se_by_st"]
            se_available = bundle["se_available"]
            n_ints_arr = bundle["n_ints_arr"]
            scale_type_arr = bundle["scale_type_arr"]
            octave_by_st = bundle["octave_by_st"]
            in_range = bundle["in_range"]

            # h_vs_m: compute per-scale offsets and drop scales with
            # non-finite log p_M or log V from the LR analysis.  See
            # paper/methodology_audit.md §F.
            correction = np.zeros(len(df), dtype=float)
            log_V_per_scale = np.full(len(df), np.nan)
            log_pM_per_scale = np.full(len(df), np.nan)
            if reference == "h_vs_m":
                log_V_per_scale, log_pM_per_scale, correction = (
                    _h_vs_m_corrections(
                        df, n_ints_arr, scale_type_arr, in_range, nmax=nmax,
                    )
                )
                finite_corr = np.isfinite(correction)
                n_pre = int(in_range.sum())
                in_range = in_range & finite_corr
                bundle["in_range"] = in_range
                n_dropped = n_pre - int(in_range.sum())
                if n_dropped > 0:
                    info(
                        f"h_vs_m: dropped {n_dropped} scales with non-finite "
                        f"log p_M or log V (Theory scales missing from "
                        f"option_A_interp__nq400.pkl, or V/I scales with an "
                        f"interval outside the support of P_E)"
                    )
                # Zero out the (now-NaN) entries so the weighted shift below
                # doesn't propagate NaN through the grid.
                correction = np.where(in_range, correction, 0.0)

            # Aggregate per ScaleType with the regional-cap weighting.
            log_lr_grid: Dict[str, np.ndarray] = {}
            log_lr_se_grid: Dict[str, np.ndarray] = {}
            weights_by_st: Dict[str, np.ndarray] = {}
            for st in SCALE_TYPES:
                w_full = regional_weights(df, st, nmax=nmax) * in_range
                weights_by_st[st] = w_full
                log_lr_grid[st] = weighted_log_lr_grid(bundle, w_full)
                log_lr_se_grid[st] = weighted_log_lr_se_grid(bundle, w_full)
                # h_vs_m: subtract weighted-mean correction (uniform shift
                # across the (β, params) grid since the correction does not
                # depend on (β, params)).  SE unchanged: V and p_M are
                # deterministic.
                if reference == "h_vs_m":
                    w_sum = float(w_full.sum())
                    if w_sum > 0:
                        mean_corr = float((w_full * correction).sum() / w_sum)
                        log_lr_grid[st] = log_lr_grid[st] - mean_corr

            # k = number of free model parameters varied in the grid + 1 (β).
            n_free_params = int(sum(1 for d in param_shape if d > 1)) + 1

            info(f"SE propagation: {'enabled' if se_available else 'unavailable (legacy Z source)'}")

            # --- Best (β, params) + per-scale LR at best -----------------
            best: Dict[str, dict] = {}
            param_names = list(cost_spec.params.keys())
            param_values = [list(v) for v in cost_spec.params.values()]

            info("results:")
            for st, arr in log_lr_grid.items():
                if np.all(np.isnan(arr)):
                    info(f"  {st}: dropped (no Z data)")
                    best[st] = {"best_log_lr": None, "reason": "all-nan"}
                    continue
                flat = int(np.nanargmax(arr))
                idx = np.unravel_index(flat, arr.shape)
                beta_idx = int(idx[0])
                param_idx = tuple(int(x) for x in idx[1:])
                beta = float(beta_grid[beta_idx])
                params = {
                    name: param_values[i][param_idx[i]]
                    for i, name in enumerate(param_names)
                }

                # Per-scale LR at this (β, params).  Each scale uses its
                # ScaleType's hypothesis routing.  When SE is available the
                # per-scale SE inherits the cell's own SE(log Z') in full --
                # the cost term is deterministic from empirical data.
                log_lr = np.full(len(df), np.nan, dtype=float)
                log_lr_se = np.full(len(df), np.nan, dtype=float)
                for i in range(len(df)):
                    if not in_range[i]:
                        continue
                    st_i = scale_type_arr[i]
                    if st_i not in _PER_TYPE:
                        continue
                    costs_arr = costs_by_octave[octave_by_st[st_i]]
                    c_i = costs_arr[(i,) + param_idx]
                    if not np.isfinite(c_i):
                        continue
                    n_i = int(n_ints_arr[i])
                    logZ_grid = logZ_by_st[st_i][n_i]
                    log_lr[i] = -beta * c_i - float(logZ_grid[(beta_idx,) + param_idx])
                    if reference == "h_vs_m":
                        log_lr[i] -= correction[i]
                    if se_available:
                        se_grid = logZ_se_by_st[st_i][n_i]
                        log_lr_se[i] = float(se_grid[(beta_idx,) + param_idx])

                w_full = weights_by_st[st]
                params_txt = ", ".join(f"{k}={v}" for k, v in params.items())

                # Fraction of (weighted, finite) scales with per-scale log-LR > 0
                # at the best (β, params).  Unweighted count.
                keep = (w_full > 0) & np.isfinite(log_lr)
                n_used = int(keep.sum())
                n_gt0 = int(np.sum(log_lr[keep] > 0.0))
                frac_gt0 = float(n_gt0 / n_used) if n_used else float("nan")

                mean_log_lr = float(arr[idx])
                mean_log_lr_se = (
                    float(log_lr_se_grid[st][idx]) if se_available else float("nan")
                )

                # Fraction with per-scale LR > its own SE (only when SE
                # available).  Reports how many scales' LRs are larger than
                # one s.d. of MC noise.
                frac_gt_se = float("nan")
                n_gt_se = 0
                if se_available:
                    keep_se = keep & np.isfinite(log_lr_se)
                    if keep_se.any():
                        n_gt_se = int(np.sum(log_lr[keep_se] > log_lr_se[keep_se]))
                        frac_gt_se = float(n_gt_se / int(keep_se.sum()))

                # ΔBIC vs the reference measure.  Positive => model preferred.
                # Treats the regionally-weighted mean log-LR as the per-scale
                # log-Bayes-factor estimate (the quantity the optimiser
                # actually maximises) and N = n_used as the sample size.
                bic_delta = (
                    2.0 * n_used * mean_log_lr - n_free_params * np.log(max(n_used, 1))
                    if n_used else float("nan")
                )

                # Legacy p-value.  Under H0 (β=0), the optimised mean LLR is
                # asymptotically N(0, 1/k) with k = Σ_i ω_i (regional weight
                # sum), giving the main-text "LLR > 2 k^{-1/2}" threshold
                # for p<0.05.  Two-sided gaussian: p = 2(1 − Φ(|LLR|·√k)).
                w_sum = float(w_full.sum())
                if w_sum > 0 and np.isfinite(mean_log_lr):
                    z_legacy = mean_log_lr * np.sqrt(w_sum)
                    p_legacy = float(2.0 * norm.sf(abs(z_legacy)))
                else:
                    p_legacy = float("nan")

                info(f"  {st}:")
                if se_available:
                    info(
                        f"    mean log-LR per scale:  {mean_log_lr:+.4f} "
                        f"± {mean_log_lr_se:.4f}"
                    )
                else:
                    info(f"    mean log-LR per scale:  {mean_log_lr:+.4f}")
                # h_vs_m: print the three components that compose the final LR.
                # mean_log_lr (after correction) = h_only_LR − log V − log p_M,
                # so the H_only quantity is reconstructed by adding the mean
                # correction back.  All means use the same regional weights
                # used in the LR aggregation.
                if reference == "h_vs_m":
                    keep_corr = (w_full > 0) & np.isfinite(log_V_per_scale) & np.isfinite(log_pM_per_scale)
                    w_keep = w_full[keep_corr]
                    w_keep_sum = float(w_keep.sum())
                    if w_keep_sum > 0:
                        mean_log_V = float(
                            (w_keep * log_V_per_scale[keep_corr]).sum() / w_keep_sum
                        )
                        mean_log_pM = float(
                            (w_keep * log_pM_per_scale[keep_corr]).sum() / w_keep_sum
                        )
                        mean_log_h_only = mean_log_lr + mean_log_V + mean_log_pM
                    else:
                        mean_log_V = float("nan")
                        mean_log_pM = float("nan")
                        mean_log_h_only = float("nan")
                    info(
                        f"      = (H_only) {mean_log_h_only:+.4f}  "
                        f"− (log V) {mean_log_V:+.4f}  "
                        f"− (log p_M) {mean_log_pM:+.4f}"
                    )
                    info(f"    mean log [exp(-βC) / Z̃_H]:  {mean_log_h_only:+.4f}  (H_only LR, pre-correction)")
                    info(f"    mean log V (simplex vol.):  {mean_log_V:+.4f}")
                    info(f"    mean log p_M (M_only):      {mean_log_pM:+.4f}")
                info(f"    n scales averaged:      {n_used}")
                info(f"    frac log-LR > 0:        {frac_gt0:.3f}  ({n_gt0}/{n_used})")
                if se_available:
                    info(
                        f"    frac log-LR > SE:       {frac_gt_se:.3f}  "
                        f"({n_gt_se}/{n_used})"
                    )
                info(f"    ΔBIC vs reference:      {bic_delta:+.2f}  (k={n_free_params})")
                info(f"    p-value (legacy):       {p_legacy:.3g}")
                info(f"    best β:                 {beta:.3g}")
                info(f"    best params:            {params_txt}")

                best[st] = {
                    "best_log_lr": mean_log_lr,
                    "best_log_lr_se": mean_log_lr_se if se_available else None,
                    "beta_idx": beta_idx,
                    "beta": beta,
                    "param_idx": list(param_idx),
                    "params": params,
                    "log_lr": log_lr,
                    "log_lr_se": log_lr_se if se_available else None,
                    "weight": w_full,
                    "n_used": n_used,
                    "n_log_lr_gt0": n_gt0,
                    "frac_log_lr_gt0": frac_gt0,
                    "n_log_lr_gt_se": n_gt_se if se_available else None,
                    "frac_log_lr_gt_se": frac_gt_se if se_available else None,
                    "bic_delta": bic_delta,
                    "n_free_params": n_free_params,
                    "p_legacy": p_legacy,
                }

        result = {
            "reference": reference,
            "param_names": param_names,
            "param_values": param_values,
            "beta_grid": beta_grid,
            "scale_types": SCALE_TYPES,
            "log_lr_grid": log_lr_grid,
            "log_lr_se_grid": log_lr_se_grid if se_available else None,
            "se_available": se_available,
            "n_free_params": n_free_params,
            "best": best,
            "sources_used": bundle["sources_used"],
            "z_policy": z_policy,
            "missing_z": bundle["missing_z"],
            "n_present_by_st": bundle["n_present_by_st"],
        }
        if reference == "h_vs_m":
            # Per-scale offsets for transparency / downstream inspection.
            # Aligned to df row order; NaN for scales not in in_range or
            # missing a piece.  c = 0 hard-coded (see methodology_audit §F).
            result["h_vs_m_log_V"] = log_V_per_scale
            result["h_vs_m_log_p_M"] = log_pM_per_scale
            result["h_vs_m_c"] = 0.0
        return result

    return load_or_compute(
        "model_comparison", f"{cost_spec.name}__{reference}",
        _compute, redo=redo, ext="pkl",
    )

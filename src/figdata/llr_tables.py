"""LLR table assembly — log-probability gain over chance, per model and fitness.

This module lifts the table-assembly functions from new_fig5.py, which read
cached results from `compare/summary` and `step_eval` to produce pandas
DataFrames of log-likelihood-ratio (LLR) statistics indexed by model and
scale type, with H/I fitness as a hyperparameter.

Functions here read caches only; they have no output side effects.
The drawing functions (_draw_heatmap, _draw_two_heatmaps, etc.) remain
in figs/fig4.py.

Table function: `model_llr_table` — the main entry point, returns a DataFrame.
Helper functions: _interval_grid, _step_grid, _representative_fitness.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from config import PATH_CACHE
from log import info, warn


# ===========================================================================
# Metadata: constants lifted from new_fig5.py
# ===========================================================================

FITNESSES: Tuple[str, ...] = ("H_GP", "H_GFO", "H_HP", "I_HK", "I_SE", "I_BE")

# NB: no FITNESS_LABELS / MODEL_LABELS here on purpose.  Paper-facing display
# names are a *rendering* concern and live in `figs/_common.py`; this module
# only assembles numbers.  An earlier draft carried copies of both dicts —
# they were unused, and their H_HP value ("Harrison–Pearce") was the stale one
# the paper does not use, so they were a trap for the next reader.  If you need
# labels, import them from `figs._common`.

SCALE_TYPES: Tuple[str, ...] = ("Vocal", "Instrumental", "Theory")

DEFAULT_MODELS: Tuple[str, ...] = ("H_only", "IS_only", "H_IS", "M_only", "MH_simplex")

FITNESS_DEP_MODELS = frozenset({"H_only", "H_IS", "MH_simplex", "MH_legacy"})

# Step-size family mapping: each model → the hypothesis family that provides its
# cached step-size LLR table (from step_eval.step_density_llr_table).
_STEP_FAMILY: Dict[str, str] = {
    "M_only":     "M_only",
    "IS_only":    "IS_only",
    "H_only":     "H_only",
    "H_IS":       "H_IS",
    "MH_simplex": "MH_simplex",
}

# Code model → key in the `compare/summary` pickle's per-ScaleType block.
_SUMMARY_KEY: Dict[str, str] = {
    "M_only":     "M_only_vs_uniform",
    "IS_only":    "IS_only_vs_uniform",
    "MC_only":    "MC_only_vs_uniform",
    "H_only":     "H_only_vs_uniform",
    "H_IS":       "H_IS_vs_uniform",
    "MH_simplex": "MH_simplex_vs_uniform",
    "MH_legacy":  "MH_legacy_vs_uniform",
}


# ===========================================================================
# Cache loaders and grid builders
# ===========================================================================

# Memoised parsed `compare/summary` pickles (lazy load).
_PKL_CACHE: Dict[str, dict] = {}

# Memoised reconstructed vs-uniform grids per (model, fitness) for the override path.
_GRID_CACHE: Dict[tuple, tuple] = {}

# Override warnings already emitted (warn once each).
_OVERRIDE_WARNED: set = set()

# Fitness-dependent models that support a parameter override (those `summary`
# reconstructs from per_scale_evidence: H_only, H_IS, MH_simplex).
_OVERRIDE_MODELS = frozenset({"H_only", "H_IS", "MH_simplex"})


def _load_pickle(path: Path) -> dict:
    """Memoised pickle load from the compare/summary cache."""
    key = str(path)
    if key not in _PKL_CACHE:
        with open(path, "rb") as f:
            _PKL_CACHE[key] = pickle.load(f)
    return _PKL_CACHE[key]


def _nearest_idx(values: Sequence, target) -> int:
    """Index of the grid value nearest `target` (params are pinned by value)."""
    return int(np.argmin(np.abs(np.asarray(values, dtype=float) - float(target))))


def _load_summary(fitness: str, m_only_source: str = "canonical") -> dict:
    """Load one cached `compare/summary` result dict (all models vs uniform).

    Preserves the default m_only_source="canonical" per project memory:
    canonical is the default source; don't plumb `kde` into new modules.
    """
    path = Path(PATH_CACHE) / "summary" / f"{fitness}__{m_only_source}__default.pkl"
    if not path.exists():
        avail = sorted(p.stem for p in (Path(PATH_CACHE) / "summary").glob("*.pkl"))
        raise FileNotFoundError(
            f"no cached summary {path.name!r}.  Run `pipeline.py summary`, or "
            f"pick from: {avail}"
        )
    return _load_pickle(path)


def _vs_uniform_grid(model: str, fitness: str, m_only_source: str,
                     nmax: int = 20) -> tuple:
    """Full (n_β, *param) LLR-vs-uniform grid per ScaleType for `model`/`fitness`.

    Reconstructed exactly as `compare/summary` does — `per_scale_evidence`
    (merged across the three ScaleType models) + `log V` + `aggregate_by_scale_type`
    — so it reads the *same* per_scale_evidence / Z′ caches summary uses, and
    therefore works for **every** fitness (unlike the standalone `m_vs_mh_simplex`
    compare pickle, which was only built for a subset).  `summary` keeps only the
    best cell of this grid; the override keeps the whole thing.

    Returns ``(by_st, frac_by_st, param_names, param_values, beta_grid)`` where
    ``by_st[st]["weighted_mean_log_lr"]`` is the (n_β, *param) mean-LLR grid and
    ``frac_by_st[st]`` is the matching (n_β, *param) grid of the *fraction of
    in-scope scales with per-scale LLR > 0* (parallels aggregate's best-cell
    ``frac_log_lr_gt0``, but kept for every cell so a pinned-parameter override
    can read the fraction at its selected cell).  Memoised per (model, fitness,
    source).
    """
    key = (model, fitness, m_only_source)
    if key in _GRID_CACHE:
        return _GRID_CACHE[key]
    # Local imports: these summary internals pull in heavier deps and we only
    # need them on the override path.
    from compare.summary import _load_merged_evidence, _build_log_v_per_scale
    from compare._aggregate import aggregate_by_scale_type, free_param_count
    from scales import load_all_scales
    from weights import regional_weights

    df = load_all_scales()
    e, e_se, beta_grid, pnames, pvals, pshape = _load_merged_evidence(
        model, fitness, z_policy="default", jobs=1, nmax=nmax,
    )
    log_v = _build_log_v_per_scale(df, nmax=nmax)
    log_v_b = log_v.reshape((-1,) + (1,) * (e.ndim - 1))
    llr = e + log_v_b                                   # LLR vs uniform, per scale
    by_st = aggregate_by_scale_type(
        llr, beta_grid, pshape, pnames, pvals, free_param_count(pvals),
        nmax=nmax, log_lr_per_scale_se=e_se,
    )
    # Per-cell fraction of in-scope scales with LLR > 0, per ScaleType.  A scale
    # is "in scope" for a ScaleType when its regional weight > 0 and its LLR is
    # finite at that cell; the fraction is unweighted (a head-count), matching
    # aggregate's `frac_log_lr_gt0`.
    finite = np.isfinite(llr)
    gt0 = finite & (llr > 0.0)
    frac_by_st: Dict[str, np.ndarray] = {}
    for st in by_st:
        scope = (regional_weights(df, st, nmax=nmax) > 0).reshape(
            (-1,) + (1,) * (llr.ndim - 1))
        den = (finite & scope).sum(axis=0).astype(float)
        num = (gt0 & scope).sum(axis=0).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            frac_by_st[st] = np.where(den > 0, num / den, np.nan)
    out = (by_st, frac_by_st, pnames, pvals, beta_grid)
    _GRID_CACHE[key] = out
    return out


def _interval_llr_override(fitness: str, model: str, st: str,
                           override: dict, m_only_source: str,
                           field: str = "mean_lr") -> float:
    """Scale-interval statistic for `model`/`fitness` with params pinned.

    `override` is a ``{param: value}`` dict (e.g. ``{"w": 20}``); β and any
    unpinned param are maximised over.  The grid is the same vs-uniform grid
    `summary` builds (see `_vs_uniform_grid`), so this is exact and available
    for every fitness.

    `field` selects the statistic: ``"mean_lr"`` (the maximised mean LLR) or
    ``"frac_gt0"`` (the fraction of scales with LLR > 0, read at the *same*
    cell that maximises the mean LLR — so the fraction describes the selected
    fit, not a separately-maximised one).  Returns NaN if the underlying
    evidence can't be loaded.
    """
    if model not in _OVERRIDE_MODELS:
        return float("nan")
    try:
        by_st, frac_by_st, pnames, pvals, _ = _vs_uniform_grid(
            model, fitness, m_only_source)
    except Exception as exc:                            # missing per_scale_evidence/Z'
        wkey = (model, fitness)
        if wkey not in _OVERRIDE_WARNED:
            _OVERRIDE_WARNED.add(wkey)
            info(f"param_override: could not load evidence for {model}/{fitness} "
                 f"({exc}); run `pipeline.py summary --fitness {fitness}` first.")
        return float("nan")
    grid = by_st.get(st, {}).get("weighted_mean_log_lr")
    if grid is None:
        return float("nan")
    grid = np.asarray(grid, dtype=float)                # (n_β, *param_shape) vs uniform
    if not np.isfinite(grid).any():
        return float("nan")
    sel: List = [slice(None)]                            # β axis: maximise
    for nm, vals in zip(pnames, pvals):
        sel.append(_nearest_idx(vals, override[nm]) if nm in override else slice(None))
    sub = grid[tuple(sel)]                                # free axes still open
    if not np.isfinite(sub).any():
        return float("nan")
    if field == "mean_lr":
        return float(np.nanmax(sub))
    # frac_gt0: read the fraction at the cell that maximises the mean LLR.
    frac_sub = np.asarray(frac_by_st[st], dtype=float)[tuple(sel)]
    return float(frac_sub.flat[int(np.nanargmax(sub))])


def _interval_grid(models: Sequence[str], scale_types: Sequence[str],
                   fitnesses: Sequence[str], m_only_source: str,
                   override: Optional[dict] = None, field: str = "mean_lr"):
    """LLR-vs-null statistic on scale intervals.

    Returns ``(indep, dep)``:
      indep[model][st]        — fitness-independent models (one value per st).
      dep[model][st][fitness]    — fitness-dependent models (one value per fitness).

    `field` picks which cached statistic to read from each per-model block:
    ``"mean_lr"`` (the mean LLR-vs-null, default) or ``"frac_gt0"`` (the
    fraction of scales with per-scale LLR > 0 at the best cell).

    `override` is ``{fitness: {param: value}}``; for any fitness it names, the
    fitness-dependent models use the pinned-parameter statistic (via
    `_interval_llr_override`) instead of the cached best-fit cell.
    """
    override = override or {}
    # Fitness-independent models are identical in every fitness's pickle — read once.
    base = None
    for c in fitnesses:
        try:
            base = _load_summary(c, m_only_source)
            break
        except FileNotFoundError:
            continue

    indep: Dict[str, dict] = {}
    dep: Dict[str, dict] = {}
    for m in models:
        key = _SUMMARY_KEY[m]
        if m in FITNESS_DEP_MODELS:
            dep[m] = {st: {} for st in scale_types}
            for c in fitnesses:
                ov = override.get(c)
                if ov:                              # pinned parameter(s) for this fitness
                    for st in scale_types:
                        dep[m][st][c] = _interval_llr_override(
                            c, m, st, ov, m_only_source, field)
                    continue
                try:
                    res = _load_summary(c, m_only_source)
                except FileNotFoundError:
                    continue
                for st in scale_types:
                    blk = res["by_scale_type"].get(st, {}).get(key, {})
                    dep[m][st][c] = float(blk.get(field, np.nan))
        else:
            indep[m] = {}
            for st in scale_types:
                blk = base["by_scale_type"].get(st, {}).get(key, {}) if base else {}
                indep[m][st] = float(blk.get(field, np.nan))
    return indep, dep


def _step_grid(models: Sequence[str], scale_types: Sequence[str],
               fitnesses: Sequence[str], beta_mode: str,
               step_normalisation: str = "per_step"):
    """LLR-vs-null on step-sizes (same return shape as `_interval_grid`).

    `beta_mode`: ``"fit"`` uses the interval-fitted β (best_params.yaml) so the
    step-size LLR reports the *same* fitted model the paper reuses to predict
    steps; ``"max"`` re-maximises β on the step-size target.
    `step_normalisation`: forwarded to `step_density_llr_table` (``"per_step"``
    default, ``"weighted_mean"``, or ``"raw"``).
    """
    from step_eval import step_density_llr_table

    fams = sorted({_STEP_FAMILY[m] for m in models if m in _STEP_FAMILY})
    tbl = step_density_llr_table(fitness_names=list(fitnesses), hyp_families=fams,
                                 scale_types=list(scale_types),
                                 normalisation=step_normalisation)
    idx = tbl["index"]
    st_pos = {s: i for i, s in enumerate(idx["scale_types"])}
    fitness_pos = {c: i for i, c in enumerate(idx["fitness_names"])}
    hyp_pos = {h: i for i, h in enumerate(idx["hyp_families"])}
    cb = tbl["fitness_based"]
    bbi = tbl["best_beta_index"]

    indep: Dict[str, dict] = {}
    dep: Dict[str, dict] = {}
    for m in models:
        if m == "M_only":
            indep[m] = {st: float(tbl["M_only"][st_pos[st]]) for st in scale_types}
            continue
        if m == "IS_only":
            indep[m] = {st: float(tbl["IS_only"][st_pos[st]]) for st in scale_types}
            continue
        if m not in _STEP_FAMILY:                       # MC_only, MH_legacy: no cache
            indep[m] = {st: float("nan") for st in scale_types}
            continue
        h = hyp_pos[_STEP_FAMILY[m]]
        dep[m] = {st: {} for st in scale_types}
        for st in scale_types:
            si = st_pos[st]
            for c in fitnesses:
                ci = fitness_pos[c]
                if beta_mode == "fit":
                    bi = int(bbi[si, ci, h])
                    val = cb[si, ci, h, bi] if bi >= 0 else np.nanmax(cb[si, ci, h])
                else:
                    val = np.nanmax(cb[si, ci, h])
                dep[m][st][c] = float(val)
    return indep, dep


def _representative_fitness(fitnesses: Sequence[str], scale_types: Sequence[str],
                         scope: str, m_only_source: str,
                         override: Optional[dict] = None) -> Optional[str]:
    """The single H/I fitness with the highest Harmony (H_IS) scale-interval LLR.

    `scope` selects what "best overall" means: ``"overall"`` averages the LLR
    across the displayed scale types; otherwise it is a single ScaleType
    (``"Theory"`` / ``"Vocal"`` / ``"Instrumental"``).  The fitness is always
    chosen from the scale-interval fit (the paper's fitting target) so the same
    representative is used in both heatmaps.  Any `override` is applied first, so
    a fitness is judged at its pinned parameters.
    """
    _, dep = _interval_grid(["H_IS"], scale_types, fitnesses, m_only_source, override)
    sts = list(scale_types) if scope == "overall" else [scope]
    best_c, best_v = None, -np.inf
    for c in fitnesses:
        vals = [dep["H_IS"][st].get(c, np.nan) for st in sts]
        v = np.nanmean(vals) if np.any(np.isfinite(vals)) else -np.inf
        if np.isfinite(v) and v > best_v:
            best_v, best_c = v, c
    return best_c


def model_llr_table(observable: str = "interval", *,
                    models: Sequence[str] = DEFAULT_MODELS,
                    scale_types: Sequence[str] = SCALE_TYPES,
                    fitnesses: Sequence[str] = FITNESSES,
                    hi_select: str = "representative",
                    best_overall_on: str = "overall",
                    hi_fitness: Optional[str] = None,
                    beta_mode: str = "fit",
                    step_normalisation: str = "per_step",
                    m_only_source: str = "canonical",
                    param_override: Optional[dict] = None,
                    metric: str = "mean_lr",
                    return_meta: bool = False):
    """LLR-vs-null table: rows = models, columns = scale types.

    The accessor to drive from ipython.  Reads cached aggregates only.

    Parameters
    ----------
    observable
        ``"interval"`` (scale-interval LLR, from `compare/summary`) or
        ``"step"`` (step-size LLR, from `step_eval`).
    models
        Row order (default `DEFAULT_MODELS`).  Code names; relabelled to paper
        names at draw time via `MODEL_LABELS`.
    scale_types
        Columns (default Vocal, Instrumental, Theory).
    hi_select
        How to fix the H/I fitness inside the Harmony rows:
          * ``"representative"`` (default) — one fitness for all such cells, the
            best on `best_overall_on` (see `_representative_fitness`).
          * ``"per_cell"`` — for each Harmony cell pick the fitness that maximises
            that cell's LLR (H/I model treated as a per-cell hyperparameter).
        Ignored if `hi_fitness` is given (explicit fitness wins).
    best_overall_on
        Scope for the representative fitness: ``"overall"`` | ``"Theory"`` |
        ``"Vocal"`` | ``"Instrumental"``.
    hi_fitness
        Force a specific fitness code for all Harmony rows.
    beta_mode
        Step-size only: ``"fit"`` (reuse the interval-fitted β) or ``"max"``.
    param_override
        ``{fitness: {param: value}}`` — pin fitness-function parameters instead of
        taking the best fit, e.g. ``{"H_GFO": {"w": 20}, "H_GP": {"w": 20}}``.
        β and any unpinned param are still maximised.  Applies to the
        ``"interval"`` observable only (step-size predictions are cached solely
        at the fitted parameter); ignored — with a notice — for ``"step"``.
    metric
        Which statistic each cell carries: ``"mean_lr"`` (the mean LLR-vs-null,
        default) or ``"frac_gt0"`` (the fraction of scales with per-scale LLR
        > 0).  ``"frac_gt0"`` is only defined for ``observable="interval"`` (the
        step-size LLR is pooled per scale type, not per scale); for
        ``"step"`` it returns an all-NaN table with a notice.
    return_meta
        If True, also return a DataFrame of which fitness was used per cell.

    Returns
    -------
    DataFrame (index = model codes, columns = scale_types), or
    ``(df, meta)`` if `return_meta`.
    """
    models = list(models)
    scale_types = list(scale_types)
    fitnesses = list(fitnesses)

    if observable == "interval":
        indep, dep = _interval_grid(models, scale_types, fitnesses, m_only_source,
                                    param_override, field=metric)
    elif observable == "step":
        if metric != "mean_lr":
            info(f"model_llr_table: metric={metric!r} is not available for "
                 "observable='step' (step LLR is pooled per scale type, not per "
                 "scale); returning an all-NaN table.")
            nan_df = pd.DataFrame(np.nan, index=list(models), columns=scale_types)
            nan_df.index.name = observable
            if return_meta:
                meta_df = pd.DataFrame(index=list(models), columns=scale_types,
                                       dtype=object)
                return nan_df, meta_df
            return nan_df
        if param_override:
            info("model_llr_table: param_override ignored for observable='step' "
                 "(step-size predictions are cached only at the fitted parameter).")
        indep, dep = _step_grid(models, scale_types, fitnesses, beta_mode,
                                step_normalisation)
    else:
        raise ValueError(f"observable must be 'interval' or 'step'; got {observable!r}")

    # Resolve the representative fitness once (always from the interval fit).
    rep_fitness = hi_fitness
    if rep_fitness is None and hi_select == "representative":
        rep_fitness = _representative_fitness(fitnesses, scale_types, best_overall_on,
                                        m_only_source, param_override)

    data: Dict[str, dict] = {}
    meta: Dict[str, dict] = {}
    for m in models:
        row, mrow = {}, {}
        for st in scale_types:
            if m not in FITNESS_DEP_MODELS:
                row[st] = indep.get(m, {}).get(st, np.nan)
                mrow[st] = None
                continue
            cmap = dep.get(m, {}).get(st, {})
            if not cmap or not np.any(np.isfinite(list(cmap.values()))):
                row[st], mrow[st] = np.nan, None
            elif rep_fitness is not None:
                row[st], mrow[st] = cmap.get(rep_fitness, np.nan), rep_fitness
            else:                                   # per_cell: argmax over fitnesses
                cbest = max(cmap, key=lambda c: cmap[c] if np.isfinite(cmap[c])
                            else -np.inf)
                row[st], mrow[st] = cmap[cbest], cbest
        data[m], meta[m] = row, mrow

    df = pd.DataFrame.from_dict(data, orient="index")[scale_types]
    df.index.name = observable
    if return_meta:
        meta_df = pd.DataFrame.from_dict(meta, orient="index")[scale_types]
        return df, meta_df
    return df

# ARCHIVED 2026-07-15 — figs/figdata restructure.  NOT LIVE CODE.
# Nothing imports this module; it is kept for provenance only.
# Plan: docs/figs_restructure_plan_2026-07-15.md
#
# MIGRATION:
#     Archived: diagnostic, not a paper figure. Not cited in `main.tex` or
#         `supplement.tex`. Its prediction machinery was not lost — it came from
#         `step_density_fit_fig`, which now lives in `figdata/model_pmf.py`.

"""Figure: scale_degree_fit — predicted vs empirical scale-degree densities.

The scale-degree analogue of ``step_density_fit_fig``, with the same two
groupings (3 rows = ScaleType):

  * by hypothesis (``scale_degree_fit__<hyp>.pdf``): one predicted line per
    H/I cost (at best β, baked into the cache dir as ``bbest=``); M_only /
    IS_only show their sampler densities.
  * by cost (``scale_degree_fit__<cost>.pdf``): one predicted line per
    hypothesis (H_only, H_IS, MH_simplex, M_only, IS_only) for that single
    cost, plus the null (the uniform-on-simplex degree distribution — the
    β=0 reference; see ``_degree_baseline_pmf``).

"Scale degrees" are the interior cumulative step positions of a scale —
``cumsum(Ints)[:-1]`` (the final position equals the range R and is dropped).

Weighting (differs from ``step_density_fit_fig``): scale degrees are weighted
by region ONLY — each interior degree carries its scale's full regional weight,
with NO 1/size normalisation.  Steps are exchangeable, so there the 1/size
convention (each *scale* counts once) is right; scale degrees are not
exchangeable — a size-n scale has n-1 genuinely distinct degrees, and dividing
by size would further starve the already-rare high degrees (scale size is
skewed low).  See ``collect_empirical_degrees`` and ``_degree_mixture_weights``.

Histograms are over integer-cent positions [1, 1950] (the cache convention).
The empirical is a weighted KDE; each model PMF is Gaussian-smoothed to the
SAME bandwidth as its scale-type empirical KDE (a fair, equal-resolution
comparison).  Tune ``KDE_BW`` if the populations are too noisy (or run more
batches).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import gaussian_kde

from config import PATH_CACHE, load_costs
from log import info, warn
# Reuse the step-fig helpers that are identical for scale degrees.
from figs.step_density_fit_fig import (
    _load_best_params, _mixture_weights, _load_and_sum_batches, _select_cost_dir,
)


HYPS_COST = ("H_only", "H_IS", "MH_simplex")
ALL_HYPS = HYPS_COST + ("M_only", "IS_only")
SCALE_TYPES = ("Vocal", "Instrumental", "Theory")

NBINS = 1950                 # cache bin count: integer cents [1, 1950]
X = np.arange(1, NBINS + 1)  # bin centres (cents)
KDE_BW = 0.04                # gaussian_kde bandwidth (fraction) for empirical.
# The model PMFs are near-delta-sharp (MC scales land on exact harmonic
# positions), so we smooth each to the SAME absolute bandwidth as its
# scale-type empirical KDE — a fair, equal-resolution comparison (an over-large
# fixed smoothing was artificially flattening the model peaks at the 4th/5th).
# Per-ScaleType x display limit (Theory is octave-bound; V/I span wider).
XLIM = {"Vocal": 1950, "Instrumental": 1950, "Theory": 1250}


def make_scale_degree_fit(
    out_path: Optional[Path] = None,
    redo: bool = False,
    hypothesis: Optional[str] = None,
    n_ints: Optional[int] = None,
    cost: Optional[str] = None,
) -> Path:
    """Render scale_degree_fit PDFs; return the last path written.

    Two groupings, selected by which selector (if any) is passed:
      * ``cost`` given       — one by-cost PDF (all hypotheses + null) for that
        cost; honours ``out_path``.
      * ``hypothesis`` given — one by-hypothesis PDF (all costs) for that hyp;
        honours ``out_path``.
      * neither               — render the full set both ways into Cache/figs/:
        one PDF per hypothesis (HYPS_COST + M_only + IS_only) and one per cost.
    ``cost`` and ``hypothesis`` are mutually exclusive; ``cost`` wins if both
    are supplied.

    n_ints: when given, show only scales of that size (per-N view, e.g. 7);
    when None, pool over all n.  Predictions always use the FITTED parameters
    (best β from best_params.yaml) — never an ad-hoc per-N refit.
    """
    costs = sorted(load_costs(include_disabled=False).keys())
    bp = _load_best_params()
    suffix = f"__n{n_ints}" if n_ints is not None else ""

    from scales import load_all_scales
    df = load_all_scales()
    per_st = {st: _precompute_per_st(df, st, n_ints) for st in SCALE_TYPES}

    figs_dir = PATH_CACHE / "figs"

    # Single by-cost render (all hypotheses + null for one cost).
    if cost is not None:
        path = (Path(out_path) if out_path is not None
                else figs_dir / f"scale_degree_fit__{cost}{suffix}.pdf")
        path.parent.mkdir(parents=True, exist_ok=True)
        _render_cost(cost, bp, per_st, path, n_ints)
        info(f"figs[scale_degree_fit] -> {path}")
        return path

    # Single by-hypothesis render (all costs for one hyp).
    if hypothesis is not None:
        path = (Path(out_path) if out_path is not None
                else figs_dir / f"scale_degree_fit__{hypothesis}{suffix}.pdf")
        path.parent.mkdir(parents=True, exist_ok=True)
        _render_hyp(hypothesis, costs, bp, per_st, path, n_ints)
        info(f"figs[scale_degree_fit] -> {path}")
        return path

    # Neither selector: render the full set both ways.
    last_path: Optional[Path] = None
    for hyp in ALL_HYPS:
        path = figs_dir / f"scale_degree_fit__{hyp}{suffix}.pdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        _render_hyp(hyp, costs, bp, per_st, path, n_ints)
        info(f"figs[scale_degree_fit] -> {path}")
        last_path = path
    for c in costs:
        path = figs_dir / f"scale_degree_fit__{c}{suffix}.pdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        _render_cost(c, bp, per_st, path, n_ints)
        info(f"figs[scale_degree_fit] -> {path}")
        last_path = path
    return last_path  # type: ignore[return-value]


# -- empirical scale degrees ----------------------------------------------

def collect_empirical_degrees(
    st: str, n_ints: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Interior scale-degree positions and weights for one ScaleType.

    Region-only weighting: each interior degree (``cumsum(Ints)[:-1]``) carries
    its scale's full regional weight ``w_scale`` — NO 1/size normalisation.
    Scale degrees are not exchangeable (unlike steps), so a size-n scale's n-1
    degrees should each count fully; dividing by size would further suppress the
    already-rare high degrees (scale size is skewed low).  This matches the
    model mixture weight ``W_n ∝ (n-1) Σ w_scale`` (see
    ``_degree_mixture_weights``).  Pass `n_ints` to restrict to one scale size
    (for the per-N view; weighting is then immaterial).
    """
    from scales import load_all_scales
    from weights import regional_weights, _EXCLUDED_SCALE_IDS

    df = load_all_scales()
    w_all = regional_weights(df, st, nmax=20)
    excl = df.index[df["ScaleID"].isin(_EXCLUDED_SCALE_IDS)].to_numpy()
    if excl.size:
        w_all[excl] = 0.0
    mask = (df["ScaleType"] == st).to_numpy() & (w_all > 0)
    if n_ints is not None:
        mask &= (df["n_ints"] == n_ints).to_numpy()
    degs, wts = [], []
    for i in np.where(mask)[0]:
        ints = np.asarray(df.iloc[i]["Ints"], dtype=float)
        if len(ints) < 2:
            continue
        d = np.cumsum(ints)[:-1]                     # drop the final (= R)
        degs.append(d)
        wts.append(np.full(len(d), w_all[i]))        # region-only: full w per degree
    if not degs:
        return np.array([]), np.array([])
    return np.concatenate(degs), np.concatenate(wts)


def _empirical_density(st: str, n_ints: Optional[int] = None) -> Tuple[np.ndarray, float]:
    """Weighted KDE of empirical degrees, plus the KDE bandwidth in cents."""
    degs, wts = collect_empirical_degrees(st, n_ints)
    if degs.size < 2:
        return np.zeros_like(X, dtype=float), 12.0
    kde = gaussian_kde(degs, weights=wts, bw_method=KDE_BW)
    # gaussian_kde's 1-D bandwidth is factor * weighted_std(data).
    mean = np.average(degs, weights=wts)
    sigma = KDE_BW * float(np.sqrt(np.average((degs - mean) ** 2, weights=wts)))
    return kde(X), max(sigma, 3.0)


def _degree_mixture_weights(df, st: str) -> Dict[int, float]:
    """Region-only mixture weights over scale size n for scale degrees.

    Unlike the step mixture (`_mixture_weights`, which makes each *scale* count
    once — the 1/size convention right for exchangeable steps), scale degrees
    are NOT exchangeable: a size-n scale has n-1 genuinely distinct interior
    degrees, each carrying its scale's full regional weight.  So size n's share
    of the pooled degree mass is (n-1) times its per-scale share — recovering
    the same region-only weighting used in `collect_empirical_degrees`, so the
    pooled empirical and the predicted mixture stay on the same footing.
    """
    base = _mixture_weights(df, st)                  # {n: per-scale share}, normalised
    raw = {n: w * (n - 1) for n, w in base.items()}  # n = n_ints; degrees per scale = n-1
    total = sum(raw.values())
    if total <= 0:
        return {}
    return {n: r / total for n, r in raw.items() if r > 0}


def _precompute_per_st(df, st: str, n_ints: Optional[int] = None) -> dict:
    # n_ints set -> single-size view (W_n picks out just that n); else pool over n.
    W_n = {n_ints: 1.0} if n_ints is not None else _degree_mixture_weights(df, st)
    y_emp, sigma = _empirical_density(st, n_ints)
    return {"Y_emp": y_emp, "W_n": W_n, "sigma": sigma}


# -- predicted densities (pool over n, mix by W_n) -------------------------

def _mix_over_n(cell_dir_fn, W_n: Dict[int, float], tag: str,
                sigma: float) -> Optional[np.ndarray]:
    """Pool batches per n, normalise, mix by W_n; smooth to `sigma`.  None if all missing."""
    accum = np.zeros(NBINS, dtype=np.float64)
    w_used, dropped = 0.0, []
    for n, w in W_n.items():
        cell = cell_dir_fn(n)
        hist = _load_and_sum_batches(cell) if cell is not None else None
        if hist is None:
            dropped.append(n); continue
        tot = float(hist.sum())
        if tot <= 0:
            dropped.append(n); continue
        accum += w * (hist / tot)
        w_used += w
    if w_used <= 0:
        return None
    if dropped:
        warn(f"scale_degree_fit: {tag} dropped n_ints={dropped}; renormalising")
    return gaussian_filter1d(accum / w_used, sigma, mode="constant")


def _cost_cell(cost: str, hyp: str, st: str, n: int,
               params: Optional[dict] = None) -> Optional[Path]:
    dirs = sorted((PATH_CACHE / "scale_degree_density_cpp")
                  .glob(f"{cost}__*__{hyp}_{st}__n{n}__bbest=*"))
    return _select_cost_dir(dirs, cost, f"__{hyp}_{st}__n{n}__bbest=", params)


def _pred_cost(st, hyp, cost, W_n, sigma, params=None):
    # Prefer the genpop annealed-SMC distribution cache (degrees); fall back to
    # the legacy scale_degree_density_cpp cache.  Smooth to `sigma` either way
    # so the model curve matches the empirical KDE bandwidth.
    from figs.step_density_fit_fig import genpop_mixed_pmf
    g = genpop_mixed_pmf("degrees", cost, hyp, st, W_n, params)
    if g is not None:
        return gaussian_filter1d(g, sigma, mode="constant")
    return _mix_over_n(lambda n: _cost_cell(cost, hyp, st, n, params), W_n,
                       f"({st},{hyp},{cost})", sigma)


def _pred_m_only(st, W_n, sigma):
    return _mix_over_n(
        lambda n: PATH_CACHE / "scale_degree_density_M_only_cpp" / f"M_only__{st}__n{n}",
        W_n, f"({st},M_only)", sigma)


def _pred_is_only(st, W_n, sigma):
    return _mix_over_n(
        lambda n: PATH_CACHE / "scale_degree_density_IS_only_cpp" / f"IS_only__{st}__n{n}",
        W_n, f"({st},IS_only)", sigma)


def _degree_baseline_pmf(n: int, st: str) -> np.ndarray:
    """Per-n null degree PMF: the uniform-on-simplex reference (β=0 baseline).

    A uniform draw over scale space puts the n step sizes on the simplex
    (Dirichlet(1,…,1) scaled to R), so the k-th interior cumulative position
    S_k = s_1+…+s_k is distributed Beta(k, n-k) scaled to R.  Pooling the n-1
    interior degrees (each equally weighted within a scale) gives this scale's
    null degree density; we evaluate it on the integer-cent grid X.  R is fixed
    at 1200 for Theory and an empirical R-mixture for V/I (same R pool as
    ``step_baseline``).  The k=1 term equals the step-size baseline exactly.
    """
    from scipy.stats import beta as _beta
    if n < 2:
        raise NotImplementedError("scale-degree baseline requires n_ints >= 2")
    x = X.astype(np.float64)

    def _one_R(R: float) -> np.ndarray:
        u = x / R
        valid = (u > 0.0) & (u < 1.0)
        acc = np.zeros_like(x)
        for k in range(1, n):                        # interior degrees k = 1..n-1
            acc[valid] += _beta.pdf(u[valid], k, n - k) / R
        return acc / (n - 1)                         # average over the interior degrees

    if st == "Theory":
        pmf = _one_R(1200.0)
    else:
        from R_pool import R_bootstrap_pool
        R_values, probs = R_bootstrap_pool(n, st, 20)
        pmf = np.zeros_like(x)
        for R_int, prob in zip(R_values, probs):
            pmf += prob * _one_R(float(R_int))

    total = pmf.sum()
    if total <= 0.0:
        raise ValueError(f"degree baseline: zero mass for n_ints={n}, scale_type={st!r}")
    return pmf / total


def _pred_null(st, W_n, sigma):
    """Mixed null degree density over n (region-only W_n), smoothed to `sigma`.

    Mirrors `_mix_over_n` but draws each per-n PMF from the closed-form
    `_degree_baseline_pmf` instead of an MC cache, so the null sits on exactly
    the same mixed-and-smoothed footing as the predicted lines.
    """
    accum = np.zeros(NBINS, dtype=np.float64)
    w_used, dropped = 0.0, []
    for n, w in W_n.items():
        try:
            pmf = _degree_baseline_pmf(n, st)
        except (NotImplementedError, ValueError):
            dropped.append(n); continue
        accum += w * pmf
        w_used += w
    if w_used <= 0:
        return None
    if dropped:
        warn(f"scale_degree_fit: ({st},null) dropped n_ints={dropped}; renormalising")
    return gaussian_filter1d(accum / w_used, sigma, mode="constant")


# -- rendering -------------------------------------------------------------

def _render_hyp(hyp, costs, bp, per_st, out_path, n_ints=None):
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 9.0))
    for si, st in enumerate(SCALE_TYPES):
        ax = axes[si]
        ctx = per_st[st]
        sigma = ctx["sigma"]
        ax.plot(X, ctx["Y_emp"], color="black", lw=2.0, label="empirical", zorder=5)

        if hyp == "M_only":
            y = _pred_m_only(st, ctx["W_n"], sigma)
            if y is not None:
                ax.plot(X, y, lw=1.6, label="M_only sampler")
        elif hyp == "IS_only":
            y = _pred_is_only(st, ctx["W_n"], sigma)
            if y is not None:
                ax.plot(X, y, lw=1.6, label="IS_only sampler")
        else:
            for cost in costs:
                entry = (bp.get(st) or {}).get(cost, {}).get(hyp, {})
                if entry.get("beta_index") is None:     # no fitted β for this cell → skip
                    continue
                y = _pred_cost(st, hyp, cost, ctx["W_n"], sigma,
                               params=entry.get("params"))
                if y is not None:
                    ax.plot(X, y, lw=1.2, label=cost)
            # Melody (M_only) reference, so the harmony predictions can be read
            # against the pure-melodic baseline on the same axes.
            y_m = _pred_m_only(st, ctx["W_n"], sigma)
            if y_m is not None:
                ax.plot(X, y_m, color="0.4", lw=1.8, ls="--",
                        label="Melody (M_only)", zorder=4)

        ax.set_title(st)
        ax.set_ylabel("density")
        ax.set_xlim(0, XLIM[st])
        ax.grid(True, alpha=0.3)
        if si == 0:
            ax.legend(loc="best", fontsize=8)
    axes[-1].set_xlabel("scale-degree position (cents above tonic)")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _render_cost(cost, bp, per_st, out_path, n_ints=None):
    """One PDF for a single H/I cost: every hypothesis' predicted degree density
    (the three cost-based hyps at best β, plus the cost-independent M_only and
    IS_only samplers) overlaid per ScaleType, against the empirical and the
    null (uniform-on-simplex degree distribution)."""
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 9.0))
    for si, st in enumerate(SCALE_TYPES):
        ax = axes[si]
        ctx = per_st[st]
        sigma = ctx["sigma"]
        ax.plot(X, ctx["Y_emp"], color="black", lw=2.0, label="empirical", zorder=5)

        # Null: the β=0 uniform-on-simplex degree distribution.
        y_null = _pred_null(st, ctx["W_n"], sigma)
        if y_null is not None:
            ax.plot(X, y_null, color="0.6", lw=1.2, ls=":", label="null", zorder=3)

        # The three cost-based hypotheses at their best β for this (st, cost).
        for hyp in HYPS_COST:
            entry = (bp.get(st) or {}).get(cost, {}).get(hyp, {})
            if entry.get("beta_index") is None:     # no fitted β for this cell → skip
                continue
            y = _pred_cost(st, hyp, cost, ctx["W_n"], sigma,
                           params=entry.get("params"))
            if y is not None:
                ax.plot(X, y, lw=1.2, label=hyp)

        # Cost-independent sampler models (identical across all by-cost figures).
        y_m = _pred_m_only(st, ctx["W_n"], sigma)
        if y_m is not None:
            ax.plot(X, y_m, lw=1.6, label="M_only")
        y_is = _pred_is_only(st, ctx["W_n"], sigma)
        if y_is is not None:
            ax.plot(X, y_is, lw=1.6, label="IS_only")

        ax.set_title(st)
        ax.set_ylabel("density")
        ax.set_xlim(0, XLIM[st])
        ax.grid(True, alpha=0.3)
        if si == 0:
            ax.legend(loc="best", fontsize=8)
    axes[-1].set_xlabel("scale-degree position (cents above tonic)")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

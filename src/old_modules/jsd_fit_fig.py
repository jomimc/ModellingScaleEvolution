# ARCHIVED 2026-07-15 — figs/figdata restructure.  NOT LIVE CODE.
# Nothing imports this module; it is kept for provenance only.
# Plan: docs/figs_restructure_plan_2026-07-15.md
#
# MIGRATION:
#     Archived: the *heatmap* half only (`make_jsd_fit_heatmap`,
#         `make_jsd_fit_steps` / `_degrees` / `_intervals`) — not cited in the paper.
#
#         Still live elsewhere:
#           * `make_jsd_fit_curves` + the steps/intervals wrappers -> `figs/si_figs.py`
#             (`jsd_fit_curves_steps.pdf` / `jsd_fit_curves_intervals.pdf` are cited)
#           * `_kde_smooth`, `_load_results`, `_load_best_params`
#                                               -> `figdata/model_pmf.py` as
#             `kde_smooth`, `load_results`, `load_best_params_lenient`
#           * `_COST_LABEL` was the *canonical* cost-label dict (the paper's
#             "Milne-Harrison-Pearce") and is now `figs/_common.COST_LABELS`.

"""SI figure: JSD goodness-of-fit overview (one observable per figure).

Reads the `genpop-jsd-fit` results (`Cache/genpop_jsd_fit/results.yaml`) and
lays out, for one observable (steps / degrees / intervals), a 3×2 grid of
panels — one per H/I cost — each a 3×3 heatmap of **hypothesis × ScaleType**.
Cell colour = JSD (best-fit, lower = better); cell text = the best-fit β and
its JSD, so the whole fit table is visible at a glance.  Cells with no fit yet
(un-generated cells / a fit still running) are drawn grey.

Entry points: `make_jsd_fit_steps`, `make_jsd_fit_degrees`,
`make_jsd_fit_intervals` (thin wrappers over `make_jsd_fit_heatmap`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

from config import PATH_CACHE
from log import info, warn

# Heatmap axes (rows × cols within each panel) and the 6 H/I cost panels.
MODELS = ("H_only", "H_IS", "MH_simplex")
SCALE_TYPES = ("Vocal", "Instrumental", "Theory")
COSTS = ("H_GP", "H_GFO", "H_HP", "I_HK", "I_SE", "I_BE")

# Display labels: paper model and cost names (code keys map to human-readable forms).
# Scale type labels are full unabbreviated names.
_MODEL_LABEL = {
    "H_only": "Harmonicity /\nInterference",
    "H_IS": "Harmony",
    "MH_simplex": "Full",
}
_ST_LABEL = {
    "Vocal": "Vocal",
    "Instrumental": "Instrumental",
    "Theory": "Theory",
}
_COST_LABEL = {
    "H_GP": "Gill-Purves",
    "H_GFO": "Octave-Fifth",
    "H_HP": "Milne-Harrison-Pearce",
    "I_HK": "Hutchinson-Knopoff",
    "I_SE": "Sethares",
    "I_BE": "Berezovsky",
}

_OBS_TITLE = {"steps": "step sizes", "degrees": "scale degrees",
              "intervals": "scale intervals"}


def _load_results(results_path: Optional[Path]) -> dict:
    import yaml
    p = Path(results_path) if results_path else PATH_CACHE / "genpop_jsd_fit" / "results.yaml"
    if not p.exists():
        warn(f"jsd_fit_fig: no results at {p}; run `pipeline.py genpop-jsd-fit` first.")
        return {}
    with open(p) as fh:
        return yaml.safe_load(fh) or {}


def _finish(fig, out_path, save, default_name):
    """Save-and-close (pipeline) or return the live Figure (ipython)."""
    if not save:
        return fig
    out = Path(out_path) if out_path else PATH_CACHE / "figs" / default_name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    info(f"figure rendered and saved to {out}")
    return out


def make_jsd_fit_heatmap(
    observable: str = "steps", *,
    results_path: Optional[Path] = None,
    annotate: bool = True,
    save: bool = False,
    out_path: Optional[Path] = None,
    redo: bool = False,
):
    """3×2 grid (H/I costs) of 3×3 (hypothesis × ScaleType) JSD heatmaps.

    ``observable`` ∈ {steps, degrees, intervals}.  Colour = best-fit JSD on a
    shared scale across all panels; text = ``β`` (and JSD when ``annotate``).
    ``redo`` is accepted for the `pipeline.py figs` dispatch but ignored — this
    figure has no cached figdata; it reads ``genpop_jsd_fit/results.yaml`` fresh.
    """
    if observable not in _OBS_TITLE:
        raise ValueError(f"observable must be one of {tuple(_OBS_TITLE)}")
    results = _load_results(results_path)

    # Assemble JSD + β matrices per cost: shape (cost, model, scale_type).
    n_m, n_s = len(MODELS), len(SCALE_TYPES)
    jsd = {c: np.full((n_m, n_s), np.nan) for c in COSTS}
    beta = {c: np.full((n_m, n_s), np.nan) for c in COSTS}
    for c in COSTS:
        for i, m in enumerate(MODELS):
            for j, st in enumerate(SCALE_TYPES):
                r = (((results.get(m) or {}).get(st) or {}).get(c) or {}).get(observable)
                if r:
                    jsd[c][i, j] = r.get("jsd", np.nan)
                    beta[c][i, j] = r.get("best_beta", np.nan)

    finite = np.concatenate([jsd[c][np.isfinite(jsd[c])] for c in COSTS]) \
        if any(np.isfinite(jsd[c]).any() for c in COSTS) else np.array([0.0, 1.0])
    vmin, vmax = float(np.min(finite)), float(np.max(finite))
    if vmax <= vmin:
        vmax = vmin + 1e-6
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap("RdYlGn_r").copy()
    cmap.set_bad("0.85")                       # grey for missing cells

    fig, axes = plt.subplots(3, 2, figsize=(8.5, 11.0))
    mappable = None
    for k, c in enumerate(COSTS):
        ax = axes[k // 2, k % 2]
        data = np.ma.masked_invalid(jsd[c])
        mappable = ax.imshow(data, cmap=cmap, norm=norm, aspect="auto")
        ax.set_title(_COST_LABEL.get(c, c), fontsize=10, fontweight="bold")
        ax.set_xticks(range(n_s))
        ax.set_xticklabels([_ST_LABEL[s] for s in SCALE_TYPES], fontsize=9, fontweight="bold")
        ax.set_yticks(range(n_m))
        ax.set_yticklabels([_MODEL_LABEL[m] for m in MODELS], fontsize=9, fontweight="bold")
        ax.tick_params(length=0)
        # Cell annotations.
        for i in range(n_m):
            for j in range(n_s):
                if not np.isfinite(jsd[c][i, j]):
                    continue
                tc = "white" if norm(jsd[c][i, j]) > 0.6 else "black"
                txt = f"β={beta[c][i, j]:.2g}"
                if annotate:
                    txt += f"\n{jsd[c][i, j]:.3f}"
                ax.text(j, i, txt, ha="center", va="center", color=tc, fontsize=6.5)

    fig.tight_layout(rect=(0, 0.04, 1, 0.98))
    if mappable is not None:
        cax = fig.add_axes([0.25, 0.015, 0.5, 0.012])
        cb = fig.colorbar(mappable, cax=cax, orientation="horizontal")
        cb.set_label("JSD (best-fit β)", fontsize=8)
        cb.ax.tick_params(labelsize=7)
    return _finish(fig, out_path, save, f"jsd_fit_{observable}.pdf")


def _load_best_params():
    import yaml
    p = PATH_CACHE / "summary" / "best_params.yaml"
    if not p.exists():
        return {}
    with open(p) as fh:
        return yaml.safe_load(fh) or {}


def _kde_smooth(pmf, grid, bw=22.0):
    """Smooth a PMF with ``scipy.stats.gaussian_kde`` at ``bw_method=bw``.

    Mirrors ``gaussian_kde(grid, weights=pmf, bw_method=bw)(grid)``: the curve is
    treated as a weighted point cloud on ``grid`` and smoothed by ``bw · its own
    weighted std``.  This is the key difference from the previous shared-kernel
    smoothing — a narrow *predicted* distribution is no longer over-smoothed by
    the (wider) *empirical* bandwidth, so the genpop curves render at the same
    tightness as a stand-alone ``gaussian_kde`` of that distribution.
    """
    if pmf is None:
        return None
    p = np.asarray(pmf, float)
    s = p.sum()
    if s <= 0:
        return None
    # gaussian_kde needs >1 distinct support point (else a singular covariance);
    # a single-bin spike is already maximally "smooth", so just return it.
    support = grid[p > 0]
    if support.size < 2 or np.ptp(support) == 0:
        return p / s

    # New kde function...
    z = (grid[:, None] - grid[None, :]) / bw

    return (
        np.exp(-0.5 * z**2)
        @ pmf
        / (np.sqrt(2*np.pi) * bw)
    )

#   y = gaussian_kde(grid.astype(float), weights=p, bw_method=bw)(grid)
#   ys = y.sum()
#   return y / ys if ys > 0 else None


def make_jsd_fit_curves(
    observable: str = "steps", *,
    results_path: Optional[Path] = None,
    smooth_bw: float = 22.0,
    cache_root: Optional[Path] = None,
    save: bool = False,
    out_path: Optional[Path] = None,
    redo: bool = False,
):
    """3×3 (hypothesis × ScaleType) grid of best-fit distribution overlays.

    Each subplot draws 9 narrow lines on the observable's cent grid: empirical,
    null, Melody, and the 6 H/I models — every predicted curve taken from the
    genpop dist cache at its JSD best-fit β (`genpop_jsd_fit/results.yaml`),
    mixed over n_ints and smoothed *per curve* with ``gaussian_kde`` at
    ``bw_method=smooth_bw`` (each curve by ``bw·its own std``, not the shared
    empirical kernel the JSD fit uses).  null = H_only@β≈0 (uniform reference);
    Melody = MH_simplex@β≈0 (= M_only).  Big canvas + thin lines for zooming.
    """
    if observable not in _OBS_TITLE:
        raise ValueError(f"observable must be one of {tuple(_OBS_TITLE)}")
    from config import build_model, load_costs, load_hypotheses, load_defaults
    from genpop.jsd_fit import empirical_hist_and_weights
    from genpop.population_cache import kept_beta_grid
    from genpop.population_distributions import GRID_BOUNDS, mixed_model_pmf

    results = _load_results(results_path)
    bp = _load_best_params()
    costs_yaml = load_costs(include_disabled=True)
    hyps_yaml = load_hypotheses(include_disabled=True)
    lo, hi = GRID_BOUNDS[observable]
    grid = np.arange(lo, hi + 1)
    beta0_idx = kept_beta_grid()[0][0]              # lowest kept grid index (β≈0.01)
    cost_cmap = plt.get_cmap("tab10")

    def _params(st, cost, hyp):
        return ((bp.get(st, {}).get(cost, {}).get(hyp) or {}).get("params")) or {}

    def _curve(cost, hyp, st, beta_index, Wn, bw):
        if f"{hyp}_{st}" not in hyps_yaml or cost not in costs_yaml:
            return None
        model = build_model(costs_yaml[cost], hyps_yaml[f"{hyp}_{st}"])
        params = _params(st, cost, hyp)
        # No best_params for this cell → can't locate its dist; skip the line.
        if any(k not in params for k in model.param_names):
            return None
        _, pmf, _ = mixed_model_pmf(
            observable=observable, model=model, params=params,
            n_weights=Wn, beta_index=int(beta_index), cache_root=cache_root)
        return _kde_smooth(pmf, grid, bw)

    def _ref(hyp_family, st, Wn, bw):
        """null (H_only@β0) / Melody (MH_simplex@β0): first cost with a cell."""
        for cost in COSTS:
            c = _curve(cost, hyp_family, st, beta0_idx, Wn, bw)
            if c is not None:
                return c
        return None

    fig, axes = plt.subplots(3, 3, figsize=(17, 13), sharex=True)
    handles_labels = None
    for col, st in enumerate(SCALE_TYPES):
        emp_hist, Wn = empirical_hist_and_weights(st, observable)
        # Each curve smoothed by gaussian_kde at bw_method=smooth_bw (per-curve
        # bandwidth = smooth_bw · that curve's own std).
        emp = _kde_smooth(emp_hist, grid, smooth_bw)
        emp = emp / emp.sum()
        null = _ref("H_only", st, Wn, smooth_bw)
        melody = _ref("MH_simplex", st, Wn, smooth_bw)
        for row, hyp in enumerate(MODELS):
            ax = axes[row, col]
            if emp is not None:
                ax.plot(grid, emp, color="black", lw=1.4, label="empirical", zorder=20)
            if null is not None:
                ax.plot(grid, null, color="0.55", lw=0.8, ls=":", label="null", zorder=2)
            if melody is not None:
                ax.plot(grid, melody, color="navy", lw=0.9, ls="--", label="Melody", zorder=3)
            for ci, cost in enumerate(COSTS):
                r = (((results.get(hyp) or {}).get(st) or {}).get(cost) or {}).get(observable)
                if not r:
                    continue
                curve = _curve(cost, hyp, st, r["best_beta_index"], Wn, smooth_bw)
                curve = curve / curve.sum()
                if curve is not None:
                    ax.plot(grid, curve, color=cost_cmap(ci), lw=0.7,
                            label=_COST_LABEL[cost], zorder=5)
            if row == 0:
                # Column title: scale type (big/bold).
                ax.set_title(_ST_LABEL[st], fontsize=13, fontweight="bold")
            if col == 0:
                # Row label: model family (separate from y-axis label, big/bold).
                ax.text(-0.28, 0.5, _MODEL_LABEL[hyp], transform=ax.transAxes,
                        fontsize=11, fontweight="bold", va="center", ha="right", rotation=90)
                ax.set_ylabel(f"P({observable[:-1]})", fontsize=10)
            if row == 2:
                ax.set_xlabel(f"{_OBS_TITLE[observable]} (cents)", fontsize=10)
            ax.set_xlim(0, hi)
            ax.tick_params(labelsize=9)
            ax.grid(True, alpha=0.25)
            if handles_labels is None and ax.get_legend_handles_labels()[0]:
                handles_labels = ax.get_legend_handles_labels()

    if handles_labels is not None:
        fig.legend(*handles_labels, loc="lower center", ncol=5, fontsize=10,
                   frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.05, 1, 0.98))
    return _finish(fig, out_path, save, f"jsd_fit_curves_{observable}.pdf")


def make_jsd_curves_steps(save: bool = False, **kw):
    return make_jsd_fit_curves("steps", save=save, **kw)


def make_jsd_curves_degrees(save: bool = False, **kw):
    return make_jsd_fit_curves("degrees", save=save, **kw)


def make_jsd_curves_intervals(save: bool = False, **kw):
    return make_jsd_fit_curves("intervals", save=save, **kw)


def make_jsd_fit_steps(save: bool = False, **kw):
    return make_jsd_fit_heatmap("steps", save=save, **kw)


def make_jsd_fit_degrees(save: bool = False, **kw):
    return make_jsd_fit_heatmap("degrees", save=save, **kw)


def make_jsd_fit_intervals(save: bool = False, **kw):
    return make_jsd_fit_heatmap("intervals", save=save, **kw)

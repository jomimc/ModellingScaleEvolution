# ARCHIVED 2026-07-15 — figs/figdata restructure.  NOT LIVE CODE.
# Nothing imports this module; it is kept for provenance only.
# Plan: docs/figs_restructure_plan_2026-07-15.md
#
# MIGRATION:
#     Renamed + split. This is paper **Figure 4** (LLR model comparison).
#           * rendering              -> `figs/fig4.py`
#           * LLR grid assembly      -> `figdata/llr_tables.py` (`model_llr_table`,
#                                       `_interval_grid`, `_step_grid`,
#                                       `_vs_uniform_grid`, `_load_summary`, ...)
#         Verified pixel-identical after the move. NB: this module's `COST_LABELS`
#         had the stale `H_HP` value ("Harrison-Pearce"); the live code uses the
#         paper's "Milne-Harrison-Pearce" from `figs/_common.py`.

"""New figure 5 — the log-likelihood-ratio (LLR) results figure.

The figure is built in three horizontal bands:

  TOP     Scale space as a simplex + how a mean LLR is computed.  Four panels:
          the 3-step octave simplex in 3D (the null), the same triangle
          flattened, the Melody field, and the Harmony field, each coloured by
          the per-scale LLR log(P_model / P_chance).  Ported from
          `tools/simplex_schematic_prototype.py`.

  MIDDLE  The LLR results, with two interchangeable layouts (the `layout` kwarg):
            * "stacked" (default) — TWO heatmaps stacked vertically, every model
              scored against the uniform null on two targets: top = step-size
              LLR (from `step_eval.step_density_llr_table`), bottom =
              scale-interval LLR (from `compare/summary`).  x = model, y = scale
              type.
            * "triple" — a 1x3 row of THREE tables: step-size LLR,
              scale-interval LLR, and a new scale-interval table giving the
              fraction of scales with per-scale LLR > 0.  x = scale type, y =
              model.  (The step-size fraction is omitted: step LLR is pooled per
              scale type, not per scale, so a per-scale fraction is undefined.)
          The H/I cost (Gill–Purves, octave–fifth, …) is a hyperparameter inside
          the Harmony rows; choose one representative cost or the best per cell.

  BOTTOM  Helper distributions (predicted vs empirical), two slim explanatory
          rows (NOT the primary results).  Row 1 = Vocal, row 2 = Theory; each a
          narrow step-size panel + a wide scale-interval panel (panels A-D).  A
          single harmonicity cost (H_HP) is shown — a counterpoint to the
          interference cost the LLR band selects.  Every empirical and model
          curve is smoothed with one fixed-bandwidth KDE (22 cents,
          `jsd_fit_fig._kde_smooth`); only the null is drawn raw.  See
          `make_newfig5_helpers` for the per-panel model sets.

Public entry points (mirroring `new_fig4.py`):
  make_newfig5(...)          — composite (TOP simplex + MIDDLE tables + BOTTOM
                               helpers; `helpers=False` drops the bottom rows).
  make_newfig5_simplex(...)  — TOP simplex schematic standalone.
  make_newfig5_llr(...)      — MIDDLE LLR-table band standalone.
  make_newfig5_helpers(...)  — BOTTOM two-row helper band standalone.

Data accessor (drive this from ipython):
  model_llr_table(observable, ...)  — pandas DataFrame of LLR-vs-null
                                      (models × scale types) for `"step"` or
                                      `"interval"`.  Reads cached aggregates only.

`save=False` (default) returns the live Figure for ipython; `pipeline.py figs`
forces `save=True` to write the PDF.

The LLR here is log(P_model / P_null), with the null = uniform over scale space
(the simplex) — i.e. "comparing models against chance" (see paper Methods).  It
is NOT the vs-Melody head-to-head.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.stats import norm

from config import PATH_CACHE, load_yaml
from log import info, warn


# ===========================================================================
# Shared metadata
# ===========================================================================

# The six Harmony/Interference cost functions (the H/I "model" hyperparameter),
# in display order (harmonicity first, then interference), with paper labels.
COSTS: Tuple[str, ...] = ("H_GP", "H_GFO", "H_HP", "I_HK", "I_SE", "I_BE")
COST_LABELS: Dict[str, str] = {
    "H_GP":  "Gill–Purves",
    "H_GFO": "octave–fifth",
    "H_HP":  "Harrison–Pearce",
    "I_HK":  "Hutchinson–Knopoff",
    "I_SE":  "Sethares",
    "I_BE":  "Berezovsky",
}

# Models scored against the null, with their paper-facing row labels.  Code
# names are internal shorthand (see the code-vs-paper-model-names memory); the
# labels marked "provisional" are not yet settled in the paper.
MODEL_LABELS: Dict[str, str] = {
    "IS_only":    "Interval\nSpacing",
    "MC_only":    "Motor Constraint",
    "M_only":     "Melody",
    "H_only":     "Harmonicity /\nInterference", 
    "H_IS":       "Harmony",
    "MH_simplex": "Full",              # provisional
    "MH_legacy":  "Full (legacy)",     # provisional: direct-ratio MH (pE_step)
}
# Default rows; override via the `models` kwarg.
DEFAULT_MODELS: Tuple[str, ...] = ("H_only", "IS_only", "H_IS", "M_only", "MH_simplex")

# Models whose LLR depends on the chosen H/I cost (the rest are cost-independent).
COST_DEP_MODELS = frozenset({"H_only", "H_IS", "MH_simplex", "MH_legacy"})

# Code model → key in the `compare/summary` pickle's per-ScaleType block.
_SUMMARY_KEY: Dict[str, str] = {
    "M_only":     "M_only_vs_uniform",
    "IS_only":    "IS_only_vs_uniform",
    "MC_only":    "MC_only_vs_uniform",
    "H_only":     "H_only_vs_uniform",
    "H_IS":       "H_IS_vs_uniform",
    "MH_simplex": "MH_simplex_vs_uniform",
    "MH_legacy":  "MH_vs_uniform",
}
# Code model → hyp-family name used by `step_density_llr_table`.  Models absent
# here have no cached step-size prediction (MC_only, MH_legacy) → NaN.
_STEP_FAMILY: Dict[str, str] = {
    "M_only":     "M_only",
    "IS_only":    "IS_only",
    "H_only":     "H_only",
    "H_IS":       "H_IS",
    "MH_simplex": "MH_simplex",
}

SCALE_TYPES: Tuple[str, ...] = ("Vocal", "Instrumental", "Theory")


def _finish(fig, out_path: Optional[Path], save: bool, default_name: str):
    """Persist the figure (pipeline) or hand it back live (ipython).

    Matches the `new_fig4._finish` contract so `pipeline.py figs` can drive
    every entry point uniformly.
    """
    if not save:
        return fig
    if out_path is None:
        out_path = Path(PATH_CACHE) / "figs" / default_name
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    info(f"figure rendered and saved to {out_path}")
    return None


# ===========================================================================
# TOP BAND — simplex schematic
# ===========================================================================
#
# Ported from tools/simplex_schematic_prototype.py.  A 3-step octave scale is
# three steps (s1, s2, s3) >= 0 summing to 1200 cents, so the set of all such
# scales is a triangle (the 2-simplex).  Colour is the per-scale LLR,
# log(P_model / P_chance): the null is 0 everywhere; positive (red) = the model
# places more probability there than chance, negative (blue) = less.
#
# NOTE: the GFO + IS fields below are the prototype's inlined copies, kept so
# the schematic is self-contained.  Follow-up (see prototype): call the
# production GFO + IS via the cost machinery so the landscape is provably
# identical to the pipeline.

OCT = 1200

# Canonical Melody parameters (models.yaml -> melody.canonical), read once.
_canon = load_yaml()["melody"]["canonical"]
SIGMA, L, I0 = float(_canon["sigma"]), float(_canon["L"]), float(_canon["I0"])

# Harmony model: octave-fifth (GFO) harmonicity, width w, strength beta.  beta
# is not pinned (the prototype computes the field directly).
W_GFO = 20.0
BETA = 3.0

# Equilateral-triangle vertices in 2D (s1, s2, s3 corners).
_V = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2.0]])

# Diverging map with a non-white (pale-yellow) centre, so the null panels read
# as a filled colour rather than blank.  Red = above chance, blue = below.
_CMAP_SIMPLEX = "RdYlBu_r"
_VLIM = 4.0                                  # symmetric LLR colour limit
_LEVELS = np.linspace(-_VLIM, _VLIM, 256)    # fine → fields read as continuous

# Example scales (steps in cents, summing to 1200) illustrating mean LLR.
# Each entry: (steps, label, label-offset in points).
_EXAMPLES = [
    ((500, 400, 300), "P1", (-14, -5)),   # both: fourth (500) + fifth (700), no tiny steps
    ((130, 370, 700), "P2", (-8, 4)),     # Harmony > IS: fourth+fifth, but a small 130-cent step
    ((400, 400, 400), "P3", (6, -2)),     # IS > Harmony: comfortable equal steps, no harmonics
]


def _gfo_norm_table() -> np.ndarray:
    """GFO harmonicity over octave-equivalent intervals [0, 1200), normalised
    min->0, std->1 (matches precompute._normalize_per_row)."""
    I = np.arange(OCT, dtype=float)
    raw = (np.exp(-((I - 702) / W_GFO) ** 2 / 2)
           + np.exp(-((I - 1200) / W_GFO) ** 2 / 2)) / (W_GFO * np.sqrt(2 * np.pi))
    return (raw - raw.min()) / raw.std()


_GFO = _gfo_norm_table()


def _is_factor(s):
    """Interval-spacing per-step likelihood, Phi(s/2; sigma)^L (unnormalised)."""
    return norm.cdf(s / 2.0, 0.0, SIGMA) ** L


def _model_fields(s1, s2, s3):
    """Return (melody, harmony) unnormalised densities at simplex points.

    Melody (M_only) is the product of the IS step factors; on a fixed-octave
    simplex the motor-cost factor is constant, so Melody here = interval
    spacing.  Harmony (H_IS) multiplies in exp(beta * mean-harmonicity), with
    GFO averaged over the scale's six octave-equivalent intervals.
    """
    is_prod = _is_factor(s1) * _is_factor(s2) * _is_factor(s3)        # M_only (octave)
    ivals = np.stack([s1, s2, s3, s1 + s2, s2 + s3, s3 + s1], axis=0)
    idx = np.clip(np.round(ivals).astype(int), 0, OCT - 1)
    f_harm = _GFO[idx].mean(axis=0)                                  # mean harmonicity
    harmony = np.exp(BETA * f_harm) * is_prod                        # H_IS
    return is_prod, harmony


def _llr(field):
    """Per-point LLR = log(density / mean density) — i.e. log(P / chance)."""
    return np.log(field / field.mean())


def _barycentric_grid(n=160):
    """Regular barycentric lattice; returns (x, y, s1, s2, s3)."""
    a, b, c = [], [], []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            a.append(i / n)
            b.append(j / n)
            c.append(1.0 - i / n - j / n)
    a, b, c = np.array(a), np.array(b), np.array(c)
    xy = a[:, None] * _V[0] + b[:, None] * _V[1] + c[:, None] * _V[2]
    return xy[:, 0], xy[:, 1], a * OCT, b * OCT, c * OCT


def _tri_outline(ax):
    tri = np.vstack([_V, _V[0]])
    ax.plot(tri[:, 0], tri[:, 1], color="0.2", lw=1.0)
    ax.set_aspect("equal")
    ax.margins(0.13)            # headroom so the outward corner labels aren't clipped
    ax.axis("off")


def _label_corners(ax):
    """Annotate the triangle's three sides (edge midpoints) with s1, s2, s3.

    Each label sits just outside the midpoint of an edge (pushed out from the
    centroid).  `annotation_clip=False` is essential: the labels sit outside the
    triangle, and matplotlib otherwise suppresses any annotation whose anchor
    falls outside the axes data area.
    """
    centroid = _V.mean(0)
    edges = ((_V[0], _V[1]), (_V[1], _V[2]), (_V[2], _V[0]))
    for (p, q), lab in zip(edges, (r"$s_1$", r"$s_2$", r"$s_3$")):
        mid = (p + q) / 2.0
        ax.annotate(lab, mid + (mid - centroid) * 0.18, ha="center", va="center",
                    fontsize=8, clip_on=False, annotation_clip=False)


def _draw_llr(ax, x, y, vals, title, label_corners=True):
    # extend="neither": values are clipped to [-VLIM, VLIM], so no out-of-range
    # caps are needed (this is what removes the spikes on the colorbar).
    tcf = ax.tricontourf(x, y, np.clip(vals, -_VLIM, _VLIM), levels=_LEVELS,
                         cmap=_CMAP_SIMPLEX, extend="neither")
    _tri_outline(ax)
    ax.set_title(title, fontsize=9, pad=12)   # pad clears the apex s3 label
    if label_corners:
        _label_corners(ax)
    return tcf


def _draw_null_flat(ax, title):
    x, y, *_ = _barycentric_grid(60)
    ax.tricontourf(x, y, np.zeros_like(x), levels=_LEVELS, cmap=_CMAP_SIMPLEX)
    _tri_outline(ax)
    ax.set_title(title, fontsize=9, pad=12)   # pad clears the apex s3 label
    _label_corners(ax)


def _draw_simplex_3d(ax, title):
    verts = [[(OCT, 0, 0), (0, OCT, 0), (0, 0, OCT)]]
    face = plt.get_cmap(_CMAP_SIMPLEX)(0.5)        # LLR = 0 colour (centre of map)
    ax.add_collection3d(Poly3DCollection(verts, alpha=0.9, facecolor=face,
                                         edgecolor="0.2"))
    for a, b in [((OCT, 0, 0), (0, OCT, 0)), ((0, OCT, 0), (0, 0, OCT)),
                 ((0, 0, OCT), (OCT, 0, 0))]:
        ax.plot(*zip(a, b), color="0.2", lw=0.8)
    ax.set_xlim(0, OCT); ax.set_ylim(0, OCT); ax.set_zlim(0, OCT)
    ax.set_xlabel(r"$s_1$", fontsize=8, labelpad=-12)
    ax.set_ylabel(r"$s_2$", fontsize=8, labelpad=-12)
    ax.set_zlabel(r"$s_3$", fontsize=8, labelpad=-12)
    # Drop the numeric (0/1200) ticks: in the 1x4 layout they overlap into an
    # illegible smear.  The simplex is a schematic — the corner/axis labels
    # carry the meaning, the exact cent values do not.
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.view_init(elev=26, azim=35)
    ax.set_title(title, fontsize=9)


def _to_xy(s1, s2, s3):
    return (s1 / OCT) * _V[0] + (s2 / OCT) * _V[1] + (s3 / OCT) * _V[2]


def _overlay_examples(ax, llr_vals):
    """Plot the example scales, each dot filled with its own LLR colour."""
    cmap = plt.get_cmap(_CMAP_SIMPLEX)
    for (steps, lab, off), v in zip(_EXAMPLES, llr_vals):
        p = _to_xy(*steps)
        color = cmap((np.clip(v, -_VLIM, _VLIM) + _VLIM) / (2 * _VLIM))
        ax.plot(p[0], p[1], "o", ms=4.5, mfc=color, mec="k", mew=1.0, zorder=5)
        ax.annotate(lab, (p[0], p[1]), xytext=off, textcoords="offset points",
                    fontsize=7, fontweight="bold", zorder=6)


def _example_llr(mel_grid, har_grid):
    """Per-example LLR under each model (grid fields supply the normalisers)."""
    exs = np.array([s for s, _l, _o in _EXAMPLES], dtype=float)
    mel_e, har_e = _model_fields(exs[:, 0], exs[:, 1], exs[:, 2])
    return np.log(mel_e / mel_grid.mean()), np.log(har_e / har_grid.mean())


def _print_example_step_probs():
    """Print the per-step Interval-Spacing factors for the example scales.

    On a fixed-octave simplex the Melody model reduces to Interval Spacing: the
    Motor-Constraint product, exp(-sum(s)/I0) = exp(-1200/I0), is identical for
    every octave scale and cancels.  What remains, IS = Phi(s/2; sigma)^L, only
    penalises steps too small to be reliably distinguished -- so this shows which
    step (if any) drags a scale's Interval-Spacing likelihood down (e.g. P2's
    100-cent step).
    """
    print(f"\nInterval-Spacing per-step factors on the octave simplex "
          f"(sigma={SIGMA:.1f}, L={L:.1f}):")
    print(f"  {'scale':<20}{'step':>6}{'IS = Phi(s/2)^L':>18}")
    for steps, lab, _ in _EXAMPLES:
        s = np.array(steps, dtype=float)
        is_f = norm.cdf(s / 2.0, 0.0, SIGMA) ** L
        for i, st in enumerate(steps):
            head = f"{lab} {tuple(steps)}" if i == 0 else ""
            print(f"  {head:<20}{st:>6.0f}{is_f[i]:>18.3f}")
        print(f"  {'product ->':<20}{'':>6}{is_f.prod():>18.3f}")


def draw_simplex_row(fig, axes, *, examples: bool = True):
    """Draw the four-panel simplex schematic into `axes` (length-4 sequence).

    axes[0] must be a 3D axis (projection="3d"); axes[1:] are 2D.  Returns the
    filled-contour handle (for a shared colorbar).
    """
    ax_3d, ax_flat, ax_mel, ax_har = axes
    x, y, s1, s2, s3 = _barycentric_grid(160)
    mel, har = _model_fields(s1, s2, s3)

    ax_3d.set_title('A  Scale Space', fontsize=10, fontweight='bold', loc='left')

    _draw_simplex_3d(ax_3d, "null (3D simplex)")
    _draw_null_flat(ax_flat, "null (flattened)")
    # On the octave simplex the Melody field IS the Interval-Spacing field (the
    # Motor-Constraint product is constant), and Harmony = Interval Spacing +
    # harmonicity.  Labelling the two panels IS and Harmony makes that nesting
    # explicit and avoids implying MC is at work here.
    _draw_llr(ax_mel, x, y, _llr(mel), "Interval Spacing", label_corners=True)
    tcf = _draw_llr(ax_har, x, y, _llr(har), "Harmony")

    if examples:
        lm, lh = _example_llr(mel, har)
        _overlay_examples(ax_mel, lm)
        _overlay_examples(ax_har, lh)
        _print_example_step_probs()

    # Curved "flatten" arrow between the 3D and flattened nulls.
    p0 = ax_3d.get_position()
    p1 = ax_flat.get_position()
    ymid = (p1.y0 + p1.y1) / 2
    arr = FancyArrowPatch((p0.x1 - 0.01, ymid), (p1.x0 + 0.01, ymid),
                          transform=fig.transFigure,
                          connectionstyle="arc3,rad=-0.3", arrowstyle="-|>",
                          mutation_scale=12, color="0.35", lw=1.2)
    fig.add_artist(arr)
    return tcf


def _add_simplex_colorbar(fig, axes, *, orientation="vertical"):
    """Continuous LLR colorbar for the simplex panels.

    Built from a `ScalarMappable` (not the filled-contour handle) so it is a
    smooth gradient with no discrete bands and no triangular extend caps; ticks
    are spaced 2 apart.
    """
    sm = ScalarMappable(norm=Normalize(-_VLIM, _VLIM), cmap=_CMAP_SIMPLEX)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, orientation=orientation,
                        fraction=0.05, pad=0.02,
                        ticks=np.arange(-_VLIM, _VLIM + 0.1, 2))
    cbar.set_label(r"model probability over chance, $\delta \log P$", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    return cbar


def make_newfig5_simplex(out_path: Optional[Path] = None, save: bool = False,
                         redo: bool = False, *, examples: bool = True):
    """TOP band standalone: the four-panel simplex schematic.

    `redo` is accepted for `pipeline.py figs` uniformity but ignored — this
    figure only reads cached aggregates and recomputes nothing.
    """
    fig = plt.figure(figsize=(9.0, 3.0))
    ax_3d = fig.add_subplot(1, 4, 1, projection="3d")
    ax_flat = fig.add_subplot(1, 4, 2)
    ax_mel = fig.add_subplot(1, 4, 3)
    ax_har = fig.add_subplot(1, 4, 4)
    draw_simplex_row(fig, (ax_3d, ax_flat, ax_mel, ax_har), examples=examples)
    _add_simplex_colorbar(fig, [ax_mel, ax_har])
    return _finish(fig, out_path, save, "newfig5_simplex.pdf")


# ===========================================================================
# MIDDLE BAND — LLR results (two heatmaps, every model vs the null)
# ===========================================================================
#
# Data is read directly from the cached aggregates, so visualising from ipython
# is fast and side-effect-free:
#   * scale-interval LLR  ← Cache/summary/<cost>__<src>__default.pkl
#   * step-size LLR       ← step_eval.step_density_llr_table (pools step_density
#                           batches; no recompute)


# Memoise the (read-only) aggregate pickles so repeated ipython calls — and the
# per-(cost, model, scale type) override reads — don't re-load from disk.
_PKL_CACHE: Dict[str, dict] = {}
# Memoise reconstructed vs-uniform grids per (model, cost) for the override path.
_GRID_CACHE: Dict[tuple, tuple] = {}
# Override warnings already emitted (warn once each).
_OVERRIDE_WARNED: set = set()

# Cost-dependent models that support a parameter override (those `summary`
# reconstructs from per_scale_evidence: H_only, H_IS, MH_simplex).
_OVERRIDE_MODELS = frozenset({"H_only", "H_IS", "MH_simplex"})


def _load_pickle(path: Path) -> dict:
    key = str(path)
    if key not in _PKL_CACHE:
        with open(path, "rb") as f:
            _PKL_CACHE[key] = pickle.load(f)
    return _PKL_CACHE[key]


def _nearest_idx(values: Sequence, target) -> int:
    """Index of the grid value nearest `target` (params are pinned by value)."""
    return int(np.argmin(np.abs(np.asarray(values, dtype=float) - float(target))))


def _load_summary(cost: str, m_only_source: str = "canonical") -> dict:
    """Load one cached `compare/summary` result dict (all models vs uniform)."""
    path = Path(PATH_CACHE) / "summary" / f"{cost}__{m_only_source}__default.pkl"
    if not path.exists():
        avail = sorted(p.stem for p in (Path(PATH_CACHE) / "summary").glob("*.pkl"))
        raise FileNotFoundError(
            f"no cached summary {path.name!r}.  Run `pipeline.py summary`, or "
            f"pick from: {avail}"
        )
    return _load_pickle(path)


def _vs_uniform_grid(model: str, cost: str, m_only_source: str,
                     nmax: int = 20) -> tuple:
    """Full (n_β, *param) LLR-vs-uniform grid per ScaleType for `model`/`cost`.

    Reconstructed exactly as `compare/summary` does — `per_scale_evidence`
    (merged across the three ScaleType models) + `log V` + `aggregate_by_scale_type`
    — so it reads the *same* per_scale_evidence / Z′ caches summary uses, and
    therefore works for **every** cost (unlike the standalone `m_vs_mh_simplex`
    compare pickle, which was only built for a subset).  `summary` keeps only the
    best cell of this grid; the override keeps the whole thing.

    Returns ``(by_st, frac_by_st, param_names, param_values, beta_grid)`` where
    ``by_st[st]["weighted_mean_log_lr"]`` is the (n_β, *param) mean-LLR grid and
    ``frac_by_st[st]`` is the matching (n_β, *param) grid of the *fraction of
    in-scope scales with per-scale LLR > 0* (parallels aggregate's best-cell
    ``frac_log_lr_gt0``, but kept for every cell so a pinned-parameter override
    can read the fraction at its selected cell).  Memoised per (model, cost,
    source).
    """
    key = (model, cost, m_only_source)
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
        model, cost, z_policy="default", jobs=1, nmax=nmax,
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


def _interval_llr_override(cost: str, model: str, st: str,
                           override: dict, m_only_source: str,
                           field: str = "mean_lr") -> float:
    """Scale-interval statistic for `model`/`cost` with params pinned.

    `override` is a ``{param: value}`` dict (e.g. ``{"w": 20}``); β and any
    unpinned param are maximised over.  The grid is the same vs-uniform grid
    `summary` builds (see `_vs_uniform_grid`), so this is exact and available
    for every cost.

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
            model, cost, m_only_source)
    except Exception as exc:                            # missing per_scale_evidence/Z'
        wkey = (model, cost)
        if wkey not in _OVERRIDE_WARNED:
            _OVERRIDE_WARNED.add(wkey)
            info(f"param_override: could not load evidence for {model}/{cost} "
                 f"({exc}); run `pipeline.py summary --cost {cost}` first.")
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
                   costs: Sequence[str], m_only_source: str,
                   override: Optional[dict] = None, field: str = "mean_lr"):
    """LLR-vs-null statistic on scale intervals.

    Returns ``(indep, dep)``:
      indep[model][st]        — cost-independent models (one value per st).
      dep[model][st][cost]    — cost-dependent models (one value per cost).

    `field` picks which cached statistic to read from each per-model block:
    ``"mean_lr"`` (the mean LLR-vs-null, default) or ``"frac_gt0"`` (the
    fraction of scales with per-scale LLR > 0 at the best cell).

    `override` is ``{cost: {param: value}}``; for any cost it names, the
    cost-dependent models use the pinned-parameter statistic (via
    `_interval_llr_override`) instead of the cached best-fit cell.
    """
    override = override or {}
    # Cost-independent models are identical in every cost's pickle — read once.
    base = None
    for c in costs:
        try:
            base = _load_summary(c, m_only_source)
            break
        except FileNotFoundError:
            continue

    indep: Dict[str, dict] = {}
    dep: Dict[str, dict] = {}
    for m in models:
        key = _SUMMARY_KEY[m]
        if m in COST_DEP_MODELS:
            dep[m] = {st: {} for st in scale_types}
            for c in costs:
                ov = override.get(c)
                if ov:                              # pinned parameter(s) for this cost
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
               costs: Sequence[str], beta_mode: str,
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
    tbl = step_density_llr_table(cost_names=list(costs), hyp_families=fams,
                                 scale_types=list(scale_types),
                                 normalisation=step_normalisation)
    idx = tbl["index"]
    st_pos = {s: i for i, s in enumerate(idx["scale_types"])}
    cost_pos = {c: i for i, c in enumerate(idx["cost_names"])}
    hyp_pos = {h: i for i, h in enumerate(idx["hyp_families"])}
    cb = tbl["cost_based"]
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
            for c in costs:
                ci = cost_pos[c]
                if beta_mode == "fit":
                    bi = int(bbi[si, ci, h])
                    val = cb[si, ci, h, bi] if bi >= 0 else np.nanmax(cb[si, ci, h])
                else:
                    val = np.nanmax(cb[si, ci, h])
                dep[m][st][c] = float(val)
    return indep, dep


def _representative_cost(costs: Sequence[str], scale_types: Sequence[str],
                         scope: str, m_only_source: str,
                         override: Optional[dict] = None) -> Optional[str]:
    """The single H/I cost with the highest Harmony (H_IS) scale-interval LLR.

    `scope` selects what "best overall" means: ``"overall"`` averages the LLR
    across the displayed scale types; otherwise it is a single ScaleType
    (``"Theory"`` / ``"Vocal"`` / ``"Instrumental"``).  The cost is always
    chosen from the scale-interval fit (the paper's fitting target) so the same
    representative is used in both heatmaps.  Any `override` is applied first, so
    a cost is judged at its pinned parameters.
    """
    _, dep = _interval_grid(["H_IS"], scale_types, costs, m_only_source, override)
    sts = list(scale_types) if scope == "overall" else [scope]
    best_c, best_v = None, -np.inf
    for c in costs:
        vals = [dep["H_IS"][st].get(c, np.nan) for st in sts]
        v = np.nanmean(vals) if np.any(np.isfinite(vals)) else -np.inf
        if np.isfinite(v) and v > best_v:
            best_v, best_c = v, c
    return best_c


def model_llr_table(observable: str = "interval", *,
                    models: Sequence[str] = DEFAULT_MODELS,
                    scale_types: Sequence[str] = SCALE_TYPES,
                    costs: Sequence[str] = COSTS,
                    hi_select: str = "representative",
                    best_overall_on: str = "overall",
                    hi_cost: Optional[str] = None,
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
        How to fix the H/I cost inside the Harmony rows:
          * ``"representative"`` (default) — one cost for all such cells, the
            best on `best_overall_on` (see `_representative_cost`).
          * ``"per_cell"`` — for each Harmony cell pick the cost that maximises
            that cell's LLR (H/I model treated as a per-cell hyperparameter).
        Ignored if `hi_cost` is given (explicit cost wins).
    best_overall_on
        Scope for the representative cost: ``"overall"`` | ``"Theory"`` |
        ``"Vocal"`` | ``"Instrumental"``.
    hi_cost
        Force a specific cost code for all Harmony rows.
    beta_mode
        Step-size only: ``"fit"`` (reuse the interval-fitted β) or ``"max"``.
    param_override
        ``{cost: {param: value}}`` — pin cost-function parameters instead of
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
        If True, also return a DataFrame of which cost was used per cell.

    Returns
    -------
    DataFrame (index = model codes, columns = scale_types), or
    ``(df, meta)`` if `return_meta`.
    """
    models = list(models)
    scale_types = list(scale_types)
    costs = list(costs)

    if observable == "interval":
        indep, dep = _interval_grid(models, scale_types, costs, m_only_source,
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
        indep, dep = _step_grid(models, scale_types, costs, beta_mode,
                                step_normalisation)
    else:
        raise ValueError(f"observable must be 'interval' or 'step'; got {observable!r}")

    # Resolve the representative cost once (always from the interval fit).
    rep_cost = hi_cost
    if rep_cost is None and hi_select == "representative":
        rep_cost = _representative_cost(costs, scale_types, best_overall_on,
                                        m_only_source, param_override)

    data: Dict[str, dict] = {}
    meta: Dict[str, dict] = {}
    for m in models:
        row, mrow = {}, {}
        for st in scale_types:
            if m not in COST_DEP_MODELS:
                row[st] = indep.get(m, {}).get(st, np.nan)
                mrow[st] = None
                continue
            cmap = dep.get(m, {}).get(st, {})
            if not cmap or not np.any(np.isfinite(list(cmap.values()))):
                row[st], mrow[st] = np.nan, None
            elif rep_cost is not None:
                row[st], mrow[st] = cmap.get(rep_cost, np.nan), rep_cost
            else:                                   # per_cell: argmax over costs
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


# ---------------------------------------------------------------------------
# Drawing

def _normalize_by(df: pd.DataFrame, ref_model: str) -> pd.DataFrame:
    """Divide each ScaleType column by the reference model's LLR in that column.

    `df` is model-indexed (rows = models, columns = scale types).  The colour of
    each cell becomes its LLR as a fraction of the reference model's LLR for the
    *same* scale type, so the two heatmaps (with very different raw magnitudes)
    read on one comparable scale.  Where the reference is non-finite or <= 0,
    falls back to that column's maximum.
    """
    col_max = df.max(axis=0)
    if ref_model in df.index:
        ref = df.loc[ref_model].copy()
        bad = ~(np.isfinite(ref) & (ref > 0))
        ref[bad] = col_max[bad]
    else:
        ref = col_max
    return df.div(ref, axis=1)


def _draw_heatmap(ax, value_df, color_df, meta_df, *, title, vmax,
                  annotate, show_cost, show_x=True, show_y=True,
                  x_is_model=True, sf=2):
    """Draw one heatmap into `ax`.  Returns the image.

    The frames may be in either orientation; `x_is_model` says which axis is
    the model axis so the tick labels get the paper model names (via
    `MODEL_LABELS`) and the scale types stay verbatim:
      * `x_is_model=True`  — rows = scale types (y), columns = models (x).
        (the stacked layout, after transposing the model-indexed table.)
      * `x_is_model=False` — rows = models (y), columns = scale types (x).
        (the 1x3 triple layout, used un-transposed.)
    Colour comes from `color_df` (e.g. LLR ÷ Full, or the fraction itself);
    the printed number comes from `value_df`.  The scale is sequential from
    white at zero.
    """
    cvals = color_df.to_numpy(dtype=float)
    rvals = value_df.to_numpy(dtype=float)
    ncol, nrow = len(value_df.columns), len(value_df.index)
    im = ax.imshow(cvals, cmap="Reds", vmin=0.0, vmax=vmax, aspect="auto")
    if x_is_model:
        xlabels = [MODEL_LABELS.get(m, m) for m in value_df.columns]
        ylabels = list(value_df.index)
#       xrot, xha = 25, "right"
        xrot, xha = 0, "center"
    else:
        xlabels = list(value_df.columns)
        ylabels = [MODEL_LABELS.get(m, m) for m in value_df.index]
        xrot, xha = 0, "center"
    ax.set_xticks(range(ncol))
    ax.set_xticklabels(xlabels if show_x else [], rotation=xrot, ha=xha, fontsize=9)
    ax.set_yticks(range(nrow))
    ax.set_yticklabels(ylabels if show_y else [], fontsize=9)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, fontsize=10, fontweight='bold', loc='left')

    # White separators between cells: a minor-tick grid on the cell boundaries.
    ax.set_xticks(np.arange(-0.5, ncol, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, nrow, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2.5)
    ax.tick_params(which="minor", length=0)

    if annotate:
        for i in range(rvals.shape[0]):
            for j in range(rvals.shape[1]):
                v = rvals[i, j]
                if not np.isfinite(v):
                    continue
                txt = f"{v:.{sf}f}"
                if show_cost and meta_df is not None:
                    c = meta_df.iat[i, j]
                    if c:
                        txt += f"\n{COST_LABELS.get(c, c)}"
                ratio = cvals[i, j]
                dark = np.isfinite(ratio) and ratio / vmax > 0.6
                ax.text(j, i, txt, ha="center", va="center", fontsize=10,
                        fontweight="medium",
                        color="white" if dark else "black")
    return im


def _hi_note(kw) -> str:
    """One-line note describing how the H/I cost was fixed (for the step title).

    Mirrors the `model_llr_table` cost-selection logic so the heatmap title
    states exactly which Harmony/Interference cost the cost-dependent rows use:
    an explicit `hi_cost`, the representative best-on-<scope> cost, or per-cell.
    Any `param_override` is appended as a "forced:" clause.
    """
    override = kw.get("param_override")
    if kw.get("hi_cost"):
        note = f"H/I cost = {COST_LABELS.get(kw['hi_cost'], kw['hi_cost'])}"
    elif kw.get("hi_select", "representative") == "representative":
        rep = _representative_cost(
            list(kw.get("costs", COSTS)),
            list(kw.get("scale_types", SCALE_TYPES)),
            kw.get("best_overall_on", "overall"),
            kw.get("m_only_source", "canonical"),
            override,
        )
        scope = kw.get("best_overall_on", "overall")
        note = f"H/I cost = {COST_LABELS.get(rep, rep)} (best on {scope})"
    else:
        note = "best H/I cost per cell"
    if override:
        forced = "; ".join(
            f"{COST_LABELS.get(c, c)} " + ",".join(f"{k}={v}" for k, v in p.items())
            for c, p in override.items()
        )
        note += f"  ·  forced: {forced}"
    return note


def _draw_three_tables(fig, ax_step, ax_int, ax_frac, *, kw,
                       normalize_color=True, norm_model="MH_simplex"):
    """Draw the new 1x3 LLR band, all in display orientation rows = model (y),
    columns = scale type (x) — i.e. the model-indexed tables un-transposed.

      ax_step  step-size mean LLR-vs-null.
      ax_int   scale-interval mean LLR-vs-null.
      ax_frac  scale-interval fraction of in-scope scales with LLR > 0.

    The two mean-LLR tables are coloured, by default, by that LLR as a fraction
    of `norm_model` (Full) within each scale type, so they share one 0..~1
    colorbar (raw step-size and interval LLR differ by ~50x); `normalize_color`
    False reverts to raw LLR with a per-table scale.  The fraction table is a
    natural 0..1 quantity, so it always uses its own 0..1 colorbar.  The H/I
    cost inside the cost-dependent rows is fixed exactly as in
    `_draw_two_heatmaps` (see `_hi_note`).  `kw` is forwarded to
    `model_llr_table`.
    """
    show_cost = (kw.get("hi_select", "representative") == "per_cell"
                 and kw.get("hi_cost") is None)

    step_df, step_meta = model_llr_table("step", return_meta=True, **kw)
    int_df,  int_meta  = model_llr_table("interval", return_meta=True, **kw)
    frac_df, frac_meta = model_llr_table("interval", metric="frac_gt0",
                                         return_meta=True, **kw)

    if normalize_color:
        step_col = _normalize_by(step_df, norm_model)
        int_col  = _normalize_by(int_df, norm_model)
        cbar_label = (r"$\langle \delta \log P \rangle$, rescaled by heatmap row")
    else:
        step_col, int_col = step_df, int_df
        cbar_label = "LLR vs null"

    def _vmax(*dfs):
        v = np.concatenate([d.to_numpy(float).ravel() for d in dfs])
        v = float(np.nanmax(v)) if np.isfinite(v).any() else 1.0
        return max(v, 1e-6)

    hi_note = _hi_note(kw)
    print(hi_note)
    if normalize_color:
        v_step = v_int = _vmax(step_col, int_col)         # shared, comparable scale
    else:
        v_step, v_int = _vmax(step_col), _vmax(int_col)   # raw: per-table scale

    # No transpose: the model-indexed tables already have rows = model (y),
    # columns = scale type (x).  Only the leftmost table shows y (model) labels.
    im_s = _draw_heatmap(ax_step, step_df, step_col, step_meta,
                         title=f"step-sizes", vmax=v_step,
                         annotate=True, show_cost=show_cost, show_x=True,
                         show_y=True, x_is_model=False, sf=3)
    im_i = _draw_heatmap(ax_int, int_df, int_col, int_meta,
                         title="scale intervals  ·  mean LLR", vmax=v_int,
                         annotate=True, show_cost=show_cost, show_x=True,
                         show_y=False, x_is_model=False, sf=2)
    im_f = _draw_heatmap(ax_frac, frac_df, frac_df, frac_meta,
                         title="scale intervals  ·  frac(LLR > 0)", vmax=1.0,
                         annotate=True, show_cost=show_cost, show_x=True,
                         show_y=False, x_is_model=False, sf=2)

    # Shared colorbar for the two mean-LLR tables; own 0..1 bar for the fraction.
    if normalize_color:
        cbar = fig.colorbar(im_i, ax=[ax_step, ax_int], fraction=0.046, pad=0.04)
        cbar.set_label(cbar_label, fontsize=8)
        cbar.set_ticks([0, 1])
        cbar.set_ticklabels(["0", "Max"])
        cbar.ax.tick_params(labelsize=7)
    else:
        for ax, im in ((ax_step, im_s), (ax_int, im_i)):
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label(cbar_label, fontsize=7)
            cbar.ax.tick_params(labelsize=6)
    cbar_f = fig.colorbar(im_f, ax=ax_frac, fraction=0.046, pad=0.04)
    cbar_f.set_label("fraction of scales with LLR > 0", fontsize=8)
    cbar_f.ax.tick_params(labelsize=7)
    return im_i


def _draw_two_heatmaps(fig, ax_step, ax_int, *, kw, normalize_color=True,
                       norm_model="MH_simplex"):
    """Draw the step-size (top) and scale-interval (bottom) heatmaps.

    Axes: x = model, y = scale type.  Cells print the raw LLR-vs-null; their
    colour is, by default, that LLR as a fraction of the `norm_model` (Full)
    LLR *within the same scale type* (`normalize_color`).  That puts both
    heatmaps on one comparable 0..~1 scale (raw step-size and scale-interval
    LLR differ by ~50x), so they share a single colorbar.  `normalize_color`
    False reverts to raw LLR with a per-heatmap scale.

    `kw` is the kwarg dict forwarded to `model_llr_table`.
    """
    show_cost = (kw.get("hi_select", "representative") == "per_cell"
                 and kw.get("hi_cost") is None)

    step_df, step_meta = model_llr_table("step", return_meta=True, **kw)
    int_df, int_meta = model_llr_table("interval", return_meta=True, **kw)

    if normalize_color:
        step_col = _normalize_by(step_df, norm_model)
        int_col = _normalize_by(int_df, norm_model)
        cbar_label = (r"$\langle \delta \log P \rangle$, rescaled by heatmap row")
    else:
        step_col, int_col = step_df, int_df
        cbar_label = "LLR vs null"

    def _vmax(*dfs):
        v = np.concatenate([d.to_numpy(float).ravel() for d in dfs])
        v = float(np.nanmax(v)) if np.isfinite(v).any() else 1.0
        return max(v, 1e-6)

    # How the H/I cost was fixed — annotate on the step (top) heatmap title.
    hi_note = _hi_note(kw)
    print(hi_note)

    # Transpose to display orientation: rows = scale type (y), cols = model (x).
    sV, sC, sM = step_df.T, step_col.T, step_meta.T
    iV, iC, iM = int_df.T, int_col.T, int_meta.T

    if normalize_color:
        v_step = v_int = _vmax(sC, iC)            # shared, comparable scale
    else:
        v_step, v_int = _vmax(sC), _vmax(iC)      # raw: per-heatmap scale

    # Top heatmap hides x labels (same models as the bottom one).
    im_s = _draw_heatmap(ax_step, sV, sC, sM, title=f"B  Step-sizes",
                         vmax=v_step, annotate=True, show_cost=show_cost,
                         show_x=False, sf=3)
    im_i = _draw_heatmap(ax_int, iV, iC, iM, title="C  Scale Intervals",
                         vmax=v_int, annotate=True, show_cost=show_cost,
                         show_x=True, sf=2)

    if normalize_color:
        cbar = fig.colorbar(im_i, ax=[ax_step, ax_int], fraction=0.046, pad=0.04)
        cbar.set_label(cbar_label, fontsize=8)
        cbar.set_ticks([0, 1])
        cbar.set_ticklabels(["0", "Max"])
        cbar.ax.tick_params(labelsize=7)
    else:
        for ax, im in ((ax_step, im_s), (ax_int, im_i)):
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label(cbar_label, fontsize=7)
            cbar.ax.tick_params(labelsize=6)
    return im_i


def make_newfig5_llr(out_path: Optional[Path] = None, save: bool = False,
                     redo: bool = False, *,
                     models: Sequence[str] = DEFAULT_MODELS,
                     scale_types: Sequence[str] = SCALE_TYPES,
                     costs: Sequence[str] = COSTS,
                     hi_select: str = "representative",
                     best_overall_on: str = "overall",
                     hi_cost: Optional[str] = None,
                     beta_mode: str = "fit",
                     step_normalisation: str = "per_step",
                     m_only_source: str = "canonical",
                     param_override: Optional[dict] = None,
                     normalize_color: bool = True,
                     norm_model: str = "MH_simplex",
                     layout: str = "stacked"):
    """MIDDLE band standalone: the LLR-vs-null tables.

    `redo` is accepted for pipeline uniformity but ignored (cache-only).
    Model/cost kwargs pass through to `model_llr_table` — including
    `param_override` (``{cost: {param: value}}``, interval heatmap only).
    `normalize_color` (default) colours each cell by its LLR relative to
    `norm_model` (Full) within its scale type; set False for raw-LLR colour.

    `layout` toggles the two versions of this band:
      * ``"stacked"`` (default) — the original TWO heatmaps stacked vertically
        (top step-size, bottom scale-interval); x = model, y = scale type.
      * ``"triple"`` — the new 1x3 row of THREE tables (step-size LLR,
        scale-interval LLR, scale-interval frac(LLR > 0)); x = scale type,
        y = model.
    """
    kw = dict(models=models, scale_types=scale_types, costs=costs,
              hi_select=hi_select, best_overall_on=best_overall_on,
              hi_cost=hi_cost, beta_mode=beta_mode,
              step_normalisation=step_normalisation, m_only_source=m_only_source,
              param_override=param_override)
    if layout == "triple":
        nm, nst = len(list(models)), len(list(scale_types))
        w = 3.0 * (1.1 * nst + 1.3)
        h = 0.7 * nm + 2.4
        fig, (ax_step, ax_int, ax_frac) = plt.subplots(
            1, 3, figsize=(w, h), constrained_layout=True)
        _draw_three_tables(fig, ax_step, ax_int, ax_frac, kw=kw,
                           normalize_color=normalize_color, norm_model=norm_model)
    else:
        w = 1.3 * len(list(models)) + 2.2
        fig, (ax_step, ax_int) = plt.subplots(2, 1, figsize=(w, 4.8),
                                              constrained_layout=True)
        _draw_two_heatmaps(fig, ax_step, ax_int, kw=kw,
                           normalize_color=normalize_color, norm_model=norm_model)
    return _finish(fig, out_path, save, "newfig5_llr.pdf")


# ===========================================================================
# BOTTOM BAND — helper distributions (predicted vs empirical), two slim rows
# ===========================================================================
#
# Explanatory overlays, NOT primary results (the tables are).  Two slim rows;
# row 1 = Vocal, row 2 = Theory.  Each row: a narrow step-size panel + a wide
# scale-interval panel.  All curves are pooled across N and smoothed with one
# FIXED 22-cent KDE (`jsd_fit_fig._kde_smooth`) — empirical and models alike —
# so the only thing that differs between lines is shape, not bandwidth; the null
# alone is drawn raw.  A single harmonicity cost (H_HP) is shown throughout
# (overridable via `hi_cost`): the LLR band picks an interference cost, so this
# band deliberately shows the harmonicity counterpart.
#
# Data sources: H_only / H_IS / MH_simplex come from the genpop population cache
# (`mixed_model_pmf`); Melody (M_only) and the null come from the step-density
# fit helpers; the empirical from the data histogram.  β indices: LLR best-fit
# from best_params.yaml, JSD best-fit from genpop_jsd_fit/results.yaml.
#
#   A  step size · Vocal : empirical, null (raw), Melody, Full (LLR-fit β).
#   B  step size · Theory: empirical, Harmony (LLR-fit β), Harmony (JSD-fit β —
#                          β tuned to the histogram shape; an eyeballed "good"
#                          fit ignores the scales the model misses, which the
#                          LLR penalises).
#   C  scale interval · Vocal : empirical, Melody, Full (LLR-fit β).
#   D  scale interval · Theory: empirical, Harmony (LLR-fit β), Harmony
#                          (JSD-fit β).
#
# Melody on the interval panels has no M_only interval cache, so it is taken as
# MH_simplex at β≈0 — the Full model with the H/I term switched off reverts to
# pure Melody (an exact-in-the-limit proxy).

# Per-line colours + labels for the helper rows.  "empirical"/"null" are line
# identities alongside the model families; paper model names mirror MODEL_LABELS.
_HELP_COLORS: Dict[str, str] = {
    "empirical":  "black",
    "null":       "0.6",
    "M_only":     "tab:blue",
    "IS_only":    "tab:green",
    "H_only":     "tab:orange",
    "MH_simplex": "tab:red",
    "H_IS":       "tab:purple",
}
_HELP_LABELS: Dict[str, str] = {
    "empirical": "empirical", "null": "null",
    "M_only": "Melody", "IS_only": "Interval Spacing",
    "H_only": "Harmonicity", "H_IS": "Harmony", "MH_simplex": "Full",
}


def _hstyle(code: str, **over) -> dict:
    """Line style (colour + paper label) for a helper-row model curve."""
    s = dict(color=_HELP_COLORS[code], lw=1.5, label=MODEL_LABELS.get(code, code))
    s.update(over)
    return s


# Fixed KDE bandwidth (cents) and single H/I cost for the helper band.  Every
# empirical/model curve is smoothed at this one bandwidth (the null excepted).
FIXED_BW: float = 10.0
HELP_COST: str = "H_HP"

# Memoised empirical (hist, W_n) per (ScaleType, observable) so the unified line
# builder can stay standalone without re-binning the data on every call.
_EMP_CACHE: Dict[tuple, tuple] = {}


def _emp_hist_weights(st: str, observable: str) -> tuple:
    """Region-weighted empirical count histogram + per-n mixing mass W_n."""
    key = (st, observable)
    if key not in _EMP_CACHE:
        from genpop.jsd_fit import empirical_hist_and_weights
        _EMP_CACHE[key] = empirical_hist_and_weights(st, observable)
    return _EMP_CACHE[key]


def _jsd_beta_index(results: dict, hyp: str, st: str, cost: str,
                    observable: str) -> Optional[int]:
    """JSD best-fit β index for a cell from genpop_jsd_fit/results.yaml, or None."""
    r = (((results.get(hyp) or {}).get(st) or {}).get(cost) or {}).get(observable)
    if r and r.get("best_beta_index") is not None:
        return int(r["best_beta_index"])
    return None


def _resolve_beta(beta, results, bp, hyp, st, cost, observable) -> Optional[int]:
    """Map a β selector to a grid index: "llr" → best_params, "jsd" → results,
    "min"/0 → β≈0 (the Melody/baseline limit), int → itself."""
    if beta == "llr":
        return _best_bi(bp, st, cost, hyp)
    if beta == "jsd":
        return _jsd_beta_index(results, hyp, st, cost, observable)
    if beta in ("min", 0):
        return 0
    if isinstance(beta, int):
        return beta
    return None


def _genpop_pmf(observable, st, hyp, cost, beta_index, Wn, params):
    """Raw (unsmoothed) genpop model PMF (H_only/H_IS/MH_simplex), mixed over n
    at ``beta_index``.  None if the cell/hypothesis is missing."""
    from config import build_model, load_costs, load_hypotheses
    from genpop.population_distributions import mixed_model_pmf
    hyps = load_hypotheses(include_disabled=True)
    if f"{hyp}_{st}" not in hyps:
        return None
    model = build_model(load_costs(include_disabled=True)[cost], hyps[f"{hyp}_{st}"])
    _, pmf, _ = mixed_model_pmf(observable=observable, model=model,
                                params=params or {}, n_weights=Wn,
                                beta_index=int(beta_index))
    return pmf


def _helper_curve(observable, st, hyp, beta, *, cost, bw, results, bp):
    """Build one helper curve → ``(grid, curve|None)``, smoothed at ``bw``
    (raw if ``bw`` is falsy).  ``hyp`` is a line identity:

      "empirical"  the data histogram.
      "null"       step baseline (steps) / H_only@β≈0 (other observables).
      "M_only"     Melody — step cache (steps) / MH_simplex@β≈0 proxy (else).
      "IS_only"    Interval-Spacing step cache (steps only; None otherwise).
      "H_only" / "H_IS" / "MH_simplex"   genpop model at the resolved β.

    ``beta`` ∈ {"llr", "jsd", "min", int, None}; ignored for the cost-independent
    identities.  ``None`` is returned for any unavailable source (caller skips).
    """
    from genpop.population_distributions import GRID_BOUNDS
    from figs.jsd_fit_fig import _kde_smooth
    from figs import step_density_fit_fig as sfig

    lo, hi = GRID_BOUNDS[observable]
    grid = np.arange(lo, hi + 1)
    emp_hist, Wn = _emp_hist_weights(st, observable)

    if hyp == "empirical":
        s = float(emp_hist.sum())
        pmf = emp_hist / s if s > 0 else None
    elif hyp == "null":
        pmf = (sfig._pred_pmf_null(st, Wn) if observable == "steps"
               else _genpop_pmf(observable, st, "H_only", cost, 0, Wn,
                                _best_params_of(bp, st, cost, "H_only")))
    elif hyp == "M_only":
        # No M_only interval/degree cache → MH_simplex@β≈0 (Full with the H/I
        # term off reverts to pure Melody) as an exact-in-the-limit proxy.
        pmf = (sfig._pred_pmf_m_only(st, Wn) if observable == "steps"
               else _genpop_pmf(observable, st, "MH_simplex", cost, 0, Wn,
                                _best_params_of(bp, st, cost, "MH_simplex")))
    elif hyp == "IS_only":
        pmf = sfig._pred_pmf_is_only(st, Wn) if observable == "steps" else None
    elif hyp in ("H_only", "H_IS", "MH_simplex"):
        bi = _resolve_beta(beta, results, bp, hyp, st, cost, observable)
        pmf = (_genpop_pmf(observable, st, hyp, cost, bi, Wn,
                           _best_params_of(bp, st, cost, hyp))
               if bi is not None else None)
    else:
        pmf = None

    if pmf is None:
        return grid, None
    if not bw:                                   # raw (the null)
        p = np.asarray(pmf, float); s = p.sum()
        return grid, (p / s if s > 0 else None)
    return grid, _kde_smooth(pmf, grid, bw)


def _line_style(hyp: str, beta) -> dict:
    """Default colour / linestyle / label for a helper line (override via the
    panel spec).  Solid = LLR β, dashed = JSD β; the β is tagged in the label."""
    color = _HELP_COLORS.get(hyp, "tab:gray")
    label = _HELP_LABELS.get(hyp, hyp)
    if hyp == "empirical":
        return dict(color=color, lw=1.0, zorder=6, label=label)
    if hyp == "null":
        return dict(color=color, lw=1.0, ls=":", label=label)
    ls = "--" if beta == "jsd" else "-"
#   if beta in ("llr", "jsd"):
#       label += f" ({beta.upper()}-fit β)"
    return dict(color=color, lw=1.0, ls=ls, label=label)


def _plot_helper_line(ax, observable, st, hyp, beta, *, cost=HELP_COST,
                      bw=FIXED_BW, results=None, bp=None, **style) -> bool:
    """Plot ONE helper line and return whether it was drawn.

    The single entry point for every A-D curve: pick ``(hyp, beta)`` and it
    locates the data, smooths at ``bw`` (the null always raw), and styles the
    line (auto-style overridable via ``**style``).  Returns ``False`` — with a
    warning — when the source is unavailable, so a panel's line list can be
    edited freely without guarding each entry.
    """
    line_bw = 0.0 if hyp == "null" else bw       # the null is drawn raw
    grid, curve = _helper_curve(observable, st, hyp, beta, cost=cost,
                                bw=line_bw, results=results, bp=bp)
    if curve is None:
        warn(f"newfig5 helper: ({observable}, {st}, {hyp}, β={beta}) "
             "unavailable — line skipped")
        return False
    sty = _line_style(hyp, beta)
    sty.update(style)
    ax.plot(grid, curve, **sty)
    return True


def _best_bi(bp: dict, st: str, cost: str, hyp: str) -> Optional[int]:
    """Best-fit β index for (ScaleType, cost, hyp) from best_params.yaml, or None."""
    entry = (bp.get(st) or {}).get(cost, {}).get(hyp, {})
    bi = entry.get("beta_index")
    return int(bi) if bi is not None else None


def _best_params_of(bp: dict, st: str, cost: str, hyp: str) -> Optional[dict]:
    """Best-fit cost params ``{name: value}`` for (st, cost, hyp), or None."""
    return (bp.get(st) or {}).get(cost, {}).get(hyp, {}).get("params")


def _cost_beta_stack(st: str, hyp: str, cost: str, W_n: Dict[int, float],
                     params: Optional[dict] = None) -> Optional[np.ndarray]:
    """Mixed-over-N step PMF at *every* β for (st, hyp, cost): (n_β, 899) or None.

    Loads each N's (n_β, 899) histogram once — unlike `_pred_pmf_cost`, which
    reloads per β — then normalises per β and mixes by `W_n`.  So the best-fit
    and JSD-tuned β lines (panel B) come from a single disk read.  `params`
    selects the best-fit cached parameter dir (see `_select_cost_dir`).
    """
    from figs.step_density_fit_fig import _load_and_sum_batches, _select_cost_dir
    cache = Path(PATH_CACHE) / "step_density_cpp"
    stack, w_used = None, 0.0
    for n, w in W_n.items():
        dirs = sorted(cache.glob(f"{cost}__*__{hyp}_{st}__n{n}"))
        cell = _select_cost_dir(dirs, cost, f"__{hyp}_{st}__n{n}", params)
        if cell is None:
            continue
        hist = _load_and_sum_batches(cell)
        if hist is None:
            continue
        hist = hist.astype(np.float64)                 # (n_β, 899)
        tot = hist.sum(axis=1, keepdims=True)
        pmf = np.divide(hist, tot, out=np.zeros_like(hist), where=tot > 0)
        stack = w * pmf if stack is None else stack + w * pmf
        w_used += w
    if stack is None or w_used <= 0:
        return None
    return stack / w_used


def _best_jsd_beta(stack: np.ndarray, y_emp: np.ndarray) -> Tuple[int, float]:
    """β index minimising Jensen–Shannon distance to the empirical PMF.

    This is the "hand-picked" β for panel B — the β that makes the Harmony
    step-size prediction visually match the data best, which (the point of the
    panel) need not be the LLR-fitted β.  Returns ``(index, JS distance)``.
    """
    from scipy.spatial.distance import jensenshannon
    q = np.asarray(y_emp, dtype=float)
    qs = q.sum()
    if qs <= 0:
        return 0, float("nan")
    q = q / qs
    best_i, best_d = 0, np.inf
    for i in range(stack.shape[0]):
        p = stack[i]
        s = p.sum()
        if s <= 0:
            continue
        d = jensenshannon(p / s, q)
        if np.isfinite(d) and d < best_d:
            best_d, best_i = float(d), i
    return best_i, best_d


def _finish_help_ax(ax, title: str, xlabel: str, ylabel: str, xlim) -> None:
    ax.set_title(title, fontsize=10, fontweight='bold', loc='left', pad=4)
    ax.set_xlabel(xlabel, fontsize=7)
    ax.set_ylabel(ylabel, fontsize=7)
    ax.set_xlim(*xlim)
    ax.tick_params(labelsize=6)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=5.5, frameon=False)


def _draw_helper_rows(axA, axB, axC, axD, *, hi_cost: Optional[str] = None,
                      costs: Sequence[str] = COSTS,
                      best_overall_on: str = "overall",
                      m_only_source: str = "canonical",
                      param_override: Optional[dict] = None) -> None:
    """Draw the four helper panels (A-D) into the given axes.

    Single harmonicity cost (``HELP_COST`` = H_HP by default; override via
    `hi_cost`).  Every empirical and model curve is smoothed with the fixed
    22-cent KDE (`jsd_fit_fig._kde_smooth`); only the null is drawn raw.  Models
    H_only/H_IS/MH_simplex come from the genpop population cache; Melody (M_only)
    and the null from the step-density fit helpers; the empirical from the data
    histogram.  LLR β from best_params.yaml, JSD β from results.yaml.

    Layout (as wired by `make_newfig5_helpers`):
      axA  step size · Vocal      : empirical, null (raw), Melody, Full (LLR β)
      axB  step size · Theory     : empirical, Harmony (LLR β), Harmony (JSD β)
      axC  scale interval · Vocal : empirical, Melody, Full (LLR β)
      axD  scale interval · Theory: empirical, Harmony (LLR β), Harmony (JSD β)
    """
    from figs import step_density_fit_fig as sfig
    from figs.jsd_fit_fig import _load_results

    cost = hi_cost or HELP_COST
    bp = sfig._load_best_params()
    results = _load_results(None)
    info(f"newfig5 helpers: H/I cost = {COST_LABELS.get(cost, cost)} (fixed); "
         f"bandwidth = {FIXED_BW:g} cents")

    blue = _HELP_COLORS["M_only"]
    # (ax, observable, ScaleType, title, xlim, [(hyp, beta, style-overrides), ...]).
    # Each tuple in the line list is ONE `_plot_helper_line` call — add/drop a
    # curve by editing the list.  beta ∈ {"llr", "jsd", "min"}; "min" (β≈0) is
    # the Melody/baseline limit.  Unavailable lines are skipped with a warning.
    PANELS = [
        (axA, "steps", "Vocal", "D  Vocal", (0, 900), [
            ("empirical",  None,  {}),
            ("null",       "min", {}),
            ("M_only",     None,  {}),
            ("IS_only",    None,  {}),
            ("MH_simplex", "llr", {}),
        ]),
        (axB, "steps", "Theory", "F  Theory", (0, 900), [
            ("empirical",  None,  {}),
            ("M_only",     None, {}),
            ("H_only",     "llr", {}),
            ("H_IS",       "llr", {}),
        ]),
        (axC, "intervals", "Vocal", "E  Vocal", (0, 1250), [
            ("empirical",  None,  {}),
            ("MH_simplex", "min", {"label": "Melody", "color": blue}),  # Melody proxy
            ("H_IS",       "llr", {}),
            ("MH_simplex", "llr", {}),
        ]),
        (axD, "intervals", "Theory", "G  Theory", (0, 1250), [
            ("empirical",  None,  {}),
            ("M_only",     None, {}),
            ("H_only",     "llr", {}),
            ("H_IS",       "llr", {}),
        ]),
    ]
    for ax, obs, st, title, xlim, lines in PANELS:
        for hyp, beta, style in lines:
            _plot_helper_line(ax, obs, st, hyp, beta, cost=cost, bw=FIXED_BW,
                              results=results, bp=bp, **style)
        xlabel = "step interval (cents)" if obs == "steps" else "scale interval (cents)"
        ylabel = "P(step)" if obs == "steps" else "density"
        _finish_help_ax(ax, title, xlabel, ylabel, xlim)


def make_newfig5_helpers(out_path: Optional[Path] = None, save: bool = False,
                         redo: bool = False, *,
                         hi_cost: Optional[str] = None,
                         costs: Sequence[str] = COSTS,
                         best_overall_on: str = "overall",
                         m_only_source: str = "canonical",
                         param_override: Optional[dict] = None):
    """BOTTOM band standalone: the two slim helper rows (panels A-D).

    Explanatory predicted-vs-empirical overlays, pooled across all N — NOT
    primary results.  Row 1 = Vocal, row 2 = Theory; each a narrow step-size
    panel + a wide scale-interval panel.  `redo` is accepted for pipeline
    uniformity but ignored (cache-only).
    """
    fig = plt.figure(figsize=(8.0, 4.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 2.5], hspace=0.62, wspace=0.24)
    axA = fig.add_subplot(gs[0, 0]); axC = fig.add_subplot(gs[0, 1])
    axB = fig.add_subplot(gs[1, 0]); axD = fig.add_subplot(gs[1, 1])
    _draw_helper_rows(axA, axB, axC, axD, hi_cost=hi_cost, costs=costs,
                      best_overall_on=best_overall_on, m_only_source=m_only_source,
                      param_override=param_override)
    return _finish(fig, out_path, save, "newfig5_helpers.pdf")


# ===========================================================================
# COMPOSITE
# ===========================================================================

def make_newfig5(out_path: Optional[Path] = None, save: bool = False,
                 redo: bool = False, *,
                 models: Sequence[str] = DEFAULT_MODELS,
                 scale_types: Sequence[str] = SCALE_TYPES,
                 costs: Sequence[str] = COSTS,
                 hi_select: str = "representative",
                 best_overall_on: str = "overall",
                 hi_cost: Optional[str] = None,
                 beta_mode: str = "fit",
                 step_normalisation: str = "per_step",
                 m_only_source: str = "canonical",
                 param_override: Optional[dict] = None,
                 normalize_color: bool = True,
                 norm_model: str = "MH_simplex",
                 ):
    """Composite figure 5: TOP simplex schematic + MIDDLE LLR band + BOTTOM helpers.

    Harmony-row kwargs (`hi_select` / `best_overall_on` / `hi_cost` /
    `beta_mode` / `param_override`) flow to the middle band.  `layout` toggles
    the middle band between ``"stacked"`` (two heatmaps, default) and
    ``"triple"`` (the 1x3 row of step LLR / interval LLR / interval
    frac(LLR > 0)); see `make_newfig5_llr`.  `helpers` (default True) appends the
    two slim explanatory rows (panels A-D); see `make_newfig5_helpers`.
    """
    fig = plt.figure(figsize=(9.0, 11.0))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 2.2, 1.5], hspace=0.35)

    # TOP: four simplex panels.
    gs_top = gs[0].subgridspec(1, 4, wspace=0.25)
    ax_3d = fig.add_subplot(gs_top[0], projection="3d")
    ax_flat = fig.add_subplot(gs_top[1])
    ax_mel = fig.add_subplot(gs_top[2])
    ax_har = fig.add_subplot(gs_top[3])
    draw_simplex_row(fig, (ax_3d, ax_flat, ax_mel, ax_har))
    _add_simplex_colorbar(fig, [ax_mel, ax_har])

    # MIDDLE: the LLR band — two stacked heatmaps, or the 1x3 triple row.
    kw = dict(models=models, scale_types=scale_types, costs=costs,
              hi_select=hi_select, best_overall_on=best_overall_on,
              hi_cost=hi_cost, beta_mode=beta_mode,
              step_normalisation=step_normalisation, m_only_source=m_only_source,
              param_override=param_override)

    gs_mid = gs[1].subgridspec(2, 1, hspace=0.3)
    ax_step = fig.add_subplot(gs_mid[0])
    ax_int = fig.add_subplot(gs_mid[1])
    _draw_two_heatmaps(fig, ax_step, ax_int, kw=kw,
                       normalize_color=normalize_color, norm_model=norm_model)

    # BOTTOM: two slim helper rows (panels A-D).
    gs_bot = gs[2].subgridspec(2, 2, width_ratios=[1.0, 2.5],
                               hspace=0.62, wspace=0.24)
    axA = fig.add_subplot(gs_bot[0, 0]); axC = fig.add_subplot(gs_bot[0, 1])
    axB = fig.add_subplot(gs_bot[1, 0]); axD = fig.add_subplot(gs_bot[1, 1])
    _draw_helper_rows(axA, axB, axC, axD, hi_cost=hi_cost, costs=costs,
                      best_overall_on=best_overall_on,
                      m_only_source=m_only_source, param_override=param_override)

    return _finish(fig, out_path, save, "newfig5.pdf")

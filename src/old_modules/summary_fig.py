# ARCHIVED 2026-07-15 — figs/figdata restructure.  NOT LIVE CODE.
# Nothing imports this module; it is kept for provenance only.
# Plan: docs/figs_restructure_plan_2026-07-15.md
#
# MIGRATION:
#     Archived: diagnostic, not a paper figure. `summary_heatmap` /
#         `summary_connected` appear in neither `main.tex` nor `supplement.tex`.
#         The LLR numbers they display are in paper Fig 4 (`figs/fig4.py`) and the
#         SI model grid (`si_figs.make_si_model_grid`).

"""Summary figures: heatmap and connected-dot plots for LLR vs uniform.

Two entry points:

``make_summary_heatmap(cost=None, ...)``
    One subplot per cost, 3 × 7 grid (ScaleType × model), colour =
    mean LLR.  Grey cells = Z not computed.

``make_summary_connected(cost=None, mh_simplex=False, ...)``
    Connected dot-plot, one subplot per ScaleType (Vocal, Instrumental,
    Theory).  X-axis categories: H_only, H_IS, M_only, MH.  Each cost
    is one coloured line; points at neighbouring categories are connected.
    ``mh_simplex=True`` swaps the MH column from the option-(b)
    approximation to the exact MH_simplex row.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

from config import PATH_CACHE, load_costs
from compare.summary import summary_for_cost


# ---------------------------------------------------------------------------
# Column / row definitions (must match compare.summary schema)
# ---------------------------------------------------------------------------

# (result-dict key, display label)
_MODEL_COLS: List[tuple] = [
    ("M_only_vs_uniform",     "M_only"),
    ("IS_only_vs_uniform",    "IS_only"),
    ("MC_only_vs_uniform",    "MC_only"),
    ("H_only_vs_uniform",     "H_only"),
    ("H_IS_vs_uniform",       "H_IS"),
    ("MH_vs_uniform",         "MH (≈)"),
    ("MH_simplex_vs_uniform", "MH_simplex"),
]

_ST_ROWS = ("Vocal", "Instrumental", "Theory")
_NAN_COLOR = "#c8c8c8"   # grey for missing cells
_CMAP = "Blues"


# ---------------------------------------------------------------------------
# Data extraction helpers
# ---------------------------------------------------------------------------

def _extract_matrix(result: dict) -> tuple:
    """Extract (data, annot, se) 2-D arrays from one cost's result dict.

    Returns
    -------
    data  : (3, 7) float array, NaN where missing
    annot : (3, 7) object array of cell label strings
    """
    n_st = len(_ST_ROWS)
    n_m = len(_MODEL_COLS)
    data = np.full((n_st, n_m), np.nan)
    annot = np.empty((n_st, n_m), dtype=object)

    for i, st in enumerate(_ST_ROWS):
        blk = result.get("by_scale_type", {}).get(st, {})
        for j, (key, _label) in enumerate(_MODEL_COLS):
            entry = blk.get(key, {})
            v = entry.get("mean_lr", np.nan)
            se = entry.get("mean_lr_se")
            if np.isfinite(float(v)):
                if se is not None and np.isfinite(float(se)):
                    annot[i, j] = f"{v:.2f}\n±{se:.2f}"
                else:
                    annot[i, j] = f"{v:.2f}"
            else:
                annot[i, j] = "—"
            data[i, j] = float(v)

    return data, annot


# ---------------------------------------------------------------------------
# Per-cost subplot
# ---------------------------------------------------------------------------

def _draw_heatmap(ax: plt.Axes, data: np.ndarray, annot: np.ndarray,
                  cost_name: str, show_ylabel: bool) -> None:
    """Draw one 3×7 heatmap into ``ax``."""
    mask = ~np.isfinite(data)

    vmin = 0.0
    vmax = float(np.nanmax(data)) if np.isfinite(data).any() else 1.0
    if vmax == 0.0:
        vmax = 1.0

    # Grey background for NaN cells.
    ax.set_facecolor(_NAN_COLOR)

    # Build a copy that fills NaN with vmin so the colormap renderer is
    # happy even for fully-masked cells.
    plot_data = np.where(mask, vmin, data)

    cmap = plt.get_cmap(_CMAP)
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    im = ax.imshow(
        plot_data, cmap=cmap, norm=norm, aspect="auto",
        interpolation="nearest",
    )

    # Grey out masked cells by drawing a solid rectangle on top.
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            if mask[i, j]:
                ax.add_patch(plt.Rectangle(
                    (j - 0.5, i - 0.5), 1, 1,
                    color=_NAN_COLOR, zorder=2,
                ))

    # Annotate every cell.
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            text_color = "black"
            if np.isfinite(data[i, j]):
                # Switch to white text on dark cells for readability.
                cell_val = (data[i, j] - vmin) / (vmax - vmin)
                if cell_val > 0.6:
                    text_color = "white"
            ax.text(
                j, i, annot[i, j],
                ha="center", va="center",
                fontsize=7, color=text_color, zorder=3,
            )

    ax.set_xticks(range(len(_MODEL_COLS)))
    ax.set_xticklabels(
        [label for _, label in _MODEL_COLS],
        rotation=40, ha="right", fontsize=8,
    )
    ax.set_yticks(range(len(_ST_ROWS)))
    ax.set_yticklabels(_ST_ROWS if show_ylabel else [""] * len(_ST_ROWS),
                       fontsize=9)
    ax.set_title(cost_name, fontsize=10, fontweight="bold")

    # Colorbar.
    cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("mean LLR vs uniform", fontsize=7)
    cbar.ax.tick_params(labelsize=7)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def make_summary_heatmap(
    cost: Optional[str] = None,
    out_path: Optional[Path] = None,
    redo: bool = False,
    m_only_source: str = "canonical",
    z_policy: str = "default",
) -> Path:
    """Render LLR-vs-uniform heatmap for all models, one subplot per cost.

    Parameters
    ----------
    cost : str, optional
        Comma-separated cost name(s), e.g. ``"H_GP"`` or ``"H_GP,H_HP"``.
        If None, all enabled cost functions are shown.
    out_path : Path, optional
        Output path for the PDF.  Defaults to
        ``Cache/figs/summary_heatmap_{cost_tag}.pdf``.
    redo : bool
        Passed through to ``summary_for_cost`` to force recomputation
        of the underlying summary data.
    m_only_source : str
        Passed to ``summary_for_cost`` (default ``"canonical"``).
    z_policy : str
        Z-source routing policy (default ``"default"``).

    Returns
    -------
    Path to the written PDF.
    """
    # Resolve cost list.
    all_costs = load_costs(include_disabled=False)
    if cost is not None:
        requested = [c.strip() for c in cost.split(",") if c.strip()]
        unknown = [c for c in requested if c not in all_costs]
        if unknown:
            raise KeyError(
                f"unknown cost(s): {unknown}; available: {sorted(all_costs)}"
            )
        cost_names: List[str] = requested
    else:
        cost_names = list(all_costs)

    # Resolve output path.
    fig_dir = PATH_CACHE / "figs"
    fig_dir.mkdir(parents=True, exist_ok=True)
    if out_path is None:
        tag = cost_names[0] if len(cost_names) == 1 else "all"
        out_path = fig_dir / f"summary_heatmap_{tag}.pdf"

    # Load summary data for each cost.
    results: dict = {}
    for cn in cost_names:
        results[cn] = summary_for_cost(
            cn,
            m_only_source=m_only_source,
            z_policy=z_policy,
            redo=redo,
        )

    # Figure layout: arrange N costs in a grid.
    n = len(cost_names)
    ncols = min(n, 3)
    nrows = (n + ncols - 1) // ncols

    # Each subplot is 7 columns × 3 rows; give it enough room.
    fig_w = ncols * 6.5
    fig_h = nrows * 3.0
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(fig_w, fig_h),
        squeeze=False,
    )

    for idx, cn in enumerate(cost_names):
        r, c = divmod(idx, ncols)
        ax = axes[r][c]
        data, annot = _extract_matrix(results[cn])
        _draw_heatmap(ax, data, annot, cn, show_ylabel=(c == 0))

    # Hide unused subplot slots.
    for idx in range(n, nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r][c].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Connected dot-plot
# ---------------------------------------------------------------------------

# The four x-axis categories and which result-dict key each maps to.
# mh_simplex=False uses the option-(b) approximation; True uses the exact row.
_CONNECTED_KEYS = {
    False: [
        ("H_only_vs_uniform", "H_only"),
        ("H_IS_vs_uniform",   "H_IS"),
        ("IS_only_vs_uniform","IS_only"),
        ("M_only_vs_uniform", "M_only"),
        ("MH_vs_uniform",     "MH (≈)"),
    ],
    True: [
        ("H_only_vs_uniform",     "H_only"),
        ("H_IS_vs_uniform",       "H_IS"),
        ("IS_only_vs_uniform","IS_only"),
        ("M_only_vs_uniform",     "M_only"),
        ("MH_simplex_vs_uniform", "MH_simplex"),
    ],
}


def _connected_palette(n: int):
    """Return n visually distinct colours from tab10 (wraps for n > 10)."""
    base = plt.get_cmap("tab10").colors
    return [base[i % len(base)] for i in range(n)]


def _draw_connected(
    ax: plt.Axes,
    results: dict,        # cost_name → summary result dict
    cost_names: List[str],
    scale_type: str,
    cols: List[tuple],    # [(result_key, label), ...]
    colors: List,
    show_legend: bool,
) -> None:
    """Draw one connected dot-plot panel for one ScaleType."""
    n_costs = len(cost_names)
    n_x = len(cols)
    x_base = np.arange(n_x, dtype=float)

    # Fixed per-cost x-jitter so connecting lines stay parallel.
    if n_costs > 1:
        jitter = np.linspace(-0.22, 0.22, n_costs)
    else:
        jitter = np.zeros(1)

    for ci, (cn, color) in enumerate(zip(cost_names, colors)):
        blk = results[cn].get("by_scale_type", {}).get(scale_type, {})
        xs, ys, ses = [], [], []
        for j, (key, _label) in enumerate(cols):
            entry = blk.get(key, {})
            v = entry.get("mean_lr", np.nan)
            se = entry.get("mean_lr_se")
            xs.append(x_base[j] + jitter[ci])
            ys.append(float(v))
            ses.append(float(se) if (se is not None and np.isfinite(float(se))) else np.nan)

        xs = np.array(xs)
        ys = np.array(ys)
        ses = np.array(ses)
        finite = np.isfinite(ys)

        # Draw connecting lines between consecutive finite points.
        # A gap in finite creates a break in the line.
        seg_xs, seg_ys = [], []
        for k in range(n_x):
            if finite[k]:
                seg_xs.append(xs[k])
                seg_ys.append(ys[k])
            else:
                if len(seg_xs) > 1:
                    ax.plot(seg_xs, seg_ys, color=color, lw=1.2,
                            alpha=0.7, zorder=1)
                seg_xs, seg_ys = [], []
        if len(seg_xs) > 1:
            ax.plot(seg_xs, seg_ys, color=color, lw=1.2, alpha=0.7, zorder=1)

        # Scatter dots at finite positions.
        ax.scatter(xs[finite], ys[finite], color=color, s=40,
                   zorder=3, label=cn if show_legend else None,
                   edgecolors="white", linewidths=0.5)

        # Error bars (thin, no caps) where SE is available.
        finite_se = finite & np.isfinite(ses)
        if finite_se.any():
            ax.errorbar(
                xs[finite_se], ys[finite_se],
                yerr=ses[finite_se],
                fmt="none", color=color, alpha=0.5,
                lw=1.0, capsize=0, zorder=2,
            )

    ax.set_xticks(x_base)
    ax.set_xticklabels([label for _, label in cols], fontsize=9)
    ax.set_xlim(-0.5, n_x - 0.5)
    ax.set_ylabel("mean LLR vs uniform", fontsize=9)
    ax.set_title(scale_type, fontsize=10, fontweight="bold")
    ax.axhline(0, color="black", lw=0.6, ls="--", alpha=0.4, zorder=0)
    ax.tick_params(axis="y", labelsize=8)

    if show_legend:
        ax.legend(title="cost", fontsize=7, title_fontsize=7,
                  loc="upper left", framealpha=0.8)


def make_summary_connected(
    cost: Optional[str] = None,
    mh_simplex: bool = False,
    out_path: Optional[Path] = None,
    redo: bool = False,
    m_only_source: str = "canonical",
    z_policy: str = "default",
) -> Path:
    """Render a connected dot-plot of mean LLR vs uniform, one panel per ScaleType.

    Parameters
    ----------
    cost : str, optional
        Comma-separated cost name(s) to include.  If None, all enabled
        cost functions are shown (different colours).
    mh_simplex : bool, default False
        If True the rightmost x-axis category is ``MH_simplex`` (exact
        LLR vs uniform) instead of ``MH (≈)`` (option-b approximation).
    out_path : Path, optional
        Output PDF path.  Defaults to
        ``Cache/figs/summary_connected_{mh_tag}.pdf``.
    redo : bool
        Passed through to ``summary_for_cost``.
    m_only_source : str
        P_E source for M_only (default ``"canonical"``).
    z_policy : str
        Z-source routing policy (default ``"default"``).

    Returns
    -------
    Path to the written PDF.
    """
    # Resolve cost list.
    all_costs = load_costs(include_disabled=False)
    if cost is not None:
        requested = [c.strip() for c in cost.split(",") if c.strip()]
        unknown = [c for c in requested if c not in all_costs]
        if unknown:
            raise KeyError(
                f"unknown cost(s): {unknown}; available: {sorted(all_costs)}"
            )
        cost_names: List[str] = requested
    else:
        cost_names = list(all_costs)

    # Resolve output path.
    fig_dir = PATH_CACHE / "figs"
    fig_dir.mkdir(parents=True, exist_ok=True)
    if out_path is None:
        mh_tag = "mh_simplex" if mh_simplex else "mh_approx"
        out_path = fig_dir / f"summary_connected_{mh_tag}.pdf"

    # Load summary data.
    results: dict = {}
    for cn in cost_names:
        results[cn] = summary_for_cost(
            cn,
            m_only_source=m_only_source,
            z_policy=z_policy,
            redo=redo,
        )

    cols = _CONNECTED_KEYS[mh_simplex]
    colors = _connected_palette(len(cost_names))

    fig, axes = plt.subplots(
        1, 3, figsize=(13, 4.5), sharey=False,
    )

    for panel_idx, st in enumerate(_ST_ROWS):
        _draw_connected(
            axes[panel_idx], results, cost_names, st, cols, colors,
            show_legend=(panel_idx == 0),
        )

    mh_label = "MH_simplex (exact)" if mh_simplex else "MH (≈)"
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path

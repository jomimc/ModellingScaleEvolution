# ARCHIVED 2026-07-15 — figs/figdata restructure.  NOT LIVE CODE.
# Nothing imports this module; it is kept for provenance only.
# Plan: docs/figs_restructure_plan_2026-07-15.md
#
# MIGRATION:
#     Renamed. This is paper **Figure 2** (the code name was one ahead of the
#         paper). Now `figs/fig2.py`, plus:
#           * the harmonic-counts heatmap chain + `make_si_harmonic_counts`
#                                    -> `figs/si_figs.py`
#           * `_finish`, `_COL_ST`, `_REGION_FULL`, `_interval_df`, `_light_shade`,
#             `_clean_spines`, `_weighted_quantile`, `_weighted_boxen_sample`
#                                    -> `figs/_common.py`
#         Dropped (harmonic panels are not in the published Fig 2):
#         `make_newfig3_harmonic`, `_harmonic_region`, `_harmonic_nints`,
#         `_newfig3_harmonic_panels`, `_bootstrap_weighted_mean`.

"""New figure 3 (data section) + the SI harmonic-count figure.

'No theory yet. Just phenomena.' — Narrative iteration 4, data section.

The data-section composite (`make_newfig3`) shows three phenomena:
  (1) step-sizes are universal              → panels A/B (port of fig3 A/B)
  (2) scale intervals over-represent certain → panels C/D/E (restyled fig4A)
      intervals (significance vs null)
  (3) scale range scales with N_ints         → panel  F   (boxen + iid null)

The harmonic-interval *count* material is descriptive only and is NOT part
of the data-section figure — it lives in the SI (`make_si_harmonic_counts`)
and is referred to from the results/discussion.  The standalone harmonic
heatmap/bar entry points below remain for ipython exploration.

Public entry points:
  make_newfig3_steptype(...)        — panel 1 standalone (step-size boxen)
  make_newfig3_intervals(...)       — panel 2 standalone (interval histograms)
  make_newfig3_range(...)           — panel 3 standalone (scale range)
  make_newfig3(...)                 — data-section composite (A–F)
  make_si_harmonic_counts(...)      — SI: 4th/5th/8ve counts × {region, n_ints}
  make_newfig3_harmonic(...)        — aux: count/rate bar per ScaleType
  make_newfig3_harmonic_region(...) — aux: count/rate heatmap × region
  make_newfig3_harmonic_nints(...)  — aux: count/rate heatmap × n_ints

See `docs/newfig3_plan_2026-06-09.md`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Tuple

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.cm import ScalarMappable
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from config import PATH_CACHE
from figdata.build_harmonic import build_harmonic_counts, build_range_expected
from figdata.build_intprob import (
    build_int_prob_lognorm,
    get_significant_intervals_st,
)
from scales import load_all_scales
from weights import _EXCLUDED_SCALE_IDS, regional_weights
from log import info, stage


# ---------------------------------------------------------------------------
# Shared style
# ---------------------------------------------------------------------------

_SCALE_TYPES: Tuple[str, ...] = ("Vocal", "Instrumental", "Theory")

_COL_ST = {
    st: c for st, c in zip(
        _SCALE_TYPES,
        np.array(sns.color_palette("colorblind"))[[2, 3, 4]],
    )
}

_REGION_FULL = {
    "NA":  "North America",
    "SA":  "South America",
    "Eu":  "Europe",
    "Af":  "Africa",
    "ME":  "Middle East",
    "CA":  "Central Asia",
    "EA":  "East Asia",
    "SAs": "South Asia",
    "SEA": "Southeast Asia",
    "Ci":  "Circumpolar",
    "Oc":  "Oceania",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _interval_df(df) -> pd.DataFrame:
    """Long-form (Int, ScaleType, n_ints, Region) per step interval, in semitones."""
    rows = []
    for ints, st, n_ints, reg in zip(
        df["Ints"], df["ScaleType"], df["n_ints"], df["Region"],
    ):
        for x in ints:
            rows.append((x / 100.0, st, n_ints, reg))
    return pd.DataFrame(rows, columns=["Int", "ScaleType", "n_ints", "Region"])


def _light_shade(c) -> tuple:
    """Blend a matplotlib color 50% toward white."""
    rgb = np.array(mcolors.to_rgb(c))
    return tuple(0.5 * rgb + 0.5)


def _weighted_boxen_sample(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Deterministic weighted expansion of a sample for a boxen plot.

    ``seaborn.boxenplot`` has no ``weights=`` argument, so to draw a boxen
    of a *weighted* distribution we repeat each value a number of times
    proportional to its weight.  The total count is kept ≈ the raw sample
    size, so the letter-value depth (and hence the visual) stays comparable
    to the previous unweighted boxen.  Values with zero / non-finite weight
    drop out.  Deterministic (no RNG) so the figure is reproducible.
    """
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    if v.size == 0 or w.sum() <= 0:
        return v
    reps = np.rint(w / w.sum() * v.size).astype(int)
    return np.repeat(v, np.maximum(reps, 0))


def _weighted_quantile(v: np.ndarray, w: np.ndarray, q) -> float:
    """Weighted quantile(s) ``q`` of values ``v`` with weights ``w``."""
    v = np.asarray(v, float); w = np.asarray(w, float)
    o = np.argsort(v)
    v, w = v[o], w[o]
    cw = (np.cumsum(w) - 0.5 * w) / w.sum()      # midpoint-rule CDF
    return np.interp(q, cw, v)


def _draw_central95_bands(ax, df, by: str, groups) -> Tuple[float, float, float, float]:
    """Shade the spread of the central-95% bounds across ``groups``.

    For each category (ScaleType or Region) take the canonical-weighted
    2.5th and 97.5th step-size percentiles, then draw two grey bands: one
    spanning the *range of lower bounds* and one the *range of upper bounds*
    across categories.  Band thickness is the message — the lower band is
    thin (the 2.5th percentile is consistent everywhere), the upper band is
    thick (the 97.5th percentile varies).  Weighting matches the boxen
    (`canonical_melody` 'region_scale').  Returns (lo_min, lo_max, hi_min,
    hi_max) in semitones.
    """
    from canonical_melody import _flat_ints_and_weights

    los, his = [], []
    for g in groups:
        sub = df.loc[df[by] == g]
        if len(sub) == 0:
            continue
        ints, w = _flat_ints_and_weights(sub, "region_scale", nmax=20)
        y = ints / 100.0                          # cents → semitones
        los.append(float(_weighted_quantile(y, w, 0.025)))
        his.append(float(_weighted_quantile(y, w, 0.975)))
    lo_min, lo_max = min(los), max(los)
    hi_min, hi_max = min(his), max(his)
    for a, b in ((lo_min, lo_max), (hi_min, hi_max)):
        ax.axhspan(a, b, color="0.5", alpha=0.2, lw=0, zorder=0)
    info(
        f"central-95% step-size bounds by {by}: "
        f"2.5th pctile {lo_min:.2f}–{lo_max:.2f} sem "
        f"({lo_min*100:.0f}–{lo_max*100:.0f} ct); "
        f"97.5th pctile {hi_min:.2f}–{hi_max:.2f} sem"
    )
    return lo_min, lo_max, hi_min, hi_max


def _clean_spines(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _finish(fig, out_path: Path | None, save: bool, default_name: str):
    """Either persist the figure or hand it back live.

    The ``save`` switch is what lets the same entry point serve the
    pipeline and an interactive ipython session:

      * ``save=True``  (forced by ``pipeline.py figs``) — write the PDF,
        close the figure, and return its ``Path`` so the CLI can log it.
      * ``save=False`` (the default, for ipython) — do *not* save or
        close; return the live ``Figure`` so it can be inspected and
        tweaked without leaving stray files or a closed canvas.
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
    return out_path


# ===========================================================================
# Panel 1 — Step-sizes (verbatim port of paper_figs._fig3_a / _fig3_b)
# ===========================================================================
#
# Per the plan: "copy as-is; do not rename or refactor `_interval_df` or
# the panel bodies."

def _fig3_a(ax, df) -> None:
    """Step intervals by ScaleType, weighted exactly as the canonical Melody
    fit (`canonical_melody` 'region_scale' = regional cap × 1/n_ints)."""
    from canonical_melody import _flat_ints_and_weights

    rows = []
    for st in _SCALE_TYPES:
        sub = df.loc[df["ScaleType"] == st]
        ints, w = _flat_ints_and_weights(sub, "region_scale", nmax=20)
        ints_w = _weighted_boxen_sample(ints / 100.0, w)   # cents → semitones
        rows.append(pd.DataFrame({"Int": ints_w, "ScaleType": st}))
    dfi = pd.concat(rows, ignore_index=True)
    sns.boxenplot(
        x="ScaleType", y="Int", data=dfi, ax=ax,
        showfliers=False, palette=_COL_ST, order=list(_COL_ST.keys()),
    )
    # Grey bands = spread of the central-95% bounds across ScaleTypes.
    _, _, _, hi_max = _draw_central95_bands(ax, df, "ScaleType", _SCALE_TYPES)
    ax.set_ylim(0, max(ax.get_ylim()[1], hi_max + 0.3))
    ax.set_ylabel(r"Step Interval, $I_S$ (semitones)")
    ax.set_xlabel("")


def _fig3_b(ax, df) -> None:
    """Step intervals by Region, weighted as the canonical Melody fit.

    Within a single region the regional cap is a constant factor, so
    'region_scale' reduces to scale-size weighting (1/n_ints) — each scale
    contributes equally regardless of how many steps it has.  A raw-N flag
    is drawn for Central Asia only (the one region thin enough to warrant
    it; the reviewer noted boxen plots hide how much data backs each box).
    """
    from canonical_melody import _flat_ints_and_weights

    label = {r: full.replace(" ", "\n") for r, full in _REGION_FULL.items()}
    rows = []
    raw_n: dict = {}
    for reg in _REGION_FULL:
        sub = df.loc[df["Region"] == reg]
        if len(sub) == 0:
            continue
        ints, w = _flat_ints_and_weights(sub, "region_scale", nmax=20)
        raw_n[reg] = int(ints.size)               # raw # of step intervals (stripplot count)
        ints_w = _weighted_boxen_sample(ints / 100.0, w)
        rows.append(pd.DataFrame({"Int": ints_w, "RegionLabel": label[reg]}))

    # Print the raw step-interval N for every region (only CA is flagged on
    # the plot; this lets you see what the rest are, all above N=60).
    n_summary = ", ".join(
        f"{reg}={raw_n[reg]}"
        for reg in sorted(raw_n, key=raw_n.get, reverse=True)
    )
    info(f"panel B step-interval N by region: {n_summary}")

    dfi = pd.concat(rows, ignore_index=True)
    dfi.loc[dfi.RegionLabel=='Circumpolar', 'RegionLabel'] = 'Circum-\npolar'
    order = (
        dfi.groupby("RegionLabel")["Int"]
        .mean()
        .sort_values()
        .index.tolist()
    )
    sns.boxenplot(
        x="RegionLabel", y="Int", data=dfi, ax=ax,
        showfliers=False, order=order, palette="husl",
    )
    # Grey bands = spread of the central-95% bounds across regions (lower band
    # thin → 2.5th pctile consistent; upper band thick → 97.5th pctile varies).
    present = [r for r in _REGION_FULL if (df["Region"] == r).any()]
    _, _, _, hi_max = _draw_central95_bands(ax, df, "Region", present)
    ax.set_ylim(0, max(5.0, hi_max + 0.3))
    ax.set_ylabel(r"Step Interval, $I_S$ (semitones)")
    ax.set_xlabel("")

    # Raw-N flag for Central Asia only (placed just under the top of the axis).
    ca_label = label["CA"]
    if "CA" in raw_n and ca_label in order:
        xi = order.index(ca_label)
        ax.text(xi, 2.5, f"N={raw_n['CA']}",
                ha="center", va="top", fontsize=8, color="0.3")
#       ax.text(xi, ax.get_ylim()[1] + 0.1, f"N={raw_n['CA']}",
#               ha="center", va="top", fontsize=8, color="0.3")


def make_newfig3_steptype(
    out_path: Path | None = None, redo: bool = False, save: bool = False,
):
    """Render panel 1: step intervals by ScaleType (A) and by Region (B).

    ``save=False`` (default) returns the live Figure for ipython;
    ``pipeline.py figs`` forces ``save=True`` to write the PDF.
    """
    with stage("figs.newfig3_steptype"):
        df = load_all_scales()

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        _fig3_a(axes[0], df)
        _fig3_b(axes[1], df)

        for ax, letter in zip(axes, "AB"):
            _clean_spines(ax)
            ax.text(-0.10, 1.07, letter, transform=ax.transAxes, fontsize=12)

        fig.tight_layout()
    return _finish(fig, out_path, save, "newfig3_steptype.pdf")


# ===========================================================================
# Panel 2 — Scale-interval significance histogram (port + restyle)
# ===========================================================================
#
# Changes from paper_figs._fig4_a:
#   1. Melody-model overlay removed (no theory in the data section).
#   2. Significance stars replaced by 5-way bar color-coding.

_FIG4A_BW = 20
_FIG4A_XMAX = 1780
_FIG4A_AI = 1          # YSAMP_LABELS[1] == 'AllInts'
_FIG4A_I2 = 3          # NSAMP_GRID[3] == 20
_FIG4A_MODE = "resample"
_FIG4A_YLIM = {"Vocal": 0.055, "Instrumental": 0.048, "Theory": 0.16}
_FIG4A_XMAX_TICK = {"Vocal": 18, "Instrumental": 18, "Theory": 13}

# Depleted colors: dark grey (p<0.005) and light grey (p<0.05).
_DEPL_DARK = "#555555"
_DEPL_LIGHT = "#aaaaaa"


def _bar_colors(
    prob: np.ndarray, is_less: np.ndarray, col_st,
) -> List:
    """Per-bin bar colors for the 5-way significance scheme.

    | Category            | Condition                        | Color              |
    |---------------------|----------------------------------|--------------------|
    | Sig. depleted p<0.005 | is_less & prob<0.005           | dark grey          |
    | Sig. depleted p<0.05  | is_less & 0.005<=prob<0.05     | light grey         |
    | Non-sig               | prob>=0.05                     | white              |
    | Sig. enriched p<0.05  | ~is_less & 0.005<=prob<0.05   | light shade of col |
    | Sig. enriched p<0.005 | ~is_less & prob<0.005         | col_st (full)      |
    """
    colors = []
    for p, il in zip(prob, is_less.astype(bool)):
        if p >= 0.05:
            colors.append("white")
        elif il and p < 0.005:
            colors.append(_DEPL_DARK)
        elif il:
            colors.append(_DEPL_LIGHT)
        elif p < 0.005:
            colors.append(col_st)
        else:
            colors.append(_light_shade(col_st))
    return colors


def _intervals_legend(ax, col_st) -> None:
    """5-swatch significance legend on the Theory panel."""
    handles = [
        Patch(facecolor=_DEPL_DARK,          edgecolor="k", label="Depleted  p < 0.005"),
        Patch(facecolor=_DEPL_LIGHT,          edgecolor="k", label="Depleted  p < 0.05"),
        Patch(facecolor="white",              edgecolor="k", label="Non-significant"),
        Patch(facecolor=_light_shade(col_st), edgecolor="k", label="Enriched  p < 0.05"),
        Patch(facecolor=col_st,               edgecolor="k", label="Enriched  p < 0.005"),
    ]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.15, 1.0),
              frameon=False, fontsize=7, ncol=1)


def _newfig3_intervals_panels(axes: Iterable, df) -> None:
    """Restyled fig4A: 5-way color-coded bars, no Melody overlay."""
    bw = _FIG4A_BW
    bins = np.arange(10, _FIG4A_XMAX + bw, bw)
    X = (bins[:-1] + bw // 2) / 100.0  # bin centers in semitones

    sig = get_significant_intervals_st(i1=_FIG4A_AI, i2=_FIG4A_I2, mode=_FIG4A_MODE)
    prob_all   = sig[:, 0]                    # (n_st, n_bins)
    is_less_all = sig[:, 1].astype(bool)

    for i, (ax, st) in enumerate(zip(axes, _SCALE_TYPES)):
        ylim      = _FIG4A_YLIM[st]
        xmax_tick = _FIG4A_XMAX_TICK[st]

        # Integer-semitone gridlines.
        for x in range(1, xmax_tick):
            ax.plot([x, x], [0, ylim], ":k", alpha=0.3, zorder=0)

        count = build_int_prob_lognorm(st=st, mode="")[_FIG4A_AI, _FIG4A_I2, :, 0]
        hist  = count.mean(axis=0)
        hist  = hist / hist.sum()

        if st == "Theory":
            mask = X < 12          # per-plan: Theory X < 12 mask
        else:
            mask = np.ones(X.size, bool)

        colors = _bar_colors(prob_all[i][mask], is_less_all[i][mask], _COL_ST[st])
        ax.bar(X[mask], hist[mask], bw / 100.0, color=colors, ec="k", lw=0.8, zorder=3)

        ax.set_xlim(0, 17.3)
        ax.set_title(st, loc="left", fontsize=12)
        ax.set_xlabel(r"Scale Interval, $I_A$ (semitones)")
        ax.set_ylabel("Density")
        ax.set_ylim(0, ylim)
        ax.set_xticks(range(0, xmax_tick, 2))
        ax.set_yticks([])
        _clean_spines(ax)

    # Single legend on the Theory panel (last axis).
    _intervals_legend(list(axes)[-1], _COL_ST["Theory"])


def make_newfig3_intervals(
    out_path: Path | None = None, redo: bool = False, save: bool = False,
):
    """Render panel 2: 5-way color-coded interval significance (no Melody).

    ``save=False`` (default) returns the live Figure for ipython;
    ``pipeline.py figs`` forces ``save=True`` to write the PDF.
    """
    with stage("figs.newfig3_intervals"):
        df = load_all_scales()
        for st in _SCALE_TYPES:
            for mode in ("", _FIG4A_MODE):
                build_int_prob_lognorm(st=st, mode=mode, redo=redo)

        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        _newfig3_intervals_panels(axes, df)

        for ax, letter in zip(axes, "ABC"):
            ax.text(-0.10, 1.07, letter, transform=ax.transAxes, fontsize=12)

        fig.tight_layout()
    return _finish(fig, out_path, save, "newfig3_intervals.pdf")


# ===========================================================================
# Panel 3 — Harmonic-interval rate (NEW)
# ===========================================================================

_INT_TYPES = ("4th", "5th", "8ve")
_INT_LABELS = {
    "4th": "Perfect 4th\n(498 ct)",
    "5th": "Perfect 5th\n(702 ct)",
    "8ve": "Octave\n(1200 ct)",
}
_N_BOOT_HARMONIC = 1000


def _bootstrap_weighted_mean(
    y: np.ndarray, w: np.ndarray, n_boot: int = _N_BOOT_HARMONIC,
) -> Tuple[float, float, float]:
    """Weighted mean and 95% bootstrap CI (vectorised).

    Samples ``n`` indices with probabilities proportional to ``w``
    (with replacement), computes the unweighted mean of ``y`` at those
    indices; repeats ``n_boot`` times.  Equivalent to sampling from the
    weighted distribution.

    Returns (mean, ci_lo, ci_hi).  All NaN if no finite, non-zero-weight
    observations.
    """
    rng = np.random.default_rng()
    keep = (w > 0) & np.isfinite(y)
    y_k = y[keep].astype(float)
    w_k = w[keep].astype(float)
    if len(y_k) == 0:
        return float("nan"), float("nan"), float("nan")
    n = len(y_k)
    p = w_k / w_k.sum()
    indices  = rng.choice(n, size=(n_boot, n), replace=True, p=p)
    boot_means = y_k[indices].mean(axis=1)
    true_mean  = float(np.average(y_k, weights=w_k))
    return true_mean, float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))


def _newfig3_harmonic_panels(
    axes: Iterable,
    df: pd.DataFrame,
    harmonic_counts: pd.DataFrame,
    rate: bool = True,
) -> None:
    """Weighted mean ± 95% CI of harmonic-interval rate/count per ScaleType.

    One subplot per ScaleType, three bars per subplot (4th / 5th / 8ve).
    `rate=True` divides by the total pairwise-interval count (n_pairwise).
    Weights via `regional_weights(df, st, nmax=20)`.  Excluded scales
    (M0025, M0222, M0413) are zeroed out before weighting.
    """
    df_idx = df.reset_index(drop=True)
    excluded = df_idx["ScaleID"].isin(_EXCLUDED_SCALE_IDS).to_numpy()

    # Left-join harmonic count columns onto df_idx (preserves row order).
    count_cols = ["ScaleID", "n_pairwise", "count_4th", "count_5th", "count_8ve"]
    merged = df_idx.merge(harmonic_counts[count_cols], on="ScaleID", how="left")

    col_map = {"4th": "count_4th", "5th": "count_5th", "8ve": "count_8ve"}
    x_pos = np.arange(len(_INT_TYPES))

    for ax, st in zip(axes, _SCALE_TYPES):
        st_mask = (df_idx["ScaleType"] == st).to_numpy()
        w = regional_weights(df_idx, st, nmax=20)
        w[excluded] = 0.0
        w_st = w[st_mask]

        means_arr = np.zeros(len(_INT_TYPES))
        lo_arr    = np.zeros(len(_INT_TYPES))
        hi_arr    = np.zeros(len(_INT_TYPES))

        for k, int_type in enumerate(_INT_TYPES):
            col = col_map[int_type]
            y_all = merged[col].to_numpy(dtype=float)
            if rate:
                n_pw = merged["n_pairwise"].to_numpy(dtype=float)
                with np.errstate(divide="ignore", invalid="ignore"):
                    y_all = np.where(n_pw > 0, y_all / n_pw, np.nan)
            y_st = y_all[st_mask]
            m, lo, hi = _bootstrap_weighted_mean(y_st, w_st)
            means_arr[k] = m
            lo_arr[k]    = lo
            hi_arr[k]    = hi

        ax.bar(x_pos, means_arr, color=_COL_ST[st], ec="k", lw=0.5, alpha=0.8)
        ax.errorbar(
            x_pos, means_arr,
            yerr=np.array([means_arr - lo_arr, hi_arr - means_arr]),
            fmt="none", c="k", capsize=4, lw=1.0,
        )
        ax.set_xticks(x_pos)
        ax.set_xticklabels([_INT_LABELS[t] for t in _INT_TYPES], fontsize=8)
        ax.set_ylabel("Rate" if rate else "Count")
        ax.set_title(st, loc="left", fontsize=12)
        _clean_spines(ax)


def make_newfig3_harmonic(
    out_path: Path | None = None, redo: bool = False, rate: bool = True,
    save: bool = False,
):
    """Render panel 3: harmonic-interval rate per ScaleType (4th / 5th / 8ve).

    ``save=False`` (default) returns the live Figure for ipython;
    ``pipeline.py figs`` forces ``save=True`` to write the PDF.
    """
    with stage("figs.newfig3_harmonic"):
        df = load_all_scales()
        harmonic_counts = build_harmonic_counts(redo=redo)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
        _newfig3_harmonic_panels(axes, df, harmonic_counts, rate=rate)

        for ax, letter in zip(axes, "ABC"):
            ax.text(-0.10, 1.07, letter, transform=ax.transAxes, fontsize=12)

        fig.tight_layout()
    return _finish(fig, out_path, save, "newfig3_harmonic.pdf")


# ===========================================================================
# Panel 3b — Harmonic-interval heatmaps: rate/count × {Region | n_ints} (NEW)
# ===========================================================================
#
# The bar panel (Panel 3) collapses every region/size into one weighted
# mean per ScaleType, which can hide where harmonic enrichment actually
# lives.  These heatmaps disaggregate it: rows = {4th, 5th, 8ve}, columns
# = Region (or n_ints), one panel per ScaleType.  Cells are the *mean*
# rate/count over the (non-excluded) scales in that cell — uniform within
# the cell (no regional sub-weighting), matching the settled "uniform
# within region" default.  Cells backed by fewer than `_HEATMAP_MIN_COUNT`
# scales are hatched out (the fig4D "too few data" treatment), because a
# mean over a handful of scales is not trustworthy.
#
# Colour can be **discrete brackets** (default, à la fig4D) or a
# **continuous** gradient (`discrete=False`).  Brackets make between-cell
# and between-ScaleType differences read at a glance; the continuous map is
# there for when you want to see the raw gradient.  Either way the scale is
# **global** — the same mapping applies to every panel and every interval
# row — so an identical rate/count is always the same colour, and the
# octave row (structurally low) honestly sits at the bottom.
#
# The bracket edges are *tolerance-independent* on purpose: tightening the
# acceptance window (±50 → ±25 cents) shifts cells down a bracket rather
# than rescaling the legend, so the two tolerances are directly comparable.
#
# To re-bin, edit ONLY `_RATE_EDGES` / `_COUNT_EDGES` below — the bracket
# colours are sampled from `_HEATMAP_CMAP` to match the edge count
# automatically (N edges ⇒ N+1 colours), so the two can never desync.

# Per-interval count column in the harmonic_counts table.
_COUNT_COL = {"4th": "count_4th", "5th": "count_5th", "8ve": "count_8ve"}

# Heatmap y-axis labels (interval rows).
_HEATMAP_ROW_LABELS = {
    "4th": "4th\n(498 ct)",
    "5th": "5th\n(702 ct)",
    "8ve": "8ve\n(1200 ct)",
}

# Minimum number of scales in a cell before it is scored (else hatched).
_HEATMAP_MIN_COUNT = 10

# Colormap for both the discrete brackets and the continuous gradient
# (light grey → dark red, low → high; echoes the fig4D ramp).  Brackets are
# sampled from this, so changing it restyles both modes at once.
_HEATMAP_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "harmonic_brackets",
    ["#f7f7f7", "#fdcc8a", "#fc8d59", "#e34a33", "#b30000"],
)

# Internal bracket edges — the ONLY knob to edit when re-binning.  Separate
# for rate/count because they live on different scales; any length is fine
# (N edges ⇒ N+1 brackets).  Chosen from the observed cell-mean spread; see
# tools/explore_harmonic_bins.py.
_RATE_EDGES = [0.01, 0.03, 0.06, 0.09, 0.12]
_COUNT_EDGES = [0.5, 1.0, 2.0, 3.0, 5.0]

# n_ints columns for the n_ints heatmap (matches Panel 4's cutoff).
_HEATMAP_N_MAX = 14


def _bracket_colors(n: int) -> list:
    """`n` RGB triples sampled evenly from `_HEATMAP_CMAP` (low → high)."""
    return [_HEATMAP_CMAP(i / max(n - 1, 1))[:3] for i in range(n)]


def _band_legend_entries(edges: list, colors: list, fmt) -> List[Tuple]:
    """(colour, label) per bracket, e.g. '< 0.01', '0.01–0.03', '≥ 0.12'.

    `colors` must have ``len(edges) + 1`` entries (one per bracket); the
    caller derives them from `_bracket_colors`, so the count always matches.
    """
    entries = []
    for k, color in enumerate(colors):
        if k == 0:
            label = f"< {fmt(edges[0])}"
        elif k == len(colors) - 1:
            label = f"≥ {fmt(edges[-1])}"
        else:
            label = f"{fmt(edges[k - 1])}–{fmt(edges[k])}"
        entries.append((color, label))
    return entries


def _harmonic_cell_table(
    sub: pd.DataFrame, x_var: str, x_order: list, rate: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-cell region-weighted mean rate/count for one ScaleType.

    ``sub`` is the merged (scales ⋈ harmonic_counts) rows for a single
    ScaleType, already stripped of excluded scales, carrying a ``_w``
    column of region-cap weights (``weights.regional_weights``).  The cell
    statistic is the **weighted** mean over scales in the cell:

      * For a **Region** column the weight factor is constant within the
        region (region-cap divides by that region's own count), so it
        reduces to a plain mean — "uniform within region".
      * For an **n_ints** column the weights differ across regions, so an
        over-represented region cannot dominate the bin (e.g. the
        Instrumental n=5 spike).

    Returns:
      * ``vals``   — (3 intervals × len(x_order)) weighted mean per cell,
                     NaN where the cell has no usable scales.
      * ``counts`` — (len(x_order),) RAW number of scales backing each
                     column (unweighted), used for the hatch threshold.
    """
    n_int = len(_INT_TYPES)
    vals = np.full((n_int, len(x_order)), np.nan, dtype=float)
    counts = np.zeros(len(x_order), dtype=int)

    for k, xv in enumerate(x_order):
        cell = sub.loc[sub[x_var] == xv]
        counts[k] = len(cell)
        if len(cell) == 0:
            continue
        n_pw = cell["n_pairwise"].to_numpy(dtype=float)
        w = cell["_w"].to_numpy(dtype=float)
        for r, int_type in enumerate(_INT_TYPES):
            c = cell[_COUNT_COL[int_type]].to_numpy(dtype=float)
            if rate:
                with np.errstate(divide="ignore", invalid="ignore"):
                    y = np.where(n_pw > 0, c / n_pw, np.nan)
            else:
                y = c
            keep = np.isfinite(y) & (w > 0)
            wsum = w[keep].sum()
            vals[r, k] = float((w[keep] * y[keep]).sum() / wsum) if wsum > 0 else np.nan
    return vals, counts


def _newfig3_harmonic_heatmap(
    fig,
    axes: Iterable,
    df: pd.DataFrame,
    harmonic_counts: pd.DataFrame,
    x_var: str,
    x_order: list,
    x_labels: list,
    rate: bool = True,
    discrete: bool = True,
    threshold: int = _HEATMAP_MIN_COUNT,
    add_legend: bool = True,
) -> None:
    """Render the 3-panel harmonic heatmap (one panel per ScaleType).

    Builds a (3 × K) value matrix per ScaleType, colours each cell on a
    global scale (discrete brackets or a continuous gradient), hatches
    under-sampled columns, and (optionally) adds a shared legend/colourbar
    to ``fig``.

    Parameters
    ----------
    x_var      : column to bin columns on — ``"Region"`` or ``"n_ints"``.
    x_order    : ordered column keys (region codes or integer n_ints).
    x_labels   : tick labels matching ``x_order``.
    rate       : per-scale rate (count / n_pairwise) vs raw count.
    discrete   : discrete brackets (``True``) vs continuous gradient.
    threshold  : hatch columns backed by fewer than this many scales.
    add_legend : draw the shared legend/colourbar (off when a caller
                 lays out several heatmaps and wants one legend total).
    """
    # Merge harmonic counts onto the scales table, drop excluded scales.
    cols = ["ScaleID", "n_pairwise"] + list(_COUNT_COL.values())
    merged = df.merge(harmonic_counts[cols], on="ScaleID", how="left")
    merged = merged.loc[~merged["ScaleID"].isin(_EXCLUDED_SCALE_IDS)].copy()

    # Region-cap weight per scale (one ScaleType's weights are non-zero at a
    # time; summing the three disjoint vectors tags each row with its own
    # type's weight).  Uniform within a region, capped across regions.
    w = np.zeros(len(merged), dtype=float)
    for st in _SCALE_TYPES:
        w = w + regional_weights(merged, st, nmax=20)
    merged["_w"] = w

    # Per-ScaleType value/count matrices.
    tables = {}
    for st in _SCALE_TYPES:
        sub = merged.loc[merged["ScaleType"] == st]
        tables[st] = _harmonic_cell_table(sub, x_var, x_order, rate)

    edges = _RATE_EDGES if rate else _COUNT_EDGES

    # Pick a per-cell colouriser shared across all panels (global scale).
    if discrete:
        # `searchsorted(edges, v, "right")` → bracket index 0..len(edges);
        # colours sampled to exactly that many brackets (no desync possible).
        band_rgb = _bracket_colors(len(edges) + 1)
        def colour_of(v):
            return band_rgb[int(np.searchsorted(edges, v, side="right"))]
    else:
        # Continuous: normalise over the *displayed* cells only (drop the
        # under-sampled columns so the colour scale isn't stretched by cells
        # we hatch out anyway).
        shown = np.concatenate([
            tables[st][0][:, tables[st][1] >= threshold].ravel()
            for st in _SCALE_TYPES
        ])
        shown = shown[np.isfinite(shown)]
        vmin = float(shown.min()) if shown.size else 0.0
        vmax = float(shown.max()) if shown.size else 1.0
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
        def colour_of(v):
            return _HEATMAP_CMAP(norm(v))[:3]

    axes = list(axes)
    for ax, st in zip(axes, _SCALE_TYPES):
        vals, counts = tables[st]
        too_few = counts < threshold

        # Paint each cell; NaN / under-sampled stay white (then hatched).
        rgb = np.ones(vals.shape + (3,), dtype=float)
        for r in range(vals.shape[0]):
            for k in range(vals.shape[1]):
                v = vals[r, k]
                if too_few[k] or not np.isfinite(v):
                    continue
                rgb[r, k] = colour_of(v)
        ax.imshow(rgb, aspect="auto", interpolation="nearest")

        # Hatch every under-sampled (or empty) column over all 3 rows.
        for k in np.where(too_few)[0]:
            ax.add_patch(Rectangle(
                (k - 0.5, -0.5), 1, vals.shape[0],
                hatch="//", fill=False, linewidth=0, snap=False,
            ))

        ax.set_yticks(range(len(_INT_TYPES)))
        ax.set_yticklabels([_HEATMAP_ROW_LABELS[t] for t in _INT_TYPES])
        ax.set_xticks(range(len(x_order)))
        ax.set_xticklabels(x_labels, rotation=90, fontsize=8)
        ax.set_title(st, loc="left", fontsize=12)
        ax.tick_params(length=0)

    if not add_legend:
        return

    metric = "rate" if rate else "count"
    fmt = lambda x: f"{x:g}"

    if discrete:
        # Shared bracket legend (+ the fig4D "too few data" hatch swatch).
        handles = [
            Patch(facecolor=color, edgecolor="k", label=lab)
            for color, lab in _band_legend_entries(edges, band_rgb, fmt)
        ]
        handles.append(Patch(facecolor="white", edgecolor="k", hatch="//",
                             label="Too few data"))
        fig.legend(
            handles=handles, title=f"Mean harmonic-interval {metric}",
            loc="lower center", bbox_to_anchor=(0.5, -0.05),
            ncol=len(handles), frameon=False, fontsize=8, handlelength=1.0,
            columnspacing=1.0,
        )
    else:
        # Shared colourbar + a single hatch swatch to explain masked cells.
        sm = ScalarMappable(norm=norm, cmap=_HEATMAP_CMAP)
        cb = fig.colorbar(sm, ax=axes, fraction=0.015, pad=0.02,
                          location="right")
        cb.set_label(f"Mean harmonic-interval {metric}", fontsize=9)
        cb.ax.tick_params(labelsize=8)
        fig.legend(
            handles=[Patch(facecolor="white", edgecolor="k", hatch="//",
                           label="Too few data")],
            loc="lower center", bbox_to_anchor=(0.5, -0.02),
            frameon=False, fontsize=10, handlelength=1.0,
        )


def make_newfig3_harmonic_region(
    out_path: Path | None = None, redo: bool = False, rate: bool = True,
    save: bool = False, tol: int = 25, discrete: bool = True, threshold = _HEATMAP_MIN_COUNT,
):
    """Harmonic-interval heatmap: {4th,5th,8ve} × Region, one panel per ScaleType.

    ``rate=True`` shows per-scale rate (count / n_pairwise); ``rate=False``
    raw counts.  ``discrete=True`` (default) colours by discrete brackets;
    ``discrete=False`` uses a continuous gradient + colourbar.  ``tol`` is
    the ± acceptance window in cents (50 permissive, 25 stricter — see
    ``build_harmonic_counts``).  Regions with fewer than
    ``_HEATMAP_MIN_COUNT`` scales (for that ScaleType) are hatched.
    ``save=False`` (default) returns the live Figure for ipython;
    ``pipeline.py figs`` forces ``save=True``.
    """
    with stage("figs.newfig3_harmonic_region"):
        df = load_all_scales()
        harmonic_counts = build_harmonic_counts(redo=redo, tol=tol)

        x_order = list(_REGION_FULL.keys())
        x_labels = [_REGION_FULL[r].replace(" ", "\n") for r in x_order]

        fig, axes = plt.subplots(1, 3, figsize=(15, 3.4))
        _newfig3_harmonic_heatmap(
            fig, axes, df, harmonic_counts,
            x_var="Region", x_order=x_order, x_labels=x_labels,
            rate=rate, discrete=discrete, threshold=threshold,
        )
        for ax, letter in zip(axes, "ABC"):
            ax.text(-0.10, 1.12, letter, transform=ax.transAxes, fontsize=12)
    return _finish(fig, out_path, save, "newfig3_harmonic_region.pdf")


def make_newfig3_harmonic_nints(
    out_path: Path | None = None, redo: bool = False, rate: bool = True,
    save: bool = False, tol: int = 25, discrete: bool = True, threshold = _HEATMAP_MIN_COUNT,
):
    """Harmonic-interval heatmap: {4th,5th,8ve} × n_ints, one panel per ScaleType.

    ``rate=True`` shows per-scale rate (count / n_pairwise); ``rate=False``
    raw counts.  ``discrete=True`` (default) colours by discrete brackets;
    ``discrete=False`` uses a continuous gradient + colourbar.  ``tol`` is
    the ± acceptance window in cents (50 permissive, 25 stricter — see
    ``build_harmonic_counts``).  n_ints bins with fewer than
    ``_HEATMAP_MIN_COUNT`` scales (for that ScaleType) are hatched.
    ``save=False`` (default) returns the live Figure for ipython;
    ``pipeline.py figs`` forces ``save=True``.
    """
    with stage("figs.newfig3_harmonic_nints"):
        df = load_all_scales()
        harmonic_counts = build_harmonic_counts(redo=redo, tol=tol)

        x_order = list(range(2, _HEATMAP_N_MAX + 1))
        x_labels = [str(n) for n in x_order]

        fig, axes = plt.subplots(1, 3, figsize=(15, 3.4))
        _newfig3_harmonic_heatmap(
            fig, axes, df, harmonic_counts,
            x_var="n_ints", x_order=x_order, x_labels=x_labels,
            rate=rate, discrete=discrete, threshold=threshold,
        )
        for ax in axes:
            ax.set_xlabel(r"Number of step intervals, $N_I$")
        for ax, letter in zip(axes, "ABC"):
            ax.text(-0.10, 1.12, letter, transform=ax.transAxes, fontsize=12)
    return _finish(fig, out_path, save, "newfig3_harmonic_nints.pdf")


# ===========================================================================
# SI figure — harmonic-interval COUNTS by {n_ints, region} (one big plot)
# ===========================================================================
#
# This is the supplement home for the harmonic-content breakdown.  It is
# *descriptive* (raw region-weighted counts of 4ths/5ths/8ves), NOT an
# inferential test — the LLR is the rigorous version, and the main text
# refers to this figure plus a few garnish numbers.  COUNT only: rate is
# deliberately avoided (it falls mechanically with n_ints and tells a
# confusing story).  Two stacked blocks share one bracket legend:
#   top    — counts by Region   (3 ScaleType panels)
#   bottom — counts by n_ints   (3 ScaleType panels)
# Cells are region-weighted (so no single over-represented region drives a
# bin); cells with < _HEATMAP_MIN_COUNT scales are hatched (fig4D style).

def make_si_harmonic_counts(
    out_path: Path | None = None, redo: bool = False, save: bool = False,
    tol: int = 25, discrete: bool = False,
):
    """SI figure: 4th/5th/8ve counts by region (top) and n_ints (bottom).

    One big plot, six heatmaps (2 blocks × 3 ScaleTypes), region-weighted,
    count only. Two rows: top = by Region, bottom = by Scale Size (n_ints).
    Row labels (big/bold, rotated) separate from y-axis. Shared colorbar
    positioned between rows. ``discrete`` toggles brackets vs continuous
    gradient; ``tol`` is the ± acceptance window (cents).  ``save=False``
    (default) returns the live Figure for ipython; ``pipeline.py figs``
    forces ``save=True``.
    """
    with stage("figs.si_harmonic_counts"):
        df = load_all_scales()
        harmonic_counts = build_harmonic_counts(redo=redo, tol=tol)

        fig, axes = plt.subplots(2, 3, figsize=(15, 7))
        axes_reg, axes_nin = axes[0], axes[1]

        # Top block — by Region (no legend yet; the bottom block draws the
        # single shared legend).
        reg_order = list(_REGION_FULL.keys())
        reg_labels = [_REGION_FULL[r].replace(" ", "\n") for r in reg_order]
        _newfig3_harmonic_heatmap(
            fig, axes_reg, df, harmonic_counts,
            x_var="Region", x_order=reg_order, x_labels=reg_labels,
            rate=False, discrete=discrete, add_legend=False,
        )

        # Bottom block — by n_ints (draws the shared legend/colourbar).
        nin_order = list(range(2, _HEATMAP_N_MAX + 1))
        nin_labels = [str(n) for n in nin_order]
        _newfig3_harmonic_heatmap(
            fig, axes_nin, df, harmonic_counts,
            x_var="n_ints", x_order=nin_order, x_labels=nin_labels,
            rate=False, discrete=discrete, add_legend=True,
        )
        for ax in axes_nin:
            ax.set_xlabel(r"Number of step intervals, $N_I$")
        # Drop the redundant ScaleType titles on the bottom block.
        for ax in axes_nin:
            ax.set_title("")

        # Add row labels: "Region" on top-left, "Scale Size" on bottom-left.
        axes_reg[0].text(-0.28, 0.5, "Region", transform=axes_reg[0].transAxes,
                        fontsize=12, fontweight="bold", va="center", ha="right", rotation=90)
        axes_nin[0].text(-0.28, 0.5, "Scale Size", transform=axes_nin[0].transAxes,
                        fontsize=12, fontweight="bold", va="center", ha="right", rotation=90)

        fig.subplots_adjust(hspace=0.55, wspace=0.25)
    return _finish(fig, out_path, save, "si_harmonic_counts.pdf")


# ===========================================================================
# Panel 4 — Scale range vs N_ints (NEW)
# ===========================================================================
#
# Boxen of empirical scale_range by n_ints, split by ScaleType.
# Expected-range line (n × E[step]) drawn for Vocal and Instrumental only
# (Theory is octave-pinned at ~1200 ct regardless of n_ints — that
# contrast is the scientific point of this panel).

_RANGE_N_MAX = 14   # x-axis cutoff: most scales lie in n_ints ∈ [2, 14]


# Manual dodge / jitter for the strip cloud (seaborn's stripplot dodge
# spreads the two ScaleTypes too far apart on the categorical axis).
_RANGE_DODGE = 0.16     # ± offset of each ScaleType from the n_ints tick
_RANGE_JITTER = 0.06    # half-width of the cosmetic point jitter


def _newfig3_range_panel(ax, df: pd.DataFrame, range_expected: dict) -> None:
    """Scale range vs N_ints (Vocal + Instrumental; Theory omitted — it is
    octave-pinned, so the contrast is the point).

    Strip cloud of per-scale range in **octaves** with a black median tick
    per (N_ints, ScaleType) cell, plus the iid-sum expected-range line.  Not
    region-weighted (agreed: the range-vs-N_ints trend is robust to region
    balance, and some N_ints cells have too few points for a boxen).
    """
    sts = ("Vocal", "Instrumental")
    sub = df.loc[(df["n_ints"] <= _RANGE_N_MAX) & df["ScaleType"].isin(sts)].copy()
    sub["scale_range_oct"] = sub["scale_range"] / 1200.0    # cents → octaves

    order = [n for n in range(2, _RANGE_N_MAX + 1) if (sub["n_ints"] == n).any()]
    x_tick_map = {n: i for i, n in enumerate(order)}

    # Deterministic seed for the cosmetic point jitter ONLY — this is not an
    # MC/statistics RNG, so a fixed seed just keeps the figure reproducible.
    jrng = np.random.default_rng(0)
    dodge = {st: (j - 0.5) * 2 * _RANGE_DODGE for j, st in enumerate(sts)}

    for st in sts:
        dx = dodge[st]
        st_sub = sub.loc[sub["ScaleType"] == st]
        for n in order:
            vals = st_sub.loc[st_sub["n_ints"] == n, "scale_range_oct"].to_numpy()
            if vals.size == 0:
                continue
            xc = x_tick_map[n] + dx
            xs = xc + jrng.uniform(-_RANGE_JITTER, _RANGE_JITTER, vals.size)
            ax.scatter(xs, vals, s=6, color=_COL_ST[st], alpha=0.45,
                       edgecolor="none", zorder=2)
            # Median tick — the summary statistic the dense cells obscure.
            med = float(np.median(vals))
            ax.plot([xc - _RANGE_DODGE * 0.8, xc + _RANGE_DODGE * 0.8],
                    [med, med], color="k", lw=1.4, zorder=6,
                    solid_capstyle="butt")

    # iid-sum expected-range line (octaves), Vocal + Instrumental.
    for st in sts:
        if st not in range_expected:
            continue
        exp_d = range_expected[st]
        xs, ys = [], []
        for n, e in zip(exp_d["n_ints"], exp_d["expected"]):
            if int(n) in x_tick_map:
                xs.append(x_tick_map[int(n)])
                ys.append(float(e) / 1200.0)
        if xs:
            ax.plot(xs, ys, "--", color=_COL_ST[st], lw=1.5, zorder=5)

    # Octave y-axis: 0.5-octave ticks + horizontal grid lines.
    ymax = float(np.ceil(sub["scale_range_oct"].max() * 2) / 2)
    ax.set_yticks(np.arange(0, ymax + 0.5, 0.5))
    ax.set_ylim(0, ymax)
    ax.grid(axis="y", ls=":", color="0.7", alpha=0.8, zorder=0)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([str(n) for n in order])
    ax.set_xlabel(r"Number of step intervals, $N_I$")
    ax.set_ylabel("Scale range (octaves)")
    _clean_spines(ax)

    handles = (
        [Line2D([], [], marker="o", ls="", color=_COL_ST[st], alpha=0.7,
                markersize=5, label=st) for st in sts]
        + [Line2D([], [], color="k", lw=1.4, label="Median"),
           Line2D([], [], ls="--", color="0.4", label="iid null")]
    )
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper left",
              bbox_to_anchor=(0.0, 1.0))


def make_newfig3_range(
    out_path: Path | None = None, redo: bool = False, save: bool = False,
):
    """Render panel 4: scale range vs n_ints with iid-sum expected line.

    ``save=False`` (default) returns the live Figure for ipython;
    ``pipeline.py figs`` forces ``save=True`` to write the PDF.
    """
    with stage("figs.newfig3_range"):
        df = load_all_scales()
        range_expected = build_range_expected(redo=redo)

        fig, ax = plt.subplots(1, 1, figsize=(10, 4))
        _newfig3_range_panel(ax, df, range_expected)

        ax.text(-0.07, 1.07, "A", transform=ax.transAxes, fontsize=12)
        fig.tight_layout()
    return _finish(fig, out_path, save, "newfig3_range.pdf")


# ===========================================================================
# Composite — data-section figure
# ===========================================================================
#
# Slimmed to the three data-section phenomena (the harmonic-count material
# moved to the SI / results — see make_si_harmonic_counts):
#
#   Row 0 (2 cols): A = step×ScaleType,  B = step×Region
#   Row 1 (3 cols): C/D/E = scale-interval significance per ScaleType
#   Row 2 (1 col):  F = scale range vs n_ints

def make_newfig3(
    out_path: Path | None = None, redo: bool = False, save: bool = False,
):
    """Composite data-section fig: step-sizes (A/B), scale-interval
    histograms (C/D/E), and scale range vs n_ints (F).

    ``save=False`` (default) returns the live Figure for ipython;
    ``pipeline.py figs`` forces ``save=True`` to write the PDF.
    """
    with stage("figs.newfig3"):
        df = load_all_scales()

        # Pre-build the interval-significance figdata caches.
        for st in _SCALE_TYPES:
            for mode in ("", _FIG4A_MODE):
                build_int_prob_lognorm(st=st, mode=mode, redo=redo)
        range_expected = build_range_expected(redo=redo)

        fig = plt.figure(figsize=(14, 11))
        gs  = GridSpec(3, 12, figure=fig, hspace=0.70, wspace=1.0)

        # Row 0 — step-size boxen.
        ax_a = fig.add_subplot(gs[0, :4])
        ax_b = fig.add_subplot(gs[0, 4:])

        # Row 1 — interval significance.
        ax_c = [fig.add_subplot(gs[1, i:j]) for i, j in [(0,4), (4,8), (8,12)]]

        # Row 2 — scale range.
        ax_f = fig.add_subplot(gs[2, :])

        _fig3_a(ax_a, df)
        _fig3_b(ax_b, df)
        _newfig3_intervals_panels(ax_c, df)
        _newfig3_range_panel(ax_f, df, range_expected)

        all_axes = [ax_a, ax_c[0], ax_f]
        ttls = ["C:  Step-sizes", "D:  Scale Intervals", "E:  Scale Range"]
        for ax in [ax_b] + ax_c[1:]:
            _clean_spines(ax)
        for ax, letter in zip(all_axes, ttls):
            _clean_spines(ax)
            ax.text(-0.10, 1.20, letter, transform=ax.transAxes, fontsize=12,
                    fontweight='bold')
    return _finish(fig, out_path, save, "newfig3.pdf")

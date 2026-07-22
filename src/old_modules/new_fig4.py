# ARCHIVED 2026-07-15 — figs/figdata restructure.  NOT LIVE CODE.
# Nothing imports this module; it is kept for provenance only.
# Plan: docs/figs_restructure_plan_2026-07-15.md
#
# MIGRATION:
#     Renamed. This is paper **Figure 3** (Melody model fit). Now `figs/fig3.py`,
#         verbatim apart from `_finish` / `_weighted_quantile` moving to
#         `figs/_common.py`. Verified pixel-identical after the move.

"""New figure 4 — the Melody model: fit and parameter support.

The figure makes one argument: the Melody model's interval-spacing factor
is a 3-parameter product (σ transmission noise, L melodic horizon, I₀
motor-cost scale), and although it fits the empirical step-size
distribution well, it is *not* a free skewed-normal — each of the three
parameters is independently pinned by external data the model never saw.

Panels (landscape: A on the left half; B, C top-right; D bottom-right):

  A  scales  canonical Vocal step-size distribution with a cluster-bootstrap
             empirical 95% band and the canonical Melody fit.
  B  I₀      folk melodic-interval distribution vs Melody ⊛ P(k), with the
             scale-step → melodic-interval I₀ reconciliation.
  C  L       melodic-horizon length: scale fit and melody fit L ranges vs the
             empirical melody and phrase lengths, as 95% interval bars on a
             shared categorical axis.
  D  σ       transmission chain: produce + perceive → transmit, with the
             model-fit σ (from scale steps and from melodic intervals) shown
             as their own 95% interval rows below the transmission range.

Public entry points (mirroring `new_fig3.py`):
  make_newfig4(...)         — the composite (A–D).
  make_newfig4_hero(...)    — panel A standalone.
  make_newfig4_i0(...)      — panel B standalone.
  make_newfig4_length(...)  — panel C standalone.
  make_newfig4_sigma(...)   — panel D standalone.

`save=False` (default) returns the live Figure for ipython; `pipeline.py
figs` forces `save=True` to write the PDF.

NOTE: the σ input ranges (`_SINGING`, `_PERCEPTION`) come from the
production+perception literature review (prod_percept_var/). They are
isolated in one block so they can be re-sourced in place.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from scipy.stats import gaussian_kde, norm

from config import PATH_CACHE, PATH_PROJECT, load_yaml
from canonical_melody import (
    DEFAULT_X, canonical_density, melody_check, fit_melody_per_corpus,
    _filter_subset, _flat_ints_and_weights,
)
from melody_inference import (
    _bootstrap_pmf, _draw_bootstrap_indices, _freeze_kde_bandwidth,
)
from scales import load_all_scales
from log import info, stage


# ---------------------------------------------------------------------------
# Shared style + constants
# ---------------------------------------------------------------------------

COL_EMP = "k"            # empirical (black)
COL_FIT = "#e8843c"      # Melody model curve / prediction (orange)
COL_SCALE = "#2ca02c"    # parameter range derived from SCALE data (green)
COL_MELODY = "#7b3294"   # parameter range derived from MELODY data (purple)

# Scale-fit landscape intervals: A-profile = profile-L1 CIs with a
# bootstrap-calibrated threshold (how flat the fitted L1 objective is around
# the optimum), docs/melody_model_consistency_2026-05-31.md §4.
_SCALE_CI = {"sigma": (49.2, 59.6), "L": (12.1, 16.0), "I0": (70.1, 89.8)}

ESSEN_PHRASE = 9         # Essen-corpus mean phrase length (notes)
N_BOOT = 300             # bootstrap replicates for the hero empirical band


def _canon() -> Tuple[float, float, float]:
    """Canonical Melody parameters (σ, L, I₀) from models.yaml."""
    c = load_yaml()["melody"]["canonical"]
    return float(c["sigma"]), float(c["L"]), float(c["I0"])


def _per_corpus_stats(per_corpus: dict) -> dict:
    """(median, q25, q75) per parameter from the per-corpus melodic fits."""
    P = per_corpus["params"]
    out = {}
    for j, nm in enumerate(per_corpus["param_names"]):
        col = P[:, j]
        out[nm] = (float(np.median(col)),
                   float(np.percentile(col, 25)),
                   float(np.percentile(col, 75)))
    return out


def _finish(fig, out_path: Path | None, save: bool, default_name: str):
    """Persist the figure (pipeline) or hand it back live (ipython).

    Matches the `new_fig3._finish` contract so `pipeline.py figs` can drive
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
    return out_path


# ===========================================================================
# Panel A — hero fit
# ===========================================================================

def _panel_hero(ax, df) -> None:
    """Empirical Vocal step PMF + 95% cluster-bootstrap band + Melody fit.

    The grey band is the pointwise 2.5/97.5 percentile of the empirical KDE
    across bootstrap resamples of *scales* (the cluster unit), same
    `region_scale` weighting and a frozen KDE bandwidth — i.e. the sampling
    error in the empirical distribution. The fit is one line; if it sits
    inside the band, that is the honest "good fit".
    """
    sigma, L, I0 = _canon()
    X = DEFAULT_X
    sub = _filter_subset(df, "Vocal").reset_index(drop=True)
    ints, wts = _flat_ints_and_weights(sub, "region_scale")
    _, bw = _freeze_kde_bandwidth(ints, wts)

    Y_emp = gaussian_kde(ints, weights=wts, bw_method=bw)(X)
    Y_emp = Y_emp / Y_emp.sum()

    idx = _draw_bootstrap_indices(len(sub), N_BOOT, seed=0)
    boot = []
    for b in range(N_BOOT):
        try:
            boot.append(_bootstrap_pmf(
                sub.iloc[idx[b]].reset_index(drop=True), "region_scale", X, bw))
        except Exception:                              # noqa: BLE001
            continue
    boot = np.array(boot)
    lo = np.percentile(boot, 2.5, axis=0)
    hi = np.percentile(boot, 97.5, axis=0)

    Y_fit = canonical_density(X, sigma, L, I0)
    Y_fit = Y_fit / Y_fit.sum()

    xs = X / 100.0
    ax.fill_between(xs, lo, hi, color="0.6", alpha=0.35, lw=0,
                    label="empirical 95% (resampled)")
    ax.plot(xs, Y_emp, color=COL_EMP, lw=2, label="empirical (Vocal)")
    ax.plot(xs, Y_fit, color=COL_FIT, lw=2.2, ls="--", label="Melody fit")

    ax.set_xlim(0, 8)
    ax.set_ylim(0, None)
    ax.set_xlabel(r"step interval $I_S$  (semitones)")
    ax.set_ylabel("probability")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.text(0.92, 0.82,
            f"σ = {sigma:.0f} cents\nL = {L:.0f} notes\nI₀ = {I0:.0f} cents",
            transform=ax.transAxes, ha="right", va="top", fontsize=9.5)


# ===========================================================================
# Panel D — σ transmission chain  (+ model-fit σ overlay)
# ===========================================================================
#
# An interval is produced (sung) then perceived; each adds Gaussian noise,
# and the two combine in quadrature:
#     σ_transmit = sqrt(σ_produce^2 + σ_perceive^2)
# Two INPUT rows (produce, perceive) sit above a separated COMBINED row, so
# the reader does not compare the fitted σ to the input ranges — only the
# combined range is what σ is fit against. Below the combined row, the two
# MODEL-fit σ estimates (scale-step fit, melodic fit) get their own 95%
# interval rows (bar + median circle) — same idiom as panel C — so the two
# fits are read side by side rather than as overlapping shaded boxes.

# --- σ <-> JND conversion (interval discrimination, 75%) ------------------
# Both intervals noisy in a 2AFC task -> JND(p) = sqrt(2)*Phi^{-1}(p)*sigma.
def sigma_to_jnd(sigma, p: float = 0.75):
    return np.sqrt(2.0) * norm.ppf(p) * np.asarray(sigma, dtype=float)


def jnd_to_sigma(jnd, p: float = 0.75):
    return np.asarray(jnd, dtype=float) / (np.sqrt(2.0) * norm.ppf(p))


# --- σ source data --------------------------------------------------------
# Set from the production+perception literature review (prod_percept_var/;
# σ table + O3 synthesis, 2026-06-12). Bands are the full empirical RANGE of
# the contributing studies; dots ("points") are per-study central values.
# (Whether bands should instead be drawn from per-study means is deferred —
# see prod_percept_var/sigma_table.md O3 note; a one-line change here.)
#
# Production (singing interval-size scatter, SD in cents, used directly):
#   professional: Devaney 13–22, CSD 22, Scherbaum 32, Dagstuhl 38.
#   poor-pitch:   Pfordresher (folded-normal recovery) 50–315.
# Perception (interval-discrimination JND→σ; conversion is per-study — Burns &
# Ward at p=0.75 → ×1.05, McDermott 2-down-1-up at p=0.707 → ×1.30. Zarate is an
# accuracy-curve fit → ×√2. McDermott corrected 2026-07-11; was ×1.05.):
#   musician (ALL musicians incl. amateur — the amateur/skilled line is too
#     fuzzy to split): Burns 40, Zarate 43/81, McDermott PM 42–78, AM 135–180.
#   non-musician: Burns 78, Zarate 86/140, McDermott NM 141–377.
# Excluded: McClaskey 2017 (σ inflated by 6/7-semitone standard intervals —
#   artifactual large values, and enough data without it); Vos 1982 (harmonic,
#   beat-mediated). Both noted in the σ table for the supplementary "broader
#   range" discussion.
_SINGING = {
    "skilled": {"band": (13.0, 38.0), "points": [17.0, 22.0, 32.0, 38.0],
                "label": "professional"},
    "poor":    {"band": (50.0, 315.0), "points": [], "label": "poor-pitch"},
}
_PERCEPTION = {
    "skilled": {"band": (40.0, 180.0), "points": [40.0, 43.0, 57.0, 81.0, 155.0],
                "label": "musician"},
    "poor":    {"band": (78.0, 377.0), "points": [78.0, 86.0, 140.0, 271.0],
                "label": "non-musician"},
}
_COL_POP = {"skilled": "#1f77b4", "poor": "#d62728"}

# Per-bar y positions: inputs grouped at the top, a gap, then the combined
# row, with a faint divider between.
_BAR_Y = {
    "produce":     {"skilled": 8.0, "poor": 7.3, "title_y": 8.7},
    "perceive":    {"skilled": 6.3, "poor": 5.6, "title_y": 6.9},
    "communicate": {"skilled": 3.3, "poor": 2.6, "title_y": 4.0},
}
_DIVIDER_Y = 4.8
# Model-fit σ rows, below the combined band and a second divider.
_FIT_Y = {"scale fit": 1.7, "melody fit": 0.9}
_DIVIDER2_Y = 2.15
_ROW_TITLE = {
    "produce":     r"$\sigma_{\mathrm{produce}}$ (singing)",
    "perceive":    r"$\sigma_{\mathrm{perceive}}$ (hearing)",
    "communicate": r"$\sigma=\sqrt{"
                   r"\sigma_{\mathrm{produce}}^2+\sigma_{\mathrm{perceive}}^2}$",
}


def _combine_bands(a, b):
    """Quadrature-combine two ranges endpoint-to-endpoint (not paired)."""
    return (float(np.hypot(a[0], b[0])), float(np.hypot(a[1], b[1])))


def _draw_chain_row(ax, ypos, groups, xmax) -> None:
    """One chain row: two population bands + points + gutter labels."""
    gtrans = ax.get_yaxis_transform()
    for key in ("skilled", "poor"):
        g = groups[key]
        lo, hi = g["band"]
        yy = ypos[key]
        ax.plot([lo, min(hi, xmax)], [yy, yy], color=_COL_POP[key], lw=7,
                solid_capstyle="butt", alpha=0.55, zorder=2)
        if hi > xmax:
            ax.plot(xmax, yy, marker=">", color=_COL_POP[key], ms=9, zorder=3)
            ax.annotate(f"{hi:.0f}", (xmax, yy), xytext=(-2, 7),
                        textcoords="offset points", ha="right", va="bottom",
                        fontsize=8, color=_COL_POP[key])
        for p in g["points"]:
            if p <= xmax:
                ax.plot(p, yy, "o", color=_COL_POP[key], ms=6,
                        mec="white", mew=0.8, zorder=4)
        ax.text(-0.015, yy, g["label"], transform=gtrans, ha="right",
                va="center", fontsize=8.5, color=_COL_POP[key],
                fontweight="bold")


def _panel_sigma(ax, per_corpus) -> None:
    """Transmission chain + model-fit σ rows (scale fit vs melody fit).

    Three empirical rows (produce, perceive, combined) sit at the top. Below
    a divider, the two model-fit σ estimates each get their own 95% interval
    row (bar + median circle), so the scale-step fit and melodic fit are read
    side by side rather than as overlapping shaded boxes.
    """
    sigma_canon, _, _ = _canon()
    xmin, xmax = 8.0, 420.0

    comm = {
        "skilled": {"band": _combine_bands(_SINGING["skilled"]["band"],
                                           _PERCEPTION["skilled"]["band"]),
                    "points": [], "label": "skilled"},
        "poor":    {"band": _combine_bands(_SINGING["poor"]["band"],
                                           _PERCEPTION["poor"]["band"]),
                    "points": [], "label": "poor-pitch"},
    }
    _draw_chain_row(ax, _BAR_Y["produce"], _SINGING, xmax)
    _draw_chain_row(ax, _BAR_Y["perceive"], _PERCEPTION, xmax)
    _draw_chain_row(ax, _BAR_Y["communicate"], comm, xmax)
    ax.axhline(_DIVIDER_Y, color="0.85", lw=1.0, zorder=0)
#   ax.axhline(_DIVIDER2_Y, color="0.85", lw=1.0, zorder=0)

    # Model-fit σ as their own interval rows below the combined band:
    # scale-step fit (green, A-profile landscape interval) and melodic fit
    # (purple, IQR across the per-corpus fits). Same bar+circle idiom as panel C.
    sfit = per_corpus["params"][:, list(per_corpus["param_names"]).index("sigma")]
    m_lo, m_med, m_hi = np.percentile(sfit, [25, 50, 75])
    s_lo, s_hi = _SCALE_CI["sigma"]
    gtrans = ax.get_yaxis_transform()
    fit_rows = [
        (s_lo, s_hi, sigma_canon, COL_SCALE, "scale fit"),
        (m_lo, m_hi, m_med,       COL_MELODY, "melody fit"),
    ]
    for lo, hi, med, col, lab in fit_rows:
        yy = _FIT_Y[lab]
        ax.plot([lo, min(hi, xmax)], [yy, yy], color=col, lw=6,
                solid_capstyle="butt", alpha=0.55, zorder=3)
        ax.plot(med, yy, "o", color=col, ms=7, mec="white", mew=0.8, zorder=4)
        ax.annotate(rf"$\sigma$ = {med:.0f}", (med, yy), xytext=(-4, 7),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=8, color=col)
        ax.text(-0.015, yy, lab, transform=gtrans, ha="right", va="center",
                fontsize=8.5, color=col, fontweight="bold")

    for name, ys in _BAR_Y.items():
        ax.text(xmin, ys["title_y"], _ROW_TITLE[name], ha="left",
                va="center", fontsize=10.5)

    ax.set_xscale("log")
    ticks = [10, 20, 50, 100, 200, 400]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(0.35, _BAR_Y["produce"]["title_y"] + 0.6)
    ax.set_yticks([])
    ax.set_xlabel(r"transmission noise $\sigma$  (cents)")
    for s in ("top", "left", "right"):
        ax.spines[s].set_visible(False)
    secax = ax.secondary_xaxis("top", functions=(sigma_to_jnd, jnd_to_sigma))
    secax.set_xlabel("interval-discrimination JND, 75%  (cents)", fontsize=9, labelpad=4)


# ===========================================================================
# Panel C — melodic-horizon length: fit ranges vs melody / phrase length
# ===========================================================================

# Categorical rows, top-to-bottom: the two model fits, then the two data
# references. Colours match panel D (green = scale fit, purple = melody fit).
_LEN_ROWS = ["scale fit", "melody fit", "melody", "phrase"]
_LEN_COL = {"scale fit": COL_SCALE, "melody fit": COL_MELODY,
            "melody": COL_EMP, "phrase": COL_EMP}


def _weighted_quantile(values, quantiles, weights):
    """Weighted quantiles (quantiles in [0, 1]); used for the melody row."""
    values = np.asarray(values, float)
    weights = np.asarray(weights, float)
    order = np.argsort(values)
    v, wt = values[order], weights[order]
    # cumulative weight at the midpoint of each value's mass, normalised to 1
    cw = (np.cumsum(wt) - 0.5 * wt) / np.sum(wt)
    return np.interp(quantiles, cw, v)


def _ci_row(ax, lo, hi, med, y, color) -> None:
    """One categorical row: a 95% interval bar + median circle + value."""
    ax.plot([lo, hi], [y, y], color=color, lw=6, solid_capstyle="butt",
            alpha=0.55, zorder=3)
    ax.plot(med, y, "o", color=color, ms=7, mec="white", mew=0.8, zorder=4)
    ax.annotate(f"{med:.0f}", (med, y), xytext=(0, 8),
                textcoords="offset points", ha="center", va="bottom",
                fontsize=8, color=color)


def _panel_length(ax, per_corpus) -> None:
    """Melodic-horizon length L: model-fit ranges vs melody & phrase length.

    Four rows share one 'length (notes)' axis, each an interval bar with a
    median circle (the phrase row is a single reported value):
      scale fit  — L from the scale-step fit (A-profile landscape interval),
      melody fit — L from the per-corpus melodic fits (IQR across corpora),
      melody     — empirical melody length (IQR, weighted percentiles),
      phrase     — Essen-corpus mean phrase length (single value).
    The two fitted rows (~12–16 notes) land well left of whole melodies (~24+)
    and near phrase length (~9): the fitted horizon L is a phrase, not a song.
    """
    _, L_canon, _ = _canon()

    # melody fit L: IQR across the per-corpus fits.
    Lfit = per_corpus["params"][:, list(per_corpus["param_names"]).index("L")]
    mf_lo, mf_med, mf_hi = np.percentile(Lfit, [25, 50, 75])

    # empirical melody length: corpora weighted equally (1 / corpus size).
    ml = pd.read_csv(PATH_PROJECT / "Data" / "melody_length.csv")
    vals = ml["chroma_nonrep_len"].to_numpy(float)
    counts = ml.groupby("db_name")["chroma_nonrep_len"].transform("size")
    w = (1.0 / counts).to_numpy(float)
    me_lo, me_med, me_hi = _weighted_quantile(vals, [0.25, 0.5, 0.75], w)

    s_lo, s_hi = _SCALE_CI["L"]
    yof = {n: len(_LEN_ROWS) - 1 - i for i, n in enumerate(_LEN_ROWS)}
    _ci_row(ax, s_lo, s_hi, L_canon, yof["scale fit"], _LEN_COL["scale fit"])
    _ci_row(ax, mf_lo, mf_hi, mf_med, yof["melody fit"], _LEN_COL["melody fit"])
    _ci_row(ax, me_lo, me_hi, me_med, yof["melody"], _LEN_COL["melody"])
    # phrase: a single reported value, no interval.
    ax.plot(ESSEN_PHRASE, yof["phrase"], "o", color=_LEN_COL["phrase"], ms=7,
            mec="white", mew=0.8, zorder=4)
    ax.annotate(f"{ESSEN_PHRASE}", (ESSEN_PHRASE, yof["phrase"]),
                xytext=(0, 8), textcoords="offset points", ha="center",
                va="bottom", fontsize=8, color=_LEN_COL["phrase"])

    ax.set_yticks([yof[n] for n in _LEN_ROWS])
    ax.set_yticklabels(_LEN_ROWS)
    for tick in ax.get_yticklabels():
        tick.set_color(_LEN_COL[tick.get_text()])
        tick.set_fontweight("bold")
    ax.set_ylim(-0.6, len(_LEN_ROWS) - 0.4)
    ax.set_xlim(0, max(35.0, me_hi * 1.15))
    ax.set_xlabel("length L  (notes)")


# ===========================================================================
# Panel B — I₀ reconciliation via convolution
# ===========================================================================

def _panel_i0(ax, df, per_corpus) -> None:
    """Folk melodic-interval histogram (bars) vs Melody ⊛ P(k) (line).

    Empirical is a discrete distribution → bars; the model prediction
    (canonical Melody PMF convolved with the folk step-count distribution
    P(k), no free parameters) is overlaid as a line. The annotation gives
    the I₀ reconciliation: scale-step I₀ scaled by ⟨k⟩ scale-steps per
    melodic interval ≈ the per-corpus melodic-fit I₀.
    """
    _, _, I0 = _canon()
    stats = _per_corpus_stats(per_corpus)
    i0_med, i0_lo, i0_hi = stats["I0"]

    res = melody_check(df)
    X = res["X_semitones"]
    mean_k = float(res["mean_k"])
    ax.bar(X, res["Y_empirical"], width=0.8, color="0.75", alpha=0.8,
           ec="0.4", lw=0.4, label="folk corpora")
    ax.plot(X, res["Y_predicted"], "-o", color=COL_FIT, ms=4, lw=1.8,
            label="Melody")

    ax.set_xlim(0.4, 14.6)
    ax.set_xlabel("melodic interval  (semitones)")
    ax.set_ylabel("probability")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
#   ax.text(0.97, 0.60,
#           f"scale-step I₀ = {I0:.0f} ct\n"
#           f"⟨k⟩ ≈ {mean_k:.1f} → expect ≈ {I0 * mean_k:.0f} ct\n"
#           f"melodic I₀ = {i0_med:.0f} [{i0_lo:.0f}, {i0_hi:.0f}]",
#           transform=ax.transAxes, ha="right", va="top", fontsize=8,
#           bbox=dict(boxstyle="round", fc="white", ec="0.7"))


# ===========================================================================
# Parameter stats report (numbers quoted in the paper)
# ===========================================================================

def report_param_stats(per_corpus=None, df=None):
    """Print the fitted parameters and the independent data they are checked
    against, so the numbers in the Results text can be regenerated.

    Standalone:
        PYTHONPATH=src python -c "import figs.new_fig4 as f; f.report_param_stats()"
    Also called at the end of ``make_newfig4`` so a figure build echoes them.
    """
    sigma_c, L_c, I0_c = _canon()
    if per_corpus is None:
        per_corpus = fit_melody_per_corpus()
    if df is None:
        df = load_all_scales()

    P = per_corpus["params"]
    names = list(per_corpus["param_names"])
    n = int(np.isfinite(P[:, 0]).sum())

    def _stats(col):
        col = col[np.isfinite(col)]
        q = np.percentile(col, [2.5, 25, 50, 75, 97.5])
        return dict(median=q[2], iqr=(q[1], q[3]), r95=(q[0], q[4]),
                    mean=float(col.mean()), minmax=(float(col.min()),
                                                    float(col.max())))

    print("\n" + "=" * 70)
    print("Melody model — parameter summary")
    print("=" * 70)
    print("\nCanonical scale-step fit (Vocal, region_scale):")
    print(f"  sigma = {sigma_c:.1f} ct   L = {L_c:.1f}   I0 = {I0_c:.1f} ct")
    print(f"  A-profile landscape CIs: sigma {_SCALE_CI['sigma']}, "
          f"L {_SCALE_CI['L']}, I0 {_SCALE_CI['I0']}")

    print(f"\nPer-corpus melodic fits (full IS.MC model, unison dropped, "
          f"n = {n} corpora):")
    for j, nm in enumerate(names):
        s = _stats(P[:, j])
        u = "" if nm == "L" else " ct"
        print(f"  {nm:>5}: median {s['median']:.1f}{u}   "
              f"IQR [{s['iqr'][0]:.1f}, {s['iqr'][1]:.1f}]   "
              f"95% [{s['r95'][0]:.1f}, {s['r95'][1]:.1f}]   "
              f"mean {s['mean']:.1f}   "
              f"range [{s['minmax'][0]:.1f}, {s['minmax'][1]:.1f}]")

    res = melody_check(df)
    mean_k = float(res["mean_k"])
    i0 = _stats(P[:, names.index("I0")])
    print("\nI0 reconciliation (independent datasets):")
    print(f"  scale-step I0 = {I0_c:.1f} ct ;  <k> = {mean_k:.2f} "
          f"steps per melodic interval")
    print(f"  predicted melodic I0 = I0 * <k> = {I0_c * mean_k:.1f} ct")
    print(f"  per-corpus melodic I0: median {i0['median']:.1f} ct, "
          f"IQR [{i0['iqr'][0]:.1f}, {i0['iqr'][1]:.1f}] ct")

    ml = pd.read_csv(PATH_PROJECT / "Data" / "melody_length.csv")
    vals = ml["chroma_nonrep_len"].to_numpy(float)
    counts = ml.groupby("db_name")["chroma_nonrep_len"].transform("size")
    w = (1.0 / counts).to_numpy(float)
    me = _weighted_quantile(vals, [0.25, 0.5, 0.75], w)
    print("\nMelody-length context (panel C):")
    print(f"  empirical melody length (weighted): median {me[1]:.0f}, "
          f"IQR [{me[0]:.0f}, {me[2]:.0f}] notes")
    print(f"  Essen mean phrase length = {ESSEN_PHRASE} notes")
    print("=" * 70 + "\n")
    return per_corpus


# ===========================================================================
# Standalone entry points (ipython) + the composite
# ===========================================================================

def make_newfig4_hero(out_path: Path | None = None, redo: bool = False,
                      save: bool = False):
    """Panel A standalone."""
    fig, ax = plt.subplots(figsize=(7, 5))
    _panel_hero(ax, load_all_scales())
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return _finish(fig, out_path, save, "newfig4_hero.pdf")


def make_newfig4_sigma(out_path: Path | None = None, redo: bool = False,
                       save: bool = False):
    """Panel B standalone."""
    fig, ax = plt.subplots(figsize=(9, 5))
    _panel_sigma(ax, fit_melody_per_corpus())
    fig.subplots_adjust(left=0.2, top=0.85)
    return _finish(fig, out_path, save, "newfig4_sigma.pdf")


def make_newfig4_length(out_path: Path | None = None, redo: bool = False,
                        save: bool = False):
    """Panel C standalone."""
    fig, ax = plt.subplots(figsize=(7, 5))
    _panel_length(ax, fit_melody_per_corpus())
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return _finish(fig, out_path, save, "newfig4_length.pdf")


def make_newfig4_i0(out_path: Path | None = None, redo: bool = False,
                    save: bool = False):
    """Panel D standalone."""
    fig, ax = plt.subplots(figsize=(7, 5))
    _panel_i0(ax, load_all_scales(), fit_melody_per_corpus())
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return _finish(fig, out_path, save, "newfig4_i0.pdf")


def make_newfig4(out_path: Path | None = None, redo: bool = False,
                 save: bool = False):
    """Composite fig4 (panels A–D)."""
    with stage("figs.newfig4"):
        df = load_all_scales()
        per_corpus = fit_melody_per_corpus()
        report_param_stats(per_corpus, df)

        fig = plt.figure(figsize=(11, 6.0))
        # 5 cols: A spans 0-1, col 2 is a spacer (room for B's gutter
        # labels), right panels in cols 3-4.
        gs = GridSpec(2, 5, figure=fig, width_ratios=[1, 1, 0.13, 1, 1],
                      height_ratios=[1, 1.1], left=0.06, right=0.985,
                      top=0.90, bottom=0.10, hspace=0.75, wspace=0.60)
        ax_A = fig.add_subplot(gs[:, 0:2])
        ax_B = fig.add_subplot(gs[0, 3])
        ax_C = fig.add_subplot(gs[0, 4])
        ax_D = fig.add_subplot(gs[1, 3:5])

        _panel_hero(ax_A, df)
        _panel_i0(ax_B, df, per_corpus)
        _panel_length(ax_C, per_corpus)
        _panel_sigma(ax_D, per_corpus)

        for ax in (ax_A, ax_B, ax_C):
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        ttls = ['A:  Melody fit to scales', 'B:  Melodic Intervals',
                'C:  Melody Lengths', 'D: Singing and psychoacoustics']
        xy = [(-0.08, 1.03), (-0.35, 1.07), (-0.25, 1.07), (-0.18, 1.30)]
        for i, ax in enumerate([ax_A, ax_B, ax_C, ax_D]):
            ax.text(*xy[i], ttls[i], transform=ax.transAxes,
                    fontsize=14, fontweight="bold")

    return _finish(fig, out_path, save, "newfig4.pdf")

# ARCHIVED 2026-07-15 — figs/figdata restructure.  NOT LIVE CODE.
# Nothing imports this module; it is kept for provenance only.
# Plan: docs/figs_restructure_plan_2026-07-15.md
#
# MIGRATION:
#     Superseded. Built `fig3.pdf` / `fig4.pdf` for an older draft; `main.tex` no
#         longer includes either, and the copies in `paper/figures/` date from Apr 27.
#           * `_fig3_a` / `_fig3_b`  -> ported verbatim into `figs/fig2.py`
#                                       (`_panel_steps_by_type` / `_panel_steps_by_region`)
#           * fig4 panels A-D        -> superseded by `figs/fig4.py` (LLR heatmaps)
#         Also already broken before archiving: `_fig4_c_pick_argmin_beta` imports
#         `genpop._MATCHING_SCALE_TYPES`, which the genpop refactor removed, so
#         `make_fig4` raised ImportError. Not repaired — archived as-is.

"""Main-paper figures (`fig3.pdf`, `fig4.pdf`, ...).

Mirrors the legacy `ModellingScaleEvolution/Src/paper_figs.py` layout:
one module that owns every main-paper figure, exposed as `make_figN`.

Public entry points
-------------------
* `make_fig3(out_path=None, redo=False) -> Path` — empirical step-interval
  distribution and IS·MC fits (panels A–H).  Port of legacy `fig3()`.
* `make_fig4(out_path=None, redo=False) -> Path` — interval probability,
  LLR bar/boxen, scale-degree KDE, LLR-per-region heatmap (panels A–D).
  Skeleton: only panel A is wired up; B/C/D render a TODO placeholder.

Both functions return the path to the rendered PDF.  They re-invoke the
relevant `figdata` builders so a `--redo figdata` from the CLI will
rebuild upstream caches in place.

Both fig4 panel B (``_per_scale_results`` / ``_fig4_b``) and panel D
(``_per_region_sig`` / ``_fig4_d``) read the new
``Cache/compare/<cost>__m_vs_mh__<z_policy>.pkl`` schema; the legacy
``Cache/model_comparison/`` consumers in this module are gone.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from scipy.optimize import minimize
from scipy.stats import norm

from config import PATH_CACHE, PATH_PROJECT
from figdata.build_empirical import (
    build_melodic_coef,
    build_null_step,
    build_scale_degree_kde,
    build_step_kde,
    build_step_stats,
)
from figdata.build_intprob import (
    NSAMP_GRID,
    YSAMP_LABELS,
    build_int_prob_lognorm,
    get_significant_intervals_st,
)
from scales import load_all_scales
from log import info, stage


# --- Shared style ----------------------------------------------------------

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


# --- Shared helpers --------------------------------------------------------

def _interval_df(df) -> pd.DataFrame:
    """Long-form (Int, ScaleType, n_ints, Region) per step interval, in semitones."""
    rows = []
    for ints, st, n_ints, reg in zip(
        df["Ints"], df["ScaleType"], df["n_ints"], df["Region"],
    ):
        for x in ints:
            rows.append((x / 100.0, st, n_ints, reg))
    return pd.DataFrame(rows, columns=["Int", "ScaleType", "n_ints", "Region"])


def _resolve_data_file(*candidates: Path) -> Path:
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "none of these exist: " + ", ".join(str(p) for p in candidates)
    )


def _load_expected_max() -> np.ndarray:
    """Bundled closed-form null max-step curve (per N_ints)."""
    return np.load(_resolve_data_file(
        PATH_PROJECT / "Precompute" / "expected_max.npy",
        PATH_PROJECT / "MinimalFigs" / "Precompute" / "expected_max.npy",
    ))


def _load_melodic_database() -> pd.DataFrame:
    return pd.read_csv(_resolve_data_file(
        PATH_PROJECT / "Data" / "melodic_database_summary.csv",
        PATH_PROJECT / "ModellingScaleEvolution" / "Data" / "Melodies"
            / "melodic_database_summary.csv",
        PATH_PROJECT / "MinimalFigs" / "Data" / "melodic_database_summary.csv",
    ))


def _load_melodic_int_prob() -> np.ndarray:
    return np.load(_resolve_data_file(
        PATH_PROJECT / "Data" / "melodic_interval_dist_per_corpus.npy",
        PATH_PROJECT / "ModellingScaleEvolution" / "Data" / "Melodies"
            / "melodic_interval_dist_per_corpus.npy",
        PATH_PROJECT / "MinimalFigs" / "Data"
            / "melodic_interval_dist_per_corpus.npy",
    ))


# ===========================================================================
# fig3 — step-interval distribution & IS·MC fits (panels A–H)
# ===========================================================================
#
# Port of `ModellingScaleEvolution/Src/paper_figs.py::fig3`.  Notes:
#   * Panels C/D/E originally overlay an H_HP step-minmax / step-KDE curve
#     from generated populations.  Those require Stage 5 (`genpop`); search
#     for `# TODO Stage 5` for the insertion points.

# IS·MC fit anchors used by panel E (CDF form):
#   P(I) ∝ norm.cdf(I/2, 0, σ=a)^L=b · exp(-I / c) / Z
_C0 = 207.4       # central best fit
_C_LO = 152.4     # 95 % CI lower (motor variance)
_C_HI = 271.3     # 95 % CI upper

# Panel C/D bootstrap scale range (cents) — matches legacy fig3cd default.
_FIG3_SCALE_RANGE_C = 1700

# Panel H knob defaults (legacy fig3h: s=31, L=14).
_FIG3_IS_SIGMA = 31
_FIG3_IS_L = 14


def _fig3_interval_probability(X: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """IS·MC interval density (CDF form), normalised by trapezoidal integration."""
    Y = norm.cdf(X / 2.0, 0.0, a) ** b * np.exp(-X / c)
    return Y / np.trapz(Y, X)


def _fig3_fit_obj(params, X, Y0, c=None):
    if c is None:
        a, b, c_val = params
    else:
        a, b = params
        c_val = c
    return float(np.abs(_fig3_interval_probability(X, a, b, c_val) - Y0).sum())


def _fig3_a(ax, df) -> None:
    dfi = _interval_df(df)
    sns.boxenplot(
        x="ScaleType", y="Int", data=dfi, ax=ax,
        showfliers=False, palette=_COL_ST, order=list(_COL_ST.keys()),
    )
    ax.set_ylabel(r"Step Interval, $I_S$ (semitones)")
    ax.set_xlabel("")


def _fig3_b(ax, df) -> None:
    dfi = _interval_df(df)
    dfi = dfi.loc[dfi["Region"].isin(_REGION_FULL)]
    label = {r: full.replace(" ", "\n") for r, full in _REGION_FULL.items()}
    dfi = dfi.assign(RegionLabel=dfi["Region"].map(label))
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
    ax.set_ylim(0, 5)
    ax.set_ylabel(r"Step Interval, $I_S$ (semitones)")
    ax.set_xlabel("")


def _fig3_cd_minmax(ax, axis: str, step_stats, null_step) -> None:
    """Panel C (min) or D (max).  Null + Empirical + Bootstrap (Vocal).

    TODO Stage 5: add a 4th line for the H_HP step minmax under the
    generative model at the best β for that model.
    """
    n_ints = step_stats["n_ints"]
    st_idx = list(step_stats["scale_types"]).index("Vocal")
    sr_idx = list(null_step["scale_ranges"]).index(_FIG3_SCALE_RANGE_C)

    if axis == "min":
        Y1 = step_stats["mean_min_step"][:, st_idx]
        Y2 = null_step["min_step"][:, st_idx, sr_idx]
        N = n_ints + 1
        Y3 = _FIG3_SCALE_RANGE_C / (N * (N - 1))
        ylabel = "Mean Minimum Step,\n" + r"$\langle \min \{S\} \rangle$ (semitones)"
        ymax = 4.0
    else:
        Y1 = step_stats["mean_max_step"][:, st_idx]
        Y2 = null_step["max_step"][:, st_idx, sr_idx]
        Y3 = _load_expected_max()[:len(n_ints)] * _FIG3_SCALE_RANGE_C
        ylabel = "Mean Maximum Step,\n" + r"$\langle \max \{S\} \rangle$ (semitones)"
        ymax = 9.0

    col = ["grey", "k", sns.color_palette()[0]]
    pat = ["-o", "-s", ":^"]
    lbls = ["Null", "Empirical", "Melody"]
    for j, Y in enumerate([Y3, Y1, Y2]):
        ax.plot(
            n_ints, Y / 100.0, pat[j], ms=10, fillstyle="none",
            label=lbls[j], c=col[j],
        )
    if axis == "max":
        ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.12),
                  frameon=False, ncol=2)
    ax.set_xlabel(r"Number of step intervals, $N_I$")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, ymax)


def _fig3_e(ax, step_kde) -> None:
    """Empirical Vocal step KDE + IS·MC fits (CDF form)."""
    X = step_kde["x"].astype(float)
    Y0 = step_kde["Vocal"]
    ax.plot(X / 100.0, Y0, "-k")

    col = np.array(sns.color_palette("Paired"))[[1, 0, 0]]

    res = minimize(
        _fig3_fit_obj, x0=[50, 20, 100], args=(X, Y0),
        bounds=[(10, 200), (1, 100), (1, 500)],
    )
    Y_unc = _fig3_interval_probability(X, *res.x)
    info(
        f"fig3 panel E (unconstrained fit of the IS·MC interval density): "
        f"σ={res.x[0]:.2f} cents, L={res.x[1]:.2f} (interval-set exponent), "
        f"I0={res.x[2]:.2f} cents (Melody decay length)"
    )
    ax.plot(X / 100.0, Y_unc, ":", c=col[0])

    Y_anchor = []
    for c in (_C0, _C_LO, _C_HI):
        r = minimize(
            _fig3_fit_obj, x0=[100, 30], args=(X, Y0, c),
            bounds=[(10, 200), (1, 100)],
        )
        Y_anchor.append(_fig3_interval_probability(X, *r.x, c))
        info(
            f"fig3 panel E (fit with Melody decay length I0 fixed to "
            f"{c} cents): σ={r.x[0]:.2f} cents, L={r.x[1]:.2f}"
        )
    Y_lo = np.min(Y_anchor[1:], axis=0)
    Y_hi = np.max(Y_anchor[1:], axis=0)
    ax.plot(X / 100.0, Y_anchor[0], color=col[0])
    ax.fill_between(X / 100.0, Y_lo, Y_hi, color=col[1])

    # TODO Stage 5: overlay H_HP_3_1 step KDE at β index 50.

    ax.set_xlim(0, 10)
    ax.set_xlabel(r"Step Interval, $I_S$ (semitones)")
    ax.set_ylabel("Density")

    handles = [
        Line2D([], [], ls="-", c="k"),
        Line2D([], [], ls=":", c=col[0]),
        Line2D([], [], ls="-", c=col[0]),
    ]
    labels = ["Empirical", "Melody — unconstrained", "Melody — constrained"]
    ax.legend(handles, labels, loc="upper center",
              bbox_to_anchor=(0.80, 1.0), frameon=False, ncol=1)


def _fig3_f(ax, melodic_coef: np.ndarray) -> None:
    """First folk corpus (Jamaica) + exponential fit."""
    dbm = _load_melodic_database()
    int_prob = _load_melodic_int_prob()

    folk_mask = (dbm["ctype"] == "Folk").to_numpy()
    if not folk_mask.any():
        raise RuntimeError("no folk corpora found in melodic_database_summary.csv")

    int_prob_folk = int_prob[folk_mask]
    coef_folk = melodic_coef[folk_mask]

    X = np.arange(0, 15)
    p = int_prob_folk[0]
    ax.plot(X, p / np.nansum(p), "o", color="grey")

    c0 = float(coef_folk[0])
    Y = np.exp(-X / c0)
    ax.plot(X, Y / Y.sum(), "-k", label=r"$P_{\mathrm{MC}} \propto e^{-I/I_{0}}$")

    ax.set_yscale("log")
    ax.set_xlabel(r"$I$ (semitones)")
    ax.set_ylabel("Probability")
    ax.legend(
        loc="upper right", bbox_to_anchor=(1.00, 1.00), frameon=False,
        handlelength=0.5, handletextpad=0.4, fontsize=8,
    )


def _fig3_g(ax, melodic_coef: np.ndarray) -> None:
    """Histogram of fitted c-coefficients across folk corpora."""
    dbm = _load_melodic_database()
    folk_mask = (dbm["ctype"] == "Folk").to_numpy()
    sns.histplot(x=melodic_coef[folk_mask], color="grey", ax=ax)
    ax.set_xlabel(r"$I_{0}$ (semitones)")


def _fig3_h(ax) -> None:
    """Bare IS factor:  norm.cdf(I/2, 0, σ)^L  for σ=31, L=14."""
    X = np.arange(0, 255, 5)
    ax.plot(X / 100.0, norm.cdf(X / 2.0, 0.0, _FIG3_IS_SIGMA) ** _FIG3_IS_L)
    ax.set_xlabel(r"$I$ (semitones)")
    ax.set_ylabel(r"$P_{\mathrm{IS}}(I)$")


def make_fig3(out_path: Path | None = None, redo: bool = False) -> Path:
    """Render fig3 (panels A–H) and return the output path."""
    if out_path is None:
        out_path = Path(PATH_CACHE) / "figs" / "fig3.pdf"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with stage("figs.fig3"):
        df = load_all_scales()
        step_stats = build_step_stats(redo=redo)
        null_step = build_null_step(redo=redo)
        step_kde = build_step_kde(redo=redo)
        melodic_coef = build_melodic_coef(redo=redo)

        fig = plt.figure(figsize=(12, 10))
        gs = GridSpec(6, 6, height_ratios=[1, 1, 1.3, 1.3, 1.3, 1.3])
        ax = (
            [fig.add_subplot(gs[:2, :2]), fig.add_subplot(gs[:2, 2:])]
            + [fig.add_subplot(gs[2:4, :3]), fig.add_subplot(gs[2:4, 3:])]
            + [
                fig.add_subplot(gs[4:6, :4]),
                fig.add_subplot(gs[4, 4]),
                fig.add_subplot(gs[4, 5]),
                fig.add_subplot(gs[5, 4:]),
            ]
        )
        fig.subplots_adjust(wspace=0.8, hspace=1.00)

        _fig3_a(ax[0], df)
        _fig3_b(ax[1], df)
        _fig3_cd_minmax(ax[2], "min", step_stats, null_step)
        _fig3_cd_minmax(ax[3], "max", step_stats, null_step)
        _fig3_e(ax[4], step_kde)
        _fig3_f(ax[5], melodic_coef)
        _fig3_g(ax[6], melodic_coef)
        _fig3_h(ax[7])

        fs = 12
        offsets = [
            (-0.15, 1.08), (-0.06, 1.08),
            (-0.08, 0.98), (-0.08, 0.98),
            (-0.10, 1.03), (-0.20, 1.03), (-0.20, 1.03), (-0.15, 1.03),
        ]
        for i, (a, letter) in enumerate(zip(ax, "ABCDEFGH")):
            a.spines["top"].set_visible(False)
            a.spines["right"].set_visible(False)
            a.text(*offsets[i], letter, transform=a.transAxes, fontsize=fs)

        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        info(f"figure rendered and saved to {out_path}")
    return out_path


# ===========================================================================
# fig4 — interval probability, LLR, scale-degree KDE, regional heatmap
# ===========================================================================
#
# Port of `ModellingScaleEvolution/Src/paper_figs.py::fig4`.  Panel A is
# implemented; B/C/D are placeholders until the upstream pieces land:
#
#   B (LLR bar + boxen) — needs a per-scale log_LR cache at the best
#       (β, params); aggregate.py only stores the weighted mean today.
#   C (scale-degree KDE) — needs Stage 5 (`genpop`).
#   D (LLR-per-region heatmap) — needs `best_model.best_for_model` to
#       accept a regional weight filter.

# fig4a knobs — match the legacy defaults.
_FIG4A_BW = 20            # cents per bin
_FIG4A_XMAX = 1780        # cents
_FIG4A_AI = 1             # 1 == 'AllInts' (ysamp index)
_FIG4A_I2 = 4             # nsamp index → NSAMP_GRID[4] == 25
_FIG4A_MODE = "resample"
_FIG4A_YLIM = {"Vocal": 0.055, "Instrumental": 0.048, "Theory": 0.16}
_FIG4A_XMAX_TICK = {"Vocal": 18, "Instrumental": 18, "Theory": 13}
_FIG4A_OFFSET = {"Vocal": 0.0050, "Instrumental": 0.0030, "Theory": 0.0100}


def _melody_int_prob(st: str, i1: int = _FIG4A_AI, i2: int = _FIG4A_I2,
                     mode: str = _FIG4A_MODE) -> Tuple[np.ndarray, np.ndarray]:
    """Per-bin Melody-model mean probability + 95 % CI (over bootstrap reps)."""
    data = build_int_prob_lognorm(st=st, mode=mode)[i1, i2, :]
    count = data[:, 0]            # (nrep, n_bins)
    N = data[:, 1]                # (nrep, n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        prob = count / N
    mean = np.nanmean(prob, axis=0)
    ci = np.nanquantile(prob, [0.025, 0.975], axis=0)
    return mean, ci


def _fig4_a(axes: Iterable, df) -> None:
    """Per-ScaleType interval-probability histogram with significance stars.

    Reads two figdata caches per ScaleType — the unperturbed `''` mode and
    the `resample` mode — and computes the binomial p-value of every
    histogram bin against the resampled null (mirrors
    `interval_stats.get_significant_intervals`).
    """
    bw = _FIG4A_BW
    bins = np.arange(10, _FIG4A_XMAX + bw, bw)
    X = (bins[:-1] + bw // 2) / 100.0          # cents → semitones

    # significance: shape (n_st, 2, n_bins) — [prob, is_less].
    sig = get_significant_intervals_st(
        i1=_FIG4A_AI, i2=_FIG4A_I2, mode=_FIG4A_MODE,
    )
    prob = sig[:, 0]
    is_less = sig[:, 1].astype(bool)

    for i, (ax, st) in enumerate(zip(axes, _SCALE_TYPES)):
        ylim = _FIG4A_YLIM[st]
        xmax_tick = _FIG4A_XMAX_TICK[st]
        offset = _FIG4A_OFFSET[st]

        for x in range(1, xmax_tick):
            ax.plot([x, x], [0, ylim], ":k", alpha=0.3)

        count = build_int_prob_lognorm(st=st, mode="")[_FIG4A_AI, _FIG4A_I2, :, 0]
        hist = count.mean(axis=0)
        hist = hist / hist.sum()
        if st == "Theory":
            mask = X < 12
        else:
            mask = np.ones(X.size, bool)
        ax.bar(
            X[mask], hist[mask], bw / 100.0, ec="k",
            alpha=0.7, color=_COL_ST[st], lw=0.3,
        )

        for j, is_sig in enumerate([prob[i] < 0.05, prob[i] < 0.005]):
            for idx_sub, fill in zip(
                (~is_less[i], is_less[i]), ("full", "none"),
            ):
                sel = is_sig & idx_sub & mask
                ax.plot(
                    X[sel], hist[sel] + offset * (j + 1),
                    "*k", fillstyle=fill, mew=0.3, ms=5,
                )

        mel_prob, mel_ci = _melody_int_prob(st)
        ax.plot(X, mel_prob, "-", color="grey", label="Melody model")
        ax.fill_between(X, *mel_ci, color="grey", alpha=0.4,
                        label=r"Melody model 95\% CI")

        ax.set_xlim(0, 17.3)
        ax.set_title(st, loc="left", fontsize=12)
        ax.set_xlabel(r"Scale Interval, $I_A$ (semitones)")
        ax.set_ylabel("Density")
        ax.set_ylim(0, ylim)
        ax.set_xticks(range(0, xmax_tick, 2))
        ax.set_yticks([])

    # Legend (drawn separately by _fig4_a_legend on the Theory panel).


def _fig4_a_legend(ax) -> None:
    """Compact star + Melody legend, drawn on the Theory panel after _fig4_a."""
    xi = [13, 13.2, 13.5]
    xi_list = [xi[:1], xi[:2], xi[:1], xi[:2]]
    fill = ["full"] * 2 + ["none"] * 2
    txt = [f"p $<$ {a} ({b})" for b in ("common", "rare") for a in (0.05, 0.005)]
    for i in range(4):
        yi = 0.14 - 0.02 * i
        ax.plot(xi_list[i], [yi] * len(xi_list[i]), "*k",
                fillstyle=fill[i], mew=0.3, ms=5)
        ax.text(xi[2], yi - 0.005, txt[i])
    ax.legend(bbox_to_anchor=(0.75, 0.10), frameon=False, handletextpad=0.5)


def _todo_panel(ax, msg: str) -> None:
    """Render a placeholder for not-yet-ported panels."""
    ax.text(
        0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes,
        fontsize=10, color="firebrick",
    )
    ax.set_xticks([])
    ax.set_yticks([])


# --- fig4 panel C — scale-degree distributions at N_I = 7 -----------------
#
# Three lines per ScaleType:
#   * Empirical  (black) — region-weighted scale-degree KDE at n_ints=7.
#   * Melody     (blue)  — KDE of populations sampled at β=0 (composite
#                          collapses to pure P_E sampling).
#   * Harmony+   (orange) — KDE at the argmin-JSD β for the HP variant
#                           matching this ScaleType.
#
# Reads:
#   * `Cache/figdata/empirical_scale_degree_kde.pkl`
#       built by `figdata.build_scale_degree_kde`; nmax=20, bw=0.05.
#   * `Cache/genpop_save/...{β}__...{hyp}.npy`
#       populations saved by `genpop.save_optimal_populations`; one
#       argmin-β cell + one β=0 cell per (cost × hypothesis × ScaleType).
#
# Routing per legacy `paper_figs.fig4c` (`MinimalFigs/Src/paper_figs.py:1129`):
#   Vocal         → H_HP with (n_partials=3,  rho=1) under MH_default
#   Instrumental  → H_HP with (n_partials=3,  rho=1) under MH_default
#   Theory        → H_HP with (n_partials=39, rho=1) under MH_octave

_FIG4C_HP_PARAMS = {
    "Vocal":        {"n_partials": 3,  "rho": 1},
    "Instrumental": {"n_partials": 3,  "rho": 1},
    "Theory":       {"n_partials": 39, "rho": 1},
}
_FIG4C_HYP = {
    "Vocal":        "MH_default",
    "Instrumental": "MH_default",
    "Theory":       "MH_octave",
}
_FIG4C_COST = "H_HP"
_FIG4C_N_INTS = 7
_FIG4C_XMAX_SEM = {"Vocal": 15, "Instrumental": 15, "Theory": 13}


def _fig4_c_load_population_kde(
    cost_name: str, params: dict, beta: float, n_ints: int,
    hyp_name: str, X_eval: np.ndarray,
) -> np.ndarray:
    """Load a genpop_save population and KDE-evaluate at `X_eval`.

    Bandwidth 0.05 matches legacy `generate_scales.evaluate_one`.
    """
    from cache import cache_path
    from genpop import _genpop_save_filename                  # internal helper
    from config import build_model, load_costs, load_hypotheses
    from scipy.stats import gaussian_kde

    costs = load_costs(include_disabled=True)
    hyps = load_hypotheses(include_disabled=True)
    model = build_model(costs[cost_name], hyps[hyp_name])

    key = _genpop_save_filename(model, params, beta, n_ints, hyp_name)
    path = cache_path("genpop_save", key, ext="npy")
    if not path.exists():
        raise FileNotFoundError(
            f"missing genpop_save cache: {path}\n"
            f"run: python pipeline.py genpop_save --n-ints {n_ints} "
            f"(default mode picks argmin-β automatically) "
            f"or `--cost {cost_name} --hypothesis {hyp_name} "
            f"--params '{','.join(f'{k}={v}' for k, v in params.items())}' "
            f"--beta {beta}` for one explicit cell"
        )
    ints = np.load(path).astype(float)
    scales = np.cumsum(ints, axis=1).ravel()
    return gaussian_kde(scales, bw_method=0.05)(X_eval)


def _fig4_c_pick_argmin_beta(
    cost_name: str, hyp_name: str, n_ints: int,
    params: dict, scale_type: str,
) -> tuple[float, float]:
    """Read `Cache/genpop_jsd/` and return (β_argmin, jsd_at_argmin) for
    the given (cost, hyp, params, ScaleType).  ScaleType selects the
    column index into the JSD array's last axis."""
    from cache import cache_path
    from config import build_model, load_costs, load_defaults, load_hypotheses
    from genpop import _MATCHING_SCALE_TYPES, _param_idx_tuple

    costs = load_costs(include_disabled=True)
    hyps = load_hypotheses(include_disabled=True)
    model = build_model(costs[cost_name], hyps[hyp_name])
    matching = _MATCHING_SCALE_TYPES[hyp_name]
    if scale_type not in matching:
        raise KeyError(
            f"ScaleType {scale_type!r} not matched by hypothesis "
            f"{hyp_name!r}; matching = {matching}"
        )
    st_idx = matching.index(scale_type)
    pidx = _param_idx_tuple(model, params)

    # Cache key matches the new `genpop/population_experiments.sweep_jsd`
    # naming: `{cost}__{params_str}__{hyp}__n{N}.npy`.
    params_str = "_".join(f"{k}={params[k]}" for k in model.param_names)
    path = cache_path(
        "genpop_jsd",
        f"{cost_name}__{params_str}__{hyp_name}__n{n_ints}",
        ext="npy",
    )
    if not path.exists():
        raise FileNotFoundError(
            f"missing genpop_jsd cache: {path}\n"
            f"run: python pipeline.py genpop_jsd --only {cost_name} "
            f"--n-ints {n_ints}"
        )
    jsd_arr = np.load(path)                                  # (*param_shape, nβ, n_st)
    col = jsd_arr[(*pidx, slice(None), st_idx)]
    if not np.isfinite(col).any():
        raise ValueError(
            f"all JSD values NaN for {cost_name} × {hyp_name} "
            f"params={params} ScaleType={scale_type}"
        )
    bi = int(np.nanargmin(col))
    beta = float(load_defaults().beta_grid()[bi])
    return beta, float(col[bi])


def _fig4_c(axes) -> None:
    """Three-line scale-degree KDE comparison at N_I=7 (Empirical, Melody,
    Harmony+Melody) per ScaleType.

    Reads from `Cache/figdata/empirical_scale_degree_kde.pkl` (built by
    `build_scale_degree_kde`) and `Cache/genpop_save/...` (built by
    `pipeline.py genpop_save --n-ints 7`).  Missing caches raise
    FileNotFoundError; the caller falls back to a _todo_panel."""
    emp_cache = build_scale_degree_kde(redo=False)
    palette = sns.color_palette()
    col_mel = palette[0]
    col_har = palette[1]

    for i, (ax, st) in enumerate(zip(axes, _SCALE_TYPES)):
        key = (st, _FIG4C_N_INTS)
        if key not in emp_cache:
            raise FileNotFoundError(
                f"empirical scale-degree KDE missing for {key}; "
                f"run `pipeline.py figdata --only scale_degree_kde`"
            )
        X_cents, Y_emp = emp_cache[key]
        X_sem = X_cents.astype(float) / 100.0

        params = _FIG4C_HP_PARAMS[st]
        hyp_name = _FIG4C_HYP[st]

        beta_har, jsd_har = _fig4_c_pick_argmin_beta(
            _FIG4C_COST, hyp_name, _FIG4C_N_INTS, params, st,
        )
        Y_har = _fig4_c_load_population_kde(
            _FIG4C_COST, params, beta_har, _FIG4C_N_INTS, hyp_name, X_cents,
        )
        Y_mel = _fig4_c_load_population_kde(
            _FIG4C_COST, params, 0.0, _FIG4C_N_INTS, hyp_name, X_cents,
        )

        info(
            f"[fig4c] {st}: params={params} hyp={hyp_name} "
            f"argmin β={beta_har:.3g} jsd={jsd_har:.4f}"
        )

        ax.plot(X_sem, Y_emp, "-k", lw=1.5, label="Empirical")
        ax.plot(X_sem, Y_mel, "-", color=col_mel, lw=1.5, label="Melody")
        ax.plot(X_sem, Y_har, "-", color=col_har, lw=1.5, label="Harmony + Melody")

        # Integer-semitone gridlines, capped per ScaleType (Theory cuts at 13).
        xmax = _FIG4C_XMAX_SEM[st]
        ylim = ax.get_ylim()
        for x in range(1, xmax):
            ax.plot([x, x], ylim, ":", color="grey", alpha=0.5, lw=0.8)
        ax.set_ylim(ylim)

        ax.set_xlim(0, 16)
        ax.set_xlabel("Scale Degree (semitones)")
        ax.set_ylabel("Density")
        ax.set_yticks([])
        ax.set_title(st, loc="left", fontsize=10)

    axes[0].legend(
        loc="upper center", bbox_to_anchor=(0.5, 1.30),
        ncol=3, frameon=False, handlelength=1.5,
        columnspacing=1.0, handletextpad=0.4,
    )


# --- fig4 panel B — LLR bar + per-scale boxen ------------------------------

_FIG4B_DEFAULT_COST = "H_HP"


def _per_scale_results(cost_name: str, z_policy: str = "default") -> dict:
    """Read the m_vs_mh pickle written by
    ``pipeline.py compare --comparison m_vs_mh``.

    No lazy compute — figs depend on caches produced by the pipeline.
    """
    from cache import cache_path  # noqa: E402
    import pickle  # noqa: E402

    key = f"{cost_name}__m_vs_mh__{z_policy}"
    path = cache_path("compare", key, ext="pkl")
    if not path.exists():
        raise FileNotFoundError(
            f"missing compare cache: {path}\n"
            f"run: python pipeline.py compare --comparison m_vs_mh --only {cost_name}"
        )
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _fig4_b(axes, cost_name: str) -> None:
    """LLR bar (`axes[0]`) + per-scale boxenplot (`axes[1]`).

    Reads `Cache/compare/{cost_name}__m_vs_mh__default.pkl` produced by
    `pipeline.py compare --comparison m_vs_mh`.  Raises if the pickle
    is missing.
    """
    result = _per_scale_results(cost_name)
    log_lr_grid = np.asarray(result["log_lr_per_scale"])  # (n_emp, n_β, *p)
    by_st = result["by_scale_type"]

    # Regional weights come from the data, not the pickle (the new
    # compare schema doesn't duplicate them — see
    # SCHEMA_CHANGES_FOR_FIGURES.md).
    from weights import regional_weights as _regional_weights
    df = load_all_scales()

    rows = []
    weighted_mean: dict[str, float] = {}
    null_2sigma: dict[str, float] = {}
    for st in _SCALE_TYPES:
        st_block = by_st.get(st)
        if st_block is None:
            continue
        best = st_block["best"]
        if best["n_used"] == 0 or not np.isfinite(best["log_lr"]):
            continue
        # Slice the per-scale LR at this ScaleType's best (β, params).
        idx = (slice(None), best["beta_idx"]) + tuple(best["param_idx"])
        log_lr = np.asarray(log_lr_grid[idx])
        weight = _regional_weights(df, st, nmax=20)
        keep = (weight > 0) & np.isfinite(log_lr)
        if not keep.any():
            continue
        x = log_lr[keep]
        w = weight[keep]
        weighted_mean[st] = float(np.average(x, weights=w))
        null_2sigma[st] = float(2.0 / np.sqrt(w.sum()))
        for v in x:
            rows.append({"ScaleType": st, "logprob": float(v)})

    dfr = pd.DataFrame(rows)

    # Left axis — bar chart with significance stars.
    ax_bar = axes[0]
    width = 0.25
    X = np.array([0.0])
    for i, st in enumerate(_SCALE_TYPES):
        if st not in weighted_mean:
            continue
        Y = np.array([weighted_mean[st]])
        sigma = null_2sigma[st]
        xoff = (i - 1) * width
        ax_bar.bar(
            X + xoff, Y, width, color=_COL_ST[st],
            alpha=0.7, ec="k", lw=0.5,
        )
        # 2σ / 3σ markers — legacy uses (1×, 1.5×) of the 2/√N proxy.
        bump = 0.5 if st == "Theory" else 0.2
        if (Y > sigma).any():
            ax_bar.plot(X[Y > sigma] + xoff, Y[Y > sigma] + bump, "*k")
        if (Y > 1.5 * sigma).any():
            ax_bar.plot(
                X[Y > 1.5 * sigma] + xoff, Y[Y > 1.5 * sigma] + 2 * bump, "*k",
            )

    ax_bar.set_xticks(X)
    ax_bar.set_xticklabels([_short_cost_label(cost_name)])
    ax_bar.set_ylabel("Log-likelihood ratio per scale")
    ax_bar.axhline(0, ls=":", c="k", lw=0.6)

    # Right axis — per-scale boxen.
    ax_box = axes[1]
    if dfr.empty:
        _todo_panel(ax_box, "no per-scale data")
        return
    dfr["model"] = _short_cost_label(cost_name)
    sns.boxenplot(
        x="model", y="logprob", hue="ScaleType",
        data=dfr, showfliers=False, ax=ax_box, palette=_COL_ST,
        hue_order=list(_SCALE_TYPES),
    )
    ax_box.axhline(0, ls=":", c="k", lw=0.6)
    ax_box.set_xlabel("")
    ax_box.set_ylabel(r"Log-likelihood ratio")
    ax_box.legend(frameon=False, ncol=3, bbox_to_anchor=(1.0, 1.15))


# --- fig4 panel D — per-region significance heatmap ------------------------
#
# For each (ScaleType, Region) we compute the weighted-mean log-LR over the
# scales in that cell at the best (β, params) for that cell, expressed as
# a multiple of the 2σ null floor 2 / √(weight_sum).  Cells with fewer
# than `_FIG4D_MIN_WSUM` scales are drawn as "too few data" (white with
# hatching).  Significance bands match `MinimalFigs/Src/paper_figs.py
# ::fig4d / map_sig_col`.

# Sum-of-weights threshold below which a (ScaleType, Region) cell is shown
# as "too few data" rather than scored.
_FIG4D_MIN_WSUM = 10.0

# Significance score bands (sig = best_log_lr / null_2sigma) and the
# colours that fill them in the heatmap.  Order matches the legend below.
_FIG4D_BANDS: Tuple[Tuple[float, float, str, str], ...] = (
    # (lo, hi, colour, legend label)
    (-np.inf, 1.0,    "#cccccc", r"$p > 0.05$"),
    (1.0,     1.5,    "#fcbba1", r"$p < 0.05$"),
    (1.5,     3.0,    "#fb6a4a", r"$p < 0.005$"),
    (3.0,     np.inf, "#a50f15", r"$p < 10^{-8}$"),
)
_FIG4D_NAN_COLOUR = "white"
_FIG4D_NAN_LABEL = "Too few data"


def _per_region_sig(cost_name: str, z_policy: str = "default") -> Tuple[np.ndarray, list[str]]:
    """Build the (n_scale_types × n_regions) array of significance scores.

    Returns `(sig, region_keys)` where:
      * `sig[i, j] = best_log_lr / (2/√weight_sum)` for ScaleType i and
        Region j.  NaN where the (ScaleType, Region) had too few scales.
      * `region_keys` is the column order (short codes, matching
        `_REGION_FULL` keys).

    Reads the m_vs_mh pickle at
    ``Cache/compare/<cost>__m_vs_mh__<z_policy>.pkl``. For each
    ``(ScaleType, Region)`` cell, we re-aggregate ``log_lr_per_scale``
    with a region-mask weight (instead of the ScaleType-level regional
    weight used by `compare._aggregate.aggregate_by_scale_type`), take
    the max over the ``(β, params)`` grid, and divide by the cell's
    2σ null floor.
    """
    from weights import _EXCLUDED_SCALE_IDS

    result = _per_scale_results(cost_name, z_policy=z_policy)
    log_lr = np.asarray(result["log_lr_per_scale"])  # (n_emp, n_β, *p)

    # `bundle["in_range"]` equivalent: a scale's LR slice is finite
    # across the whole (β, params) grid. Out-of-scope rows are NaN by
    # construction in per_scale_evidence.
    per_scale_finite = np.isfinite(log_lr).all(
        axis=tuple(range(1, log_lr.ndim))
    )

    df = load_all_scales()
    region_keys = list(_REGION_FULL.keys())
    excluded = df["ScaleID"].isin(_EXCLUDED_SCALE_IDS).to_numpy()
    sig = np.full((len(_SCALE_TYPES), len(region_keys)), np.nan, dtype=float)

    for i, st in enumerate(_SCALE_TYPES):
        in_st = (df["ScaleType"] == st).to_numpy()
        for j, reg in enumerate(region_keys):
            mask = in_st & (df["Region"] == reg).to_numpy() & ~excluded
            effective_w = (mask.astype(float)) * per_scale_finite
            w_sum = float(effective_w.sum())
            if w_sum < _FIG4D_MIN_WSUM:
                continue
            w_norm = effective_w / w_sum
            # Broadcast weight over (β, *param) axes and average over scales.
            w_b = w_norm.reshape((-1,) + (1,) * (log_lr.ndim - 1))
            mean_lr = np.nansum(w_b * log_lr, axis=0)
            if np.all(np.isnan(mean_lr)):
                continue
            best_lr_per_scale = float(np.nanmax(mean_lr))
            null_2sigma = 2.0 / np.sqrt(w_sum)
            sig[i, j] = best_lr_per_scale / null_2sigma
    return sig, region_keys


def _fig4_d_palette_image(sig: np.ndarray) -> np.ndarray:
    """Convert the (n_st × n_reg) significance score array into RGB image."""
    from matplotlib.colors import to_rgb
    img = np.zeros(sig.shape + (3,), dtype=float)
    img[:] = to_rgb(_FIG4D_NAN_COLOUR)
    for lo, hi, colour, _ in _FIG4D_BANDS:
        in_band = (sig >= lo) & (sig < hi)
        img[in_band] = to_rgb(colour)
    return img


def _fig4_d(ax, cost_name: str) -> None:
    """Per-region significance heatmap for one cost (defaults to H_HP)."""
    from matplotlib.patches import Patch, Rectangle

    sig, region_keys = _per_region_sig(cost_name)
    img = _fig4_d_palette_image(sig)

    ax.imshow(img, aspect="auto", interpolation="nearest", alpha=0.9)
    ax.set_yticks(range(len(_SCALE_TYPES)))
    ax.set_yticklabels(list(_SCALE_TYPES))
    ax.set_xticks(range(len(region_keys)))
    ax.set_xticklabels(
        [_REGION_FULL[r].replace(" ", "\n") for r in region_keys],
        rotation=90,
    )
    ax.set_title(_short_cost_label(cost_name), loc="left", fontsize=10)

    # Hatch the "too few data" cells so they're distinguishable from a
    # printed white square that happens to fall on a "p > 0.05" cell.
    nan_rows, nan_cols = np.where(np.isnan(sig))
    for r, c in zip(nan_rows, nan_cols):
        ax.add_patch(Rectangle(
            (c - 0.5, r - 0.5), 1, 1,
            hatch="//", fill=False, linewidth=0, snap=False,
        ))

    handles = [
        Patch(facecolor=_FIG4D_NAN_COLOUR, edgecolor="k", hatch="//"),
    ] + [
        Patch(facecolor=c) for (_, _, c, _) in _FIG4D_BANDS
    ]
    labels = [_FIG4D_NAN_LABEL] + [lbl for (_, _, _, lbl) in _FIG4D_BANDS]
    ax.legend(
        handles, labels,
        loc="upper left", bbox_to_anchor=(0.0, 1.30),
        frameon=False, ncol=3, handlelength=0.9,
        columnspacing=1.0, fontsize=8,
    )


def _short_cost_label(cost_name: str) -> str:
    """Pretty-print a cost name for axis labels (e.g. `Harmony + Melody`)."""
    if cost_name.startswith("H_"):
        return "Harmony +\nMelody"
    if cost_name.startswith("I_"):
        return "Interference +\nMelody"
    if cost_name.startswith("C_"):
        return "Complexity +\nMelody"
    return cost_name


def make_fig4(out_path: Path | None = None, redo: bool = False,
              cost: str = _FIG4B_DEFAULT_COST) -> Path:
    """Render fig4 (panels A–D, with B/C/D currently stubbed) and return the path."""
    if out_path is None:
        out_path = Path(PATH_CACHE) / "figs" / "fig4.pdf"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with stage("figs.fig4"):
        df = load_all_scales()

        # Trigger figdata caches up-front so the panel functions can
        # assume the .npy files exist.  redo forwards to all of them.
        for st in _SCALE_TYPES:
            for mode in ("", _FIG4A_MODE):
                build_int_prob_lognorm(st=st, mode=mode, redo=redo)

        fig = plt.figure(figsize=(12, 12))
        gs = GridSpec(22, 13)
        # Left column (A): three stacked ScaleType axes.
        ax_a = [fig.add_subplot(gs[i:j, :6]) for i, j in [(0, 4), (5, 9), (10, 14)]]
        # Right column (C): three stacked ScaleType axes.
        ax_c = [fig.add_subplot(gs[i:j, 7:]) for i, j in [(0, 4), (5, 9), (10, 14)]]
        # Bottom-left pair (B).
        ax_b = [fig.add_subplot(gs[16:, i:j]) for i, j in [(0, 3), (3, 6)]]
        # Bottom-right (D).
        ax_d = [fig.add_subplot(gs[16:, 7:])]
        ax = ax_a + ax_c + ax_b + ax_d
        fig.subplots_adjust(wspace=2.0, hspace=4.0)

        _fig4_a(ax_a, df)
        _fig4_a_legend(ax_a[2])

        try:
            _fig4_c(ax_c)
        except FileNotFoundError as exc:
            info(
                f"fig4 panel C replaced with a placeholder — a required "
                f"cache file is missing.  ({exc})"
            )
            for a in ax_c:
                _todo_panel(a, "fig4c — run `pipeline.py figdata --only scale_degree_kde` then `genpop_jsd`+`genpop_save`")
        try:
            _fig4_b(ax_b, cost)
        except FileNotFoundError as exc:
            info(
                f"fig4 panel B replaced with a placeholder — the required "
                f"cache file is missing.  ({exc})"
            )
            for a in ax_b:
                _todo_panel(a, "fig4b — run `pipeline.py compare --comparison m_vs_mh`")
        try:
            _fig4_d(ax_d[0], cost)
        except FileNotFoundError as exc:
            info(
                f"fig4 panel D replaced with a placeholder — a required "
                f"cache file is missing.  ({exc})"
            )
            _todo_panel(ax_d[0], "fig4d — run `pipeline.py compare --comparison m_vs_mh`")

        fs = 12
        for a in ax:
            a.spines["top"].set_visible(False)
            a.spines["right"].set_visible(False)
        for i, b in zip((0, 3, 6, 8), "ACBD"):
            ax[i].text(-0.10, 1.07, b, transform=ax[i].transAxes, fontsize=fs)

        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        info(f"figure rendered and saved to {out_path}")
    return out_path

"""Supplement figures.

Companion to `paper_figs.py`.  Each SI figure is exposed as
`make_<name>(out_path=None, redo=False) -> Path`.  See
`figs/__init__.py::SI_FIGS` for the registry.

New SI figures should target the post-restructure cache schemas
directly — no legacy ``Cache/model_comparison/`` consumers. Use
``compare/<fitness>__m_vs_mh__<z_policy>.pkl`` (MH vs M_only),
``compare/<fitness>__m_vs_h__<m_source>__<z_policy>.pkl`` (H_only vs
M_only), or ``compare/<fitness>__m_vs_his__<m_source>__<z_policy>.pkl``
(H_IS vs M_only). See ``src/compare/SCHEMA_CHANGES_FOR_FIGURES.md`` for
the field names.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Patch, Rectangle

from config import PATH_CACHE
from data import load_perception_curves
from figdata.build_harmonic import build_harmonic_counts
from figdata.model_pmf import (
    kde_smooth, load_best_params_lenient,
)
from figs._common import (
    COL_ST, FITNESS_LABELS, FITNESSES, MODEL_LABELS, MODELS, OVERTONE_COLS,
    REGION_FULL, SCALE_TYPES, finish,
)
from log import stage
from scales import load_all_scales
from weights import _EXCLUDED_SCALE_IDS, regional_weights

# Every supplement figure cited in supplement.tex, and nothing else.  Figures
# the paper dropped now live in `old_modules/si_figs_uncited.py`; the four .tex
# tables that used to be generated here live in `si_tables.py`.
__all__ = ["make_melody_basin", "make_harmony_overtone_comparison",
           "make_si_model_grid", "make_si_harmonic_counts",
           "make_si_scale_size_region", "make_si_scale_size_type",
           "make_si_gini",
           "make_si_step_by_n", "make_si_step_inst_method",
           "make_si_delta_region", "make_si_delta_vs_nints",
           "make_si_param_sens_hp", "make_si_param_sens_w",
           "make_si_sigma_perceive",
           "make_si_hi_scoring_examples", "make_si_canonical_steps",
           "make_jsd_fit_curves",
           "make_jsd_curves_steps", "make_jsd_curves_intervals"]


# ---------------------------------------------------------------------------
# SI — Melody-fit objective basin (σ, L, I0)
# ---------------------------------------------------------------------------
#
# Loads the cached objective grid written by
# ``melody_inference.objective_grid`` and shows, for each parameter, the L1
# objective *profile*: at each value of the focal parameter the other two
# are re-optimised (here, minimised over the grid's other two axes). This
# is the brute-force equivalent of ``melody_inference.profile_l1_ci``. The
# profile is what reveals the broad basin — the σ/L/I0 parameters trade off,
# so the profile is much wider than a slice that holds the others fixed.
# Each subplot marks the optimum and shades the range within 10 % of the
# minimum objective; a faint dotted line shows the (much narrower) fixed-
# others slice for contrast.

# Pretty axis labels per parameter.
_BASIN_XLABEL = {
    "sigma": r"transmission error $\sigma$  (cents)",
    "L":     r"melodic horizon $L$  (notes)",
    "I0":    r"motor-fitness scale $I_0$  (cents)",
}
# Fraction-above-minimum that defines the shaded "near-optimal" band.
_BASIN_BAND = 0.10


def _nearest_index(grid: np.ndarray, value: float) -> int:
    """Index of the grid point closest to ``value``."""
    return int(np.argmin(np.abs(grid - value)))


def make_melody_basin(out_path: Path | None = None, redo: bool = False) -> Path:
    """Render the three objective-vs-parameter basin slices (SI panel).

    Reads the cached grid via ``melody_inference.load_objective_grid`` (it
    does NOT recompute — run ``objective_grid(redo=True)`` first if the
    cache is stale). ``redo`` is accepted for registry uniformity but
    ignored here.
    """
    from melody_inference import load_objective_grid

    g = load_objective_grid()
    obj = g["objective"]
    axes_grid = {"sigma": g["sigma_grid"], "L": g["L_grid"], "I0": g["I0_grid"]}
    opt = g["opt"]

    # Grid indices of the optimum along each axis (slices hold the other
    # two parameters fixed here).
    i_opt = {k: _nearest_index(axes_grid[k], opt[k]) for k in axes_grid}

    if out_path is None:
        out_path = Path(PATH_CACHE) / "figs" / "si_melody_basin.pdf"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Axis over which to minimise for the profile of each parameter, and
    # the fixed-index slice for the dotted contrast line.
    _PROFILE_AXES = {"sigma": (1, 2), "L": (0, 2), "I0": (0, 1)}

    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    order = ("sigma", "L", "I0")
    for ax, name in zip(axs, order):
        x = axes_grid[name]

        # Profile: minimise over the other two parameters at each value of
        # `name` (re-optimising them) — matches profile_l1_ci.
        profile = obj.min(axis=_PROFILE_AXES[name])
        # Slice: hold the other two at the optimum (much narrower).
        if name == "sigma":
            sl = obj[:, i_opt["L"], i_opt["I0"]]
        elif name == "L":
            sl = obj[i_opt["sigma"], :, i_opt["I0"]]
        else:
            sl = obj[i_opt["sigma"], i_opt["L"], :]

        ax.plot(x, profile, "-", color="0.2", lw=1.8, label="profile")
        ax.plot(x, sl, ":", color="0.55", lw=1.2, label="fixed-others slice")

        # Shade where the profile is within _BASIN_BAND of its minimum.
        near = profile <= profile.min() * (1.0 + _BASIN_BAND)
        x_near = x[near]
        ax.axvspan(x_near.min(), x_near.max(), color="#e8843c", alpha=0.20,
                   lw=0, label=f"within {_BASIN_BAND:.0%} of min")
        ax.axvline(opt[name], color="#e8843c", ls="--", lw=1.4)

        ax.set_xlabel(_BASIN_XLABEL[name])
        ax.set_ylabel("L1 objective" if name == "sigma" else "")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    axs[0].legend(loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_si_canonical_steps(out_path: Path | None = None, redo: bool = False) -> Path:
    """SI: empirical step-size distributions per subset x sampling strategy.

    Renders ``canonical_melody.explore_distributions`` (a 2x2 grid, one panel
    per candidate scale subset, with the four sampling strategies overlaid) --
    the comparison used to decide which subset+strategy defines the canonical
    Melody model. ``redo`` is accepted for registry uniformity; the figure is
    always drawn fresh from the cached scale table.
    """
    from canonical_melody import explore_distributions
    from scales import load_all_scales

    fig = explore_distributions(load_all_scales())

    if out_path is None:
        out_path = Path(PATH_CACHE) / "figs" / "si_canonical_steps.pdf"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# SI — Do extra overtones beyond the octave + fifth buy anything?
# ---------------------------------------------------------------------------
#
# The six Harmony/interference fitness functions differ mainly in how many
# overtones they take into account, from the octave-fifth model (H_GFO,
# only the first couple of harmonics) up to Gill-Purves (H_GP, a full
# harmonic series weighted equally) and the interference models.  If a
# bias toward just octaves and fifths already explains most of the
# predictive power, then the more elaborate models should land close to
# H_GFO on empirical (Vocal, Instrumental) scales, and pull ahead only on
# the mathematically designed Theory scales.
#
# This figure tests exactly that.  It reuses the ``summary_connected``
# idea from ``summary_fig.py`` (one panel per ScaleType; each fitness a
# connected line over the model groupings) but restricts the x-axis to
# the three Harmony-relevant groupings and adds a second row that
# expresses every model's LLR as a fraction of H_GFO's, so the
# octave-fifth reference sits at 1.0 and the gain from extra overtones is
# read off directly.

# Moved to figs._common.OVERTONE_COLS (shared with si_tables.py) so si_tables
# doesn't have to import this whole module for one constant.
_OVERTONE_COLS = OVERTONE_COLS
_OVERTONE_ST = ("Vocal", "Instrumental", "Theory")
_REFERENCE_FITNESS = "H_GFO"   # octave-fifth model; the 1.0 baseline

# Paper fitness names for the harmony overtone figure.
_OVERTONE_FITNESS_NAMES = {
    "H_GP": "Gill-Purves",
    "H_GFO": "Octave-Fifth",
    "H_HP": "Milne-Harrison-Pearce",
    "I_HK": "Hutchinson-Knopoff",
    "I_SE": "Sethares",
    "I_BE": "Berezovsky",
}


def _is_interference(fitness_name: str) -> bool:
    """True for interference fitness functions (I_HK, I_SE, I_BE).

    Interference and harmonicity fitnesses are distinguished by their yaml
    prefix: ``I_`` for interference, ``H_`` for harmonicity.
    """
    return fitness_name.startswith("I_")


def _lr_value(result: dict, scale_type: str, key: str) -> tuple:
    """Return (mean_lr, mean_lr_se) for one fitness/ScaleType/model cell.

    Missing cells come back as ``(nan, nan)``.  ``result`` is the dict
    returned by ``summary_for_fitness`` for a single fitness function.
    """
    blk = result.get("by_scale_type", {}).get(scale_type, {})
    entry = blk.get(key, {})
    v = entry.get("mean_lr", np.nan)
    se = entry.get("mean_lr_se", np.nan)
    v = float(v) if v is not None else np.nan
    se = float(se) if se is not None else np.nan
    return v, se


def _collect_hgfo_pairs(results: dict, fitness_names: list, h_only_idx: int) -> dict:
    """Paired LLR differences of every other model against H_GFO.

    For each ScaleType and each grouping (column), and for every fitness
    other than H_GFO, form ``d = LLR_other - LLR_H_GFO``.  Pairing is
    within a ``(ScaleType, grouping)`` cell so the large structural
    differences in LLR across groupings/ScaleTypes cancel and only the
    octave-fifth-vs-other contrast remains.  Interference models are
    skipped at the Harmonicity/Interference grouping (``h_only_idx``), as
    in the rescaled figure panel.  Returns ``{ScaleType: [d, ...]}`` with
    finite differences only.
    """
    pairs = {st: [] for st in _OVERTONE_ST}
    for st in _OVERTONE_ST:
        for j, (key, _lbl) in enumerate(_OVERTONE_COLS):
            ref = _lr_value(results[_REFERENCE_FITNESS], st, key)[0]
            if not np.isfinite(ref):
                continue
            for cn in fitness_names:
                if cn == _REFERENCE_FITNESS:
                    continue
                if j == h_only_idx and _is_interference(cn):
                    continue
                v = _lr_value(results[cn], st, key)[0]
                if np.isfinite(v):
                    pairs[st].append(v - ref)
    return pairs


def _print_hgfo_stats(results: dict, fitness_names: list, h_only_idx: int) -> None:
    """Print paired tests of every other model's LLR against H_GFO's.

    Reports, for all ScaleTypes combined and for each separately, the
    Wilcoxon signed-rank test and a sign test on the paired differences
    ``d = LLR_other - LLR_H_GFO`` (see ``_collect_hgfo_pairs``).  A
    positive median ``d`` means the richer-overtone models predict better
    than the octave-fifth model; a negative median means H_GFO is better.
    """
    from scipy import stats

    pairs = _collect_hgfo_pairs(results, fitness_names, h_only_idx)
    scopes = [("All scale types",
               [d for st in _OVERTONE_ST for d in pairs[st]])]
    scopes += [(st, pairs[st]) for st in _OVERTONE_ST]

    print("\n=== Paired test: other models vs H_GFO (octave-fifth) ===")
    print("d = LLR_other - LLR_H_GFO, paired within (ScaleType x grouping).")
    print("Interference models excluded at the Harmonicity/Interference grouping.")
    print("d>0 => richer-overtone model predicts better; d<0 => octave-fifth better.")
    print("Note: pairs are not fully independent (shared H_GFO anchor, "
          "correlated models), so p-values are descriptive.\n")
    print(f"  {'scope':<18}{'n':>4}{'median d':>11}{'mean d':>10}"
          f"{'n(d>0)':>8}{'Wilcoxon p':>13}{'sign p':>10}")

    for label, d_list in scopes:
        d = np.asarray(d_list, dtype=float)
        d = d[np.isfinite(d)]
        n = d.size
        if n == 0:
            print(f"  {label:<18}{n:>4}{'—':>11}")
            continue
        med = float(np.median(d))
        mean = float(d.mean())
        n_pos = int((d > 0).sum())
        n_nz = int((d != 0).sum())
        # Wilcoxon signed-rank (undefined if every difference is zero).
        try:
            w_p = float(stats.wilcoxon(d).pvalue) if n_nz > 0 else float("nan")
        except Exception:
            w_p = float("nan")
        # Sign test: binomial on the share of positive differences.
        try:
            s_p = (float(stats.binomtest(n_pos, n_nz, 0.5).pvalue)
                   if n_nz > 0 else float("nan"))
        except Exception:
            s_p = float("nan")
        print(f"  {label:<18}{n:>4}{med:>11.3f}{mean:>10.3f}"
              f"{n_pos:>8}{w_p:>13.4g}{s_p:>10.4g}")


def make_harmony_overtone_comparison(
    out_path: Path | None = None,
    redo: bool = False,
    fitness: str | None = None,
    m_only_source: str = "canonical",
    z_policy: str = "default",
) -> Path:
    """Render the octave-fifth-vs-richer-overtone SI comparison.

    Two rows of three panels (one panel per ScaleType):

    * **Top row** — raw region-weighted mean LLR vs the uniform null, for
      each fitness function, across the H_only / H_IS / MH_simplex groupings
      (with MC-error bars where available).
    * **Bottom row** — the same values divided by ``H_GFO`` (the
      octave-fifth model), so H_GFO is a flat line at 1.0 and any model
      rising above it shows the gain from richer overtone structure.

    The raw and rescaled numbers are also printed to stdout so they can be
    quoted in the text.

    Parameters
    ----------
    out_path : Path, optional
        Output PDF.  Defaults to
        ``Cache/figs/si_harmony_overtone_comparison.pdf``.
    redo : bool
        Forwarded to ``summary_for_fitness`` (recompute the summary aggregate).
    fitness : str, optional
        Comma-separated fitness names to include.  Defaults to every enabled
        fitness.  ``H_GFO`` must be among them (it is the rescaling reference).
    m_only_source, z_policy : str
        Forwarded to ``summary_for_fitness``.
    """
    # Imported here (not at module top) to keep import-time fitness low and
    # mirror the lazy-import style used elsewhere in this module.
    from config import load_fitnesses
    from compare.summary import summary_for_fitness

    # Resolve which fitness functions to plot.
    all_fitnesses = load_fitnesses(include_disabled=False)
    if fitness is not None:
        fitness_names = [c.strip() for c in fitness.split(",") if c.strip()]
        unknown = [c for c in fitness_names if c not in all_fitnesses]
        if unknown:
            raise KeyError(f"unknown fitness(s): {unknown}; available: {sorted(all_fitnesses)}")
    else:
        fitness_names = list(all_fitnesses)
    if _REFERENCE_FITNESS not in fitness_names:
        raise ValueError(
            f"reference fitness {_REFERENCE_FITNESS!r} must be included "
            f"(it defines the 1.0 baseline); got {fitness_names}"
        )

    # Load the per-fitness summary aggregates.
    results = {
        cn: summary_for_fitness(cn, m_only_source=m_only_source,
                             z_policy=z_policy, redo=redo)
        for cn in fitness_names
    }

    # Colour map: every fitness gets a tab10 colour except the reference,
    # which is drawn in black and slightly thicker so it stands out as
    # the baseline.
    palette = plt.get_cmap("tab10").colors
    non_ref = [c for c in fitness_names if c != _REFERENCE_FITNESS]
    colors = {c: palette[i % len(palette)] for i, c in enumerate(non_ref)}
    colors[_REFERENCE_FITNESS] = "black"

    # -------------------------------------------------------------------
    # Print the numbers (raw, then as a fraction of H_GFO).
    # -------------------------------------------------------------------
    n_cat = len(_OVERTONE_COLS)
    cat_labels = [lbl for _, lbl in _OVERTONE_COLS]
    # Index of the Harmonicity/Interference grouping (H_only); interference
    # models are dropped here in the rescaled view.
    h_only_idx = next(i for i, (k, _) in enumerate(_OVERTONE_COLS)
                      if k == "H_only_vs_uniform")
    cw = max(14, max(len(l) for l in cat_labels) + 2)   # column width
    print("\n=== Harmony overtone comparison: mean δ log P vs uniform ===")
    print(f"(reference for rescaling = {_REFERENCE_FITNESS}; "
          f"m_only_source={m_only_source!r}, z_policy={z_policy!r})")
    for st in _OVERTONE_ST:
        print(f"\n[{st}]")
        header = f"  {'fitness':<8}" + "".join(f"{lbl:>{cw}}" for lbl in cat_labels)
        print(header)
        # Reference values for this ScaleType (denominators).
        ref_vals = [_lr_value(results[_REFERENCE_FITNESS], st, k)[0]
                    for k, _ in _OVERTONE_COLS]
        for cn in fitness_names:
            raw = [_lr_value(results[cn], st, k)[0] for k, _ in _OVERTONE_COLS]
            raw_str = "".join(f"{v:>{cw}.3f}" for v in raw)
            print(f"  {cn:<8}" + raw_str)
        print(f"  {'-- ratio to ' + _REFERENCE_FITNESS + ' --':<8}")
        for cn in fitness_names:
            ratios = []
            for j, (k, _) in enumerate(_OVERTONE_COLS):
                v = _lr_value(results[cn], st, k)[0]
                d = ref_vals[j]
                # Drop interference models at the Harmonicity/Interference
                # grouping; ratio only meaningful when reference LLR > 0.
                if j == h_only_idx and _is_interference(cn):
                    ratios.append(np.nan)
                else:
                    ratios.append(v / d if (np.isfinite(d) and d > 0) else np.nan)
            ratio_str = "".join(f"{r:>{cw}.3f}" for r in ratios)
            print(f"  {cn:<8}" + ratio_str)

    # -------------------------------------------------------------------
    # Draw the figure: 2 rows (raw, rescaled) x 3 cols (ScaleType).
    # -------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharex=True)
    x_base = np.arange(n_cat, dtype=float)
    # Small per-fitness x-jitter so the connecting lines stay readable.
    jitter = (np.linspace(-0.18, 0.18, len(fitness_names))
              if len(fitness_names) > 1 else np.zeros(1))

    for col, st in enumerate(_OVERTONE_ST):
        ax_raw = axes[0][col]
        ax_rel = axes[1][col]

        ref_vals = [_lr_value(results[_REFERENCE_FITNESS], st, k)[0]
                    for k, _ in _OVERTONE_COLS]

        for ci, cn in enumerate(fitness_names):
            color = colors[cn]
            is_ref = (cn == _REFERENCE_FITNESS)
            lw = 2.2 if is_ref else 1.3
            zorder = 4 if is_ref else 2
            xs = x_base + jitter[ci]

            raw = np.array([_lr_value(results[cn], st, k)[0]
                            for k, _ in _OVERTONE_COLS])
            ses = np.array([_lr_value(results[cn], st, k)[1]
                            for k, _ in _OVERTONE_COLS])

            # --- top row: raw LLR ---
            finite = np.isfinite(raw)
            ax_raw.plot(xs[finite], raw[finite], "-", color=color, lw=lw,
                        alpha=0.85, zorder=zorder)
            ax_raw.scatter(xs[finite], raw[finite], color=color, s=34,
                           zorder=zorder + 1, edgecolors="white", linewidths=0.5,
                           label=_OVERTONE_FITNESS_NAMES.get(cn, cn))
            se_ok = finite & np.isfinite(ses)
            if se_ok.any():
                ax_raw.errorbar(xs[se_ok], raw[se_ok], yerr=ses[se_ok],
                                fmt="none", color=color, alpha=0.5, lw=1.0,
                                capsize=0, zorder=zorder)

            # --- bottom row: LLR as a fraction of H_GFO ---
            rel = np.array([
                raw[j] / ref_vals[j]
                if (np.isfinite(ref_vals[j]) and ref_vals[j] > 0) else np.nan
                for j in range(n_cat)
            ])
            # Interference models are dropped at the Harmonicity/Interference
            # grouping in the rescaled view (their H_only LLR is not a clean
            # fraction of the octave-fifth harmonicity reference).
            if _is_interference(cn):
                rel[h_only_idx] = np.nan
            rel_finite = np.isfinite(rel)
            ax_rel.plot(xs[rel_finite], rel[rel_finite], "-", color=color,
                        lw=lw, alpha=0.85, zorder=zorder)
            ax_rel.scatter(xs[rel_finite], rel[rel_finite], color=color, s=34,
                           zorder=zorder + 1, edgecolors="white", linewidths=0.5)

        # Cosmetics: top row.
        ax_raw.set_title(st, fontsize=12, fontweight="bold")
        ax_raw.axhline(0, color="black", lw=0.6, ls="--", alpha=0.4, zorder=0)
        ax_raw.tick_params(axis="y", labelsize=8)
        if col == 0:
            # Row label: "raw" values (big/bold, separate from y-axis).
            ax_raw.text(-0.20, 0.5, "Full vs Null", transform=ax_raw.transAxes,
                        fontsize=11, fontweight="bold", va="center", ha="right", rotation=90)
            ax_raw.set_ylabel("mean δ log P vs uniform", fontsize=9)
            ax_raw.legend(fontsize=7, title_fontsize=8,
                          loc="upper left", framealpha=0.85)

        # Cosmetics: bottom row (H_GFO baseline at 1.0).
        ax_rel.axhline(1.0, color="black", lw=0.8, ls="--", alpha=0.5, zorder=0)
        ax_rel.set_ylim(0.0, 1.5)
        ax_rel.tick_params(axis="y", labelsize=8)
        ax_rel.set_xticks(x_base)
        ax_rel.set_xticklabels(cat_labels, fontsize=10, rotation=20, ha="right")
        ax_rel.set_xlim(-0.5, n_cat - 0.5)
        if col == 0:
            # Row label: "ratio" values (big/bold, separate from y-axis).
            ax_rel.text(-0.20, 0.5, f"Ratio to {_OVERTONE_FITNESS_NAMES[_REFERENCE_FITNESS]}",
                        transform=ax_rel.transAxes, fontsize=11, fontweight="bold",
                        va="center", ha="right", rotation=90)
            ax_rel.set_ylabel(f"δ log P / {_OVERTONE_FITNESS_NAMES[_REFERENCE_FITNESS]}", fontsize=9)

    if out_path is None:
        out_path = Path(PATH_CACHE) / "figs" / "si_harmony_overtone_comparison.pdf"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    # Paired tests of every other model's LLR against the octave-fifth
    # reference (H_GFO), combined and per ScaleType.
    _print_hgfo_stats(results, fitness_names, h_only_idx)

    return out_path


# ---------------------------------------------------------------------------
# Statistical test: Octave-Fifths (H_GFO) two-tailed comparison
# ---------------------------------------------------------------------------
#
# Test whether the octave-fifths model (H_GFO) performs significantly
# differently (better or worse) from other H/I models. Uses a non-parametric
# test (Wilcoxon signed-rank) on per-scale LLR differences to account for
# non-Gaussian distributions.

def _octave_fifths_significance_test(
    m_only_source: str = "canonical",
    z_policy: str = "default",
    fitness: str = "H_GFO",
) -> None:
    """Two-tailed test: does Octave-Fifths (H_GFO) differ significantly from other H/I models?

    Uses Wilcoxon signed-rank test on per-scale LLR differences (non-parametric)
    to handle the non-Gaussian distribution of LLRs across scale types.
    Prints the test statistic and p-value to stdout.
    """
    from compare.summary import summary_for_fitness
    from figdata.build_si_delta import per_scale_delta_logp
    from scales import load_all_scales
    from scipy.stats import wilcoxon
    from weights import regional_weights

    # Load scales for regional weighting.
    df = load_all_scales()

    # H/I fitnesses to compare against H_GFO.
    other_fitnesses = ("H_GP", "H_HP", "I_HK", "I_SE", "I_BE")
    test_model = "H_only"

    print("\n=== Octave-Fifths (H_GFO) significance test ===")
    print("(Wilcoxon signed-rank, two-tailed; H_only model, per-scale LLRs)")

    for st in ("Vocal", "Instrumental", "Theory"):
        w = regional_weights(df, st, nmax=20)

        # Per-scale LLR for H_GFO.
        llr_gfo = per_scale_delta_logp(test_model, st, fitness=fitness, m_only_source=m_only_source, nmax=20)

        # For each other fitness, compute the difference (other - GFO) and test.
        print(f"\n[{st}]")
        for other_fitness in other_fitnesses:
            llr_other = per_scale_delta_logp(test_model, st, fitness=other_fitness, m_only_source=m_only_source, nmax=20)

            # Compute paired differences (other - GFO).
            diff = llr_other - llr_gfo

            # Filter to finite differences only.
            finite_mask = np.isfinite(diff)
            diff_finite = diff[finite_mask]

            if len(diff_finite) < 2:
                print(f"  {other_fitness:<6s}  n_pairs={len(diff_finite)} (too few for test)")
                continue

            # Wilcoxon signed-rank test (two-tailed).
            stat, p_value = wilcoxon(diff_finite)
            print(f"  {other_fitness:<6s}  W={stat:8.1f}, p={p_value:.4f}, n_pairs={len(diff_finite)}")




# ---------------------------------------------------------------------------
# SI — NS-B core: every H/I fitness's δ log P vs the uniform-simplex null,
# on both the step-size and scale-interval tracks (replaces S26/S27).
# ---------------------------------------------------------------------------
#
# The main-text claim is that all six H/I fitness functions (harmonicity and
# interference alike) agree: they all predict step sizes and scale
# intervals better than chance (the uniform-simplex null), on both Vocal
# and Instrumental corpora, and the gain from fitness-dependent models over
# Melody/IS_only alone is consistent across fitnesses.  This SI figure is the
# receipts for that claim — instead of collapsing the six fitnesses down to
# one "representative" line (as `new_fig5`'s main-text panel does), every
# fitness gets its own line, so a reader can see the six fitnesses move together.
#
# No new computation: this is a re-layout of the same per-model,
# per-ScaleType, per-fitness δ log P values `new_fig5` already assembles from
# `compare/summary` (scale-interval track) and `step_eval` (step-size
# track) via `_interval_grid`/`_step_grid`.

# x-axis model categories, in the order the paper introduces them.  The
# two fitness-*independent* models (M_only, IS_only) get one flat value per
# ScaleType; the three fitness-*dependent* models (H_only, H_IS, MH_simplex)
# get one point per H/I fitness.
_MODEL_GRID_MODELS = ("M_only", "IS_only", "H_only", "H_IS", "MH_simplex")
_MODEL_GRID_FITNESS_DEP = frozenset({"H_only", "H_IS", "MH_simplex"})
_MODEL_GRID_OBS = (("step", "step size"), ("interval", "scale interval"))

# Paper fitness names (override FITNESS_LABELS from new_fig5 which has the wrong
# H_HP label; see recurring-bug note in instructions).
_FITNESS_PAPER_NAMES = {
    "H_GP": "Gill-Purves",
    "H_GFO": "Octave-Fifth",
    "H_HP": "Milne-Harrison-Pearce",
    "I_HK": "Hutchinson-Knopoff",
    "I_SE": "Sethares",
    "I_BE": "Berezovsky",
}


def make_si_model_grid(
    out_path: Path | None = None,
    redo: bool = False,
    fitnesses: tuple = None,
    scale_types: tuple = None,
    m_only_source: str = "canonical",
) -> Path:
    """SI: per-model δ log P vs the uniform-simplex null, every H/I fitness shown.

    Two rows (step-size track, scale-interval track) × three columns
    (Vocal, Instrumental, Theory).  Within each panel, the x-axis walks
    through the five models (M_only, IS_only, H_only, H_IS, MH_simplex);
    the three fitness-dependent models each carry six points — one per H/I
    fitness function — connected across models so the six fitnesses' trajectories
    can be compared directly. This is the all-fitnesses counterpart to
    `new_fig5`'s main-text panel, which shows only one representative fitness.

    Pure aggregation: reuses `figs.new_fig5._interval_grid` (from
    `compare/summary`) and `figs.new_fig5._step_grid` (from
    `step_eval.step_density_llr_table`) for every cached H/I fitness.  No new
    compute.  Both trackers must already be populated in the cache — see
    ``figs.new_fig5.make_newfig5_llr`` (if that renders, this will too).

    Parameters
    ----------
    out_path : Path, optional
        Output PDF.  Defaults to ``Cache/figs/si_model_grid.pdf``.
    redo : bool
        Accepted for registry uniformity; ignored (the underlying
        `compare/summary` cache is always freshly aggregated from its own
        pickles, and `step_eval` reads a cache it does not recompute here).
    fitnesses : tuple of str, optional
        H/I fitness codes to include.  Defaults to `new_fig5.FITNESSES` (the six
        enabled Harmony/Interference fitnesses: H_GP, H_GFO, H_HP, I_HK, I_SE,
        I_BE).
    scale_types : tuple of str, optional
        Defaults to ``("Vocal", "Instrumental", "Theory")``.
    m_only_source : str
        Forwarded to `_interval_grid` (default ``"canonical"``).
    """
    # Grids are data assembly (figdata); labels are presentation (figs._common).
    # This module deliberately does not import from fig4.py — both sides pull
    # the grids from the same place instead.
    from figdata.llr_tables import _interval_grid, _step_grid
    from figs._common import (
        FITNESSES as _ALL_FITNESSES, MODEL_LABELS, SCALE_TYPES as _ALL_ST,
    )

    fitnesses = tuple(fitnesses) if fitnesses is not None else _ALL_FITNESSES
    scale_types = tuple(scale_types) if scale_types is not None else _ALL_ST
    models = _MODEL_GRID_MODELS

    palette = plt.get_cmap("tab10").colors
    colors = {c: palette[i % len(palette)] for i, c in enumerate(fitnesses)}

    x_base = np.arange(len(models), dtype=float)
    jitter = (np.linspace(-0.16, 0.16, len(fitnesses)) if len(fitnesses) > 1
              else np.zeros(1))

    fig, axes = plt.subplots(len(_MODEL_GRID_OBS), len(scale_types),
                             figsize=(4.6 * len(scale_types), 3.6 * len(_MODEL_GRID_OBS)),
                             sharex=True)
    if axes.ndim == 1:
        axes = axes.reshape(len(_MODEL_GRID_OBS), len(scale_types))

    for row, (obs, obs_label) in enumerate(_MODEL_GRID_OBS):
        if obs == "interval":
            indep, dep = _interval_grid(models, scale_types, fitnesses, m_only_source)
        else:
            indep, dep = _step_grid(models, scale_types, fitnesses, beta_mode="fit")

        for col, st in enumerate(scale_types):
            ax = axes[row][col]
            for ci, c in enumerate(fitnesses):
                ys = np.array([
                    dep.get(m, {}).get(st, {}).get(c, np.nan)
                    if m in _MODEL_GRID_FITNESS_DEP
                    else indep.get(m, {}).get(st, np.nan)
                    for m in models
                ])
                xs = x_base + jitter[ci]
                finite = np.isfinite(ys)
                if not finite.any():
                    continue
                ax.plot(xs[finite], ys[finite], "-", color=colors[c], lw=1.3,
                        alpha=0.85, zorder=2)
                ax.scatter(
                    xs[finite], ys[finite], color=colors[c], s=28, zorder=3,
                    edgecolors="white", linewidths=0.4,
                    # Use paper fitness names (with corrected H_HP label).
                    label=_FITNESS_PAPER_NAMES.get(c, c) if (row == 0 and col == 0) else None,
                )
            ax.axhline(0, color="black", lw=0.6, ls="--", alpha=0.4, zorder=0)
            ax.tick_params(axis="y", labelsize=8)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if row == 0:
                ax.set_title(st, fontsize=12, fontweight="bold")
            if col == 0:
                # Row label: observable type (big/bold, separate from y-axis).
                ax.text(-0.18, 0.5, obs_label.capitalize(), transform=ax.transAxes,
                        fontsize=12, fontweight="bold", va="center", ha="right", rotation=90)
                ax.set_ylabel("mean δ log P vs uniform", fontsize=9)
            if row == len(_MODEL_GRID_OBS) - 1:
                ax.set_xticks(x_base)
                ax.set_xticklabels(
                    [MODEL_LABELS.get(m, m).replace("\n", " ") for m in models],
                    rotation=25, ha="right", fontsize=8,
                )

    axes[0][0].legend(fontsize=7, title_fontsize=7,
                      loc="best", framealpha=0.85)

    if out_path is None:
        out_path = Path(PATH_CACHE) / "figs" / "si_model_grid.pdf"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# SI — Scale-size descriptives (S22, S23): how many notes do scales have?
# ---------------------------------------------------------------------------
#
# Two purely descriptive panels ported from legacy `scale_size_per_reg` /
# `scale_size_per_st` (`MinimalFigs/Src/si_figs.py`), re-plotted from the
# region/ScaleType/n_ints counts table `figdata.build_empirical.build_scale_size`
# already caches.  No new compute: the counts table is expanded back into a
# per-scale n_ints sample (repeating each (Region, n_ints) count) — this
# reproduces the exact empirical distribution the legacy code plotted from
# the raw per-scale rows, since a groupby-count is a lossless summary of a
# single 1-D column.

_SCALE_SIZE_ST = ("Vocal", "Instrumental", "Theory")


def make_si_scale_size_region(out_path: Path | None = None, redo: bool = False) -> Path:
    """SI (S22): scale size (n_ints) distribution per region.

    Boxplot + stripplot, regions ordered by descending median scale size.
    Ports `scale_size_per_reg` (legacy `MinimalFigs/Src/si_figs.py`), reading
    from the cached `empirical_scale_size` counts table instead of the raw df.
    """
    import seaborn as sns
    from figdata.build_empirical import build_scale_size

    counts = build_scale_size(redo=redo)
    # Expand counts back to one row per scale (exact: a groupby-count is a
    # lossless summary of the 1-D n_ints column for boxplot/stripplot purposes).
    expanded = counts.loc[counts.index.repeat(counts["count"])].reset_index(drop=True)
    order = (
        expanded.groupby("Region")["n_ints"].median().sort_values(ascending=False).index
    )

    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.boxplot(x="Region", y="n_ints", data=expanded, order=order,
               color="white", fliersize=0, ax=ax)
    sns.stripplot(x="Region", y="n_ints", data=expanded, order=order,
                 jitter=0.25, palette="Paired", size=3, alpha=0.6, ax=ax)
    ax.set_ylabel("Number of step intervals")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    if out_path is None:
        out_path = Path(PATH_CACHE) / "figs" / "si_scale_size_region.pdf"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# SI — Scale-degree counts across the 62 melodic corpora (S24)
# ---------------------------------------------------------------------------
#
# Context for `new_fig4`'s melody fit: each of the 62 folk-song corpora
# (the melodic-interval source, kept separate from the empirical scale
# database — see the "melodic corpus is its own source" note) contributes
# its own scale-degree-count histogram.  This is purely descriptive: one
# small panel per corpus, showing how many distinct scale degrees its
# melodies use.  Pure passthrough of the bundled per-corpus counts — no
# recomputation.




def make_si_scale_size_type(out_path: Path | None = None, redo: bool = False) -> Path:
    """SI (S23): scale size (n_ints) count histogram per ScaleType.

    Three stacked bar panels (Vocal, Instrumental, Theory), each coloured
    with its scale-type colour. Ports `scale_size_per_st` (legacy
    `MinimalFigs/Src/si_figs.py`), reading from the cached
    `empirical_scale_size` counts table.
    """
    from figdata.build_empirical import build_scale_size

    counts = build_scale_size(redo=redo)

    fig, axes = plt.subplots(len(_SCALE_SIZE_ST), 1, figsize=(9, 6))
    fig.subplots_adjust(hspace=0.5)

    # Compute x-range from Instrumental panel for equal scaling.
    inst_sub = (counts.loc[counts["ScaleType"] == "Instrumental"]
                .groupby("n_ints")["count"].sum().sort_index())
    xmax = float(inst_sub.index.max()) + 0.5

    for ax, st in zip(axes, _SCALE_SIZE_ST):
        sub = (counts.loc[counts["ScaleType"] == st]
               .groupby("n_ints")["count"].sum().sort_index())
        # Colour each panel with its scale-type colour.
        ax.bar(sub.index, sub.to_numpy(), color=COL_ST[st], width=0.8)
        ax.set_xlim(-0.5, xmax)
        ax.set_xlabel("Number of step intervals")
        ax.set_ylabel("Count")
        ax.set_title(st, loc="left", fontsize=10)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    if out_path is None:
        out_path = Path(PATH_CACHE) / "figs" / "si_scale_size_type.pdf"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# SI — Gini coefficient vs region sample cap (S29)
# ---------------------------------------------------------------------------
#
# Regions are sampled unevenly (some contribute hundreds of scales, others
# a handful), so every regionally-weighted statistic in the paper caps each
# region's contribution at `nmax` samples (`weights.regional_weights`,
# `nmax=20` throughout).  This figure is the justification for that cap: the
# Gini coefficient of the per-region scale counts, swept over nmax, shows
# inequality collapsing well before nmax=20.  Ports `sampling_gini_1`
# (legacy `MinimalFigs/Src/si_figs.py`).
#
# The values printed here supersede the main-text G=0.23/0.27/0.26 numbers
# (L2047), which were computed with the legacy `scales_utils.gini` — a
# Lorenz-area form with a normalisation bug (see
# `figdata.build_empirical._gini`'s docstring: it returned 0.25, not 0, for
# a perfectly equal input).  `figdata.build_empirical.build_gini` already
# uses the corrected mean-absolute-difference form; nothing further to fix
# here, just report the corrected numbers for Opus to drop into the text.

_GINI_NMAX_REPORT = 20   # the cap used everywhere else (regional_weights default)


def make_si_gini(out_path: Path | None = None, redo: bool = False) -> Path:
    """SI (S29): Gini coefficient of per-region scale counts vs sample cap.

    One line per ScaleType, x = nmax (max samples per region), y = Gini
    coefficient of the capped per-region counts.  Dashed vertical line at
    nmax=20, the cap used everywhere else in the paper. Prints the
    corrected G(nmax=20) values (see module note above) for the main text.
    Colours by standard scale-type palette.
    """
    from figdata.build_empirical import build_gini
    from figs._common import COL_ST

    g = build_gini(redo=redo)
    nmax_grid = g["nmax"]
    scale_types = list(g["scale_types"])
    gini = g["gini"]   # (n_st, n_nmax)

    fig, ax = plt.subplots(figsize=(7, 4))
    report_idx = int(np.argmin(np.abs(nmax_grid - _GINI_NMAX_REPORT)))
    print(f"\n=== Gini coefficient at nmax={_GINI_NMAX_REPORT} (corrected) ===")
    for j, st in enumerate(scale_types):
        ax.plot(nmax_grid, gini[j], color=COL_ST[st], lw=1.6, label=st)
        g_at_cap = float(gini[j, report_idx])
        print(f"  {st:<14s} G = {g_at_cap:.3f}")
    ax.axvline(_GINI_NMAX_REPORT, color="black", ls=":", lw=1.0, alpha=0.6)
    ax.set_ylim(0, 0.55)
    ax.set_xlabel("Max. number of samples per region")
    ax.set_ylabel("Gini coefficient")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="best", frameon=False)

    if out_path is None:
        out_path = Path(PATH_CACHE) / "figs" / "si_gini.pdf"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# SI — Step-size distribution vs N and vs region (replaces S8), and by
# measurement type (S7).
# ---------------------------------------------------------------------------
#
# Main-text fig2E shows step-size distributions with a canonical-Melody-fit
# weighting applied (region cap x 1/n_ints) and a boxenplot summary.  These
# SI panels are the unweighted, per-step raw-data view as a stripplot — every
# individual step interval is a point, so a reader can see how much data (and
# how much spread) sits behind the weighted boxen summary.  Reuses
# `figs.new_fig3._interval_df` (the long-form per-step table) and `COL_ST`
# (the ScaleType colour map) rather than rebuilding either.

def make_si_step_by_n(out_path: Path | None = None, redo: bool = False) -> Path:
    """SI (replaces S8): step-size distribution vs N and vs region.

    Two stripplots, coloured by ScaleType: (A) step size (semitones) vs
    number of step intervals N; (B) step size vs region.  Unweighted raw
    data — the weighted, boxenplot-summarised version is main-text fig2E
    (`new_fig3.make_newfig3_steptype`).
    """
    import seaborn as sns
    from figs._common import COL_ST, interval_df as _interval_df
    from scales import load_all_scales

    df = load_all_scales()
    dfi = _interval_df(df)   # (Int, ScaleType, n_ints, Region), semitones

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), gridspec_kw={'width_ratios': [1.2, 1]})
    axes = axes.T.reshape(axes.size)

    n_grid = sorted(int(n) for n in dfi["n_ints"].unique())
    sns.stripplot(x="n_ints", y="Int", hue="ScaleType", data=dfi, order=n_grid,
                 dodge=True, jitter=0.25, size=2.2, alpha=0.45, ax=axes[0],
                 palette=COL_ST)
    sns.boxplot(x="n_ints", y="Int", hue="ScaleType", data=dfi, order=n_grid,
               dodge=True, showfliers=False, ax=axes[1], palette=COL_ST)
    for i in [0,1]:
        axes[i].set_xlabel(r"Number of step intervals, $N_I$")
        axes[i].set_ylabel(r"Step Interval, $I_S$ (semitones)")
        axes[i].legend(title="", frameon=False, fontsize=8, loc="upper right")

    order = dfi.groupby("Region")["Int"].mean().sort_values().index.tolist()
    sns.stripplot(x="Region", y="Int", hue="ScaleType", data=dfi, order=order,
                 dodge=True, jitter=0.25, size=2.2, alpha=0.45, ax=axes[2],
                 palette=COL_ST)
    sns.boxplot(x="Region", y="Int", hue="ScaleType", data=dfi, order=order,
               dodge=True, showfliers=False, ax=axes[3], palette=COL_ST)
    for i in [2,3]:
        axes[i].set_xlabel("")
        axes[i].set_ylabel("")
        axes[i].tick_params(axis="x", rotation=45, labelsize=8)
        leg = axes[i].get_legend()
        if leg is not None:
            leg.remove()

    for ax, letter in zip(axes, "ACBD"):
        ax.set_ylim(0, 6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.text(-0.08, 1.06, letter, transform=ax.transAxes, fontsize=12)

    if out_path is None:
        out_path = Path(PATH_CACHE) / "figs" / "si_step_by_n.pdf"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path




# ---------------------------------------------------------------------------
# SI (S3) — Instrumental step sizes: instrument tuning vs performance
# ---------------------------------------------------------------------------
#
# Instrumental scales reach the dataset by two quite different measurements:
# reading off a physical instrument's tuning (315 scales), or transcribing a
# recorded performance (69 scales).  The main text appeals to this split to
# explain part of the spread in the *upper* tail of the step-size
# distribution — steps inferred from performance are expected to be larger
# and noisier than steps read off a tuning, since a performance adds
# production and transcription error on top of the instrument's tuning.
#
# Restricting to ScaleType == "Instrumental" is what makes this a controlled
# comparison.  Splitting on Method alone would not: every Vocal scale is
# transcribed from a recording (`scales.py` assigns Method='Recording' to all
# non-DaMuSc collections), so a Method-only split pits Vocal+Instrumental
# recordings against Instrumental tunings and confounds measurement type with
# scale type.  Within Instrumental, scale type is held fixed and only the
# measurement differs.
#
# Letter-value (boxen) plot rather than a box plot because the claim is about
# the tails: boxen keeps subdividing the outer quantiles into visible boxes
# instead of collapsing them into one whisker plus a flier cloud.

# Method codes in the scale table -> the labels used in the paper's S3 text.
_INST_METHOD_LABEL = {"Instrument": "Tuning", "Recording": "Performance"}


def make_si_step_inst_method(out_path: Path | None = None, redo: bool = False) -> Path:
    """SI (S3): Instrumental step-size distribution, tuning vs performance.

    Letter-value (boxen) plot of the step interval $I_S$ (semitones) for
    Instrumental scales only, split by how the scale was measured:
    instrument tuning (``Method == "Instrument"``) or a recorded
    performance (``Method == "Recording"``).  Unweighted raw steps — one
    observation per step interval — matching the other S3 descriptive
    figures (`make_si_step_by_n`, `make_si_scale_size_type`) rather than
    the region-weighted main-text fig2E.

    ``redo`` is accepted for registry uniformity but unused: the only input
    is the cached scale table, which this figure reads rather than builds.
    """
    import pandas as pd
    import seaborn as sns
    from figs._common import light_shade as _light_shade
    from scales import load_all_scales

    df = load_all_scales()
    inst = df.loc[df["ScaleType"] == "Instrumental"]

    # One row per step interval, cents -> semitones.  Theory scales have no
    # measurement method and are already excluded by the ScaleType filter.
    rows = []
    for ints, method in zip(inst["Ints"], inst["Method"]):
        label = _INST_METHOD_LABEL.get(method)
        if label is None:
            continue
        for x in ints:
            rows.append((x / 100.0, label))
    dfi = pd.DataFrame(rows, columns=["Int", "Method"])

    order = ["Tuning", "Performance"]
    n_scales = inst["Method"].map(_INST_METHOD_LABEL).value_counts()

    # Both groups are Instrumental, so keep the ScaleType colour and separate
    # the two methods by shade rather than by hue.
    base = COL_ST["Instrumental"]
    palette = {"Tuning": base, "Performance": _light_shade(base)}

    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    # hue=Method + legend=False: seaborn 0.13 deprecates `palette` without `hue`.
    sns.boxenplot(x="Method", y="Int", hue="Method", data=dfi, order=order,
                  hue_order=order, palette=palette, showfliers=False,
                  linewidth=0.6, legend=False, ax=ax)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{m}\n({int(n_scales[m])} scales)" for m in order])
    ax.set_ylim(0, 6)
    ax.set_xlabel("")
    ax.set_ylabel(r"Step Interval, $I_S$ (semitones)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # Numbers for the S3 text: median plus the central-95% range, which is
    # where the tuning/performance difference should show up.
    print("\n=== Instrumental step size by measurement type (semitones) ===")
    for m in order:
        v = dfi.loc[dfi["Method"] == m, "Int"].to_numpy()
        lo, hi = np.percentile(v, [2.5, 97.5])
        print(f"  {m:<12s} n_scales={int(n_scales[m]):3d}  n_steps={v.size:5d}  "
              f"median={np.median(v):.2f}  95% range=[{lo:.2f}, {hi:.2f}]")

    if out_path is None:
        out_path = Path(PATH_CACHE) / "figs" / "si_step_inst_method.pdf"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# SI — Interval significance by region (S14): extends fig2D by region.
# ---------------------------------------------------------------------------
#
# Main-text fig2D asks "which scale-degree bins are enriched/depleted
# relative to a lognormal null?" pooling all regions of a ScaleType
# together.  This SI panel repeats the same lognormal-null bootstrap
# separately *per region* (`figdata.build_intprob`, which already supports
# `region=` — a per-(ScaleType, region) bootstrap is a documented opt-in
# build, just not wired into the default `figdata` sweep) and averages the
# per-region "fraction frequent" / "fraction significant" curves, so a
# reader can see whether the fig2D enrichment pattern is a global average
# or holds up region by region.  Ports `plot_scale_degree_sig_region`
# (legacy `MinimalFigs/Src/si_figs.py`).
#
# IMPORTANT — cache dependency: this reads
# `Cache/figdata/int_prob_lognorm__{ScaleType}__{region}[__mode].npy`,
# which is NOT built by a plain `pipeline.py figdata` pass (opt-in, see
# `figdata.build_intprob.build_regions`).  Run
# `pipeline.py figdata --only int_prob_lognorm_region` first; absent that,
# the first call to this figure will build the missing region/mode
# combinations inline (each is a `nrep=1` bootstrap — much cheaper than the
# nrep=1000 global build, but there are many (ScaleType, region) pairs).



# ---------------------------------------------------------------------------
# SI — δ log P broken down by region (B1, NS-G) and by scale size N (B2, S15)
# ---------------------------------------------------------------------------
#
# `compare/summary` reports one regionally-weighted mean δ log P per
# ScaleType — it never shows the per-region or per-N breakdown that mean is
# built from.  These two figures use `figdata.build_si_delta`'s per-scale
# reconstruction (same arithmetic `compare/summary` uses internally, sliced
# at the already-fitted best cell) to show that breakdown directly: is the
# ScaleType-level gain driven by a handful of regions, and does it hold up
# for small scales (where a chance harmonic match is more likely) as well
# as large ones?  For fitness-dependent models the H/I fitness defaults to the
# "representative" fitness `new_fig5` uses for the main-text panel, so the
# numbers here are directly comparable to it.

# A region must hold at least this many in-scope scales of a given ScaleType
# before it gets a column in `make_si_delta_region`.
_MIN_REGION_SCALES = 10


def make_si_delta_region(
    out_path: Path | None = None, redo: bool = False,
    m_only_source: str = "canonical",
) -> Path:
    """SI (§8) — scale-interval δ log P vs uniform, broken down by region.

    Interval-track only. A 3-tier stack of heatmaps (9 panels total):
    - Tier 1: Melody (M_only, 1 row)
    - Tier 2: Harmony (H_IS, 6 rows for H/I fitnesses)
    - Tier 3: Full (MH_simplex, 6 rows for H/I fitnesses)

    Within each tier: 3 scale-type blocks side by side (Vocal|Instrumental|Theory).
    Columns: regions with ≥10 scales of that scale type, in standard geographic
    order. Each cell: mean per-scale δ log P over uniform-simplex null,
    normalised *per panel* on a symmetric diverging scale about zero.
    Positive values = the model beats chance in that region.
    """
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.gridspec import GridSpec
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    from figdata.build_si_delta import delta_logp_by_region

    scale_types = ("Vocal", "Instrumental", "Theory")
    # Paper fitness names for H/I fitnesses (used as row labels in tiers 2 & 3).
    hi_fitnesses = ("H_GP", "H_GFO", "H_HP", "I_HK", "I_SE", "I_BE")
    paper_fitness_names = {
        "H_GP": "Gill-Purves",
        "H_GFO": "Octave-Fifth",
        "H_HP": "Milne-Harrison-Pearce",
        "I_HK": "Hutchinson-Knopoff",
        "I_SE": "Sethares",
        "I_BE": "Berezovsky",
    }
    # Tier specification: (model, list_of_fitnesses, tier_label)
    # For M_only, fitness is None; for H_IS and MH_simplex, fitnesses are the 6 H/I fitnesses.
    tiers = [
        ("M_only", [None], "Melody"),
        ("H_IS", hi_fitnesses, "Harmony"),
        ("MH_simplex", hi_fitnesses, "Full"),
    ]
    tier_height_ratios = [1, 6, 6]

    # Precompute all (model, st, fitness) region tables. Region-level δ log P is
    # disk-cached (via per_scale_delta_logp), so re-runs are cheap.
    tables = {}
    for model, fitnesses_in_tier, _ in tiers:
        for st in scale_types:
            for fitness in fitnesses_in_tier:
                tables[(model, st, fitness)] = delta_logp_by_region(
                    model, st, fitness=fitness, m_only_source=m_only_source, redo=redo)

    # Regions in scope for each scale type (identical across all rows of a tier).
    def _regions_for(st: str) -> list:
        """Regions holding at least `_MIN_REGION_SCALES` scales of this type.

        A region's mean is only meaningful if enough scales stand behind it:
        with two or three, the cell is one scale's noise, and — because each
        panel is colour-normalised on its own min/max — that noise sets the
        whole panel's colour scale (Theory/Africa, n=3, was the largest cell
        in its panel).  `n_eff` is the raw count of in-scope scales behind a
        region's mean; it depends only on the ScaleType's scope mask, so it is
        the same for every (model, fitness) row of a column.  We take the max
        across rows purely to ignore rows where a non-finite value dropped a
        scale.
        """
        n_by_region: dict = {}
        for model, fitnesses_in_tier, _ in tiers:
            for fitness in fitnesses_in_tier:
                tbl = tables[(model, st, fitness)]
                for reg, n in zip(tbl["Region"], tbl["n_eff"]):
                    n_by_region[reg] = max(n_by_region.get(reg, 0), int(n))
        # Standard geographic order; under-sampled regions dropped entirely.
        return [r for r in REGION_FULL
                if n_by_region.get(r, 0) >= _MIN_REGION_SCALES]

    regions_per_st = {st: _regions_for(st) for st in scale_types}

    # Figure layout: GridSpec with 3 rows (tiers) × 3 columns (scale types).
    # Row-height ratios 1:6:6 separate the tiers visually.
    fig = plt.figure(figsize=(14, 10))
    gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.35,
                  height_ratios=tier_height_ratios)
    cmap = plt.cm.RdBu_r.copy()
    cmap.set_bad("white")

    # Iterate over tiers and scale types, creating panels. Keep the leftmost
    # panel of each tier so the tier label can be anchored to it later (we
    # can't index fig.axes by position because each panel also appends its
    # own colorbar axis, interleaving the axes list).
    tier_first_ax = {}
    for tier_idx, (model, fitnesses_in_tier, tier_label) in enumerate(tiers):
        for st_idx, st in enumerate(scale_types):
            ax = fig.add_subplot(gs[tier_idx, st_idx])
            if st_idx == 0:
                tier_first_ax[tier_idx] = ax
            regions = regions_per_st[st]

            # Build value matrix: rows = fitnesses in tier, columns = regions.
            mat = np.full((len(fitnesses_in_tier), len(regions)), np.nan)
            for row_i, fitness in enumerate(fitnesses_in_tier):
                lookup = dict(zip(
                    tables[(model, st, fitness)]["Region"],
                    tables[(model, st, fitness)]["mean_delta_logp"]
                ))
                for col_j, reg in enumerate(regions):
                    if reg in lookup:
                        mat[row_i, col_j] = lookup[reg]

            # Symmetric diverging normalisation, centered at zero, per panel.
            finite = mat[np.isfinite(mat)]
            vabs = float(np.max(np.abs(finite))) if finite.size else 1.0
            vabs = max(vabs, 0.1)  # Ensure non-zero range for normalisation.
            norm = TwoSlopeNorm(vmin=-vabs, vcenter=0.0, vmax=vabs)

            im = ax.imshow(mat, aspect="auto", cmap=cmap, norm=norm,
                          interpolation="nearest")

            # Annotate each cell with its δ log P value.
            for r in range(mat.shape[0]):
                for c in range(mat.shape[1]):
                    if np.isfinite(mat[r, c]):
                        txt_c = "black" if abs(mat[r, c]) < 0.55 * vabs else "white"
                        ax.text(c, r, f"{mat[r, c]:.1f}", ha="center", va="center",
                               fontsize=6, color=txt_c)

            # Column titles (scale types) on top tier only, big/bold, with colour.
            if tier_idx == 0:
                ax.set_title(st, fontsize=13, fontweight="bold",
                            color=COL_ST[st])

            # X-axis: region names (full, not abbreviated), rotated.
            ax.set_xticks(range(len(regions)))
            if tier_idx == 2:
                ax.set_xticklabels(
                    [REGION_FULL[r] for r in regions],
                    fontsize=8, rotation=45, ha="right"
                )
            else:
                ax.set_xticklabels([""]*len(regions))

            # Y-axis: row labels (fitnesses or "Melody"), big/bold.
            if model == "M_only":
                yticklabels = ["Melody"]
            else:
                yticklabels = [paper_fitness_names[c] for c in fitnesses_in_tier]

            ax.set_yticks(range(len(fitnesses_in_tier)))
            if st_idx == 0:
                ax.set_yticklabels(yticklabels, fontsize=9, fontweight="bold")
            else:
                ax.set_yticklabels([""]*len(fitnesses_in_tier))

            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)

            # Individual colorbar per panel, height-matched to the panel.
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.02)
            cb = fig.colorbar(im, cax=cax)
            # Show only "min" and "max" as tick labels.
            cb.set_ticks([-vabs, vabs])
            cb.set_ticklabels(["min", "max"], fontsize=7)
            cb.ax.tick_params(labelsize=7)

    # Tier labels on the far left of each tier (big/bold, separate from axes).
    for tier_idx, (_, _, tier_label) in enumerate(tiers):
        ax = tier_first_ax[tier_idx]
        # Place tier label to the left of the leftmost panel.
        ax.text(-0.65, 0.5, tier_label, transform=ax.transAxes,
               fontsize=12, fontweight="bold", va="center", ha="right", rotation=90)

    if out_path is None:
        out_path = Path(PATH_CACHE) / "figs" / "si_delta_region.pdf"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_si_delta_vs_nints(
    out_path: Path | None = None, redo: bool = False,
    m_only_source: str = "canonical", per_step: bool = True,
) -> Path:
    """SI (S15): δ log P vs uniform as a function of scale size N_I.

    A 6×3 grid: rows = H/I fitnesses (H_GP, H_GFO, H_HP, I_HK, I_SE, I_BE),
    columns = scale types (Vocal, Instrumental, Theory). Each panel shows
    multi-line curves: M_only (fitness-independent reference, present in all
    panels) plus H_only, H_IS, MH_simplex (evaluated at the panel's row fitness).
    Data shown over the full N_I range (no filtering).

    β is fitted once per (model, fitness, ScaleType) by `compare/summary` and held
    fixed across N_I — it is *not* re-optimised per scale size.

    Parameters
    ----------
    per_step : Divide each mean by (N_I − 1), the dimension of the scale's
        simplex, giving δ log P per free step interval (default).

        δ log P is a per-scale total: a log-density ratio on the
        (N_I − 1)-dimensional simplex of steps summing to the scale range (see
        `simplex.log_simplex_volume`).  It therefore grows roughly linearly
        with N_I *by construction*, which makes the raw per-scale curve climb
        to ~15 for the largest scales and say little beyond "big scales have
        more intervals".  Dividing by that dimension makes scale sizes
        comparable and flattens the profile (Vocal ≈0.3–0.8 across N_I=3–8),
        isolating whether the model actually fits large scales better.

        Pass ``per_step=False`` for the untransformed per-scale totals.
    """
    from figdata.build_si_delta import delta_logp_by_nints

    scale_types = ("Vocal", "Instrumental", "Theory")
    hi_fitnesses = ("H_GP", "H_GFO", "H_HP", "I_HK", "I_SE", "I_BE")
    paper_fitness_names = {
        "H_GP": "Gill-Purves",
        "H_GFO": "Octave-Fifth",
        "H_HP": "Milne-Harrison-Pearce",
        "I_HK": "Hutchinson-Knopoff",
        "I_SE": "Sethares",
        "I_BE": "Berezovsky",
    }
    # Paper model names.
    model_paper_names = {
        "M_only": "Melody",
        "H_only": "Harmonicity /\nInterference",
        "H_IS": "Harmony",
        "MH_simplex": "Full",
    }
    # Line style per model.
    model_styles = {
        "M_only": {"color": "navy", "lw": 1.2, "ls": "--"},
        "H_only": {"lw": 0.8},
        "H_IS": {"lw": 0.8},
        "MH_simplex": {"lw": 0.8},
    }
    palette = plt.get_cmap("tab10").colors
    model_colors = {
        "M_only": "navy",
        "H_only": palette[0],
        "H_IS": palette[1],
        "MH_simplex": palette[2],
    }

    fig, axes = plt.subplots(len(hi_fitnesses), len(scale_types),
                            figsize=(13, 12), sharex=True)

    # Cache computed tables to avoid redundant disk I/O.
    table_cache = {}
    def _get_table(model, st, fitness):
        key = (model, st, fitness)
        if key not in table_cache:
            # fitness=None for M_only; fitness-dependent models use the row's fitness.
            fitness_arg = None if model == "M_only" else fitness
            table_cache[key] = delta_logp_by_nints(
                model, st, fitness=fitness_arg, m_only_source=m_only_source, redo=redo
            )
        return table_cache[key]

    def _xy(tbl):
        """(N_I, y) for one table, normalised per free step when `per_step`.

        The divisor is (N_I − 1), the simplex dimension, not N_I: the steps are
        constrained to sum to the scale range, so only N_I − 1 of them are
        free.  N_I = 1 has no free step and is dropped rather than divided by
        zero.
        """
        n = tbl["n_ints"].to_numpy(dtype=float)
        y = tbl["mean_delta_logp"].to_numpy(dtype=float)
        if per_step:
            with np.errstate(divide="ignore", invalid="ignore"):
                y = np.where(n > 1, y / (n - 1.0), np.nan)
        return n, y

    # Draw each panel in the grid.
    for row_idx, fitness in enumerate(hi_fitnesses):
        for col_idx, st in enumerate(scale_types):
            ax = axes[row_idx, col_idx]

            # Plot M_only on every panel (fitness-independent reference).
            tbl_m = _get_table("M_only", st, None)
            if len(tbl_m) > 0:
                n_m, y_m = _xy(tbl_m)
                ax.plot(n_m, y_m,
                       color=model_colors["M_only"], lw=1.2, ls="--",
                       label="Melody", zorder=2)

            # Plot the three fitness-dependent models at this row's fitness.
            for model in ["H_only", "H_IS", "MH_simplex"]:
                tbl = _get_table(model, st, fitness)
                if len(tbl) > 0:
                    n_v, y_v = _xy(tbl)
                    ax.plot(n_v, y_v,
                           color=model_colors[model], lw=0.8,
                           label=model_paper_names[model].replace("\n", " "),
                           zorder=3)

            ax.axhline(0, color="black", lw=0.6, ls="--", alpha=0.5, zorder=0)
            ax.tick_params(axis="y", labelsize=8)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)

            # Column titles on top row (scale types, big/bold, coloured).
            if row_idx == 0:
                ax.set_title(st, fontsize=12, fontweight="bold",
                           color=COL_ST[st])

            # Y-axis label only for leftmost column.
            if col_idx == 0:
                ax.set_ylabel(
                    "mean δ log P per\nstep interval, vs uniform" if per_step
                    else "mean δ log P per\nscale, vs uniform",
                    fontsize=9)

            # X-axis label only for bottom row.
            if row_idx == len(hi_fitnesses) - 1:
                ax.set_xlabel(r"Number of step intervals, $N_I$", fontsize=9)

    # Row labels on the left (fitness names, big/bold, rotated).
    for row_idx, fitness in enumerate(hi_fitnesses):
        ax = axes[row_idx, 0]
        ax.text(-0.35, 0.5, paper_fitness_names[fitness], transform=ax.transAxes,
               fontsize=10, fontweight="bold", va="center", ha="right", rotation=90)

    # Legend in a single location (top-right panel, e.g., row 0, col 2).
    ax_legend = axes[0, 2]
    handles, labels = ax_legend.get_legend_handles_labels()
    if handles:
        ax_legend.legend(handles=handles, labels=labels, frameon=False,
                        fontsize=9, loc="upper right")

    if out_path is None:
        out_path = Path(PATH_CACHE) / "figs" / "si_delta_vs_nints.pdf"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# SI — Fitness-parameter sensitivity: Milne-Harrison-Pearce (n, ρ) [S16] and the
# octave-fifth-window weight w [S28]
# ---------------------------------------------------------------------------
#
# Each H/I fitness function's own parameters (partial count / rolloff for
# Harrison-Pearce, Gaussian window width for the octave-fifth-family fitnesses)
# were picked by grid search, not fixed a priori.  These panels show that
# the fit isn't a knife-edge in that grid: `compare/summary`'s per-fitness
# evidence is already computed over the *full* (β, params) grid — nothing
# new to compute, just read the grid (`new_fig5._vs_uniform_grid`, the same
# per-scale reconstruction `compare/summary` itself uses) instead of only
# its best cell, and maximise over β (a nuisance parameter here, exactly as
# `aggregate_by_scale_type` does when it picks the best cell) to get a pure
# param-vs-param_value grid.

def make_si_param_sens_hp(
    out_path: Path | None = None, redo: bool = False,
    m_only_source: str = "canonical",
) -> Path:
    """SI (S16): δ log P vs Harrison-Pearce params across multiple H/I models.

    4×3 grid: one row per H/I fitness (H_HP, I_HK, I_SE, I_BE),
    columns are scale types (Vocal, Instrumental, Theory). For fitnesses with
    Harrison-Pearce-like parameters (n_partials, ρ), shows a heatmap
    x = ρ (rolloff), y = n_partials, colour = δ log P vs uniform maximised
    over β. Normalization is per-scale-type (not across all scale types),
    so each panel has its own vmin/vmax. Row labels (fitness names, big/bold)
    separate from y-axis. Column titles (scale types) big/bold at top.
    Uses H_only model throughout.
    """
    from figdata.llr_tables import _vs_uniform_grid
    from figs._common import SCALE_TYPES as _ALL_ST

    scale_types = _ALL_ST
    fitnesses = ("H_HP", "I_HK", "I_SE", "I_BE")
    fitness_labels = {
        "H_HP": "Milne-Harrison-Pearce",
        "I_HK": "Hutchinson-Knopoff",
        "I_SE": "Sethares",
        "I_BE": "Berezovsky",
    }
    model = "H_only"

    fig, axes = plt.subplots(len(fitnesses), len(scale_types), figsize=(13, 14))
    for i, fitness in enumerate(fitnesses):
        try:
            by_st, _frac, pnames, pvals, _beta_grid = _vs_uniform_grid(model, fitness, m_only_source)
        except (KeyError, ValueError):
            # Fitness not available or doesn't have the expected structure; skip this row.
            for j in range(len(scale_types)):
                ax = axes[i, j]
                ax.text(0.5, 0.5, "Not available", ha="center", va="center", fontsize=10)
                ax.set_xticks([])
                ax.set_yticks([])
            continue

        # Skip fitnesses that don't have n_partials/rho parameters (show placeholder).
        if "n_partials" not in pnames or "rho" not in pnames:
            for j in range(len(scale_types)):
                ax = axes[i, j]
                ax.text(0.5, 0.5, "No n/ρ params", ha="center", va="center", fontsize=10)
                ax.set_xticks([])
                ax.set_yticks([])
            continue

        i_n = pnames.index("n_partials")
        i_rho = pnames.index("rho")
        n_vals, rho_vals = pvals[i_n], pvals[i_rho]

        # Compute per-scale-type vmax (not global).
        grids = {}
        vmaxes = {}
        for st in scale_types:
            grid = np.asarray(by_st[st]["weighted_mean_log_lr"], dtype=float)
            # grid axes: 0 = β; axis (p+1) = parameter p (in pnames order).
            # Reduce to a 2-D (n_partials, rho) heatmap by maximising over β
            # and over any *other* parameter (some fitnesses carry extra params
            # beyond n/ρ, which would otherwise leave g with >2 dimensions).
            if np.isfinite(grid).any():
                keep = (i_n + 1, i_rho + 1)
                reduce_axes = tuple(ax for ax in range(grid.ndim) if ax not in keep)
                g = np.nanmax(grid, axis=reduce_axes)
                # Surviving axes keep their relative order; ensure (n, rho).
                if i_n > i_rho:
                    g = g.T
            else:
                g = np.full((len(n_vals), len(rho_vals)), np.nan)
            grids[st] = g
            if np.isfinite(g).any():
                vmaxes[st] = float(np.nanmax(g))
            else:
                vmaxes[st] = 1.0

        for j, st in enumerate(scale_types):
            ax = axes[i, j]
            g = grids[st]
            vmax = vmaxes[st]
            im = ax.imshow(g, aspect="auto", cmap="Blues", vmin=0, vmax=vmax,
                           interpolation="nearest", origin="lower")
            ax.set_xticks(range(len(rho_vals)))
            ax.set_xticklabels([str(v) for v in rho_vals], fontsize=8, rotation=45)
            ax.set_yticks(range(len(n_vals)))
            ax.set_yticklabels([str(v) for v in n_vals], fontsize=8)
            ax.set_xlabel(r"$\rho$" if i == len(fitnesses) - 1 else "", fontsize=9)
            # Y-axis label: just "$n$" (axis parameter).
            ax.set_ylabel(r"$n$", fontsize=9)
            # Column titles (scale type) at the top, big/bold.
            if i == 0:
                ax.set_title(st, fontsize=12, fontweight="bold",
                           color=COL_ST[st])
            # Row labels (fitness names, big/bold, rotated) separate from y-axis.
            if j == 0:
                ax.text(-0.35, 0.5, fitness_labels[fitness], transform=ax.transAxes,
                       fontsize=10, fontweight="bold", va="center", ha="right", rotation=90)
            cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label("δ log P", fontsize=8)
            cbar.ax.tick_params(labelsize=8)

    fig.tight_layout()

    if out_path is None:
        out_path = Path(PATH_CACHE) / "figs" / "si_param_sens_hp.pdf"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_si_param_sens_w(
    out_path: Path | None = None, redo: bool = False,
    model: str = "H_only", m_only_source: str = "canonical",
    fitnesses: tuple = ("H_GP", "H_GFO"),
) -> Path:
    """SI (S28): δ log P vs the octave-fifth-family window weight w.

    One panel per ScaleType, one line per fitness in ``fitnesses`` (default the
    two fitnesses with a single ``w`` parameter: Gill-Purves and octave-fifth).
    y = δ log P vs uniform maximised over β.
    """
    from figdata.llr_tables import _vs_uniform_grid
    from figs._common import FITNESS_LABELS, SCALE_TYPES as _ALL_ST

    scale_types = _ALL_ST
    palette = plt.get_cmap("tab10").colors
    colors = {c: palette[i % len(palette)] for i, c in enumerate(fitnesses)}

    fig, axes = plt.subplots(1, len(scale_types), figsize=(4.6 * len(scale_types), 4.2))
    for ax, st in zip(axes, scale_types):
        for c in fitnesses:
            by_st, _frac, pnames, pvals, _beta_grid = _vs_uniform_grid(model, c, m_only_source)
            i_w = pnames.index("w")
            w_vals = pvals[i_w]
            grid = np.asarray(by_st[st]["weighted_mean_log_lr"], dtype=float)  # (n_β, n_w)
            y = np.nanmax(grid, axis=0)
            ax.plot(w_vals, y, "-o", ms=4, color=colors[c], label=FITNESS_LABELS.get(c, c))
        ax.axhline(0, color="black", lw=0.6, ls="--", alpha=0.5)
        ax.set_title(st, fontsize=11, fontweight="bold")
        ax.set_xlabel("window weight, $w$")
        ax.set_ylabel("δ log P vs uniform (max over β)")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("δ log P vs uniform (max over β)")
    axes[0].legend(frameon=False, fontsize=8, loc="best")

    if out_path is None:
        out_path = Path(PATH_CACHE) / "figs" / "si_param_sens_w.pdf"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# SI — Random-fitness significance threshold (NS-E, L835)
# ---------------------------------------------------------------------------
#
# "Is every reported δ log P actually significant, or just an artefact of
# optimising β?"  Answered by the parametric-bootstrap null in
# `nulls.random_fitness` (three β=0-equivalent comparisons: uniform vs H_only,
# IS_only vs H_IS, M_only vs MH_simplex; null drawn from each comparison's β=0
# baseline).  This reads that cache, applies a Benjamini–Hochberg FDR correction
# across the whole table (many comparisons), prints raw *and* corrected
# p-values, and emits a .tex fragment carrying only the corrected p-values.





# ---------------------------------------------------------------------------
# SI — Melody-fit robustness across weighting schemes (NS-A, L1507)
# ---------------------------------------------------------------------------
#
# The canonical Melody fit (σ, L, I0) uses `strategy="region_scale"` — each
# scale's intervals weighted by (regional cap) x (1 / n_intervals), the
# combined correction for oversampled regions and note-count.  This panel
# checks the fit doesn't hinge on that specific choice: refit under two
# weaker weighting schemes and compare the three (σ, L, I0) triples with
# their bootstrap CIs.  Reuses `melody_inference.bootstrap_l1` (Method A,
# cluster bootstrap) exactly as the canonical fit is computed — no new
# fitting logic.
#
# NOTE — no cache: `bootstrap_l1` has no on-disk cache (unlike
# `objective_grid`/`load_objective_grid`), so every call to this figure
# re-runs three B=1000-replicate cluster bootstraps (a few minutes total).
# This is compute the *figure* triggers on demand, not something run here.





# ---------------------------------------------------------------------------
# SI — σ_perceive: interval-discrimination accuracy fit (S6)
# ---------------------------------------------------------------------------
#
# Rebuild of `per_var_zarate.pdf` (legacy `prod_percept_var/sdt_fit.py`):
# fits a signal-detection-theory accuracy curve
# ``P(correct | δI) = Φ(δI / (2σ))`` to the Zarate et al. (2013)
# interval-discrimination data (raw accuracy-vs-δI, `prod_percept_var/
# Perception/zarate_data/`) for four musician/roving conditions.  The
# fitted σ is per sdt_fit.py's own convention — a raw model parameter, not
# yet the corrected per-interval σ.
#
# What changed vs the legacy figure: `sigma_table.md`'s protocol §3e
# applies a ×√2 correction to every accuracy-curve-fit σ (converts the
# SDT-model σ to a per-interval σ comparable to the JND-based estimates,
# reconciled via `new_fig4.sigma_to_jnd`/`jnd_to_sigma`).  This figure
# applies that correction and annotates the corrected σ (matching
# `sigma_table.md`'s Zarate rows: 42.9 / 86.4 / 80.6 / 140.2 cents), and
# colours each condition by population per `new_fig4._PERCEPTION`
# (musician -> skilled, non-musician -> poor) instead of the legacy
# per-condition palette.
#
# Fit logic ported verbatim from `prod_percept_var/sdt_fit.py`
# (`get_sdt_accuracy`, `fit_accuracy`) per the plan's read-only-source
# rule; only the file path resolution changed (absolute, not CWD-relative).

_ZARATE_CONDITIONS = ("1a_mus", "1a_nonmus", "1b_mus", "1b_nonmus")
_ZARATE_POP = {  # condition -> new_fig4._PERCEPTION population key
    "1a_mus": "skilled", "1a_nonmus": "poor",
    "1b_mus": "skilled", "1b_nonmus": "poor",
}
_ZARATE_LABEL = {
    "1a_mus": "musician, fixed fundamental",
    "1a_nonmus": "non-musician, fixed fundamental",
    "1b_mus": "musician, roving fundamental",
    "1b_nonmus": "non-musician, roving fundamental",
}
_SIGMA_ACC_CORRECTION = np.sqrt(2.0)   # protocol §3e: accuracy-curve σ -> per-interval σ


def _zarate_accuracy_curve(dI: np.ndarray, sigma: float) -> np.ndarray:
    """SDT accuracy model, verbatim port of `sdt_fit.get_sdt_accuracy`."""
    from scipy.stats import norm
    return norm.cdf(dI / 2.0, 0, sigma)


def _fit_zarate_sigma(dI: np.ndarray, acc: np.ndarray) -> float:
    """Least-abs-deviation fit of the SDT σ, verbatim port of `sdt_fit.fit_accuracy`."""
    from scipy.optimize import minimize

    def _obj(coef):
        return float(np.abs(acc - _zarate_accuracy_curve(dI, coef[0])).sum())

    res = minimize(_obj, x0=[10.0], bounds=[(1.0, 200.0)])
    return float(res.x[0])


def make_si_sigma_perceive(out_path: Path | None = None, redo: bool = False) -> Path:
    """SI (S6): σ_perceive — Zarate et al. interval-discrimination fit.

    Accuracy (% correct) vs interval difference δI, one curve per
    musician x roving-fundamental condition, coloured by population
    (skilled/poor, per `new_fig4._PERCEPTION`).  Prints the fitted raw σ
    and the √2-corrected per-interval σ for all four conditions to stdout;
    the four accuracy-curve fits are unchanged.
    """
    from figs.fig3 import _COL_POP

    curves = load_perception_curves()

    fig, ax = plt.subplots(figsize=(7.5, 5))
    dI_smooth = np.linspace(1, 200, 400)

    # Collect σ values for printing to stdout.
    sigma_results = []
    for cond in _ZARATE_CONDITIONS:
        dI, acc_pct = curves[cond]
        acc = acc_pct / 100.0
        sigma_sdt = _fit_zarate_sigma(dI, acc)
        sigma_cents_corrected = sigma_sdt * _SIGMA_ACC_CORRECTION

        sigma_results.append({
            "condition": cond,
            "label": _ZARATE_LABEL[cond],
            "sigma_raw": float(sigma_sdt),
            "sigma_corrected": float(sigma_cents_corrected),
        })

        pop = _ZARATE_POP[cond]
        color = _COL_POP[pop]
        marker = "o" if "1a" in cond else "^"
        ax.plot(dI, acc_pct, marker, color=color, ms=6, mfc="none",
                label=_ZARATE_LABEL[cond])
        ax.plot(dI_smooth, _zarate_accuracy_curve(dI_smooth, sigma_sdt) * 100,
               "-", color=color, lw=1.3, alpha=0.8)

    ax.set_xlabel(r"Interval difference, $\delta I$ (cents)")
    ax.set_ylabel("Accuracy (% correct)")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    if out_path is None:
        out_path = Path(PATH_CACHE) / "figs" / "si_sigma_perceive.pdf"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    # Print fitted σ values to stdout.
    print("\n=== Zarate et al. interval-discrimination σ values (S6) ===")
    for res in sigma_results:
        print(f"  {res['label']:<40s} σ_raw={res['sigma_raw']:6.1f} σ_corrected={res['sigma_corrected']:6.1f} cents")

    return out_path


# ---------------------------------------------------------------------------
# SI — σ_produce: singing interval-size support (S5) — PARTIAL, see note
# ---------------------------------------------------------------------------
#
# The legacy S5 (`prod_var.pdf`, `MinimalFigs/Src/prod_variance.py::csd`) is
# a Gaussian-mixture fit to raw Choral Singing Dataset melodic-interval
# audio annotations.  That raw dataset and the code that reads it
# (`process_raw_data.process_csd`, imported from
# `/home/johnmcbride/projects/TranscriptionValidation/Src` — a path on a
# machine this project no longer has access to) are **not present anywhere
# under this repo**; there is no histogram to refit.
#
# What *is* available: `sigma_table.md`'s already-synthesised per-study σ
# point values (Devaney 2011, Scherbaum/Erkomaishvili, Mauch 2014 for
# "skilled"/professional; Pfordresher & Brown for "poor"-pitch), already
# encoded in `new_fig4._SINGING`.  This renders those points/bands directly
# — a support panel, not a histogram+GMM.  If the true histogram+GMM panel
# is wanted, the Choral Singing Dataset annotations need to be re-supplied
# under `prod_percept_var/` (flagged in the completion report; not
# fabricated here).



# ---------------------------------------------------------------------------
# SI — H/I interval-scoring examples (B3)
# ---------------------------------------------------------------------------
#
# Show how H/I models score intervals across the interval range. Top row
# shows two models with single parameters (Gill-Purves w, Octave-Fifths w).
# Below is a 3×3 grid showing four models (H_HP, I_HK, I_SE, I_BE) with
# varying n ∈ {2, 5, 10} (rows) and ρ ∈ {1, 3, 6} (columns), overlayed
# on each subplot.

def make_si_hi_scoring_examples(out_path: Path | None = None, redo: bool = False) -> Path:
    """SI (B3): H/I interval-scoring profiles across parameter ranges.

    Shows how Harmonicity and Interference models score intervals across
    the range [0, 2400] cents. Top row: Gill-Purves and Octave-Fifths with
    their single parameter w varied. Below: 3×3 grid varying n_partials
    and ρ, overlaying Harrison-Pearce, Hutchinson-Knopoff, Sethares, and
    Berezovsky. Fixed f0 = 1000 Hz.

    Score curves come from the cached `figdata.build_hi_scoring_examples`
    builder (not `fitness_functions` directly) — this is the only SI figure that
    illustrates raw fitness-function shapes, so it is cached like any other
    figure-data source rather than importing the fitness machinery here.
    """
    from figdata.build_hi_scoring_examples import (
        IMAX, N_VALS, RHO_VALS, W_VALS, build_hi_scoring_examples,
    )

    n_vals, rho_vals, w_vals = N_VALS, RHO_VALS, W_VALS
    data = build_hi_scoring_examples(redo=redo)
    cents_grid = np.arange(len(next(iter(data["gill_purves"].values()))))

    palette = plt.get_cmap("tab10")
    color_gp = palette(0)
    color_of = palette(1)
    color_hp = palette(2)
    color_hk = palette(3)
    color_se = palette(4)
    color_be = palette(5)

    # Create figure: 1 row for GP + OF, then 3 rows × 3 cols for parameter grids.
    fig = plt.figure(figsize=(14, 12))
    gs = fig.add_gridspec(5, 3, height_ratios=[1, 0.2, 1.2, 1.2, 1.2], hspace=0.35, wspace=0.3)

    # Top row: Gill-Purves and Octave-Fifths (share the first row across 2 columns).
    ax_gp = fig.add_subplot(gs[0, 0])
    ax_of = fig.add_subplot(gs[0, 1])

    for w in w_vals:
        ax_gp.plot(cents_grid, data["gill_purves"][w], lw=1, label=f"w={w}", alpha=0.7)
    ax_gp.set_title("Gill-Purves", fontsize=11, fontweight="bold")
    ax_gp.set_xlabel("Interval (cents)")
    ax_gp.set_ylabel("Harmonicity score")
    ax_gp.legend(fontsize=8, loc="best", ncol=2, frameon=False)
    ax_gp.spines["top"].set_visible(False)
    ax_gp.spines["right"].set_visible(False)

    for w in w_vals:
        ax_of.plot(cents_grid, data["oct_fifth"][w], lw=1, label=f"w={w}", alpha=0.7)
    ax_of.set_title("Octave+Fifth", fontsize=11, fontweight="bold")
    ax_of.set_xlabel("Interval (cents)")
    ax_of.set_ylabel("Harmonicity score")
    ax_of.legend(fontsize=8, loc="best", ncol=2, frameon=False)
    ax_of.spines["top"].set_visible(False)
    ax_of.spines["right"].set_visible(False)

    # 3×3 grid: n_partials (rows) × ρ (columns), overlaying 4 models.
    # Fitness paper names for the legend.
    fitness_paper_names_grid = {
        "H_HP": "Milne-Harrison-Pearce",
        "I_HK": "Hutchinson-Knopoff",
        "I_SE": "Sethares",
        "I_BE": "Berezovsky",
    }

    for i, n in enumerate(n_vals):
        for j, rho in enumerate(rho_vals):
            ax = fig.add_subplot(gs[i + 2, j])

            # Cached scores for the 4 models at this (n, ρ) combination.
            cell = data["grid"][(n, rho)]

            ax.plot(cents_grid, cell["H_HP"], lw=0.9, color=color_hp,
                   label=fitness_paper_names_grid["H_HP"], alpha=0.8)
            ax.plot(cents_grid, cell["I_HK"], lw=0.9, color=color_hk,
                   label=fitness_paper_names_grid["I_HK"], alpha=0.8)
            ax.plot(cents_grid, cell["I_SE"], lw=0.9, color=color_se,
                   label=fitness_paper_names_grid["I_SE"], alpha=0.8)
            ax.plot(cents_grid, cell["I_BE"], lw=0.9, color=color_be,
                   label=fitness_paper_names_grid["I_BE"], alpha=0.8)

            # Remove per-subplot titles; they are now encoded in row/column labels.
            ax.set_xlim(0, IMAX)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            # Column headers: ρ values on top row (big/bold).
            if i == 0:
                ax.text(0.5, 1.12, f"ρ = {rho}", transform=ax.transAxes,
                       fontsize=11, fontweight="bold", ha="center", va="bottom")

            if i == 2:  # Bottom row.
                ax.set_xlabel("Interval (cents)", fontsize=9)
            if j == 0:  # Left column.
                ax.set_ylabel("Score", fontsize=9)

            # Row labels: n values on left (big/bold, rotated).
            if j == 0:
                ax.text(-0.25, 0.5, f"n = {n}", transform=ax.transAxes,
                       fontsize=11, fontweight="bold", va="center", ha="right", rotation=90)

            # Legend once in the top-left panel (bigger, all models).
            if i == 0 and j == 2:
                ax.legend(fontsize=9, loc="upper left", frameon=False,
                         title_fontsize=9, bbox_to_anchor=(1.2, 0.0))

    if out_path is None:
        out_path = Path(PATH_CACHE) / "figs" / "si_hi_scoring_examples.pdf"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ===========================================================================
# SI figure — harmonic-interval COUNTS by {n_ints, region}
# ===========================================================================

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
    _INT_TYPES = ("4th", "5th", "8ve")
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


def _harmonic_tables(
    df: pd.DataFrame,
    harmonic_counts: pd.DataFrame,
    x_var: str,
    x_order: list,
    rate: bool,
) -> dict:
    """Per-ScaleType ``(values, counts)`` matrices for one heatmap block.

    Split out from the painter so a caller drawing several blocks can pool
    every block's values into ONE colour scale before anything is drawn (see
    `_harmonic_colour_scale`).

    Parameters
    ----------
    x_var   : column to bin columns on — ``"Region"`` or ``"n_ints"``.
    x_order : ordered column keys (region codes or integer n_ints).
    rate    : per-scale rate (count / n_pairwise) vs raw count.
    """
    cols = ["ScaleID", "n_pairwise"] + list(_COUNT_COL.values())
    merged = df.merge(harmonic_counts[cols], on="ScaleID", how="left")
    merged = merged.loc[~merged["ScaleID"].isin(_EXCLUDED_SCALE_IDS)].copy()

    # Region-cap weight per scale (one ScaleType's weights are non-zero at a
    # time; summing the three disjoint vectors tags each row with its own
    # type's weight).  Uniform within a region, capped across regions.
    w = np.zeros(len(merged), dtype=float)
    for st in SCALE_TYPES:
        w = w + regional_weights(merged, st, nmax=20)
    merged["_w"] = w

    return {
        st: _harmonic_cell_table(
            merged.loc[merged["ScaleType"] == st], x_var, x_order, rate)
        for st in SCALE_TYPES
    }


def _harmonic_colour_scale(
    blocks: list, rate: bool, discrete: bool,
    threshold: int = _HEATMAP_MIN_COUNT,
):
    """One cell→RGB map shared by *every* block in ``blocks``.

    Sharing is the whole point.  The two blocks of `make_si_harmonic_counts`
    plot the same quantity, so a single colourbar has to describe both — but
    this code used to normalise each block over its own cells, which silently
    gave the halves different scales (by-region topped out at 5.0 where by-N_I
    reached 5.8) and left the one colourbar wrong for whichever block did not
    draw it.  Pooling the values here is what makes the shared colourbar
    honest.

    ``blocks`` is a list of ``{ScaleType: (vals, counts)}`` dicts.  Returns
    ``(colour_of, norm, band_rgb)``; ``norm`` is None in discrete mode and
    ``band_rgb`` is None in continuous mode.
    """
    edges = _RATE_EDGES if rate else _COUNT_EDGES

    if discrete:
        # `searchsorted(edges, v, "right")` → bracket index 0..len(edges);
        # colours sampled to exactly that many brackets (no desync possible).
        # Brackets are fixed constants, so they're shared across blocks anyway.
        band_rgb = _bracket_colors(len(edges) + 1)

        def colour_of(v):
            """Map cell value to colour from the discrete bracket set."""
            return band_rgb[int(np.searchsorted(edges, v, side="right"))]

        return colour_of, None, band_rgb

    # Continuous: normalise over the *displayed* cells of every block (drop
    # the under-sampled columns so the scale isn't stretched by cells we hatch
    # out anyway).
    shown = np.concatenate([
        vals[:, counts >= threshold].ravel()
        for block in blocks for vals, counts in block.values()
    ])
    shown = shown[np.isfinite(shown)]
    vmin = float(shown.min()) if shown.size else 0.0
    vmax = float(shown.max()) if shown.size else 1.0
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    def colour_of(v):
        """Map cell value to colour from the continuous colormap."""
        return _HEATMAP_CMAP(norm(v))[:3]

    return colour_of, norm, None


def _newfig3_harmonic_heatmap(
    axes: Iterable,
    tables: dict,
    x_order: list,
    x_labels: list,
    colour_of,
    threshold: int = _HEATMAP_MIN_COUNT,
) -> None:
    """Paint the 3-panel harmonic heatmap (one panel per ScaleType).

    Pure rendering: takes the matrices from `_harmonic_tables` and the shared
    colouriser from `_harmonic_colour_scale`, and draws.  It deliberately owns
    no colour scale and no legend of its own — those belong to the caller,
    which is the only place that can see all the blocks at once.

    Parameters
    ----------
    tables    : ``{ScaleType: (vals, counts)}`` from `_harmonic_tables`.
    x_labels  : tick labels matching ``x_order``.
    colour_of : cell value → RGB triple.
    threshold : hatch columns backed by fewer than this many scales.
    """
    _INT_TYPES = ("4th", "5th", "8ve")
    for ax, st in zip(list(axes), SCALE_TYPES):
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


def _harmonic_legend(
    fig, axes: list, rate: bool, discrete: bool, norm, band_rgb,
) -> None:
    """The figure's single colour key, describing every panel in ``axes``.

    ``axes`` must be *all* the painted panels: passing the full list is what
    centres the colourbar on their union, so it reads as applying to the whole
    figure rather than to the row it happens to sit beside.
    """
    edges = _RATE_EDGES if rate else _COUNT_EDGES
    # The cell statistic is a weighted mean over scales of a per-scale count
    # of matching intervals (`build_harmonic.count_*` counts every matching
    # interval in the scale, and reaches 14) — NOT a number of scales, and not
    # a fraction of them.
    label = ("Mean fraction of interval pairs matching, per scale" if rate
             else "Mean number of matching intervals per scale")
    fmt = lambda x: f"{x:g}"
    hatch_swatch = Patch(facecolor="white", edgecolor="k", hatch="//",
                         label="Too few data")

    if discrete:
        handles = [
            Patch(facecolor=color, edgecolor="k", label=lab)
            for color, lab in _band_legend_entries(edges, band_rgb, fmt)
        ]
        handles.append(hatch_swatch)
        fig.legend(
            handles=handles, title=label,
            loc="lower center", bbox_to_anchor=(0.5, -0.05),
            ncol=len(handles), frameon=False, fontsize=8, handlelength=1.0,
            columnspacing=1.0,
        )
        return

    # One colourbar for every panel, vertically centred across the rows.
    # `shrink` keeps it clear of the outermost panels' tick labels.
    sm = ScalarMappable(norm=norm, cmap=_HEATMAP_CMAP)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=axes, fraction=0.02, pad=0.03,
                      location="right", shrink=0.55, aspect=30)
    cb.set_label(label, fontsize=9)
    cb.ax.tick_params(labelsize=8)
    fig.legend(
        handles=[hatch_swatch], loc="lower center",
        bbox_to_anchor=(0.5, -0.02), frameon=False, fontsize=10,
        handlelength=1.0,
    )


def make_si_harmonic_counts(
    out_path: Path | None = None, redo: bool = False, save: bool = False,
    tol: int = 25, discrete: bool = False,
):
    """SI figure: 4th/5th/8ve counts by region (top) and n_ints (bottom).

    One big plot, six heatmaps (2 blocks × 3 ScaleTypes), region-weighted,
    count only. Two rows: top = by Region, bottom = by Scale Size (n_ints).
    Row labels (big/bold, rotated) separate from y-axis.

    Each cell is the region-weighted **mean number of intervals within ±tol of
    the target** (4th/5th/8ve) **per scale** — not a count of scales, and not a
    fraction of them: `build_harmonic.count_*` counts every matching interval
    in a scale and runs up to 14.

    Both blocks share ONE colour scale and ONE colourbar, centred across the
    two rows (see `_harmonic_colour_scale` — normalising the blocks separately
    used to make that single colourbar wrong for the top block).  ``discrete``
    toggles brackets vs continuous gradient; ``tol`` is the ± acceptance window
    (cents).  ``save=False`` (default) returns the live Figure for ipython;
    ``pipeline.py figs`` forces ``save=True``.
    """
    with stage("figs.si_harmonic_counts"):
        df = load_all_scales()
        harmonic_counts = build_harmonic_counts(redo=redo, tol=tol)

        fig, axes = plt.subplots(2, 3, figsize=(15, 7))
        axes_reg, axes_nin = axes[0], axes[1]

        reg_order = list(REGION_FULL.keys())
        reg_labels = [REGION_FULL[r].replace(" ", "\n") for r in reg_order]
        nin_order = list(range(2, _HEATMAP_N_MAX + 1))
        nin_labels = [str(n) for n in nin_order]

        # Build both blocks *before* drawing, so the colour scale can be
        # pooled over every cell either block will show.
        tbl_reg = _harmonic_tables(df, harmonic_counts, "Region", reg_order,
                                   rate=False)
        tbl_nin = _harmonic_tables(df, harmonic_counts, "n_ints", nin_order,
                                   rate=False)
        colour_of, norm, band_rgb = _harmonic_colour_scale(
            [tbl_reg, tbl_nin], rate=False, discrete=discrete)

        # Top block — by Region.
        _newfig3_harmonic_heatmap(axes_reg, tbl_reg, reg_order, reg_labels,
                                  colour_of)
        # Bottom block — by n_ints.
        _newfig3_harmonic_heatmap(axes_nin, tbl_nin, nin_order, nin_labels,
                                  colour_of)
        for ax in axes_nin:
            ax.set_xlabel(r"Number of step intervals, $N_I$")
            # Drop the redundant ScaleType titles on the bottom block.
            ax.set_title("")

        # Add row labels: "Region" on top-left, "Scale Size" on bottom-left.
        axes_reg[0].text(-0.28, 0.5, "Region", transform=axes_reg[0].transAxes,
                        fontsize=12, fontweight="bold", va="center", ha="right", rotation=90)
        axes_nin[0].text(-0.28, 0.5, "Scale Size", transform=axes_nin[0].transAxes,
                        fontsize=12, fontweight="bold", va="center", ha="right", rotation=90)

        # Space the panels BEFORE the colourbar: `fig.colorbar(ax=...)` sizes
        # itself from the axes' positions, so a later `subplots_adjust` would
        # move the panels out from under it.
        fig.subplots_adjust(hspace=0.55, wspace=0.25, right=0.88)
        _harmonic_legend(fig, list(axes_reg) + list(axes_nin),
                         rate=False, discrete=discrete, norm=norm,
                         band_rgb=band_rgb)
    return finish(fig, out_path, save, "si_harmonic_counts.pdf")


# ===========================================================================
# SI — JSD best-fit distribution overlays (moved verbatim from jsd_fit_fig.py)
# ===========================================================================

# Scale-type display names; identity today, kept as a dict so the axis
# labels have one place to change if the paper ever renames a scale type.
_ST_LABEL = {"Vocal": "Vocal", "Instrumental": "Instrumental", "Theory": "Theory"}

_OBS_TITLE = {"steps": "step sizes", "degrees": "scale degrees",
              "intervals": "scale intervals"}


def make_jsd_fit_curves(
    observable: str = "steps", *,
    smooth_bw: float = 22.0,
    cache_root: Optional[Path] = None,
    save: bool = False,
    out_path: Optional[Path] = None,
    redo: bool = False,
):
    """3×3 (hypothesis × ScaleType) grid of best-fit distribution overlays.

    Each subplot draws 9 narrow lines on the observable's cent grid: empirical,
    null, Melody, and the 6 H/I models — every predicted curve taken from the
    genpop dist cache at the **evolutionary** (maximum-likelihood) best-fit β
    from `Cache/summary/best_params.yaml`, mixed over n_ints and smoothed *per
    curve* with ``gaussian_kde`` at ``bw_method=smooth_bw`` (each curve by
    ``bw·its own std``).  null = H_only@β≈0 (uniform reference);
    Melody = MH_simplex@β≈0 (= M_only) — both fitness-independent references sit
    at β≈0 by construction.  Big canvas + thin lines for zooming.
    """
    if observable not in _OBS_TITLE:
        raise ValueError(f"observable must be one of {tuple(_OBS_TITLE)}")
    from config import build_model, load_fitnesses, load_hypotheses, load_defaults
    from genpop.jsd_fit import empirical_hist_and_weights
    from genpop.population_cache import kept_beta_grid
    from genpop.population_distributions import GRID_BOUNDS, mixed_model_pmf

    bp = load_best_params_lenient()
    fitnesses_yaml = load_fitnesses(include_disabled=True)
    hyps_yaml = load_hypotheses(include_disabled=True)
    lo, hi = GRID_BOUNDS[observable]
    grid = np.arange(lo, hi + 1)
    beta0_idx = kept_beta_grid()[0][0]              # lowest kept grid index (β≈0.01)
    fitness_cmap = plt.get_cmap("tab10")

    def _params(st, fitness, hyp):
        return ((bp.get(st, {}).get(fitness, {}).get(hyp) or {}).get("params")) or {}

    def _beta_index(st, fitness, hyp):
        """Evolutionary best-fit β index for one (ScaleType, fitness, hypothesis).

        Read from `best_params.yaml` — the same maximum-likelihood fit the main
        text's δ log P quotes — so the curve and the headline number describe
        the *same* fitted model.  Deliberately NOT the JSD best fit in
        `genpop_jsd_fit/results.yaml`: that optimises a different objective and
        can land on a very different β (Vocal/H_IS/Octave-Fifth is β index 27
        by likelihood vs 0 — i.e. no selection at all — by JSD).

        `kept_beta_grid` indices are positions in the full LLR β grid, so this
        index addresses the genpop distribution cache directly with no
        remapping; every fitted cell is present in that cache because the
        population builder forces each cell's best-fit β into its grid.
        """
        bi = ((bp.get(st, {}).get(fitness, {}).get(hyp) or {}).get("beta_index"))
        return None if bi is None else int(bi)

    def _curve(fitness, hyp, st, beta_index, Wn, bw):
        if f"{hyp}_{st}" not in hyps_yaml or fitness not in fitnesses_yaml:
            return None
        model = build_model(fitnesses_yaml[fitness], hyps_yaml[f"{hyp}_{st}"])
        params = _params(st, fitness, hyp)
        # No best_params for this cell → can't locate its dist; skip the line.
        if any(k not in params for k in model.param_names):
            return None
        _, pmf, _ = mixed_model_pmf(
            observable=observable, model=model, params=params,
            n_weights=Wn, beta_index=int(beta_index), cache_root=cache_root)
        return kde_smooth(pmf, grid, bw)

    def _ref(hyp_family, st, Wn, bw):
        """null (H_only@β0) / Melody (MH_simplex@β0): first fitness with a cell."""
        for fitness in FITNESSES:
            c = _curve(fitness, hyp_family, st, beta0_idx, Wn, bw)
            if c is not None:
                return c
        return None

    fig, axes = plt.subplots(3, 3, figsize=(17, 13), sharex=True)
    handles_labels = None
    for col, st in enumerate(SCALE_TYPES):
        emp_hist, Wn = empirical_hist_and_weights(st, observable)
        # Each curve smoothed by gaussian_kde at bw_method=smooth_bw (per-curve
        # bandwidth = smooth_bw · that curve's own std).
        emp = kde_smooth(emp_hist, grid, smooth_bw)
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
            for ci, fitness in enumerate(FITNESSES):
                beta_index = _beta_index(st, fitness, hyp)
                if beta_index is None:
                    continue          # cell never fitted → nothing to draw
                curve = _curve(fitness, hyp, st, beta_index, Wn, smooth_bw)
                if curve is None:
                    continue          # no cached distribution for this cell
                curve = curve / curve.sum()
                ax.plot(grid, curve, color=fitness_cmap(ci), lw=0.7,
                        label=FITNESS_LABELS[fitness], zorder=5)
            if row == 0:
                # Column title: scale type (big/bold).
                ax.set_title(_ST_LABEL[st], fontsize=13, fontweight="bold")
            if col == 0:
                # Row label: model family (separate from y-axis label, big/bold).
                ax.text(-0.28, 0.5, MODEL_LABELS[hyp], transform=ax.transAxes,
                        fontsize=11, fontweight="bold", va="center", ha="right", rotation=90)
                ax.set_ylabel(f"P({observable[:-1]})", fontsize=10)
            if row == 2:
                ax.set_xlabel(f"{_OBS_TITLE[observable]} (cents)", fontsize=10)
            ax.set_xlim(0, hi)
            ax.tick_params(labelsize=9)
            ax.grid(True, alpha=0.25)
            if handles_labels is None and ax.get_legend_handles_labels()[0]:
                handles_labels = ax.get_legend_handles_labels()

    ax.set_xlim(0, min(ax.get_xlim()[1], 1700))

    if handles_labels is not None:
        fig.legend(*handles_labels, loc="lower center", ncol=5, fontsize=10,
                   frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.05, 1, 0.98))
    return finish(fig, out_path, save, f"jsd_fit_curves_{observable}.pdf")


def make_jsd_curves_steps(save: bool = False, **kw):
    """SI: best-fit distribution overlays for step sizes.

    Convenience wrapper around make_jsd_fit_curves("steps"). See that
    function for details. Plots empirical, null, and model distributions
    at the evolutionary β from best_params.yaml.
    """
    return make_jsd_fit_curves("steps", save=save, **kw)




def make_jsd_curves_intervals(save: bool = False, **kw):
    """SI: best-fit distribution overlays for scale intervals.

    Convenience wrapper around make_jsd_fit_curves("intervals"). See that
    function for details. Plots empirical, null, and model distributions
    at the evolutionary β from best_params.yaml.
    """
    return make_jsd_fit_curves("intervals", save=save, **kw)

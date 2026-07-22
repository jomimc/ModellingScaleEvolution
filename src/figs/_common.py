"""Shared style, labels, and utilities for figure rendering.

The one home for what used to be copy-pasted across the figure modules: `finish`
existed in four near-identical copies, the scale-type palette in three, and
`SCALE_TYPES` in eight.  Everything here is lifted verbatim from those copies, so
the figures render byte-identically to the pre-restructure output (verified by
pixel diff).

Rule of thumb for what belongs here: **presentation**.  Colours, paper-facing
labels, the save/return switch, and small plotting utilities.  Anything that
reads a cache or computes a number belongs in `figdata/` instead — that split is
what lets `figs/` modules avoid importing each other.

Sources (all now archived under `old_modules/`, one number lower than the paper
figure they built): new_fig3 -> fig2, new_fig4 -> fig3, new_fig5 -> fig4, plus
jsd_fit_fig.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import PATH_CACHE
from log import info


# ===========================================================================
# Scale type and region labels
# ===========================================================================

SCALE_TYPES: Tuple[str, ...] = ("Vocal", "Instrumental", "Theory")

# Seaborn colorblind palette indices 2, 3, 4 — must stay byte-identical
# (fig2.svg was hand-edited against these exact colours).
COL_ST = {
    st: c for st, c in zip(
        SCALE_TYPES,
        np.array(sns.color_palette("colorblind"))[[2, 3, 4]],
    )
}

REGION_FULL = {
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


# ===========================================================================
# Model and fitness labels (paper-facing names)
# ===========================================================================

# The six Harmony/Interference fitness functions (the H/I "model" hyperparameter),
# in display order (harmonicity first, then interference), with paper labels.
FITNESSES: Tuple[str, ...] = ("H_GP", "H_GFO", "H_HP", "I_HK", "I_SE", "I_BE")

# Paper fitness labels — these must match the prose in main.tex / supplement.tex.
#
# Three competing versions of this dict existed before the restructure and they
# disagreed.  The one in new_fig5 (which fed paper Fig 4) rendered H_HP as
# "Harrison-Pearce" and used en-dashes; the paper writes "Milne-Harrison-Pearce"
# with plain hyphens, 26 times, and never "Harrison-Pearce".  So the values below
# are the jsd_fit_fig / si_figs version, which si_figs had already been
# overriding locally for exactly this reason.  Checked against the .tex; do not
# "tidy" the hyphens into en-dashes.
#
# The stale dict did reach one *cited* figure: si_param_sens_w (S28) drew its
# legend from it and rendered "octave–fifth" (lowercase, en-dash) where the paper
# writes "Octave-Fifth".  Consolidating here fixed that legend; the figure's
# numbers and axes are unchanged.  Paper Fig 4 was unaffected — it only passed
# these labels to a stdout log line, never to the canvas.
FITNESS_LABELS: Dict[str, str] = {
    "H_GP": "Gill-Purves",
    "H_GFO": "Octave-Fifth",
    "H_HP": "Milne-Harrison-Pearce",
    "I_HK": "Hutchinson-Knopoff",
    "I_SE": "Sethares",
    "I_BE": "Berezovsky",
}

# Models scored against the null, with their paper-facing row labels.
# Code names are internal shorthand (see the code-vs-paper-model-names memory);
# the labels marked "provisional" are not yet settled in the paper.
MODEL_LABELS: Dict[str, str] = {
    "IS_only":    "Interval\nSpacing",
    "MC_only":    "Motor Constraint",
    "M_only":     "Melody",
    "H_only":     "Harmonicity /\nInterference",
    "H_IS":       "Harmony",
    "MH_simplex": "Full",              # provisional
    "MH_legacy":  "Full (legacy)",     # provisional: direct-ratio MH (pE_step)
}

# Fitness-dependent models (those whose LLR depends on the chosen H/I fitness).
MODELS: Tuple[str, ...] = ("H_only", "H_IS", "MH_simplex")
ALL_HYPS: Tuple[str, ...] = MODELS + ("M_only", "IS_only")

# Default models for rendering (all fitness-related + fitness-independent).
DEFAULT_MODELS: Tuple[str, ...] = ("H_only", "IS_only", "H_IS", "M_only", "MH_simplex")

# x-axis groupings for the harmony/overtone SI comparison, labelled with the
# paper's model names (code keys H_only / H_IS / MH_simplex map onto the
# paper's Harmonicity/Interference, Harmony and Full models). (result-key, paper label).
OVERTONE_COLS = [
    ("H_only_vs_uniform",     "Harmonicity / Interference"),
    ("H_IS_vs_uniform",       "Harmony"),
    ("MH_simplex_vs_uniform", "Full"),
]

# Models that depend on the H/I fitness parameter (used in rendering logic).
FITNESS_DEP_MODELS = frozenset({"H_only", "H_IS", "MH_simplex", "MH_legacy"})


# ===========================================================================
# Helper functions
# ===========================================================================

def interval_df(df) -> pd.DataFrame:
    """Long-form (Int, ScaleType, n_ints, Region) per step interval, in semitones.

    Lifted verbatim from the module that is now fig2.py.
    """
    rows = []
    for ints, st, n_ints, reg in zip(
        df["Ints"], df["ScaleType"], df["n_ints"], df["Region"],
    ):
        for x in ints:
            rows.append((x / 100.0, st, n_ints, reg))
    return pd.DataFrame(rows, columns=["Int", "ScaleType", "n_ints", "Region"])


def light_shade(c) -> tuple:
    """Blend a matplotlib color 50% toward white.

    Lifted verbatim from the module that is now fig2.py.
    """
    rgb = np.array(mcolors.to_rgb(c))
    return tuple(0.5 * rgb + 0.5)


def clean_spines(ax) -> None:
    """Remove top and right spines from a matplotlib axis.

    Lifted verbatim from the module that is now fig2.py.
    """
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def weighted_quantile(v: np.ndarray, w: np.ndarray, q) -> float:
    """Weighted quantile(s) ``q`` of values ``v`` with weights ``w``.

    Lifted verbatim from the module that is now fig2.py.

    Argument order is ``(values, weights, quantiles)``.  The module that is now
    fig3.py had a second copy taking ``(values, quantiles, weights)`` — same
    maths, arguments swapped.  That one is gone and its call sites were
    rewritten to this order; if you are porting old code, check the order.
    """
    v = np.asarray(v, float); w = np.asarray(w, float)
    o = np.argsort(v)
    v, w = v[o], w[o]
    cw = (np.cumsum(w) - 0.5 * w) / w.sum()      # midpoint-rule CDF
    return np.interp(q, cw, v)


def weighted_boxen_sample(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Deterministic weighted expansion of a sample for a boxen plot.

    ``seaborn.boxenplot`` has no ``weights=`` argument, so to draw a boxen
    of a *weighted* distribution we repeat each value a number of times
    proportional to its weight.  The total count is kept ≈ the raw sample
    size, so the letter-value depth (and hence the visual) stays comparable
    to the previous unweighted boxen.  Values with zero / non-finite weight
    drop out.  Deterministic (no RNG) so the figure is reproducible.

    Lifted verbatim from the module that is now fig2.py.
    """
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    if v.size == 0 or w.sum() <= 0:
        return v
    reps = np.rint(w / w.sum() * v.size).astype(int)
    return np.repeat(v, np.maximum(reps, 0))


def finish(fig, out_path: Path | None, save: bool, default_name: str):
    """Either persist the figure or hand it back live.

    The ``save`` switch is what lets the same entry point serve the
    pipeline and an interactive ipython session:

      * ``save=True``  (forced by ``pipeline.py figs``) — write the PDF,
        close the figure, and return its ``Path`` so the CLI can log it.
      * ``save=False`` (the default, for ipython) — do *not* save or
        close; return the live ``Figure`` so it can be inspected and
        tweaked without leaving stray files or a closed canvas.

    Lifted from new_fig3._finish (the best-documented copy).
    Bug fix: new_fig5._finish returned None instead of the path.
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

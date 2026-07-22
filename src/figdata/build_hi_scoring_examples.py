"""figdata builder for the H/I scoring-example illustration panels (SI B3).

`si_figs.make_si_hi_scoring_examples` shows how each Harmonicity/Interference
fitness function scores intervals across [0, 2400) cents, for a fixed grid of
illustrative parameter values. This is the *only* place a `figs/` module used
to reach into `fitness_functions` directly; that direct import dragged the whole
normalization/precompute stack into si_figs' transitive closure. This module
is the cached-artifact seam so the figure only ever talks to `figdata`.

The computation is cheap (a handful of closed-form arrays, no Monte Carlo),
so caching is about the de-jumping boundary, not performance.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from cache import load_or_compute

# Illustrative parameter grid — fixed by the figure design, not derived from
# any fit. Kept here (not duplicated in si_figs.py) as the single source of
# truth for both the computation and the plot's row/column loop.
IMAX: int = 1250
F0: float = 1000.0
N_VALS: Tuple[int, ...] = (3, 6, 12)
RHO_VALS: Tuple[int, ...] = (1, 3, 6)
W_VALS: Tuple[int, ...] = (5, 10, 20, 40)


def _norm_score(score: np.ndarray) -> np.ndarray:
    """(score - min) / std — puts every model on a comparable illustrative scale."""
    return (score - np.min(score)) / np.std(score)


def build_hi_scoring_examples(redo: bool = False) -> Dict:
    """Normalized H/I scoring-example curves for the SI B3 illustration, cached.

    Returns
    -------
    dict with keys:
      "gill_purves" : {w: score_array} for w in W_VALS — Gill-Purves harmonicity.
      "oct_fifth"   : {w: score_array} for w in W_VALS — Octave+Fifth harmonicity.
      "grid"        : {(n, rho): {"H_HP": arr, "I_HK": arr, "I_SE": arr, "I_BE": arr}}
                      for every (n, rho) in N_VALS x RHO_VALS — the four
                      overtone-based models at fixed f0 = 1000 Hz.
    Every array has length IMAX and is normalized by `_norm_score`.
    """
    def _compute() -> Dict:
        from fitness_functions.harmonicity import gill_purves, gauss_oct_fifth, harrison_pearce
        from fitness_functions.interference import (
            hutchinson_knopoff, sethares, berezovsky_interference,
        )

        gill_purves_curves = {w: _norm_score(gill_purves(IMAX, w=w)) for w in W_VALS}
        oct_fifth_curves = {w: _norm_score(gauss_oct_fifth(IMAX, w=w)) for w in W_VALS}

        grid = {}
        for n in N_VALS:
            for rho in RHO_VALS:
                grid[(n, rho)] = {
                    "H_HP": _norm_score(harrison_pearce(IMAX, n_partials=int(n), rho=rho)),
                    "I_HK": _norm_score(hutchinson_knopoff(IMAX, n_partials=int(n), rho=rho, f0=F0)),
                    "I_SE": _norm_score(sethares(IMAX, n_partials=int(n), rho=rho, f0=F0)),
                    "I_BE": _norm_score(berezovsky_interference(IMAX, n_partials=int(n), rho=rho, f0=F0)),
                }

        return {"gill_purves": gill_purves_curves, "oct_fifth": oct_fifth_curves, "grid": grid}

    return load_or_compute("figdata", "hi_scoring_examples", _compute, redo=redo, ext="pkl")

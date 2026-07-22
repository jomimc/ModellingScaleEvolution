"""Null samplers for the parametric-bootstrap null distributions.

Each function draws pseudo-scales from the exact reference measure used
to build Z' for the corresponding comparison family.  Thin wrappers
over the already-registered samplers in ``scale_sampler.py`` — no new
drawing logic here.

Sampler choice by (comparison_family, scale_type)
--------------------------------------------------
m_vs_mh + Theory      pE_step_octave   steps i.i.d. from P_E, rescaled to 1200
m_vs_mh + V/I         pE_step          steps i.i.d. from P_E, no sum constraint
harmony + Theory      uniform_simplex_constrained(R_source="fixed_1200")
harmony + V/I         uniform_simplex_constrained(R_source="empirical", scale_type=st)
"""
from __future__ import annotations

import numpy as np

from config import octave_for
from scale_sampler import pE_step, pE_step_octave, uniform_simplex_constrained


def draw_null_scales(
    n_ints: int,
    n_scales: int,
    comparison_family: str,
    scale_type: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw ``n_scales`` pseudo-scales from the null sampler for this pool.

    Parameters
    ----------
    n_ints : int
        Step-interval count (scale size).
    n_scales : int
        Number of pseudo-scales to draw.
    comparison_family : {"m_vs_mh", "harmony"}
        Determines which reference measure Z' was built from.
    scale_type : {"Vocal", "Instrumental", "Theory"}
        Determines the octave constraint and (for harmony V/I) which
        empirical scale-range pool to bootstrap from.
    rng : np.random.Generator
        Worker-local RNG.  A random 31-bit seed is derived from it and
        forwarded to the underlying sampler so the worker's entropy
        state advances coherently without seeding from cell identifiers.

    Returns
    -------
    (n_scales, n_ints) int array of step intervals in cents.
    """
    # Derive one seed from the worker RNG; this advances the RNG and
    # produces a per-call seed independent of any cell identifier.
    seed = int(rng.integers(0, 2**31))
    is_octave = octave_for(scale_type)   # octave-ness from models.yaml

    if comparison_family == "m_vs_mh":
        if is_octave:
            # Melody+Harmony octave reference: steps drawn i.i.d. from
            # P_E, then rescaled to exactly 1200 cents.  Matches the
            # MH_octave hypothesis used to build Z'.
            return pE_step_octave(n_ints, n_scales, seed=seed)
        else:
            # Non-octave M+H reference: steps i.i.d. from P_E with no
            # sum constraint.  The scale range is whatever the draw
            # yields.  Matches MH_default.
            return pE_step(n_ints, n_scales, seed=seed)

    else:  # harmony (covers both m_vs_h and m_vs_his; same sampler)
        if is_octave:
            # Uniform on the simplex {sum = 1200}.  Theory scales are
            # always octave-closed.  Matches H_only_Theory / H_IS_Theory.
            return uniform_simplex_constrained(
                n_ints, n_scales, seed=seed, R_source="fixed_1200",
            )
        else:
            # Uniform on {sum = R}, R drawn per-scale from the regional-
            # weighted empirical scale-range pool for this scale type.
            # Matches H_only_{scale_type} / H_IS_{scale_type}.
            return uniform_simplex_constrained(
                n_ints, n_scales, seed=seed,
                R_source="empirical", scale_type=scale_type,
            )

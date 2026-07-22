"""Random scale samplers used to estimate the partition function Z'.

Each sampler returns a ``(n_scales, n_ints)`` integer-cent array of step
intervals. Samplers are registered by name so ``models.yaml`` /
``--sampler`` can dispatch via the bottom-of-file ``sample`` helper.

Built-in samplers
-----------------
- ``pE_step``                  steps drawn i.i.d. from the empirical step KDE
                               ``P_E(I_S)``. The Melody+Harmony non-octave
                               reference measure.
- ``pE_step_octave``           ``pE_step`` rescaled so each scale sums to 1200
                               cents. The MH octave reference (Theory).
- ``uniform_step``             steps uniform on ``[0, max_step)`` cents. No
                               octave constraint. Used by some genpop branches.
- ``simplex_uniform_octave``   cut-points uniform on the octave simplex
                               ``{sum = 1200}``. Used by some legacy callers
                               and the figure pipeline.
- ``uniform_simplex_constrained`` cut-points uniform on the simplex ``{sum = R}``
                               where R is either fixed at 1200 (Theory) or
                               drawn per-sample from the regional-weighted
                               empirical ``R | N`` bootstrap pool (V/I).
                               Shared reference for H_only, H_IS, and M_only —
                               the three models differ only in the integrand
                               applied inside the MC mean.

See ``paper/methodology_audit.md`` §B for the reference-measure design
rationale.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np

from R_pool import R_bootstrap_pool
from scales import load_step_kde


# Registry populated at import time by the @register_sampler decorators below.
SAMPLERS: Dict[str, Callable] = {}


def register_sampler(name: str):
    """Decorator: register the wrapped function under ``name`` in ``SAMPLERS``.

    The registry is the bridge between yaml ``sampler:`` strings and the
    Python callables; ``sample(name, ...)`` looks up here.
    """
    def deco(fn: Callable) -> Callable:
        """Register the sampler and return it unchanged."""
        SAMPLERS[name] = fn
        return fn
    return deco


def _rng(seed: Optional[int]) -> np.random.Generator:
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# KDE-based samplers (Melody+Harmony reference measure)
# ---------------------------------------------------------------------------

@register_sampler("pE_step")
def pE_step(
    n_ints: int, n_scales: int, *, seed: Optional[int] = None,
) -> np.ndarray:
    """Sample step intervals i.i.d. from the empirical step KDE.

    No octave (or any other) constraint on the row sums; each cell of
    the returned array is an independent draw from ``P_E(I_S)``. This
    is the non-octave Melody+Harmony reference measure.
    """
    int_set, prob = load_step_kde()
    rng = _rng(seed)
    return rng.choice(int_set, size=(n_scales, n_ints), p=prob).astype(int)


def _rescale_to_sum(steps: np.ndarray, target_sum: int) -> np.ndarray:
    """Rescale each row of ``steps`` (int, >= 0) to sum exactly to ``target_sum``.

    Largest-remainder rounding: float-rescale -> floor -> add 1 to the cells
    with the largest fractional remainder until each row's sum reaches the
    target. Vectorised over rows.

    The exact-sum guarantee matters for the MH octave path: downstream code
    indexes by scale sum, so a ±1 cent drift from naive rounding would
    misroute scales between (n_ints, R) cells.

    Assumes ``steps.sum(axis=1) > 0`` for every row.
    """
    n_rows, n_cols = steps.shape
    s = steps.sum(axis=1, keepdims=True).astype(float)
    scaled = steps.astype(float) * target_sum / s
    floored = np.floor(scaled).astype(int)
    deficit = target_sum - floored.sum(axis=1)
    remainders = scaled - floored
    # Rank cells within each row by descending remainder; add 1 to the
    # `deficit` cells with the largest remainders.
    order = np.argsort(-remainders, axis=1)
    ranks = np.empty_like(order)
    rows = np.arange(n_rows)[:, None]
    ranks[rows, order] = np.arange(n_cols)
    add_mask = ranks < deficit[:, None]
    return floored + add_mask.astype(int)


@register_sampler("pE_step_octave")
def pE_step_octave(
    n_ints: int, n_scales: int, *, seed: Optional[int] = None,
    octave_cents: int = 1200,
) -> np.ndarray:
    """Octave-closing variant of `pE_step`.

    Each row is drawn i.i.d. from `P_E`, then rescaled to sum exactly
    to ``octave_cents`` via largest-remainder rounding. The MH octave
    reference measure (Theory scales).
    """
    int_set, prob = load_step_kde()
    rng = _rng(seed)
    raw = rng.choice(int_set, size=(n_scales, n_ints), p=prob).astype(int)
    # Guard against the (vanishingly rare) all-zero row that would divide
    # by zero in `_rescale_to_sum`. Force one cell to 1 in those rows.
    if (raw.sum(axis=1) == 0).any():
        bad = raw.sum(axis=1) == 0
        raw[bad, 0] = 1
    return _rescale_to_sum(raw, octave_cents)


# ---------------------------------------------------------------------------
# Uniform samplers
# ---------------------------------------------------------------------------

@register_sampler("uniform_step")
def uniform_step(
    n_ints: int, n_scales: int, *, max_step: int = 500,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Sample steps uniformly in ``[0, max_step)`` integer cents.

    No constraint on row sums. Default ``max_step=500`` mirrors the
    ``bias_ints=False`` branch of the legacy ``ScaleGenerator``.
    """
    rng = _rng(seed)
    return rng.integers(0, max_step, size=(n_scales, n_ints))


@register_sampler("simplex_uniform_octave")
def simplex_uniform_octave(
    n_ints: int, n_scales: int, *, octave_cents: int = 1200,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Uniform sample on the octave simplex ``{sum = octave_cents}``.

    Cut-points (order-statistics) construction: draw ``n_ints - 1``
    uniforms on ``[0, octave_cents)``, sort, take consecutive
    differences. Returns step intervals (so the output shape matches
    the other samplers).
    """
    rng = _rng(seed)
    breaks = np.sort(
        rng.uniform(0, octave_cents, size=(n_scales, n_ints - 1)), axis=1
    )
    full = np.concatenate(
        [
            np.zeros((n_scales, 1)),
            breaks,
            np.full((n_scales, 1), float(octave_cents)),
        ],
        axis=1,
    )
    steps = np.diff(full, axis=1)
    return np.rint(steps).astype(int)


# ---------------------------------------------------------------------------
# Shared reference for H_only / H_IS / M_only
# ---------------------------------------------------------------------------

def _draw_R_emp_weighted(
    n_ints: int, n_scales: int, *,
    scale_type: Optional[str], nmax: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Bootstrap-draw ``n_scales`` values of R from the empirical pool.

    Reuses the cached pool from ``R_pool.R_bootstrap_pool`` so the
    expensive per-(n_ints, scale_type, nmax) DataFrame filtering happens
    once and is shared across all reps / batches / models.
    """
    R_values, probs = R_bootstrap_pool(n_ints, scale_type, nmax)
    return rng.choice(R_values, size=n_scales, p=probs).astype(np.int64)


@register_sampler("uniform_simplex_constrained")
def uniform_simplex_constrained(
    n_ints: int, n_scales: int, *,
    seed: Optional[int] = None,
    R_source: str = "fixed_1200",
    scale_type: Optional[str] = None,
    nmax: int = 20,
) -> np.ndarray:
    """Uniform sample on the simplex ``{S : sum(S) = R}``.

    Shared reference measure for H_only, H_IS, and M_only — the three
    models use this sampler and differ only in the integrand applied
    inside the MC mean. The pairing is what makes the new H_only / M_only
    log-likelihood ratio's V term cancel exactly (see ``paper/methodology_audit.md`` §F).

    Parameters
    ----------
    R_source : {"fixed_1200", "empirical"}
        ``"fixed_1200"``: R = 1200 cents for every sample (Theory).
        ``"empirical"``:  R drawn per-sample from the regional-weighted
        empirical ``R | n_ints`` bootstrap pool (V/I). Requires
        ``scale_type`` to select the subset to bootstrap from
        (``"All"`` pools across types).
    scale_type : {"Vocal", "Instrumental", "Theory", "All"}, optional
        Restricts the empirical R bootstrap. Ignored if
        ``R_source == "fixed_1200"``.
    nmax : int, default 20
        Regional-weight cap for the empirical R bootstrap. Matches
        ``weights.regional_weights``.

    Returns
    -------
    (n_scales, n_ints) int array of step intervals in cents.

    Notes
    -----
    The per-sample R draw means the empirical histogram of R across
    n_scales samples is a noisy approximation of the bootstrap pool's
    p_R, not p_R exactly. At production sample counts
    (``n_scales * n_batches >= 10^5``) the bias on
    ``E_R[integrand(R)]`` from this is negligible.

    Cut-points (order-statistics) is the canonical construction of a
    uniform sample on the simplex (Devroye, *Non-Uniform Random Variate
    Generation*, 1986, Ch. XI). A similar-looking recipe — draw
    ``n_ints`` uniforms, normalise to sum 1, multiply by R — is **not**
    uniform on the simplex; it biases toward equal-step scales. The
    correct normalise-and-scale recipe uses exponentials, not uniforms.
    """
    rng = _rng(seed)

    if R_source == "fixed_1200":
        R = np.full(n_scales, 1200, dtype=np.int64)
    elif R_source == "empirical":
        R = _draw_R_emp_weighted(
            n_ints, n_scales, scale_type=scale_type, nmax=nmax, rng=rng,
        )
    else:
        raise ValueError(
            f"R_source must be 'fixed_1200' or 'empirical', got {R_source!r}"
        )

    # n_ints == 1: nothing to cut; the single step equals R.
    if n_ints == 1:
        return R.reshape(n_scales, 1).astype(int)

    # Cut-points on Δ_R: draw n_ints-1 uniforms on [0, 1), sort, scale
    # by each row's R to land in [0, R[i]], then take diffs to get
    # n_ints segments summing to R.
    cuts = rng.uniform(0.0, 1.0, size=(n_scales, n_ints - 1))
    cuts.sort(axis=1)
    cuts = cuts * R[:, None]
    full = np.concatenate(
        [
            np.zeros((n_scales, 1)),
            cuts,
            R[:, None].astype(float),
        ],
        axis=1,
    )
    steps = np.diff(full, axis=1)
    return np.rint(steps).astype(int)


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

def sample(
    sampler_name: str, n_ints: int, n_scales: int, **kwargs,
) -> np.ndarray:
    """Dispatch to a registered sampler by name.

    Routes through the ``SAMPLERS`` registry populated by the
    ``@register_sampler`` decorators above. Used by the MC core in
    ``normalization/`` to keep the per-model wrappers free of sampler
    lookup boilerplate.
    """
    if sampler_name not in SAMPLERS:
        raise KeyError(
            f"Unknown sampler {sampler_name!r}. Known: {sorted(SAMPLERS)}"
        )
    return SAMPLERS[sampler_name](n_ints, n_scales, **kwargs)

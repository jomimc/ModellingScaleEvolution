"""Random scale samplers used to estimate the partition function Z'.

Each sampler returns a `(n_scales, n_ints)` integer-cent array of step
intervals.  The samplers are registered by name so `models.yaml` /
`--sampler` can dispatch.

Built-in samplers:
  - `pE_step`                   sample steps i.i.d. from the empirical step KDE P_E(I_S)
  - `pE_step_octave`            P_E steps rescaled so each row sums to 1200
  - `uniform_step`              sample steps uniform on `[0, max_step_cents)`
  - `simplex_uniform_octave`    cut-points uniform on the simplex with sum = 1200
  - `uniform_simplex_constrained` Harmony-only reference: cut-points uniform on
                                  the truncated simplex {steps >= min_step,
                                  sum = R}, with R either fixed at 1200 or drawn
                                  per-sample from the regional-weighted empirical
                                  R | n_ints bootstrap.

See `paper/methodology_audit.md` §B for the Harmony-only design rationale.
"""
from __future__ import annotations

import functools
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from scales import load_step_kde
from log import info


SAMPLERS: Dict[str, Callable] = {}


def register_sampler(name: str):
    def deco(fn: Callable) -> Callable:
        SAMPLERS[name] = fn
        return fn
    return deco


def _rng(seed: Optional[int]) -> np.random.Generator:
    return np.random.default_rng(seed)


@register_sampler("pE_step")
def pE_step(
    n_ints: int, n_scales: int, *, seed: Optional[int] = None,
) -> np.ndarray:
    """Sample step-interval scales from the empirical Melody prior P_E(I_S).

    Each step is drawn i.i.d. from the cached step KDE.  No octave constraint.
    """
    int_set, prob = load_step_kde()
    rng = _rng(seed)
    return rng.choice(int_set, size=(n_scales, n_ints), p=prob).astype(int)


def _rescale_to_sum(steps: np.ndarray, target_sum: int) -> np.ndarray:
    """Rescale each row of `steps` (int, ≥0) so it sums exactly to `target_sum`.

    Largest-remainder rounding: float-rescale → floor → add 1 to the cells
    with the largest fractional remainder until each row's sum reaches the
    target.  Vectorised over rows.

    Assumes `steps.sum(axis=1) > 0` for every row.
    """
    n_rows, n_cols = steps.shape
    s = steps.sum(axis=1, keepdims=True).astype(float)
    scaled = steps.astype(float) * target_sum / s            # (R, C)
    floored = np.floor(scaled).astype(int)
    deficit = target_sum - floored.sum(axis=1)               # (R,)  >= 0
    remainders = scaled - floored                            # (R, C)  in [0, 1)
    # Rank columns within each row by descending remainder.
    order = np.argsort(-remainders, axis=1)                  # (R, C)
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
    """Octave-closing variant of `pE_step`: KDE steps rescaled so each row
    sums exactly to 1200 cents (largest-remainder rounding).

    Equivalent to the legacy ``generate_scales_sampling(..., octave=True)``
    in ``ModellingScaleEvolution/Src/evaluate_models.py``, with the
    rounding tightened so the row-sum is exact rather than ±1.
    """
    int_set, prob = load_step_kde()
    rng = _rng(seed)
    raw = rng.choice(int_set, size=(n_scales, n_ints), p=prob).astype(int)
    # Guard against the (vanishingly rare) all-zero row that would divide by zero.
    if (raw.sum(axis=1) == 0).any():
        bad = raw.sum(axis=1) == 0
        # Force at least one cell to 1 so rescaling is well-defined.
        raw[bad, 0] = 1
    return _rescale_to_sum(raw, octave_cents)


@register_sampler("uniform_step")
def uniform_step(
    n_ints: int, n_scales: int, *, max_step: int = 500,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Sample steps uniformly in `[0, max_step)` integer cents.

    No octave constraint.  Default `max_step=500` mirrors the
    `bias_ints=False` branch of the original `ScaleGenerator`.
    """
    rng = _rng(seed)
    return rng.integers(0, max_step, size=(n_scales, n_ints))


@register_sampler("simplex_uniform_octave")
def simplex_uniform_octave(
    n_ints: int, n_scales: int, *, octave_cents: int = 1200,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Sample N_I scale degrees uniformly within (0, 1200) cents, sorted.

    Returns step intervals (consecutive differences including the wrap-around
    to 1200) so the output shape and meaning match the other samplers.
    Equivalent to a uniform draw on the (n_ints-1)-simplex of fractions of
    the octave; matches the `interval_constraints.get_int_prob_null` null.
    """
    rng = _rng(seed)
    # Draw n_ints-1 break points; cumulative differences give n_ints intervals.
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


@functools.lru_cache(maxsize=None)
def _R_bootstrap_pool(
    n_ints: int, scale_type: Optional[str], nmax: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build the regional-weighted empirical R | n_ints bootstrap pool.

    Returns `(R_values, probs)` where `probs` sum to 1.  Hashable args
    only — the rng-using draw lives in `_draw_R_emp_weighted`.

    Caching: built once per `(n_ints, scale_type, nmax)` and reused
    across every MC rep, batch, and call.  Saves the per-rep cost of
    filtering `df` and computing region weights.

    The pool does NOT depend on `min_step`: feasibility of the truncated
    simplex (`R >= N * c`) is enforced at draw time inside
    `uniform_simplex_constrained`.  See §B.2 in
    `paper/methodology_audit.md`.
    """
    from scales import load_all_scales

    df = load_all_scales()
    mask = (df["n_ints"] == n_ints).values
    if scale_type is not None and scale_type != "All":
        mask = mask & (df["ScaleType"] == scale_type).values

    sub = df.loc[mask]
    if len(sub) == 0:
        raise ValueError(
            f"No empirical scales with n_ints={n_ints}"
            + (f" and ScaleType={scale_type}" if scale_type else "")
        )

    R_values = np.array(
        [int(np.sum(ints)) for ints in sub["Ints"]], dtype=np.int64,
    )

    region_counts = sub["Region"].value_counts().to_dict()
    region_factor = {r: min(c, nmax) / c for r, c in region_counts.items()}
    weights = np.asarray(
        sub["Region"].map(region_factor).values, dtype=float,
    )

    probs = weights / weights.sum()
    return R_values, probs


def _draw_R_emp_weighted(
    n_ints: int, n_scales: int, *,
    scale_type: Optional[str], nmax: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Bootstrap-draw `n_scales` values of R using the cached pool from
    `_R_bootstrap_pool`."""
    R_values, probs = _R_bootstrap_pool(n_ints, scale_type, nmax)
    return rng.choice(R_values, size=n_scales, p=probs).astype(np.int64)


@register_sampler("uniform_simplex_constrained")
def uniform_simplex_constrained(
    n_ints: int, n_scales: int, *,
    seed: Optional[int] = None,
    R_source: str = "fixed_1200",
    min_step: int = 0,
    scale_type: Optional[str] = None,
    nmax: int = 20,
) -> np.ndarray:
    """Uniform sample on the truncated simplex

        { (I_1, ..., I_N)  :  I_i >= min_step,  sum I_i = R }

    using the cut-points (order-statistics) method on the reduced simplex
    `y_i = I_i - min_step` with sum `R - n_ints * min_step`.  Adding
    `min_step` back to each segment recovers a uniform draw on the
    original truncated simplex.

    This is the Harmony-only reference measure: it constrains scale
    range and (optionally) a perceptual-floor minimum interval, but
    imposes no step-size prior.  See `paper/methodology_audit.md` §B.

    Parameters
    ----------
    R_source : {"fixed_1200", "empirical"}
        - "fixed_1200": R = 1200 cents for every sample (octave / Theory).
        - "empirical":  R drawn per MC sample from the regional-weighted
          empirical `R | n_ints` bootstrap (`_draw_R_emp_weighted`).
          Requires `scale_type` to select the subset to bootstrap from
          ("All" pools across types).
    min_step : int
        Minimum step size in cents (the IS perceptual floor).
        Reduces the simplex sum to `R - n_ints * min_step`; raises if
        that becomes negative for any sample.
    scale_type : {"Vocal", "Instrumental", "Theory", "All"}, optional
        Restricts the empirical R bootstrap.  Ignored if
        `R_source == "fixed_1200"`.
    nmax : int
        Regional-weight cap for the empirical R bootstrap.  Matches
        `aggregate.regional_weights`.

    Returns
    -------
    (n_scales, n_ints) int array of step intervals in cents.

    Notes
    -----
    Cut-points (the order-statistics method) is the canonical
    construction of a uniform sample on the simplex (Devroye,
    *Non-Uniform Random Variate Generation*, 1986, Ch. XI).  A
    similar-looking recipe -- draw `n_ints` uniforms, normalise to sum
    1, multiply by R -- is **not** uniform on the simplex; it biases
    toward equal-step scales.  The correct normalise-and-scale recipe
    uses exponentials, not uniforms (the ratio Y_i / sum Y_j with
    Y_i ~ Exp(1) i.i.d. is Dirichlet(1, ..., 1)).
    """
    rng = _rng(seed)

    if R_source == "fixed_1200":
        R = np.full(n_scales, 1200, dtype=np.int64)
    elif R_source == "empirical":
        R = _draw_R_emp_weighted(
            n_ints, n_scales, scale_type=scale_type, nmax=nmax,
            rng=rng,
        )
    else:
        raise ValueError(
            f"R_source must be 'fixed_1200' or 'empirical', got {R_source!r}"
        )

    reduced = R - n_ints * min_step
    if (reduced < 0).any():
        bad = int((reduced < 0).sum())
        raise ValueError(
            f"min_step={min_step} infeasible for {bad}/{n_scales} samples "
            f"(n_ints={n_ints}, min R={int(R.min())}); "
            f"need R >= n_ints * min_step = {n_ints * min_step}."
        )

    # n_ints == 1: nothing to cut; the single step equals R.
    if n_ints == 1:
        return R.reshape(n_scales, 1).astype(int)

    # Cut-points on each row's reduced simplex.  Draw n_ints-1 uniforms
    # on [0, 1), sort, scale by `reduced[i]` to land in [0, reduced[i]].
    cuts = rng.uniform(0.0, 1.0, size=(n_scales, n_ints - 1))
    cuts.sort(axis=1)
    cuts = cuts * reduced[:, None]
    full = np.concatenate(
        [
            np.zeros((n_scales, 1)),
            cuts,
            reduced[:, None].astype(float),
        ],
        axis=1,
    )
    y = np.diff(full, axis=1)              # uniform on reduced simplex
    steps = y + float(min_step)
    return np.rint(steps).astype(int)


def sample(
    sampler_name: str, n_ints: int, n_scales: int, **kwargs,
) -> np.ndarray:
    """Dispatch to a registered sampler by name."""
    if sampler_name not in SAMPLERS:
        raise KeyError(
            f"Unknown sampler {sampler_name!r}.  Known: {sorted(SAMPLERS)}"
        )
    return SAMPLERS[sampler_name](n_ints, n_scales, **kwargs)


"""log M_only estimation: the Melody-only normalisation factor.

M_only is structurally different from the other models in this package
— it has no fitness function and no β-tilt. The cell's normalisation is
just::

    log M_M(scale_type, n_ints) = log E_S [ ∏_i P_E(S_i) ]
                                = log E_S [ exp( Σ_i log P_E(S_i) ) ]

where S is sampled uniformly on the truncated simplex with R drawn from
the empirical R | N bootstrap (V/I) or fixed at 1200 cents (Theory) —
**the same reference measure as H_only and H_IS**, so the simplex
volume V cancels exactly in the H/M log-LR (see paper/methodology_audit
§F).

Two P_E sources are supported:

- ``"kde"`` (default, legacy): the cached step-interval KDE
  (`scales.load_step_kde`), zero outside its support. Matches legacy
  ``melody_density.estimate_log_Z_q`` apart from the sampler choice.
- ``"canonical"``: the canonical Melody PMF
  `canonical_density(X; σ, L, I0)` with (σ, L, I0) taken from
  ``models.yaml`` under ``melody.canonical`` (populate via
  ``pipeline.py melody-fit``).

This module is intentionally standalone — no FitnessModel, no
``estimate_Z_via_MC``. M_only's MC structure is the same as the rest
(batches × reps × n_scales, same SeedSequence formula, same cache
schema) but the per-rep output is a scalar (no β grid, no params) so
shoehorning it into the fitness-based estimator would just hide the
difference. The standalone path reuses the low-level helpers
(`_pool_logZ`, `_derive_seed`, `_batch_filename`, `_list_batches`)
from `z_estimator` for cache and pooling consistency.

**Note on code duplication.** The driver loop, the "decide which
batches to compute" block, and the "reload + pool + report" block
here are copies of the same blocks in
``z_estimator.estimate_Z_via_MC``. That's deliberate: the *integrand*
is fundamentally different (a scalar ``Σ log P_E`` per scale, with no
β-axis and no parameter axis), and the shared core's per-rep output
shape ``(n_β, *param_shape)`` doesn't fit. Unifying the two would
either require a "scalar output" special case in the hot path of
``_one_rep_logz`` or a degenerate β=[0] axis here. Both were
considered worse than duplicating ~150 lines. See
``M_ONLY_Z_AUDIT.md`` for the full reasoning; revisit if a second
scalar-integrand model is ever added.

Cache layout::

    Cache/Z_M_only/<scale_type>__n<n_ints>__<source>/
        batch_b00000_r1000_s1000.npy
        batch_b00001_r1000_s1000.npy
        ...

Each batch file is a 0-d float32 array (the per-batch log mean).
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.special import logsumexp

from cache import stage_dir
from config import load_defaults, r_source_for, scale_type_names
from log import info, stage, warn
from scale_sampler import uniform_simplex_constrained

from .z_estimator import (
    _BATCH_RE,
    _batch_filename,
    _derive_seed,
    _list_batches,
    _pool_logZ,
    _rel_se_stats,
    _suggest_more_samples,
    _REL_SE_WARN,
    n_ints_for_scale_types,
)


_VALID_SOURCES = ("kde", "canonical", "canonical_is", "canonical_mc")


# ---------------------------------------------------------------------------
# P_E callable factories
# ---------------------------------------------------------------------------

def _make_p_e(source: str) -> Callable[[np.ndarray], np.ndarray]:
    """Build the P_E callable for ``source ∈ {"kde", "canonical"}``.

    Returns a function ``p_e(S)`` taking step intervals (any shape, in
    integer cents) and returning the per-step probability. Padded with
    zeros at the boundaries so out-of-support intervals contribute 0
    to the product (and ``-inf`` to the log sum, which the MC mean
    swallows via logmeanexp).
    """
    if source == "kde":
        # Legacy step-interval KDE, padded with zeros either side so
        # np.interp returns 0 outside the cached support.
        from scales import load_step_kde
        int_grid, prob = load_step_kde()
        grid = int_grid.astype(float)
        vals = prob.astype(float)
        grid_padded = np.concatenate([[grid[0] - 1.0], grid, [grid[-1] + 1.0]])
        vals_padded = np.concatenate([[0.0], vals, [0.0]])

        def p_e_kde(S: np.ndarray) -> np.ndarray:
            """Evaluate the empirical step-interval KDE at step values S."""
            return np.interp(
                np.asarray(S, dtype=float),
                grid_padded, vals_padded,
                left=0.0, right=0.0,
            )
        return p_e_kde

    if source == "canonical":
        # Canonical Melody PMF on the 1..899 cent grid, sum-normalised
        # to act as a discrete probability over integer cents.
        from canonical_melody import canonical_density
        from config import load_yaml
        y = load_yaml()
        canonical = (y or {}).get("melody", {}).get("canonical") or {}
        missing = [k for k in ("sigma", "L", "I0") if canonical.get(k) is None]
        if missing:
            raise RuntimeError(
                f"M_only source='canonical' requires `melody.canonical` "
                f"to be populated in models.yaml, missing: {missing}. "
                f"Run `pipeline.py melody-fit` and paste the printed "
                f"values into the yaml block."
            )
        sigma = float(canonical["sigma"])
        L = float(canonical["L"])
        I0 = float(canonical["I0"])
        X_fine = np.arange(1, 900, dtype=float)
        Y_fine = canonical_density(X_fine, sigma, L, I0)
        # Re-normalise to sum=1 so that interpolated values at integer
        # cents form a proper discrete PMF. (canonical_density is
        # trapz-normalised; for unit-spaced X the two agree to ~0.1%.)
        Y_pmf = Y_fine / Y_fine.sum()

        def p_e_canonical(S: np.ndarray) -> np.ndarray:
            """Evaluate the canonical Melody PMF (IS·MC product) at step values S."""
            return np.interp(
                np.asarray(S, dtype=float),
                X_fine, Y_pmf,
                left=0.0, right=0.0,
            )
        return p_e_canonical

    if source == "canonical_is":
        # IS factor alone (unnormalised IS likelihood, sum-normalised over
        # the 1..899 grid), matching the IS component of the canonical PMF.
        # Used to decompose M_only = IS_only × MC_only (modulo constants).
        from canonical_melody import is_likelihood
        from config import load_yaml
        y = load_yaml()
        canonical = (y or {}).get("melody", {}).get("canonical") or {}
        missing = [k for k in ("sigma", "L") if canonical.get(k) is None]
        if missing:
            raise RuntimeError(
                f"M_only source='canonical_is' requires `melody.canonical` "
                f"to have sigma and L in models.yaml. "
                f"Run `pipeline.py melody-fit` first."
            )
        sigma = float(canonical["sigma"])
        L = float(canonical["L"])
        X_fine = np.arange(1, 900, dtype=float)
        Y_is = is_likelihood(X_fine, sigma, L)
        Y_pmf = Y_is / Y_is.sum()

        def p_e_canonical_is(S: np.ndarray) -> np.ndarray:
            """Evaluate the canonical Interval-Spacing PMF at step values S."""
            return np.interp(
                np.asarray(S, dtype=float),
                X_fine, Y_pmf,
                left=0.0, right=0.0,
            )
        return p_e_canonical_is

    if source == "canonical_mc":
        # MC factor alone (motor-fitness exponential, sum-normalised over
        # the 1..899 grid). Counterpart to canonical_is.
        from canonical_melody import mc_likelihood
        from config import load_yaml
        y = load_yaml()
        canonical = (y or {}).get("melody", {}).get("canonical") or {}
        if canonical.get("I0") is None:
            raise RuntimeError(
                f"M_only source='canonical_mc' requires `melody.canonical.I0` "
                f"in models.yaml. Run `pipeline.py melody-fit` first."
            )
        I0 = float(canonical["I0"])
        X_fine = np.arange(1, 900, dtype=float)
        Y_mc = mc_likelihood(X_fine, I0)
        Y_pmf = Y_mc / Y_mc.sum()

        def p_e_canonical_mc(S: np.ndarray) -> np.ndarray:
            """Evaluate the canonical Motor-Fitness (exponential decay) PMF at step values S."""
            return np.interp(
                np.asarray(S, dtype=float),
                X_fine, Y_pmf,
                left=0.0, right=0.0,
            )
        return p_e_canonical_mc

    raise ValueError(
        f"unknown M_only source {source!r}; expected one of {_VALID_SOURCES}"
    )


def _sampler_kwargs_for(scale_type: str, nmax: int) -> dict:
    """Sampler kwargs for ``uniform_simplex_constrained`` per ScaleType.

    Reads the ScaleType's ``R_source`` from ``models.yaml`` (``config.
    r_source_for``): octave types fix R=1200, non-octave types bootstrap R
    from their own empirical scales. ``r_source_for`` raises if the type is
    not configured.
    """
    if r_source_for(scale_type) == "fixed_1200":
        return {"R_source": "fixed_1200"}
    return {
        "R_source": "empirical",
        "scale_type": scale_type,
        "nmax": nmax,
    }


# ---------------------------------------------------------------------------
# Cache layout
# ---------------------------------------------------------------------------

def _m_only_cache_dir(scale_type: str, n_ints: int, source: str) -> Path:
    """Cache directory for one M_only ``(scale_type, n_ints, source)`` cell."""
    cell_id = f"{scale_type}__n{n_ints}__{source}"
    return stage_dir("Z_M_only") / cell_id


# ---------------------------------------------------------------------------
# Per-batch MC computation
# ---------------------------------------------------------------------------

def _compute_one_batch(
    b: int, nrep: int, n_scales: int, n_ints: int,
    sampler_kwargs: dict, p_e_eval: Callable[[np.ndarray], np.ndarray],
) -> float:
    """One batch of MC: ``nrep`` reps, each averaging ``∏_i P_E(S_i)`` over ``n_scales`` scales.

    For each rep:

    1. Draw ``n_scales`` scales uniformly on the truncated simplex
       (R from bootstrap pool or fixed-1200 depending on
       ``sampler_kwargs``).
    2. Evaluate P_E at every step, take ``Σ_i log P_E(S_i)`` per scale.
    3. logsumexp over scales minus ``log(n_scales)`` = log-mean-exp
       = per-rep estimate of ``log <∏ P_E>_S``.

    Then logmeanexp over reps gives the per-batch log mean. Per-rep
    seeds come from ``_derive_seed(nrep, n_scales, b, r)`` so the
    seed convention matches ``estimate_Z_via_MC``.
    """
    rep_log_means = np.empty(nrep, dtype=np.float64)
    log_n_scales = float(np.log(n_scales))
    for r in range(nrep):
        seed = _derive_seed(nrep, n_scales, b, r)
        scales = uniform_simplex_constrained(
            n_ints, n_scales, seed=seed, **sampler_kwargs,
        )
        P = p_e_eval(scales.astype(float))                          # (n_scales, n_ints)
        with np.errstate(divide="ignore"):
            log_prod = np.log(P).sum(axis=1)                        # (n_scales,)
        rep_log_means[r] = float(logsumexp(log_prod) - log_n_scales)
    return float(logsumexp(rep_log_means) - np.log(nrep))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def estimate_Z_M_only(
    scale_type: str,
    *,
    n_ints: int,
    source: str = "kde",
    nrep: int | None = None,
    n_scales: int | None = None,
    n_batches: int | None = None,
    redo: bool = False,
    return_se: bool = False,
    nmax: int = 20,
    load_only: bool = False,
) -> Union[float, Tuple[float, float]]:
    """Estimate ``log M_only(scale_type, n_ints, source)`` for one cell.

    Parameters
    ----------
    scale_type : {"Vocal", "Instrumental", "Theory"}
        Selects the reference measure: Theory uses ``R=1200`` fixed;
        V/I use the empirical R bootstrap for that ScaleType.
    n_ints : int
        Number of intervals (scale degrees minus one).
    source : {"kde", "canonical"}, default ``"kde"``
        Which P_E to use. ``"kde"`` matches the legacy step-interval
        KDE; ``"canonical"`` uses the canonical Melody PMF whose
        parameters live under ``melody.canonical`` in yaml.
    nrep, n_scales, n_batches : ints
        MC sizing. Defaults from ``models.yaml`` defaults.
    redo : bool
        If True, recompute batches 0..n_batches-1 even if cached.
        Older batches at the same indices are overwritten in place;
        batches at different ``(nrep, n_scales)`` are left alone.
    return_se : bool
        If True, return ``(log_M_mean, log_M_se)`` instead of just
        the mean.
    nmax : int, default 20
        Regional sample cap for the empirical R bootstrap (V/I only).

    Returns
    -------
    log_M_mean : float
        Pooled mean across all batches on disk for this cell, with
        sample-count weighting (matches ``estimate_Z_via_MC``'s
        pooling convention).
    log_M_se : float, optional
        Bessel-corrected weighted SE of the pooled mean. Returned
        only if ``return_se=True``.
    """
    if scale_type not in scale_type_names():
        raise ValueError(
            f"scale_type must be one of {scale_type_names()}; got {scale_type!r}"
        )
    if source not in _VALID_SOURCES:
        raise ValueError(
            f"source must be one of {_VALID_SOURCES}; got {source!r}"
        )

    defaults = load_defaults()

    d = _m_only_cache_dir(scale_type, n_ints, source)

    if load_only:
        # Pool-only path: don't touch the sampler or P_E setup; just
        # read existing batches and return the pooled mean (+SE).
        all_batches = _list_batches(d)
        if not all_batches:
            raise FileNotFoundError(
                f"load_only=True but no Z_M_only batches at {d}. "
                f"Run estimate_Z_M_only with the same (scale_type, n_ints, "
                f"source) first."
            )
        logM_vals: List[float] = []
        Ns: List[int] = []
        for path, _b, r, s in all_batches:
            logM_vals.append(float(np.load(path)))
            Ns.append(r * s)
        log_M_arr = np.asarray(logM_vals, dtype=np.float64)
        N_b = np.asarray(Ns, dtype=np.int64)
        log_M_pool, log_M_se = _pool_logZ(log_M_arr, N_b)
        log_M_pool = float(log_M_pool)
        log_M_se = float(log_M_se) if np.isfinite(log_M_se) else float("nan")
        if return_se:
            return log_M_pool, log_M_se
        return log_M_pool

    nrep = max(1, int(nrep if nrep is not None else defaults.nrep))
    n_scales = max(1, int(n_scales if n_scales is not None else defaults.n_scales))
    K_target = max(1, int(n_batches if n_batches is not None else defaults.n_batches))

    p_e_eval = _make_p_e(source)
    sampler_kwargs = _sampler_kwargs_for(scale_type, nmax=nmax)

    d.mkdir(parents=True, exist_ok=True)

    # Decide which batches to compute (mirrors estimate_Z_via_MC).
    existing_all = _list_batches(d)
    existing_curr = sorted(
        b for (_, b, r, s) in existing_all if r == nrep and s == n_scales
    )
    if redo:
        existing_curr_K = 0
        next_b = 0
    else:
        existing_curr_K = len(existing_curr)
        next_b = (max(existing_curr) + 1) if existing_curr else 0
    n_to_compute = max(0, K_target - existing_curr_K)
    to_compute = list(range(next_b, next_b + n_to_compute))

    label = f"M_only[{scale_type},n={n_ints},src={source}]"
    with stage(label):
        info(
            f"estimating M_only for {scale_type}, n_ints={n_ints}, source={source!r}: "
            f"target {K_target} independent batches, each averaging "
            f"∏ P_E over {nrep} reps × {n_scales} scales "
            f"(= {nrep * n_scales:,} samples per batch)."
        )
        info(
            f"on disk already: {existing_curr_K} batches at the current "
            f"(nrep={nrep}, n_scales={n_scales}) settings, "
            f"{len(existing_all)} batches in total across all settings."
        )
        if to_compute:
            info(
                f"computing batches {to_compute[0]}..{to_compute[-1]} "
                f"({len(to_compute)} total)."
            )
            cache_dtype = defaults.cache_dtype
            for b in to_compute:
                batch_logM = _compute_one_batch(
                    b, nrep, n_scales, n_ints, sampler_kwargs, p_e_eval,
                )
                final = d / _batch_filename(b, nrep, n_scales)
                tmp = final.with_name(final.name + ".tmp")
                with open(tmp, "wb") as fh:
                    np.save(
                        fh,
                        np.asarray(batch_logM, dtype=cache_dtype),
                        allow_pickle=False,
                    )
                tmp.replace(final)

    # Reload everything on disk, pool, report.
    all_batches = _list_batches(d)
    if not all_batches:
        raise RuntimeError(f"no batches in {d}")

    logM_vals: List[float] = []
    Ns: List[int] = []
    for path, _b, r, s in all_batches:
        logM_vals.append(float(np.load(path)))
        Ns.append(r * s)
    log_M_arr = np.asarray(logM_vals, dtype=np.float64)             # (K,)
    N_b = np.asarray(Ns, dtype=np.int64)
    log_M_pool, log_M_se = _pool_logZ(log_M_arr, N_b)
    # _pool_logZ returns 0-d arrays for scalar cell_shape; cast.
    log_M_pool = float(log_M_pool)
    log_M_se = float(log_M_se) if np.isfinite(log_M_se) else float("nan")

    info(
        f"M_only[{scale_type},n={n_ints},src={source}] "
        f"pooled {len(all_batches)} batch(es), "
        f"{int(N_b.sum()):,} samples total: "
        f"log M = {log_M_pool:.4f}" +
        (f" ± {log_M_se:.4f}" if np.isfinite(log_M_se) else "")
    )

    # Convergence warning, in keeping with estimate_Z_via_MC's style.
    if np.isfinite(log_M_se) and abs(log_M_pool) >= 1.0:
        rel = abs(log_M_se / log_M_pool)
        if rel > _REL_SE_WARN:
            hint = _suggest_more_samples(nrep, n_scales, rel)
            warn(
                f"M_only[{scale_type},n={n_ints}] hasn't converged: "
                f"SE/|log M| = {rel:.2g} > {_REL_SE_WARN} target.  {hint}"
            )

    if return_se:
        return log_M_pool, log_M_se
    return log_M_pool


def estimate_Z_M_only_all_n(
    scale_type: str,
    *,
    source: str = "kde",
    n_ints_list: Optional[List[int]] = None,
    nrep: int | None = None,
    n_scales: int | None = None,
    n_batches: int | None = None,
    redo: bool = False,
    nmax: int = 20,
) -> Dict[int, float]:
    """Estimate log M_only for every n_ints in this ScaleType's natural range.

    If ``n_ints_list`` is None, the range is derived from the
    empirical data filtered to ``scale_type`` (same rule as the H_only
    and H_IS wrappers).
    """
    if n_ints_list is None:
        n_ints_list = n_ints_for_scale_types(scale_type)
    out: Dict[int, float] = {}
    for n in n_ints_list:
        out[n] = estimate_Z_M_only(
            scale_type,
            n_ints=n,
            source=source,
            nrep=nrep,
            n_scales=n_scales,
            n_batches=n_batches,
            redo=redo,
            nmax=nmax,
        )
    return out

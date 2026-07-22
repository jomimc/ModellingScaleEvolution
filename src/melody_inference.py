"""Inferential statistics for the canonical Melody model fit.

Standalone exploratory module.  Do NOT wire into ``pipeline.py``.
Run as::

    python src/melody_inference.py [--B N] [--seed S] [--outdir DIR]
                                   [--subset S] [--strategy T]

Purpose
-------
``canonical_melody.py`` returns point estimates (sigma, L, I0) for the
IS·MC model with no uncertainty quantification.  This module adds 95 %
confidence intervals via three methods and plots the results.

**Method A** — Cluster bootstrap on the L1 fit.
    Same L1 objective as the published fit; the resampling unit is the
    *scale* (not the individual interval), because intervals within a
    scale share generative constraints (they approximately sum to
    ~1200 cents for octave-equivalent scales) and are not iid.

**Method B** — Switch the objective to a proper likelihood (NLL).
    Two CI methods on top of the MLE:

    * **B-profile**: profile-likelihood CIs (textbook; assumes iid, so
      CIs will be too narrow for our clustered data).
    * **B-boot**: cluster bootstrap on the MLE (same resampling unit
      as A; cluster-honest).

Diagnostic comparisons
    * A vs B-boot isolates the **objective effect** (L1 vs NLL/MLE).
    * B-profile vs B-boot isolates the **clustering effect** (iid-assumed
      vs cluster-honest).

NOTE on ``pipeline.py`` convention
    This module has a ``__main__`` block for convenience (reviewer asked
    for a standalone deliverable).  This is a deliberate exception to the
    project rule that ``pipeline.py`` is the only CLI entry point; the
    exception is documented in NEW_TASK_May_29.md.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2, gaussian_kde

# Import from the existing fit module — do NOT edit canonical_melody.py.
# _filter_subset and _flat_ints_and_weights are private helpers imported
# by name; we do not rename or promote them.
from canonical_melody import (
    PARAM_NAMES,          # ('sigma', 'L', 'I0')
    DEFAULT_X,            # np.arange(1, 900) — 1-cent grid
    _BOUNDS,              # {'sigma': (10,200), 'L': (1,100), 'I0': (1,500)}
    _INITIAL,             # {'sigma': 50, 'L': 20, 'I0': 100}
    _filter_subset,
    _flat_ints_and_weights,
    canonical_density,
    fit as l1_fit,
    empirical_density,
)
from config import PATH_CACHE, load_yaml


# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

# Chi-squared threshold for a 95 % profile-likelihood CI (1 degree of
# freedom).  The CI is the set of theta where
#   2 * (NLL_profile(theta) - NLL_min) <= _CHI2_95.
_CHI2_95 = float(chi2.ppf(0.95, df=1))   # ≈ 3.841

# Number of grid points for the profile-likelihood sweep per parameter.
# 40 is enough to resolve the CI boundary; widen the grid if crossings
# are not bracketed (logged at runtime).
_N_PROFILE_GRID = 40

# Fraction of MLE value by which the profile grid extends on each side.
# 0.60 → grid spans [0.40*mle, 1.60*mle] clamped to _BOUNDS.
_PROFILE_HALF_WIDTH = 0.60

# Floor used inside log() in the NLL to prevent log(0).  Canonical density
# is strictly positive over the grid, so this is a defensive guard only.
_LOG_EPS = 1e-300


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _draw_bootstrap_indices(n_scales: int, B: int, seed: int) -> np.ndarray:
    """Draw B bootstrap resample index arrays from a fixed RNG.

    Both ``bootstrap_l1`` and ``bootstrap_mle`` call this with the same
    arguments so they draw **identical scale resamples**.  Any difference
    between their CIs is therefore attributable to the objective function
    (L1 vs NLL), not to sampling variation.

    Parameters
    ----------
    n_scales : int
        Number of scales in the filtered subset.
    B : int
        Number of bootstrap replicates.
    seed : int
        RNG seed (fixed for reproducibility of this exploration).

    Returns
    -------
    indices : ndarray, shape (B, n_scales)
        Row ``b`` contains positional indices for replicate ``b``
        (sampling with replacement from 0 .. n_scales-1).
    """
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_scales, size=(B, n_scales))


def _freeze_kde_bandwidth(
    ints: np.ndarray, weights: np.ndarray
) -> tuple[gaussian_kde, float]:
    """Fit a KDE to the full data and return (kde, bandwidth_factor).

    The bandwidth factor is Scott's rule applied to the full sample.
    Passing the *same* factor as ``bw_method`` in bootstrap replicates
    ensures that the CI width reflects parameter uncertainty only, not
    variation in KDE smoothing across resamples.

    Returns
    -------
    kde : gaussian_kde
    bw_factor : float
        ``kde.factor`` — the scalar to pass as ``bw_method`` to
        subsequent ``gaussian_kde`` calls.  When ``bw_method`` is a
        scalar, scipy uses it as the bandwidth *factor* (multiplied by
        the data std to give the actual bandwidth); passing the same
        factor freezes the bandwidth scale.
    """
    kde = gaussian_kde(ints, weights=weights)
    return kde, float(kde.factor)


def _bootstrap_pmf(
    df_boot,
    strategy: str,
    X: np.ndarray,
    bw_factor: float,
    nmax: int = 20,
) -> np.ndarray:
    """Compute the sum-normalised empirical PMF for one bootstrap sample.

    Re-builds (ints, weights) from the resampled DataFrame so that the
    regional cap and 1/n_intervals weighting are recomputed on the
    resampled set — exactly as prescribed in the task spec.

    Parameters
    ----------
    df_boot : DataFrame
        One bootstrap resample of the filtered subset (may contain
        duplicate rows; ``reset_index`` before passing in).
    strategy : str
        Passed to ``_flat_ints_and_weights``.
    X : ndarray
        Step-size grid.
    bw_factor : float
        Frozen KDE bandwidth factor.
    nmax : int
        Regional cap.

    Returns
    -------
    prob : ndarray, shape (len(X),)
        Sum-normalised PMF.  Sums to 1 over X.
    """
    ints, weights = _flat_ints_and_weights(df_boot, strategy, nmax=nmax)
    prob = gaussian_kde(ints, weights=weights, bw_method=bw_factor)(X)
    return prob / prob.sum()


def _make_nll_fn(
    ints: np.ndarray, weights: np.ndarray, X: np.ndarray
):
    """Return a callable NLL([sigma, L, I0]) for scipy.optimize.minimize.

    The likelihood is::

        NLL(sigma, L, I0) = -sum_i  w_i * log p(x_i | sigma, L, I0)

    where ``p`` is ``canonical_density`` evaluated at the continuous
    interval value ``x_i`` via linear interpolation from the 1-cent grid.

    Interpolation is chosen over evaluating the unnormalised product at
    ``x_i`` and dividing by the trapz integral because it reuses the
    same normalised density that the L1 fit uses, making the two
    objectives directly comparable.

    Parameters
    ----------
    ints : ndarray
        Observed interval values, already filtered to (0, 900) cents.
    weights : ndarray
        Per-interval weights (same length as ``ints``).
    X : ndarray
        1-cent grid (DEFAULT_X = 1..899).

    Returns
    -------
    nll : callable
        ``nll([sigma, L, I0]) -> float``.
    """
    def nll(params_vec):
        """Negative log-likelihood of observed intervals under the Melody model."""
        sigma, L, I0 = params_vec
        # Evaluate the trapz-normalised canonical density on the 1-cent grid.
        p_grid = canonical_density(X, sigma, L, I0)
        # Interpolate to continuous observed values.
        p_obs = np.interp(ints, X, p_grid)
        # Weighted NLL.  The floor guards against log(0) for any stray
        # value that falls exactly at the grid boundary.
        return -float(np.dot(weights, np.log(np.maximum(p_obs, _LOG_EPS))))

    return nll


def _interpolate_ci_crossing(
    grid: np.ndarray,
    stat: np.ndarray,
    threshold: float,
    side: str,
) -> tuple[float, bool]:
    """Find where a U-shaped profile statistic crosses a threshold.

    Parameters
    ----------
    grid : ndarray
        Parameter values (monotone increasing).
    stat : ndarray
        Profile statistic ``2*(NLL_profile - NLL_min)``, U-shaped with
        minimum near the MLE.  May contain NaNs for failed grid points.
    threshold : float
        The chi-squared threshold (``_CHI2_95`` ≈ 3.841).
    side : 'lower' or 'upper'
        Which side of the CI to find.

    Returns
    -------
    crossing : float
        Interpolated crossing.  Returns the grid edge if not found.
    bracketed : bool
        True if a crossing was found strictly inside the grid.
    """
    mle_idx = int(np.nanargmin(stat))

    if side == "lower":
        # Walk left from MLE; find adjacent pair where stat crosses
        # from below threshold (near MLE) to above threshold (far left).
        for i in range(mle_idx, 0, -1):
            if np.isnan(stat[i]) or np.isnan(stat[i - 1]):
                continue
            if stat[i] < threshold <= stat[i - 1]:
                # Linear interpolation.
                t = (threshold - stat[i]) / (stat[i - 1] - stat[i])
                return float(grid[i] + t * (grid[i - 1] - grid[i])), True
        return float(grid[0]), False   # boundary not reached

    else:  # upper
        for i in range(mle_idx, len(grid) - 1):
            if np.isnan(stat[i]) or np.isnan(stat[i + 1]):
                continue
            if stat[i] < threshold <= stat[i + 1]:
                t = (threshold - stat[i]) / (stat[i + 1] - stat[i])
                return float(grid[i] + t * (grid[i + 1] - grid[i])), True
        return float(grid[-1]), False  # boundary not reached


# ---------------------------------------------------------------------------
# Method A — Cluster bootstrap on the L1 fit
# ---------------------------------------------------------------------------

def bootstrap_l1(
    df,
    subset: str = "Vocal",
    strategy: str = "region_scale",
    B: int = 1000,
    seed: int = 0,
) -> dict:
    """Cluster bootstrap 95 % CIs for the L1-fitted (sigma, L, I0).

    The resampling unit is the *scale* (one row of the filtered subset
    DataFrame), not the individual interval.  Intervals within a scale
    are not iid — they share generative constraints — so treating the
    scale as the unit gives honest uncertainty estimates.

    The KDE bandwidth is frozen at the full-sample Scott's-rule value
    so that CI width reflects parameter uncertainty only, not bandwidth
    noise.

    Parameters
    ----------
    df : DataFrame
        Full scales DataFrame (output of ``scales.load_all_scales()``).
    subset : str
    strategy : str
    B : int
        Number of bootstrap replicates.
    seed : int
        Fixed RNG seed.

    Returns
    -------
    dict
        ``point_estimate`` : dict {param: value} — L1 fit on full data.
        ``ci_lower``       : dict {param: value} — 2.5th percentile.
        ``ci_upper``       : dict {param: value} — 97.5th percentile.
        ``boot_params``    : ndarray (n_success, 3) — per-replicate
                             (sigma, L, I0).
        ``resample_idx``   : ndarray (B, n_scales) — resample matrix
                             (shared with ``bootstrap_mle`` at same seed).
        ``n_attempted``    : int — B.
        ``n_success``      : int — converged replicates.
        ``n_skipped``      : int — dropped (failure or degenerate sample).
        ``bw_factor``      : float — frozen KDE bandwidth factor.
        ``result_full``    : OptimizeResult — full-data optimiser result.
    """
    X = DEFAULT_X
    sub = _filter_subset(df, subset)
    n_scales = len(sub)

    # --- Step 1: full-data L1 point estimate (the published result) ----------
    # This is the headline value; it must not move.
    fitted, result_full = l1_fit(df, subset=subset, strategy=strategy)
    print(
        f"[A] Full-data L1 fit:  success={result_full.success}, "
        f"fun={result_full.fun:.6f}, nit={result_full.nit}"
    )
    print(f"    message: '{result_full.message}'")

    # --- Step 2: freeze KDE bandwidth ----------------------------------------
    # Scott's rule computed once on the full data; reused in every replicate.
    ints_full, weights_full = _flat_ints_and_weights(sub, strategy)
    _, bw_factor = _freeze_kde_bandwidth(ints_full, weights_full)

    # --- Step 3: generate resample matrix ------------------------------------
    # Generated upfront so bootstrap_mle can replicate the identical
    # sequence by calling _draw_bootstrap_indices with the same arguments.
    resample_idx = _draw_bootstrap_indices(n_scales, B, seed)
    sub_reset = sub.reset_index(drop=True)

    # --- Step 4: B bootstrap replicates --------------------------------------
    boot_params = []
    n_skipped = 0
    x0 = [_INITIAL[n] for n in PARAM_NAMES]
    bounds = [_BOUNDS[n] for n in PARAM_NAMES]

    for b in range(B):
        idx = resample_idx[b]
        df_boot = sub_reset.iloc[idx].reset_index(drop=True)

        # Build empirical PMF for this bootstrap sample with frozen bandwidth.
        try:
            Y_boot = _bootstrap_pmf(df_boot, strategy, X, bw_factor)
        except Exception:
            # Degenerate sample (e.g. all intervals identical) — skip.
            n_skipped += 1
            continue

        # Re-fit L1 objective: same bounds and initial values as the
        # published fit, applied to the bootstrap empirical PMF.
        def _obj(free_vec, _Y=Y_boot):
            s, l, i0 = free_vec
            Y_fit = canonical_density(X, s, l, i0)
            return float(np.abs(Y_fit - _Y).sum())

        res = minimize(_obj, x0=x0, bounds=bounds)
        if not res.success:
            n_skipped += 1
            continue
        boot_params.append(res.x.copy())

    boot_params = np.array(boot_params)   # (n_success, 3)
    n_success = len(boot_params)

    # 95 % percentile CIs from the bootstrap distribution of each parameter.
    ci_lower, ci_upper = {}, {}
    for j, name in enumerate(PARAM_NAMES):
        ci_lower[name] = float(np.percentile(boot_params[:, j], 2.5))
        ci_upper[name] = float(np.percentile(boot_params[:, j], 97.5))

    return {
        "point_estimate": fitted,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "boot_params": boot_params,
        "resample_idx": resample_idx,
        "n_attempted": B,
        "n_success": n_success,
        "n_skipped": n_skipped,
        "bw_factor": bw_factor,
        "result_full": result_full,
    }


def profile_l1_ci(
    df,
    subset: str = "Vocal",
    strategy: str = "region_scale",
    l1_result: Optional[dict] = None,
    alpha: float = 0.05,
) -> dict:
    """Profile L1 CIs for sigma, L, I0, with bootstrap-calibrated threshold.

    Analogous to ``profile_likelihood_ci`` (Method B-profile) but for the
    L1 objective: fix one parameter at a grid of values, optimise the
    other two against the empirical PMF, record the profile L1.

    Because the L1 objective has no distributional theory (unlike NLL where
    ``2*(NLL_profile - NLL_min) ~ chi2(1)``), the threshold must be
    calibrated from data.  We use the existing bootstrap distribution:
    for each bootstrap replicate b, interpolate the full-data profile L1
    curve at the bootstrap parameter value theta_k_b; the increment
    ``L1_profile(theta_k_b) - L1_min`` is how much the full-data landscape
    rises at that replicate's optimum.  The (1-alpha) percentile of these
    increments is the threshold Δ*.

    The CI is all theta_k where ``L1_profile(theta_k) - L1_min ≤ Δ*``.

    Interpretation
    --------------
    * Profile CI >> bootstrap CI: the L1 landscape is flat — many parameter
      values give nearly the same loss.
    * Profile CI ≈ bootstrap CI: landscape curvature and sampling variability
      are comparable.

    Parameters
    ----------
    df : DataFrame
    subset : str
    strategy : str
    l1_result : dict
        Output of ``bootstrap_l1()``.  Provides ``point_estimate``,
        ``boot_params``, ``bw_factor``, ``result_full``.
    alpha : float
        Significance level (default 0.05 → 95 % CI).

    Returns
    -------
    dict
        ``ci``             : dict {param: (lower, upper)}.
        ``profile_curves`` : dict {param: {'grid': ..., 'stat': ...}}
                             where ``stat`` = L1_profile - L1_min.
        ``thresholds``     : dict {param: Δ*} — calibrated per parameter.
        ``bracketed``      : dict {param: (lower_ok, upper_ok)}.
    """
    if l1_result is None:
        raise ValueError("Pass the output of bootstrap_l1() as `l1_result`.")

    X = DEFAULT_X
    sub = _filter_subset(df, subset)

    # Reconstruct the full-data empirical PMF with the frozen bandwidth so
    # the profile objective is identical to the one used in bootstrap_l1.
    ints_full, weights_full = _flat_ints_and_weights(sub, strategy)
    bw_factor = l1_result["bw_factor"]
    Y_emp = gaussian_kde(ints_full, weights=weights_full, bw_method=bw_factor)(X)
    Y_emp = Y_emp / Y_emp.sum()

    l1_min = float(l1_result["result_full"].fun)
    point_est = l1_result["point_estimate"]
    boot_params = l1_result["boot_params"]   # (n_success, 3)

    ci = {}
    profile_curves = {}
    thresholds = {}
    bracketed = {}

    for k, name in enumerate(PARAM_NAMES):
        point_val = point_est[name]
        other_names = [n for n in PARAM_NAMES if n != name]
        other_bounds = [_BOUNDS[n] for n in other_names]
        x0_other = [point_est[n] for n in other_names]

        boot_vals_k = boot_params[:, k]

        # Grid: cover _PROFILE_HALF_WIDTH around the point estimate AND
        # the full bootstrap distribution.  The calibration interpolates
        # the profile curve at each bootstrap value, so the grid must
        # span at least the 1st–99th percentile of the bootstrap.
        lo_grid = min(
            point_val * (1.0 - _PROFILE_HALF_WIDTH),
            float(np.percentile(boot_vals_k, 1)),
        )
        hi_grid = max(
            point_val * (1.0 + _PROFILE_HALF_WIDTH),
            float(np.percentile(boot_vals_k, 99)),
        )
        lo_grid = max(lo_grid, _BOUNDS[name][0])
        hi_grid = min(hi_grid, _BOUNDS[name][1])
        grid = np.linspace(lo_grid, hi_grid, _N_PROFILE_GRID)

        l1_profile = np.full(len(grid), np.nan)
        for i, theta_val in enumerate(grid):
            # Fix this parameter; optimise the other two.
            def _profile_obj(free_vec, _theta=theta_val):
                params_dict = dict(zip(other_names, free_vec))
                params_dict[name] = _theta
                params_ordered = [params_dict[n] for n in PARAM_NAMES]
                Y_fit = canonical_density(X, *params_ordered)
                return float(np.abs(Y_fit - Y_emp).sum())

            res = minimize(_profile_obj, x0=x0_other, bounds=other_bounds)
            if res.success or np.isfinite(res.fun):
                l1_profile[i] = res.fun

        # Profile increment (U-shaped, minimum near the full-data optimum).
        stat = l1_profile - l1_min

        # Calibrate the threshold from the bootstrap distribution.
        # Interpolate stat at each bootstrap replicate's parameter value;
        # the (1-alpha) percentile is the threshold.
        l1_at_boot = np.interp(boot_vals_k, grid, stat)
        threshold = float(np.percentile(l1_at_boot, (1.0 - alpha) * 100))
        thresholds[name] = threshold

        profile_curves[name] = {"grid": grid, "stat": stat}

        # Interpolate CI crossings (where stat first crosses threshold on
        # each side of the minimum).
        ci_lo, lo_ok = _interpolate_ci_crossing(grid, stat, threshold, "lower")
        ci_hi, hi_ok = _interpolate_ci_crossing(grid, stat, threshold, "upper")
        ci[name] = (ci_lo, ci_hi)
        bracketed[name] = (lo_ok, hi_ok)

        if not lo_ok:
            print(
                f"[A-profile] WARNING: {name} lower CI boundary not bracketed "
                f"— grid lower edge returned.  Widen _PROFILE_HALF_WIDTH."
            )
        if not hi_ok:
            print(
                f"[A-profile] WARNING: {name} upper CI boundary not bracketed "
                f"— grid upper edge returned.  Widen _PROFILE_HALF_WIDTH."
            )

    return {
        "ci": ci,
        "profile_curves": profile_curves,
        "thresholds": thresholds,
        "bracketed": bracketed,
    }


# ---------------------------------------------------------------------------
# Method B — MLE fit, profile-likelihood CIs, and cluster bootstrap on MLE
# ---------------------------------------------------------------------------

def fit_mle(
    df,
    subset: str = "Vocal",
    strategy: str = "region_scale",
) -> dict:
    """Fit the canonical Melody model by maximum weighted likelihood.

    The log-likelihood is::

        ell(sigma, L, I0) = sum_i  w_i * log p(x_i | sigma, L, I0)

    where ``p`` is ``canonical_density`` interpolated at the continuous
    interval value ``x_i`` (see ``_make_nll_fn`` for details).

    Intervals outside (0, 900) cents are dropped before optimising
    (``canonical_density`` is only defined on the 1-cent grid 1..899).

    Parameters
    ----------
    df : DataFrame
    subset : str
    strategy : str

    Returns
    -------
    dict
        ``params``      : dict {param: value} — MLE point estimate.
        ``nll``         : float — NLL at MLE (NLL_min used by profile CI).
        ``result``      : OptimizeResult.
        ``n_dropped``   : int — intervals outside (0, 900) cents.
        ``ints_in``     : ndarray — filtered interval values.
        ``weights_in``  : ndarray — filtered weights.
    """
    X = DEFAULT_X
    sub = _filter_subset(df, subset)
    ints_full, weights_full = _flat_ints_and_weights(sub, strategy)

    # Drop intervals outside the support of canonical_density.
    mask = (ints_full > 0) & (ints_full < 900)
    n_dropped = int((~mask).sum())
    if n_dropped > 0:
        print(
            f"[B-MLE] Dropped {n_dropped} intervals outside (0, 900) cents "
            f"({n_dropped / len(ints_full) * 100:.2f} % of total)."
        )
    ints_in = ints_full[mask]
    weights_in = weights_full[mask]

    nll_fn = _make_nll_fn(ints_in, weights_in, X)
    x0 = [_INITIAL[n] for n in PARAM_NAMES]
    bounds = [_BOUNDS[n] for n in PARAM_NAMES]

    result = minimize(nll_fn, x0=x0, bounds=bounds, method="L-BFGS-B")
    params = dict(zip(PARAM_NAMES, result.x))

    print(
        f"[B-MLE] Full-data MLE fit: success={result.success}, "
        f"nll={result.fun:.4f}, nit={result.nit}"
    )
    print(f"        message: '{result.message}'")

    return {
        "params": params,
        "nll": float(result.fun),
        "result": result,
        "n_dropped": n_dropped,
        "ints_in": ints_in,
        "weights_in": weights_in,
    }


def profile_likelihood_ci(
    df,
    subset: str = "Vocal",
    strategy: str = "region_scale",
    mle: Optional[dict] = None,
    alpha: float = 0.05,
) -> dict:
    """Profile-likelihood 95 % CIs for sigma, L, I0.

    For each parameter theta_k in {sigma, L, I0}:

    1. Sweep a grid of ~40 values around the MLE.
    2. At each grid value, fix theta_k and re-optimise the other two
       parameters (starting from their MLE values).
    3. Compute the profile statistic ``2*(NLL_profile - NLL_min)`` at
       each grid point.
    4. The 95 % CI is where the profile statistic crosses
       ``chi2.ppf(0.95, df=1) ≈ 3.841``; the crossing is interpolated.

    **WARNING**: Profile CIs assume iid observations.  Our intervals are
    clustered within scales, so these CIs will be too narrow.  Compare
    with B-boot CIs to quantify the clustering effect.

    Parameters
    ----------
    df : DataFrame
    subset : str
    strategy : str
    mle : dict
        Output of ``fit_mle()``.  Provides NLL_min, MLE params, and
        the already-filtered interval data (avoids re-filtering).
    alpha : float
        Significance level. Default 0.05 → 95 % CI.

    Returns
    -------
    dict
        ``ci``             : dict {param: (lower, upper)}.
        ``profile_curves`` : dict {param: {'grid': ..., 'stat': ...}}.
        ``threshold``      : float — chi-squared threshold used.
        ``bracketed``      : dict {param: (lower_ok, upper_ok)} — True if
                             the CI boundary was found strictly inside the
                             grid (False means the grid edge was returned).
    """
    if mle is None:
        raise ValueError("Pass the output of fit_mle() as `mle`.")

    X = DEFAULT_X
    # Reuse the already-filtered data from fit_mle.
    ints_in = mle["ints_in"]
    weights_in = mle["weights_in"]
    nll_fn = _make_nll_fn(ints_in, weights_in, X)
    nll_min = mle["nll"]
    threshold = float(chi2.ppf(1.0 - alpha, df=1))

    ci = {}
    profile_curves = {}
    bracketed = {}

    for name in PARAM_NAMES:
        mle_val = mle["params"][name]
        other_names = [n for n in PARAM_NAMES if n != name]
        other_bounds = [_BOUNDS[n] for n in other_names]
        # Start the inner optimisation from MLE values of the other
        # parameters — much faster convergence than _INITIAL.
        x0_other = [mle["params"][n] for n in other_names]

        # Grid: ±_PROFILE_HALF_WIDTH around MLE, clamped to _BOUNDS.
        lo_grid = max(mle_val * (1.0 - _PROFILE_HALF_WIDTH), _BOUNDS[name][0])
        hi_grid = min(mle_val * (1.0 + _PROFILE_HALF_WIDTH), _BOUNDS[name][1])
        grid = np.linspace(lo_grid, hi_grid, _N_PROFILE_GRID)

        profile_nll = np.full(len(grid), np.nan)
        for i, theta_val in enumerate(grid):
            # Fix theta_val for this parameter; optimise the other two.
            # Default-argument capture (_theta=theta_val) is needed because
            # the closure would otherwise bind to the loop variable.
            def _profile_obj(free_vec, _theta=theta_val):
                params_dict = dict(zip(other_names, free_vec))
                params_dict[name] = _theta
                params_vec = [params_dict[n] for n in PARAM_NAMES]
                return nll_fn(params_vec)

            res = minimize(
                _profile_obj, x0=x0_other, bounds=other_bounds,
                method="L-BFGS-B",
            )
            # Accept if converged or if the result is finite (near-success
            # with small gradient is common at tight bounds).
            if res.success or np.isfinite(res.fun):
                profile_nll[i] = res.fun

        # Profile statistic (should be U-shaped with minimum near MLE).
        stat = 2.0 * (profile_nll - nll_min)
        profile_curves[name] = {"grid": grid, "stat": stat}

        # Interpolate CI boundaries.
        ci_lo, lo_ok = _interpolate_ci_crossing(grid, stat, threshold, "lower")
        ci_hi, hi_ok = _interpolate_ci_crossing(grid, stat, threshold, "upper")
        ci[name] = (ci_lo, ci_hi)
        bracketed[name] = (lo_ok, hi_ok)

        if not lo_ok:
            print(
                f"[B-profile] WARNING: {name} lower CI boundary not bracketed "
                f"— grid lower edge returned.  Widen _PROFILE_HALF_WIDTH."
            )
        if not hi_ok:
            print(
                f"[B-profile] WARNING: {name} upper CI boundary not bracketed "
                f"— grid upper edge returned.  Widen _PROFILE_HALF_WIDTH."
            )

    return {
        "ci": ci,
        "profile_curves": profile_curves,
        "threshold": threshold,
        "bracketed": bracketed,
    }


def bootstrap_mle(
    df,
    subset: str = "Vocal",
    strategy: str = "region_scale",
    B: int = 1000,
    seed: int = 0,
) -> dict:
    """Cluster bootstrap 95 % CIs for the MLE-fitted (sigma, L, I0).

    Identical resampling procedure to ``bootstrap_l1`` — same seed and
    therefore the same sequence of scale resamples (via
    ``_draw_bootstrap_indices``).  Any difference between the two sets of
    CIs is attributable to the objective function (L1 vs NLL) alone.

    The inner fit minimises the NLL on the raw interval data from each
    bootstrap sample (no KDE involved).

    Parameters
    ----------
    df : DataFrame
    subset : str
    strategy : str
    B : int
    seed : int

    Returns
    -------
    dict
        ``point_estimate`` : dict — MLE on full data.
        ``ci_lower``       : dict — 2.5th percentile.
        ``ci_upper``       : dict — 97.5th percentile.
        ``boot_params``    : ndarray (n_success, 3).
        ``n_attempted``    : int.
        ``n_success``      : int.
        ``n_skipped``      : int.
        ``mle_full``       : dict — output of ``fit_mle()`` on full data.
    """
    X = DEFAULT_X
    sub = _filter_subset(df, subset)
    n_scales = len(sub)

    # --- Full-data MLE (point estimate) --------------------------------------
    mle = fit_mle(df, subset=subset, strategy=strategy)

    # --- Resample matrix — same seed → same scales drawn as bootstrap_l1 ----
    resample_idx = _draw_bootstrap_indices(n_scales, B, seed)
    sub_reset = sub.reset_index(drop=True)

    # --- B bootstrap replicates, NLL objective --------------------------------
    boot_params = []
    n_skipped = 0
    x0 = [_INITIAL[n] for n in PARAM_NAMES]
    bounds = [_BOUNDS[n] for n in PARAM_NAMES]

    for b in range(B):
        idx = resample_idx[b]
        df_boot = sub_reset.iloc[idx].reset_index(drop=True)

        # Get raw intervals and weights for this bootstrap sample.
        try:
            ints_b, weights_b = _flat_ints_and_weights(df_boot, strategy)
        except Exception:
            n_skipped += 1
            continue

        # Drop out-of-grid intervals (same filter as in fit_mle).
        mask = (ints_b > 0) & (ints_b < 900)
        ints_b = ints_b[mask]
        weights_b = weights_b[mask]
        if len(ints_b) == 0:
            n_skipped += 1
            continue

        nll_b = _make_nll_fn(ints_b, weights_b, X)
        res = minimize(nll_b, x0=x0, bounds=bounds, method="L-BFGS-B")
        if not res.success:
            n_skipped += 1
            continue
        boot_params.append(res.x.copy())

    boot_params = np.array(boot_params)   # (n_success, 3)
    n_success = len(boot_params)

    ci_lower, ci_upper = {}, {}
    for j, name in enumerate(PARAM_NAMES):
        ci_lower[name] = float(np.percentile(boot_params[:, j], 2.5))
        ci_upper[name] = float(np.percentile(boot_params[:, j], 97.5))

    return {
        "point_estimate": mle["params"],
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "boot_params": boot_params,
        "n_attempted": B,
        "n_success": n_success,
        "n_skipped": n_skipped,
        "mle_full": mle,
    }


# ---------------------------------------------------------------------------
# Distribution comparison
# ---------------------------------------------------------------------------

def compare_to_distribution(
    df,
    subset: str = "Vocal",
    strategy: str = "region_scale",
    other_pmf: Optional[np.ndarray] = None,
    l1_result: Optional[dict] = None,
    seed: int = 0,
    B: int = 1000,
    nmax: int = 20,
) -> dict:
    """Paired cluster bootstrap: is Melody a better fit than ``other_pmf``?

    Test statistic::

        delta = L1(other_pmf, emp_pmf) - L1(Melody_pmf, emp_pmf)

    Positive delta means Melody is closer to the empirical distribution.

    Both model PMFs are held **fixed** at full-data values; only the
    empirical PMF varies across bootstrap resamples.  Evaluating both L1
    distances against the *same* bootstrap empirical PMF (the "paired"
    structure) controls for sampling variability in the empirical
    distribution — differences in the CI are attributable to the models'
    relative fit, not to the particular scales sampled.

    ``other_pmf`` can be any pre-computed distribution on the DEFAULT_X
    grid: a Harmony model prediction, a simple exponential, a flat
    distribution, etc.  It is sum-normalised internally.

    Parameters
    ----------
    df : DataFrame
    subset : str
    strategy : str
    other_pmf : ndarray, shape (len(DEFAULT_X),)
        Pre-computed PMF on the 1..899 cent grid.  Sum-normalised internally.
    l1_result : dict
        Output of ``bootstrap_l1()``.  Provides ``point_estimate`` (fixed
        Melody parameters) and ``bw_factor`` (frozen KDE bandwidth).
    seed : int
        RNG seed for bootstrap.  Using the same seed as ``bootstrap_l1``
        reuses the identical scale resamples (useful for paired comparisons
        across runs); a different seed gives an independent bootstrap.
    B : int
        Bootstrap replicates.
    nmax : int
        Regional cap for ``_flat_ints_and_weights``.

    Returns
    -------
    dict
        ``delta_observed`` : float — L1(other) - L1(Melody) on full data.
                             Positive = Melody fits better.
        ``delta_boot``     : ndarray (n_success,) — bootstrap distribution
                             of delta.
        ``ci_lower``       : float — 2.5th percentile (95 % CI lower bound).
        ``ci_upper``       : float — 97.5th percentile (95 % CI upper bound).
        ``p_value``        : float — fraction of delta_boot ≤ 0.  Small p
                             means Melody is consistently better across
                             scale resamples.
        ``n_attempted``    : int — B.
        ``n_success``      : int — converged replicates.
        ``n_skipped``      : int — dropped (degenerate resample).
    """
    if other_pmf is None:
        raise ValueError("Pass other_pmf — a PMF array on the DEFAULT_X grid.")
    if l1_result is None:
        raise ValueError("Pass the output of bootstrap_l1() as `l1_result`.")

    X = DEFAULT_X
    sub = _filter_subset(df, subset)
    n_scales = len(sub)

    # Normalise the comparison PMF (defensive; caller may have already done it).
    other_pmf = np.asarray(other_pmf, dtype=float)
    other_pmf = other_pmf / other_pmf.sum()

    # Fixed Melody PMF (full-data L1 point estimate).
    melody_params = l1_result["point_estimate"]
    melody_pmf = canonical_density(X, **melody_params)
    melody_pmf = melody_pmf / melody_pmf.sum()

    bw_factor = l1_result["bw_factor"]

    # Full-data empirical PMF (frozen bandwidth, same as bootstrap_l1).
    ints_full, weights_full = _flat_ints_and_weights(sub, strategy, nmax=nmax)
    Y_emp_full = gaussian_kde(
        ints_full, weights=weights_full, bw_method=bw_factor
    )(X)
    Y_emp_full = Y_emp_full / Y_emp_full.sum()

    # Observed delta on the full data.
    delta_observed = float(
        np.abs(other_pmf - Y_emp_full).sum()
        - np.abs(melody_pmf - Y_emp_full).sum()
    )
    print(
        f"[compare] delta_observed = {delta_observed:.5f}  "
        f"({'Melody better' if delta_observed > 0 else 'other better'})"
    )

    # Bootstrap: resample scales, compute delta on each bootstrap PMF.
    resample_idx = _draw_bootstrap_indices(n_scales, B, seed)
    sub_reset = sub.reset_index(drop=True)

    delta_boot = []
    n_skipped = 0

    for b in range(B):
        idx = resample_idx[b]
        df_boot = sub_reset.iloc[idx].reset_index(drop=True)

        try:
            Y_boot = _bootstrap_pmf(df_boot, strategy, X, bw_factor, nmax=nmax)
        except Exception:
            n_skipped += 1
            continue

        # Paired: both L1 distances evaluated against the same bootstrap PMF.
        d = float(
            np.abs(other_pmf - Y_boot).sum()
            - np.abs(melody_pmf - Y_boot).sum()
        )
        delta_boot.append(d)

    delta_boot = np.array(delta_boot)
    n_success = len(delta_boot)

    ci_lower = float(np.percentile(delta_boot, 2.5))
    ci_upper = float(np.percentile(delta_boot, 97.5))
    # One-sided p-value: fraction of resamples where other fits at least
    # as well as Melody.  Small p = Melody is consistently better.
    p_value = float(np.mean(delta_boot <= 0))

    print(
        f"[compare] 95% CI on delta: [{ci_lower:.5f}, {ci_upper:.5f}]  "
        f"p_value = {p_value:.4f}"
    )
    print(
        f"[compare] Bootstrap: {n_success}/{B} succeeded "
        f"({n_skipped} skipped)."
    )

    return {
        "delta_observed": delta_observed,
        "delta_boot": delta_boot,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "p_value": p_value,
        "n_attempted": B,
        "n_success": n_success,
        "n_skipped": n_skipped,
    }


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _compute_density_band(
    boot_params: np.ndarray, X: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Pointwise 2.5th and 97.5th percentile band of the model density.

    Evaluates ``canonical_density`` for each bootstrap (sigma, L, I0)
    triple, sum-normalises each replicate (consistent with how the central
    fit is displayed), then takes the per-point 95 % interval across all
    replicates.

    Parameters
    ----------
    boot_params : ndarray, shape (n_success, 3)
        Each row is one bootstrap (sigma, L, I0).
    X : ndarray
        Step-size grid.

    Returns
    -------
    lo, hi : ndarray, shape (len(X),)
        Lower and upper bounds of the 95 % pointwise CI band.
    """
    densities = np.array([
        canonical_density(X, *row) for row in boot_params
    ])  # (n_success, len(X))
    # Sum-normalise each replicate so the band is on the same scale as
    # the empirical PMF and the central fit.
    densities /= densities.sum(axis=1, keepdims=True)
    lo = np.percentile(densities, 2.5, axis=0)
    hi = np.percentile(densities, 97.5, axis=0)
    return lo, hi


def _save_figure(
    method_label: str,
    X: np.ndarray,
    Y_emp: np.ndarray,
    Y_central: np.ndarray,
    band_lo: np.ndarray,
    band_hi: np.ndarray,
    title: str,
    outdir: Path,
    filename: str,
) -> Path:
    """Plot empirical KDE, central fit, and 95 % CI band; save to disk.

    Parameters
    ----------
    method_label : str
        Label for the fit line in the legend.
    X : ndarray
    Y_emp : ndarray
        Sum-normalised empirical PMF (full data, frozen KDE bandwidth).
    Y_central : ndarray
        Sum-normalised central model density.
    band_lo, band_hi : ndarray
        Pointwise 2.5th / 97.5th percentile over bootstrap replicates.
    title : str
    outdir : Path
    filename : str

    Returns
    -------
    Path to the saved figure.
    """
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        X, Y_emp, color="C0", linewidth=2,
        label="empirical KDE (full data)",
    )
    ax.plot(
        X, Y_central, color="C1", linewidth=2, linestyle="--",
        label=f"{method_label} fit",
    )
    ax.fill_between(
        X, band_lo, band_hi, alpha=0.25, color="C1",
        label="95 % pointwise CI band",
    )

    ax.set_xlabel("step size (cents)")
    ax.set_ylabel("probability (sum = 1)")
    ax.set_title(title)
    ax.legend(fontsize=9)
    fig.tight_layout()

    outpath = outdir / filename
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    return outpath


def _print_table(
    l1_fitted: dict,
    a_boot_ci_lo: dict,
    a_boot_ci_hi: dict,
    a_prof_ci: dict,
    mle_params: dict,
    b_prof_ci: dict,
    b_boot_ci_lo: dict,
    b_boot_ci_hi: dict,
) -> None:
    """Print Method A and Method B comparison tables to stdout.

    Prints two separate tables:
    - Method A: L1 point | A-boot CI (sampling) | A-profile CI (landscape)
    - Method B: B-MLE point | B-profile CI (iid) | B-boot CI (cluster)
    """
    labels = {"sigma": "sigma", "L": "L", "I0": "I0"}

    # --- Method A table ------------------------------------------------------
    col_w_a = [10, 12, 22, 22]
    header_a = (
        f"{'Parameter':<{col_w_a[0]}}"
        f"{'L1 point':>{col_w_a[1]}}"
        f"{'A-boot CI (sampling)':>{col_w_a[2]}}"
        f"{'A-profile CI (landscape)':>{col_w_a[3]}}"
    )
    sep_a = "-" * len(header_a)

    print()
    print("Method A — L1 objective")
    print(header_a)
    print(sep_a)

    for name in PARAM_NAMES:
        l1_pt = l1_fitted[name]
        ab_lo, ab_hi = a_boot_ci_lo[name], a_boot_ci_hi[name]
        ap_lo, ap_hi = a_prof_ci[name]

        ab_str = f"[{ab_lo:.3g}, {ab_hi:.3g}]"
        ap_str = f"[{ap_lo:.3g}, {ap_hi:.3g}]"

        print(
            f"{labels[name]:<{col_w_a[0]}}"
            f"{l1_pt:>{col_w_a[1]}.4g}"
            f"{ab_str:>{col_w_a[2]}}"
            f"{ap_str:>{col_w_a[3]}}"
        )

    print()

    # --- Method B table ------------------------------------------------------
    col_w_b = [10, 14, 22, 22]
    header_b = (
        f"{'Parameter':<{col_w_b[0]}}"
        f"{'B-MLE point':>{col_w_b[1]}}"
        f"{'B-profile CI (iid)':>{col_w_b[2]}}"
        f"{'B-boot CI (cluster)':>{col_w_b[3]}}"
    )
    sep_b = "-" * len(header_b)

    print("Method B — NLL/MLE objective")
    print(header_b)
    print(sep_b)

    for name in PARAM_NAMES:
        mle_pt = mle_params[name]
        bp_lo, bp_hi = b_prof_ci[name]
        bb_lo, bb_hi = b_boot_ci_lo[name], b_boot_ci_hi[name]

        bp_str = f"[{bp_lo:.3g}, {bp_hi:.3g}]"
        bb_str = f"[{bb_lo:.3g}, {bb_hi:.3g}]"

        print(
            f"{labels[name]:<{col_w_b[0]}}"
            f"{mle_pt:>{col_w_b[1]}.4g}"
            f"{bp_str:>{col_w_b[2]}}"
            f"{bb_str:>{col_w_b[3]}}"
        )

    print()


# ---------------------------------------------------------------------------
# Objective grid — visualise the flat basin around the canonical optimum
# ---------------------------------------------------------------------------
#
# The canonical fit reports point estimates with no picture of the
# parameter landscape. The bootstrap / profile CIs above hint that the L1
# basin is broad and the parameters trade off; this brute-force grid lets
# us see it directly. We compute the SAME L1 objective the canonical fit
# minimises (``canonical_density`` vs the sum-normalised empirical PMF) on
# a grid around the optimum, and cache the parameter axes alongside the
# full objective cube so the grid can be loaded and inspected later.


def _basin_cache_path() -> Path:
    """Location of the cached objective grid (.npz)."""
    return Path(PATH_CACHE) / "melody_basin" / "objective_grid.npz"


def objective_grid(
    df=None,
    subset: str = "Vocal",
    strategy: str = "region_scale",
    lo_factor: float = 0.5,
    hi_factor: float = 2.0,
    n: int = 50,
    redo: bool = False,
) -> dict:
    """Brute-force the L1 objective on a grid around the canonical optimum.

    The grid spans ``[lo_factor*opt, hi_factor*opt]`` per parameter
    (clamped to ``_BOUNDS``) at ``n`` points each — by default from half
    the optimum to double it. The objective matches the canonical fit
    exactly: ``|canonical_density(X, σ, L, I0) - Y_emp|.sum()`` with
    ``Y_emp`` the sum-normalised empirical step PMF.

    Caches to ``_basin_cache_path()`` and returns the loaded grid. Pass
    ``redo=True`` to recompute. ``n=50`` is 125k cheap density evaluations
    (tens of seconds); lower ``n`` for a quicker, coarser picture.
    """
    path = _basin_cache_path()
    if path.exists() and not redo:
        return load_objective_grid()

    opt = {k: float(v) for k, v in load_yaml()["melody"]["canonical"].items()
           if k in PARAM_NAMES}

    if df is None:
        from scales import load_all_scales
        df = load_all_scales()

    X = DEFAULT_X
    _, Y_emp = empirical_density(df, subset, strategy, X=X)

    grids = {}
    for name in PARAM_NAMES:
        lo = max(opt[name] * lo_factor, _BOUNDS[name][0])
        hi = min(opt[name] * hi_factor, _BOUNDS[name][1])
        grids[name] = np.linspace(lo, hi, n)
    S, Lg, Ig = grids["sigma"], grids["L"], grids["I0"]

    obj = np.empty((n, n, n), dtype=float)
    for a, s in enumerate(S):
        for b, l in enumerate(Lg):
            for c, i0 in enumerate(Ig):
                Y = canonical_density(X, s, l, i0)
                obj[a, b, c] = float(np.abs(Y - Y_emp).sum())

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        sigma_grid=S, L_grid=Lg, I0_grid=Ig, objective=obj,
        opt_sigma=opt["sigma"], opt_L=opt["L"], opt_I0=opt["I0"],
        subset=subset, strategy=strategy,
        lo_factor=lo_factor, hi_factor=hi_factor, n=n,
    )
    amin = np.unravel_index(np.argmin(obj), obj.shape)
    print(
        f"[basin] wrote {path}\n"
        f"        grid {n}^3, objective min {obj.min():.5f} at "
        f"σ={S[amin[0]]:.2f}, L={Lg[amin[1]]:.2f}, I0={Ig[amin[2]]:.2f} "
        f"(optimum σ={opt['sigma']:.2f}, L={opt['L']:.2f}, I0={opt['I0']:.2f})"
    )
    return load_objective_grid()


def load_objective_grid() -> dict:
    """Load the cached objective grid written by ``objective_grid``.

    Returns a dict with the three parameter axes (``sigma_grid``,
    ``L_grid``, ``I0_grid``), the ``objective`` cube (shape n×n×n indexed
    [σ, L, I0]), the canonical ``opt`` point, and the grid metadata.
    """
    path = _basin_cache_path()
    if not path.exists():
        raise FileNotFoundError(
            f"no basin cache at {path}; run objective_grid(redo=True) first"
        )
    d = np.load(path)
    return {
        "sigma_grid": d["sigma_grid"],
        "L_grid": d["L_grid"],
        "I0_grid": d["I0_grid"],
        "objective": d["objective"],
        "opt": {"sigma": float(d["opt_sigma"]), "L": float(d["opt_L"]),
                "I0": float(d["opt_I0"])},
        "subset": str(d["subset"]), "strategy": str(d["strategy"]),
        "lo_factor": float(d["lo_factor"]), "hi_factor": float(d["hi_factor"]),
        "n": int(d["n"]),
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Run all four inference methods; print table and save figures."""
    parser = argparse.ArgumentParser(
        description=(
            "Inferential statistics for the canonical Melody model. "
            "Runs Method A (L1 cluster bootstrap), Method B-profile "
            "(profile likelihood), and Method B-boot (MLE cluster bootstrap)."
        )
    )
    parser.add_argument(
        "--B", type=int, default=1000,
        help="Number of bootstrap replicates (default 1000).",
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        help="RNG seed for both bootstrap methods (default 0).",
    )
    parser.add_argument(
        "--outdir", type=str, default="figs/inference",
        help="Output directory for figures (default figs/inference).",
    )
    parser.add_argument(
        "--subset", type=str, default="Vocal",
        help="Scale subset (default Vocal).",
    )
    parser.add_argument(
        "--strategy", type=str, default="region_scale",
        help="Sampling strategy (default region_scale).",
    )
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Load scale data — standard entry point.
    print("Loading scales...")
    from scales import load_all_scales
    df = load_all_scales()
    print(f"Loaded {len(df)} scales.\n")

    X = DEFAULT_X

    # -----------------------------------------------------------------------
    # Method A: cluster bootstrap on L1 fit
    # -----------------------------------------------------------------------
    print("=" * 60)
    print("Method A: Cluster bootstrap on L1 fit")
    print("=" * 60)
    a_result = bootstrap_l1(
        df, subset=args.subset, strategy=args.strategy,
        B=args.B, seed=args.seed,
    )
    print(
        f"[A] Bootstrap: {a_result['n_success']}/{a_result['n_attempted']} "
        f"succeeded ({a_result['n_skipped']} skipped).\n"
    )

    # -----------------------------------------------------------------------
    # Method A-profile: profile L1 CIs (landscape flatness)
    # -----------------------------------------------------------------------
    print("=" * 60)
    print("Method A-profile: Profile L1 CIs (bootstrap-calibrated threshold)")
    print("  (compare width to A-boot to see how flat the L1 landscape is)")
    print("=" * 60)
    a_prof = profile_l1_ci(
        df, subset=args.subset, strategy=args.strategy,
        l1_result=a_result, alpha=0.05,
    )
    print("[A-profile] Done.\n")

    # -----------------------------------------------------------------------
    # Method B: MLE fit on full data
    # -----------------------------------------------------------------------
    print("=" * 60)
    print("Method B: MLE fit on full data")
    print("=" * 60)
    mle = fit_mle(df, subset=args.subset, strategy=args.strategy)
    print()

    # -----------------------------------------------------------------------
    # Method B-profile: profile-likelihood CIs
    # -----------------------------------------------------------------------
    print("=" * 60)
    print("Method B-profile: Profile-likelihood CIs")
    print(f"  (assumes iid; expects CIs narrower than B-boot)")
    print("=" * 60)
    b_prof = profile_likelihood_ci(
        df, subset=args.subset, strategy=args.strategy,
        mle=mle, alpha=0.05,
    )
    print("[B-profile] Done.\n")

    # -----------------------------------------------------------------------
    # Method B-boot: cluster bootstrap on MLE
    # -----------------------------------------------------------------------
    print("=" * 60)
    print("Method B-boot: Cluster bootstrap on MLE")
    print(f"  (same scale resamples as Method A — objective effect only)")
    print("=" * 60)
    # bootstrap_mle calls fit_mle internally; result is consistent with the
    # `mle` dict computed above (same data, same objective).
    b_boot = bootstrap_mle(
        df, subset=args.subset, strategy=args.strategy,
        B=args.B, seed=args.seed,
    )
    print(
        f"[B-boot] Bootstrap: {b_boot['n_success']}/{b_boot['n_attempted']} "
        f"succeeded ({b_boot['n_skipped']} skipped).\n"
    )

    # -----------------------------------------------------------------------
    # Summary diagnostics
    # -----------------------------------------------------------------------
    print("=" * 60)
    print("Summary diagnostics")
    print("=" * 60)
    print(
        f"  L1 fit convergence:     success={a_result['result_full'].success}"
    )
    print(
        f"  MLE fit convergence:    success={mle['result'].success}"
    )
    print(
        f"  MLE intervals dropped:  {mle['n_dropped']}"
    )
    print(
        f"  Method A bootstrap:     {a_result['n_success']}/{a_result['n_attempted']} "
        f"({a_result['n_skipped']} skipped)"
    )
    print(
        f"  Method B-boot bootstrap:{b_boot['n_success']}/{b_boot['n_attempted']} "
        f"({b_boot['n_skipped']} skipped)"
    )
    print()

    # -----------------------------------------------------------------------
    # Comparison tables
    # -----------------------------------------------------------------------
    _print_table(
        l1_fitted=a_result["point_estimate"],
        a_boot_ci_lo=a_result["ci_lower"],
        a_boot_ci_hi=a_result["ci_upper"],
        a_prof_ci=a_prof["ci"],
        mle_params=mle["params"],
        b_prof_ci=b_prof["ci"],
        b_boot_ci_lo=b_boot["ci_lower"],
        b_boot_ci_hi=b_boot["ci_upper"],
    )

    # -----------------------------------------------------------------------
    # Figures
    # -----------------------------------------------------------------------
    # Empirical PMF computed once on the full data.  Use the frozen
    # bandwidth from Method A so all three curves share the same empirical
    # reference (minor: empirical_density uses its own KDE internally, but
    # the difference at full-data bandwidth is negligible).
    _, Y_emp = empirical_density(
        df, subset=args.subset, strategy=args.strategy, X=X
    )

    # Figure A: L1 fit + bootstrap CI band.
    Y_l1 = canonical_density(X, **a_result["point_estimate"])
    Y_l1 = Y_l1 / Y_l1.sum()
    lo_a, hi_a = _compute_density_band(a_result["boot_params"], X)
    params_str_a = ", ".join(
        f"{k}={v:.3g}" for k, v in a_result["point_estimate"].items()
    )
    title_a = (
        f"Method A: {args.subset} | {args.strategy} — L1 cluster bootstrap\n"
        f"L1 fit: {params_str_a}"
    )
    path_a = _save_figure(
        method_label="L1",
        X=X, Y_emp=Y_emp, Y_central=Y_l1,
        band_lo=lo_a, band_hi=hi_a,
        title=title_a, outdir=outdir,
        filename="method_A_l1_bootstrap.png",
    )
    print(f"Saved figure A  →  {path_a}")

    # Figure B-boot: MLE fit + bootstrap CI band.
    Y_mle = canonical_density(X, **mle["params"])
    Y_mle = Y_mle / Y_mle.sum()
    lo_b, hi_b = _compute_density_band(b_boot["boot_params"], X)
    params_str_b = ", ".join(
        f"{k}={v:.3g}" for k, v in mle["params"].items()
    )
    title_b = (
        f"Method B-boot: {args.subset} | {args.strategy} — MLE cluster bootstrap\n"
        f"MLE: {params_str_b}"
    )
    path_b = _save_figure(
        method_label="MLE",
        X=X, Y_emp=Y_emp, Y_central=Y_mle,
        band_lo=lo_b, band_hi=hi_b,
        title=title_b, outdir=outdir,
        filename="method_B_mle_bootstrap.png",
    )
    print(f"Saved figure B  →  {path_b}")


if __name__ == "__main__":
    main()

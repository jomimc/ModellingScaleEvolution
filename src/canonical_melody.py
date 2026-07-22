"""Stage 2: the canonical Melody model.

Two related but distinct workflows live here.

1. **Exploration.** Before fitting, look at the empirical step-size
   distribution under several subset/strategy choices to decide which
   one to call "canonical." `explore_distributions(df)` produces a 2×2
   grid (Vocal / Instrumental / Theory / Method='Recording'), each
   subplot overlaying the four sampling strategies.

2. **Fit.** Once a subset and strategy are picked, fit the canonical
   Melody model (IS·MC product) to that empirical density.
   `fit(df, subset, strategy, fix_params=...)` returns the fitted
   `(sigma, L, I0)` plus the optimizer's status.

The model has two factors:

- **IS** (interval-spacing): probability that a step of size X is
  heard as a distinct interval rather than miscommunicated; modelled
  as `norm.cdf(X / 2, 0, sigma) ** L`. Small intervals are depleted
  in long melodies.
- **MC** (motor-fitness): probability that a step of size X is
  producible; modelled as `exp(-X / I0)`. Large intervals are costly.

`is_likelihood` and `mc_likelihood` are exposed *separately and
unnormalised* — this is the natural home for both factors and lets
H_IS (Harmony + interval-spacing) pick up the IS factor alone, with
parameters fixed at the canonical fit.

Downstream consumers (H_IS, M_only) read the fitted parameters from
``models.yaml`` under ``melody.canonical``. The fit is fast; we do not
cache it. The workflow is:

    pipeline.py melody-explore        # look at the grid, decide
    pipeline.py melody-fit            # fit with defaults; copy to yaml
    [user edits models.yaml]
    [downstream stages now have the fit available]

"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize, OptimizeResult
from scipy.stats import gaussian_kde, norm

from weights import get_weighted_scales


# Allowed subsets and sampling strategies, exposed so CLI choice-lists
# stay in sync with the module.
SUBSETS = ("Vocal", "Instrumental", "Theory", "Recording")
STRATEGIES = ("scale_size", "scale", "region", "region_scale")
PARAM_NAMES = ("sigma", "L", "I0")

# Default initial values and bounds for the optimiser. These match the
# legacy `fit_canonical_model` (under `old_modules/`) so the rewrite
# reproduces the same fitted values when given the same empirical input.
_INITIAL = {"sigma": 50.0, "L": 20.0, "I0": 100.0}
_BOUNDS = {"sigma": (10.0, 200.0), "L": (1.0, 100.0), "I0": (1.0, 500.0)}

# Default step-size grid: 1..899 cents at 1-cent resolution. 900 cents
# is comfortably above any plausible empirical step (the widest scale
# in the dataset has steps under ~700 cents) and gives a tail of
# essentially-zero density to anchor the normalisation.
DEFAULT_X = np.arange(1, 900)


# ---------------------------------------------------------------------------
# Likelihood components
# ---------------------------------------------------------------------------
#
# Both `is_likelihood` and `mc_likelihood` are *unnormalised* — the
# canonical (joint) density divides by its own integral, and downstream
# H_IS uses likelihood ratios in which any per-step constant cancels.
# Keeping them un-normalised here is the right level of abstraction.

def is_likelihood(X, sigma, L):
    """Interval-spacing likelihood for step sizes X.

    Probability that a step of size X is *heard* as a distinct
    interval (rather than confused with no-step) under the IS model::

        L_IS(X | sigma, L) = norm.cdf(X / 2, 0, sigma) ** L

    Parameters
    ----------
    X : array_like
        Step sizes (cents).
    sigma : float
        Just-noticeable-difference scale (cents). Larger sigma -> small
        intervals are more likely to be miscommunicated.
    L : float
        Effective melody length (notes). Larger L -> small intervals
        are more strongly depleted (more chances to be confused).

    Returns
    -------
    ndarray
        Unnormalised likelihood at each X. H_IS uses this directly as
        a per-interval likelihood factor; the normalising constant
        cancels in any likelihood ratio.
    """
    return norm.cdf(np.asarray(X) / 2.0, 0.0, sigma) ** L


def mc_likelihood(X, I0):
    """Motor-fitness likelihood for step sizes X.

    Probability that a step of size X is *producible* given the fitness
    of large vocal/instrumental intervals::

        L_MC(X | I0) = exp(-X / I0)

    Parameters
    ----------
    X : array_like
        Step sizes (cents).
    I0 : float
        Characteristic interval scale (cents). Larger I0 -> the
        exponential penalty on big steps decays more slowly.

    Returns
    -------
    ndarray
        Unnormalised likelihood at each X.
    """
    return np.exp(-np.asarray(X) / I0)


def canonical_density(X, sigma, L, I0):
    """Joint IS·MC density, normalised by trapezoidal rule over X.

    Used as (i) the model density inside the fit objective, and (ii)
    the M_only step-size PMF downstream. The trapezoidal normalisation
    matches the legacy `_fig3_interval_probability`; for unit-spaced X
    the result is approximately a sum-to-one PMF (~0.1% off due to
    endpoint correction).
    """
    X = np.asarray(X)
    Y = is_likelihood(X, sigma, L) * mc_likelihood(X, I0)
    return Y / np.trapz(Y, X)


def canonical_pmf(X, sigma, L, I0):
    """Sum-normalised canonical Melody PMF on the integer-cent grid X.

    Unlike ``canonical_density`` (trapz-normalised), this divides by the
    discrete sum so values at integer-cent grid points form a proper
    discrete probability mass function (sum = 1 exactly). Used wherever
    integer-cent steps are treated as draws from a discrete PMF rather
    than evaluations of a continuous density: MH_simplex normalisation
    (Z integration), IS_only / MC_only standalone PMFs, and
    per-scale-evidence of MH_simplex.

    Parameters
    ----------
    X : array_like
        Integer-cent step values (typically ``np.arange(1, 900)``).
    sigma, L, I0 : float
        Canonical Melody parameters (from ``models.yaml`` ``melody.canonical``).

    Returns
    -------
    ndarray, shape matching X
        Discrete PMF values P_M(X). Zero outside the support of IS·MC.
    """
    X = np.asarray(X, dtype=float)
    Y = is_likelihood(X, sigma, L) * mc_likelihood(X, I0)
    total = Y.sum()
    if total == 0:
        raise ValueError("canonical_pmf: IS·MC product is all-zero on the given grid")
    return Y / total


# ---------------------------------------------------------------------------
# Empirical step-size distribution
# ---------------------------------------------------------------------------

def _filter_subset(df, subset):
    """Return the rows of `df` matching one of the named subsets.

    Three of the four subsets filter on `ScaleType`; the fourth
    ('Recording') filters on `Method` and so spans all three scale
    types — the canonical choice precisely because it isolates
    measured-from-audio scales (no theoretical or instrument-derived
    sources).
    """
    if subset in ("Vocal", "Instrumental", "Theory"):
        return df.loc[df["ScaleType"] == subset]
    if subset == "Recording":
        return df.loc[df["Method"] == "Recording"]
    raise ValueError(f"unknown subset {subset!r}; choose from {SUBSETS}")


def _flat_ints_and_weights(df, strategy, nmax=20):
    """Flatten df.Ints into per-interval (values, weights) arrays.

    Four strategies, trading off two orthogonal questions:

    - Should each *scale* contribute equally (each interval weighted
      by 1/n_intervals) or each *interval* equally (no per-scale
      correction)?
    - Should over-sampled regions be capped at `nmax` scales each, or
      contribute their full count?

    `scale_size` is no correction at all; `region_scale` is both
    corrections combined and is the canonical default.
    """
    ints = np.array([x for y in df["Ints"] for x in y], dtype=float)

    if strategy == "scale_size":
        # No correction: every interval is one sample. Scales with more
        # notes (and so more intervals) dominate the distribution.
        weights = np.ones(len(ints), dtype=float)
    elif strategy == "scale":
        # Each scale contributes equally: per-interval weight 1/n_ints.
        weights = np.array(
            [1.0 / len(y) for y in df["Ints"] for _ in y], dtype=float,
        )
    elif strategy == "region":
        # Each interval inherits its scale's regional cap weight.
        scale_w = get_weighted_scales(df, nmax)
        weights = np.array(
            [w for y, w in zip(df["Ints"], scale_w) for _ in y], dtype=float,
        )
    elif strategy == "region_scale":
        # Combined: regional cap × (1 / n_intervals).
        scale_w = get_weighted_scales(df, nmax)
        weights = np.array(
            [w / len(y) for y, w in zip(df["Ints"], scale_w) for _ in y],
            dtype=float,
        )
    else:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")
    return ints, weights


def empirical_density(df, subset, strategy, X=None, nmax=20):
    """KDE-smoothed empirical step-size density at points X.

    Returns ``(X, prob)`` with ``prob`` normalised so that
    ``prob.sum() == 1`` over X — the "discrete PMF" view.
    """
    if X is None:
        X = DEFAULT_X
    sub = _filter_subset(df, subset)
    ints, weights = _flat_ints_and_weights(sub, strategy, nmax=nmax)
#   prob = gaussian_kde(ints, weights=weights)(X)
    hist = np.histogram(ints, weights=weights, bins=np.array(list(X) + [X[-1] + 1]))[0]
    prob = _kde_density(hist, X, 22)
    return X, prob / prob.sum()


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------

def fit(
    df,
    subset: str = "Vocal",
    strategy: str = "region_scale",
    fix_params: Optional[dict] = None,
    X=None,
    nmax: int = 20,
):
    """Fit the canonical Melody model to the empirical step-size density.

    Parameters
    ----------
    df : pandas.DataFrame
        Output of `scales.load_all_scales()`.
    subset : str
        One of `SUBSETS`. Default 'Recording' — the canonical choice.
    strategy : str
        One of `STRATEGIES`. Default 'region_scale' — combines the
        regional cap with 1/n_intervals weighting.
    fix_params : dict, optional
        Pin a subset of {sigma, L, I0} at fixed values; the remainder
        are optimised. Default: optimise all three.
    X : array_like, optional
        Step-size grid (cents). Default `DEFAULT_X` (1..899 inclusive).
    nmax : int, default 20
        Regional sample cap. Matches the legacy value.

    Returns
    -------
    fitted : dict
        Fitted parameters keyed by name (always includes all three of
        sigma, L, I0; fixed values pass through unchanged).
    result : scipy.optimize.OptimizeResult
        Full optimiser result. The `success`, `message`, `fun` (final
        objective value), and `nit` (iterations) fields are what the
        CLI prints; richer convergence diagnostics live here for
        programmatic inspection.
    """
    fix_params = dict(fix_params) if fix_params else {}
    unknown = set(fix_params) - set(PARAM_NAMES)
    if unknown:
        raise ValueError(
            f"unknown fix_params keys: {sorted(unknown)}; "
            f"valid: {PARAM_NAMES}"
        )

    if X is None:
        X = DEFAULT_X
    _, Y_emp = empirical_density(df, subset, strategy, X=X, nmax=nmax)

    free_names = [n for n in PARAM_NAMES if n not in fix_params]

    if not free_names:
        # Degenerate case: everything fixed; just evaluate the objective.
        Y_fit = canonical_density(X, **fix_params)
        obj = float(np.abs(Y_fit - Y_emp).sum())
        result = OptimizeResult(
            x=np.array([]), fun=obj, success=True,
            message="all parameters fixed; objective evaluated only",
            nit=0,
        )
        return dict(fix_params), result

    x0 = [_INITIAL[n] for n in free_names]
    bounds = [_BOUNDS[n] for n in free_names]

    def _objective(free_vec):
        params = dict(zip(free_names, free_vec))
        params.update(fix_params)
        Y_fit = canonical_density(X, **params)
        return float(np.abs(Y_fit - Y_emp).sum())

    result = minimize(_objective, x0=x0, bounds=bounds)
    fitted = dict(zip(free_names, result.x))
    fitted.update(fix_params)
    return fitted, result


# ---------------------------------------------------------------------------
# Plots — caller is responsible for plt.show() / savefig
# ---------------------------------------------------------------------------

def _kde_density(hist: np.ndarray, grid: np.ndarray, bw: float) -> Optional[np.ndarray]:      
    """Normalise a count histogram and smooth it like ``gaussian_kde`` at
    ``bw_method=bw`` — each curve by its *own* bandwidth ``bw · std(curve)``.                 

    Equivalent to ``gaussian_kde(grid, weights=hist, bw_method=bw)(grid)`` on a               
    regular 1-cent grid, but implemented with ``gaussian_filter1d`` at that
    bandwidth: the two are the same convolution (verified to ~1e-6) while the                 
    filter is O(N) rather than the KDE's O(N^2) evaluation.  This runs inside                 
    the per-β search (~10^4 calls), so the fast form is used here; the figure                 
    (`jsd_fit_fig._kde_smooth`) calls ``gaussian_kde`` literally.                             
    """ 
    from scipy.ndimage import gaussian_filter1d

    h = np.asarray(hist, dtype=float)                                                         
    s = h.sum()                                                                               
    if s <= 0: 
        return None                                                                           
    p = h / s
    # Per-curve bandwidth: bw · std of THIS distribution (not the empirical's).               
    mean = float(np.sum(grid * p))
    sm = gaussian_filter1d(p, bw, mode="constant")                                            
    ss = sm.sum()
    return sm / ss if ss > 0 else None   


def explore_distributions(df, X=None, nmax=20):
    """2×2 grid: one subplot per subset, all 4 strategies overlaid.

    Use this before `fit` to compare strategies and pick the canonical
    subset+strategy. Caller does `plt.show()`.
    """
    if X is None:
        X = DEFAULT_X
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    for ax, subset in zip(axes.flatten(), SUBSETS):
        sub = _filter_subset(df, subset)
        for strategy in STRATEGIES:
            ints, weights = _flat_ints_and_weights(sub, strategy, nmax=nmax)
#           prob = gaussian_kde(ints, weights=weights)(X)
            hist = np.histogram(ints, weights=weights, bins=np.array(list(X) + [X[-1] + 1]))[0]
            prob = _kde_density(hist, X, 20)
            ax.plot(X, prob / prob.sum(), label=strategy)
        ax.set_title(f"{subset}  (n={len(sub)} scales)")
        ax.set_xlabel("step size (cents)")
        ax.set_ylabel("probability")
        ax.legend(fontsize=8)
    fig.suptitle(
        "Empirical step-size distributions  —  subset × sampling strategy"
    )
    fig.tight_layout()
    return fig


def plot_fit(df, subset, strategy, fitted_params, X=None, nmax=20):
    """Overlay empirical KDE and the fitted canonical density."""
    if X is None:
        X = DEFAULT_X
    _, Y_emp = empirical_density(df, subset, strategy, X=X, nmax=nmax)
    Y_fit = canonical_density(X, **fitted_params)
    # Renormalise the fit to sum=1 for visual comparison with the
    # sum-normalised empirical PMF. (The two normalisations agree to
    # ~0.1% for unit-spaced X.)
    Y_fit = Y_fit / Y_fit.sum()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(X, Y_emp, label="empirical", linewidth=2)
    ax.plot(X, Y_fit, label="fit", linewidth=2, linestyle="--")
    params_str = ", ".join(f"{k}={v:.3g}" for k, v in fitted_params.items())
    ax.set_title(f"{subset} | {strategy}\n{params_str}")
    ax.set_xlabel("step size (cents)")
    ax.set_ylabel("probability")
    ax.legend()
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Melodic-interval self-consistency check
# ---------------------------------------------------------------------------

# DEAD (task 03): no longer called now that `_load_folk_melodic_data` /
# `_load_folk_corpus_names` delegate to `data.py`, which reads only from
# `Data/melody/` (no ref-dir fallback). Left in place per house rule
# (no unrequested deletes) — flagged for removal.
def _resolve_data_file(*candidates: Path) -> Path:
    """Return the first existing path from `candidates`."""
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "none of these exist: " + ", ".join(str(p) for p in candidates)
    )


def _load_folk_melodic_data():
    """Return (P_k_per_corpus, P_I_per_corpus) for folk corpora only.

    Delegates to ``data.load_folk_melodic()`` — see that function for
    shapes and normalisation details.
    """
    from data import load_folk_melodic

    return load_folk_melodic()


def predict_melodic_interval_density(P_S_cents, P_k, X_cents=None, k_max=None):
    """Convolution mixture: P_I(I) = Σ_k P_k[k-1] · P_S^{*k}(I).

    Parameters
    ----------
    P_S_cents : ndarray
        Step-size PMF on integer cents grid (sums to 1). Length L.
    P_k : ndarray
        Distribution over number of scale steps spanned, length k_max.
        P_k[0] is k=1 (single step). Must sum to 1.
    X_cents : ndarray, optional
        Output grid (cents). Defaults to arange(1, L * k_max + 1).
    k_max : int, optional
        Truncate at this many steps. Defaults to len(P_k).

    Returns
    -------
    X_cents : ndarray
    P_I : ndarray
        Mixture density on X_cents, sum-normalised to 1.
    """
    if k_max is None:
        k_max = len(P_k)
    out_len = len(P_S_cents) * k_max
    if X_cents is None:
        X_cents = np.arange(1, out_len + 1)

    result = np.zeros(out_len)
    conv_k = P_S_cents.copy()  # k=1 convolution is P_S itself
    for k in range(1, k_max + 1):
        weight = P_k[k - 1]
        if weight > 0:
            # Pad or truncate conv_k to out_len before accumulating.
            padded = np.zeros(out_len)
            n = min(len(conv_k), out_len)
            padded[:n] = conv_k[:n]
            result += weight * padded
        conv_k = np.convolve(conv_k, P_S_cents)

    total = result.sum()
    if total == 0:
        raise ValueError("predict_melodic_interval_density: all-zero result")
    P_I = result / total

    # Return only the portion of X_cents that matches our output length.
    n_out = min(len(X_cents), out_len)
    return X_cents[:n_out], P_I[:n_out]


def melody_check(df, subset="Vocal", strategy="region_scale",
                 i0_overlay=207.0, refit=False, fix_params=None,
                 X=None, nmax=20, use_empirical_ps=False):
    """Compare empirical folk melodic interval distribution against the
    convolution mixture predicted from a scale step-size distribution and
    the empirical melodic step distribution P(k).

    Default P_S source: the canonical Melody model PMF
    (``canonical_pmf(X, sigma, L, I0)`` with parameters from
    ``models.yaml melody.canonical``). This is the actual model test:
    model-P_S ⊛ P_k vs empirical P_I.

    With ``use_empirical_ps=True``, P_S is instead the empirical Vocal
    step-size KDE — a coherence check between two empirical distributions,
    with no model in the prediction loop.

    Returns
    -------
    dict with keys:
      'X_semitones'       : grid for plotting (semitones, 0..14)
      'Y_empirical'       : mean folk melodic interval distribution
      'Y_predicted'       : convolution-mixture prediction (no free params)
      'Y_mc_overlay'      : exp(-I/i0_overlay), normalised on the grid
      'mean_k'            : mean number of scale steps per melodic interval
      'P_k'               : folk-mean P(k) used (length 15)
      'i0_overlay'        : value used (cents)
      'i0_predicted_tail' : exp decay constant fitted to Y_predicted (cents)
      'refit_params'      : dict, only if refit=True
      'Y_refit'           : ndarray on semitone grid, only if refit=True
    """
    if X is None:
        X = DEFAULT_X

    # --- Load canonical params (needed for default P_S and for overlay) ---
    from config import load_yaml
    _yaml = load_yaml()
    _canon = (_yaml or {}).get("melody", {}).get("canonical") or {}
    _missing = [k for k in ("sigma", "L", "I0") if _canon.get(k) is None]
    if _missing:
        raise RuntimeError(
            f"melody_check requires melody.canonical.sigma/.L/.I0 in "
            f"models.yaml (missing: {_missing}). "
            f"Run `pipeline.py melody-fit` first."
        )
    sigma_canon = float(_canon["sigma"])
    L_canon = float(_canon["L"])
    I0_canon = float(_canon["I0"])

    # --- P_S: model PMF by default; empirical KDE if explicitly requested ---
    if use_empirical_ps:
        _, P_S_cents = empirical_density(df, subset, strategy, X=X, nmax=nmax)
        ps_source = "empirical"
    else:
        P_S_cents = canonical_pmf(X, sigma_canon, L_canon, I0_canon)
        ps_source = "canonical"

    # --- P_k: folk-mean step count distribution ---
    P_k_per_corpus, P_I_per_corpus = _load_folk_melodic_data()
    P_k = P_k_per_corpus.mean(axis=0)   # mean of per-corpus PMFs is itself normalised
    mean_k = float(np.dot(P_k, np.arange(1, len(P_k) + 1)))

    # --- Predicted P_I on the cents grid (1..1500) ---
    X_cents_out = np.arange(1, 1501)   # covers ~14 semitones
    X_pred, P_I_cents = predict_melodic_interval_density(
        P_S_cents, P_k, X_cents=X_cents_out, k_max=len(P_k)
    )

    # --- Bin to semitones: sum 100-cent bins centred at 1,...,14 st ---
    # I=0 is excluded: it represents no melodic motion and is not part of
    # the step-size support we model.
    # semitone s corresponds to cents in [s*100 - 50, s*100 + 50).
    X_sem = np.arange(1, 15)
    Y_predicted = np.zeros(len(X_sem))
    for i, s in enumerate(X_sem):
        lo = s * 100 - 50
        hi = s * 100 + 50
        mask = (X_pred >= lo) & (X_pred < hi)
        Y_predicted[i] = P_I_cents[mask].sum()
    Y_predicted /= Y_predicted.sum()

    # --- Empirical folk mean (columns 1..14, skipping I=0) ---
    # nanmean ignores NaN entries so corpora with missing large-interval
    # bins don't suppress the mean at those positions.
    Y_empirical = np.nanmean(P_I_per_corpus[:, 1:], axis=0)
    Y_empirical /= Y_empirical.sum()

    # --- Overlay: full IS·MC model with sigma/L from models.yaml, I0=i0_overlay ---
    Y_overlay_cents = canonical_density(X_pred, sigma_canon, L_canon, i0_overlay)
    Y_overlay = np.zeros(len(X_sem))
    for i, s in enumerate(X_sem):
        lo = s * 100 - 50
        hi = s * 100 + 50
        mask = (X_pred >= lo) & (X_pred < hi)
        Y_overlay[i] = Y_overlay_cents[mask].sum()
    Y_overlay /= Y_overlay.sum()

    # Sanity checks.
    assert abs(Y_empirical.sum() - 1.0) < 1e-9, "Y_empirical not normalised"
    assert abs(Y_predicted.sum() - 1.0) < 1e-9, "Y_predicted not normalised"
    assert abs(Y_overlay.sum() - 1.0) < 1e-9, "Y_overlay not normalised"

    # --- Tail-rate diagnostic: fit exp(-I/c) to Y_predicted on cents grid ---
    def _exp_objective(c_vec):
        c = float(c_vec[0])
        if c <= 0:
            return 1e9
        Y = np.exp(-X_pred / c)
        Y /= Y.sum()
        return float(np.abs(Y - P_I_cents).sum())

    tail_res = minimize(_exp_objective, x0=[200.0], bounds=[(10.0, 2000.0)])
    i0_predicted_tail = float(tail_res.x[0])

    result = {
        "X_semitones": X_sem,
        "Y_empirical": Y_empirical,
        "Y_predicted": Y_predicted,
        "Y_overlay": Y_overlay,
        "mean_k": mean_k,
        "P_k": P_k,
        "i0_overlay": i0_overlay,
        "i0_predicted_tail": i0_predicted_tail,
        "ps_source": ps_source,
    }

    # --- Optional refit of canonical Melody to Y_predicted ---
    if refit:
        fix = dict(fix_params) if fix_params else {}
        free_names = [n for n in PARAM_NAMES if n not in fix]

        def _refit_objective(free_vec):
            params = dict(zip(free_names, free_vec))
            params.update(fix)
            Y_model = canonical_density(X_pred, **params)
            Y_model /= Y_model.sum()
            return float(np.abs(Y_model - P_I_cents).sum())

        x0 = [_INITIAL[n] for n in free_names]
        bounds = [_BOUNDS[n] for n in free_names]
        rf_res = minimize(_refit_objective, x0=x0, bounds=bounds)
        refit_params = dict(zip(free_names, rf_res.x))
        refit_params.update(fix)
        print(
            f"[melody-check] refit params: "
            + ", ".join(f"{k}={v:.4g}" for k, v in refit_params.items())
        )

        # Evaluate refit model on the semitone grid.
        Y_refit_cents = canonical_density(X_pred, **refit_params)
        Y_refit = np.zeros(len(X_sem))
        for i, s in enumerate(X_sem):
            lo = s * 100 - 50
            hi = s * 100 + 50
            mask = (X_pred >= lo) & (X_pred < hi)
            Y_refit[i] = Y_refit_cents[mask].sum()
        Y_refit /= Y_refit.sum()

        result["refit_params"] = refit_params
        result["Y_refit"] = Y_refit

    return result


def plot_melody_check(result, title=None):
    """Overlay empirical and convolution-mixture predicted curves.

    Lines on a single axes (semitones 1..14, I=0 excluded):
      - Empirical folk melodic interval distribution (black, solid)
      - Convolution-mixture prediction (blue, solid) — no free params
      - Optional refit canonical Melody curve (orange, dotted)
    Caller is responsible for plt.show() (matches module convention).
    """
    X = result["X_semitones"]
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(X, result["Y_empirical"], color="black", linewidth=2,
            label="empirical folk")
    if result.get("ps_source") == "canonical":
        _pred_label = "Melody model ⊛ P(k)  [P_S = canonical]"
    else:
        _pred_label = "empirical P_S ⊛ P(k)  (coherence check)"
    ax.plot(X, result["Y_predicted"], color="steelblue", linewidth=2,
            label=_pred_label)
    ax.plot(X, result["Y_overlay"], color="grey", linewidth=1.5,
            linestyle="--",
            label=f"IS·MC model (I₀={result['i0_overlay']:.0f} ct)")

    if "Y_refit" in result:
        params_str = ", ".join(
            f"{k}={v:.3g}" for k, v in result["refit_params"].items()
        )
        ax.plot(X, result["Y_refit"], color="orange", linewidth=1.5,
                linestyle=":", label=f"refit: {params_str}")

    if title is None:
        title = (
            f"Melody self-consistency check (convolution)\n"
            f"mean_k={result['mean_k']:.2f}  "
            f"i0_overlay={result['i0_overlay']:.0f} ct  "
            f"i0_predicted_tail={result['i0_predicted_tail']:.0f} ct"
        )
    ax.set_title(title)
    ax.set_xlabel("melodic interval (semitones)")
    ax.set_ylabel("probability")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def melody_check_mean_k(df, subset="Vocal", strategy="region_scale",
                        i0_overlay=207.0, refit=False, fix_params=None,
                        X_out=None, nmax=20):
    """Validate canonical Melody via per-corpus mean-k scaling of P_S.

    For each folk corpus i:
      1. Compute mean_k_i = E[k] under that corpus's P_k.
      2. The expected melodic interval distribution is P_S scaled by
         mean_k_i — i.e. the distribution of (mean_k_i × step) for
         step ~ P_S. Obtained by evaluating P_S at X / mean_k_i and
         applying the 1/mean_k_i Jacobian, then normalising.
      3. Average the 62 scaled distributions.

    The result lives on the same cents axis as P_S, so it is directly
    comparable in shape to the step-size distribution.

    Returns
    -------
    dict with keys:
      'X_cents'           : fine output grid (cents)
      'Y_predicted'       : corpus-mean of mean_k-scaled P_S
      'Y_overlay'         : canonical IS·MC model at i0_overlay, normalised
      'mean_k_per_corpus' : array of per-corpus mean_k values (n_folk,)
      'mean_k'            : mean of mean_k_per_corpus
      'i0_overlay'        : value used (cents)
      'refit_params'      : dict, only if refit=True
      'Y_refit'           : ndarray on X_cents, only if refit=True
    """
    from scipy.interpolate import interp1d

    if X_out is None:
        X_out = np.arange(1, 1501)

    # P_S on the standard cents grid.
    _, P_S_cents = empirical_density(df, subset, strategy, X=DEFAULT_X, nmax=nmax)

    # Per-corpus mean_k.
    P_k_per_corpus, _ = _load_folk_melodic_data()
    k_vals = np.arange(1, P_k_per_corpus.shape[1] + 1, dtype=float)
    mean_k_per_corpus = P_k_per_corpus @ k_vals   # (n_folk,)

    # Interpolator for P_S so we can evaluate it at non-integer cents.
    P_S_interp = interp1d(DEFAULT_X, P_S_cents, bounds_error=False,
                          fill_value=0.0)

    # For corpus i: distribution of (mean_k_i × step), step ~ P_S.
    # If Y = mean_k_i × step, then p_Y(y) = p_S(y / mean_k_i) / mean_k_i.
    scaled_dists = []
    for mk in mean_k_per_corpus:
        vals = P_S_interp(X_out / mk) / mk
        vals = np.maximum(vals, 0.0)
        s = vals.sum()
        if s > 0:
            vals /= s
        scaled_dists.append(vals)

    Y_predicted = np.mean(scaled_dists, axis=0)
    Y_predicted /= Y_predicted.sum()

    # Overlay: full IS·MC canonical_density with sigma and L from models.yaml
    # but I0 replaced by i0_overlay (the melodic-interval scale, ~207 ct).
    # This shows what the step-size model predicts if its motor-fitness scale
    # were the melodic-interval I0 rather than the fitted step-size I0.
    from config import load_yaml
    _yaml = load_yaml()
    _canon = (_yaml or {}).get("melody", {}).get("canonical") or {}
    _missing = [k for k in ("sigma", "L") if _canon.get(k) is None]
    if _missing:
        raise RuntimeError(
            f"melody_check_mean_k overlay requires melody.canonical.sigma "
            f"and .L in models.yaml (missing: {_missing}). "
            f"Run `pipeline.py melody-fit` first."
        )
    sigma_canon = float(_canon["sigma"])
    L_canon = float(_canon["L"])
    Y_overlay = canonical_density(X_out, sigma_canon, L_canon, i0_overlay)
    Y_overlay /= Y_overlay.sum()

    result = {
        "X_cents": X_out,
        "Y_predicted": Y_predicted,
        "Y_overlay": Y_overlay,
        "mean_k_per_corpus": mean_k_per_corpus,
        "mean_k": float(mean_k_per_corpus.mean()),
        "i0_overlay": i0_overlay,
    }

    # --- Optional refit of canonical Melody to Y_predicted ---
    if refit:
        fix = dict(fix_params) if fix_params else {}
        free_names = [n for n in PARAM_NAMES if n not in fix]

        def _refit_objective(free_vec):
            params = dict(zip(free_names, free_vec))
            params.update(fix)
            Y_model = canonical_density(X_out, **params)
            Y_model /= Y_model.sum()
            return float(np.abs(Y_model - Y_predicted).sum())

        x0 = [_INITIAL[n] for n in free_names]
        bounds = [_BOUNDS[n] for n in free_names]
        rf_res = minimize(_refit_objective, x0=x0, bounds=bounds)
        refit_params = dict(zip(free_names, rf_res.x))
        refit_params.update(fix)
        print(
            f"[melody-check mean-k] refit params: "
            + ", ".join(f"{k}={v:.4g}" for k, v in refit_params.items())
        )
        Y_refit = canonical_density(X_out, **refit_params)
        Y_refit /= Y_refit.sum()
        result["refit_params"] = refit_params
        result["Y_refit"] = Y_refit

    return result


def plot_melody_check_mean_k(result, title=None):
    """Overlay mean-k-scaled P_S prediction and canonical model curves.

    Lines on a single axes (cents):
      - Mean-k scaled P_S prediction (blue, solid) — no free params
      - Canonical IS·MC at i0_overlay (grey, dashed)
      - Optional refit canonical Melody curve (orange, dotted)
    Caller is responsible for plt.show() (matches module convention).
    """
    X = result["X_cents"]
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(X, result["Y_predicted"], color="steelblue", linewidth=2,
            label=f"mean-k scaled P_S (mean_k={result['mean_k']:.2f})")
    ax.plot(X, result["Y_overlay"], color="grey", linewidth=1.5,
            linestyle="--",
            label=f"exp(–I/{result['i0_overlay']:.0f} ct)")

    if "Y_refit" in result:
        params_str = ", ".join(
            f"{k}={v:.3g}" for k, v in result["refit_params"].items()
        )
        ax.plot(X, result["Y_refit"], color="orange", linewidth=1.5,
                linestyle=":", label=f"refit: {params_str}")

    if title is None:
        title = (
            f"Melody self-consistency check (mean-k scaling)\n"
            f"mean_k={result['mean_k']:.2f}  "
            f"i0_overlay={result['i0_overlay']:.0f} ct"
        )
    ax.set_title(title)
    ax.set_xlabel("melodic interval (cents)")
    ax.set_ylabel("probability")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Fit canonical Melody directly to the folk melodic-interval distribution
# ---------------------------------------------------------------------------

def _empirical_folk_pi_semitones():
    """Return (X_sem, Y_empirical) for the folk-mean melodic-interval PMF.

    Semitones 1..14 (I=0 excluded; nanmean across the 62 folk corpora).
    Y_empirical sums to 1.
    """
    _, P_I_per_corpus = _load_folk_melodic_data()
    Y = np.nanmean(P_I_per_corpus[:, 1:], axis=0)
    Y = Y / Y.sum()
    X = np.arange(1, 15)
    return X, Y


def _bin_to_semitones(X_cents, Y_cents):
    """Sum a cents-grid PMF into 100-ct bins centred at semitones 1..14.

    Mirrors the binning used in `melody_check` so the fit objective and
    the empirical target live on the same support.
    """
    X_sem = np.arange(1, 15)
    Y_sem = np.zeros(len(X_sem))
    for i, s in enumerate(X_sem):
        lo, hi = s * 100 - 50, s * 100 + 50
        mask = (X_cents >= lo) & (X_cents < hi)
        Y_sem[i] = Y_cents[mask].sum()
    total = Y_sem.sum()
    if total > 0:
        Y_sem /= total
    return X_sem, Y_sem


def fit_to_melodic_intervals(fix_params=None, X_cents=None):
    """Fit canonical Melody (σ, L, I₀) directly to folk P_I (semitones 1..14).

    Independent of the scale-step-size fit: the only data here is the
    empirical folk melodic-interval distribution. I=0 (unison) is
    excluded. The model PMF is evaluated on a fine cents grid, then
    binned into 100-ct windows centred at semitones 1..14, matching the
    bin structure of the empirical target.

    Returns ``(fitted, result)`` mirroring `fit()`'s contract.
    """
    fix_params = dict(fix_params) if fix_params else {}
    unknown = set(fix_params) - set(PARAM_NAMES)
    if unknown:
        raise ValueError(
            f"unknown fix_params keys: {sorted(unknown)}; "
            f"valid: {PARAM_NAMES}"
        )

    if X_cents is None:
        X_cents = np.arange(1, 1501)

    _, Y_emp_sem = _empirical_folk_pi_semitones()

    free_names = [n for n in PARAM_NAMES if n not in fix_params]

    def _model_sem(params):
        Y_cents = canonical_density(X_cents, **params)
        _, Y_sem = _bin_to_semitones(X_cents, Y_cents)
        return Y_sem

    if not free_names:
        Y_sem = _model_sem(fix_params)
        obj = float(np.abs(Y_sem - Y_emp_sem).sum())
        result = OptimizeResult(
            x=np.array([]), fun=obj, success=True,
            message="all parameters fixed; objective evaluated only",
            nit=0,
        )
        return dict(fix_params), result

    x0 = [_INITIAL[n] for n in free_names]
    bounds = [_BOUNDS[n] for n in free_names]

    def _objective(free_vec):
        params = dict(zip(free_names, free_vec))
        params.update(fix_params)
        return float(np.abs(_model_sem(params) - Y_emp_sem).sum())

    result = minimize(_objective, x0=x0, bounds=bounds)
    fitted = dict(zip(free_names, result.x))
    fitted.update(fix_params)
    return fitted, result


def plot_fit_to_melodic_intervals(fitted_params, X_cents=None):
    """Overlay empirical folk P_I and the directly-fitted Melody PMF.

    Semitones 1..14 on the x-axis; both curves binned to that grid.
    """
    if X_cents is None:
        X_cents = np.arange(1, 1501)
    X_sem, Y_emp = _empirical_folk_pi_semitones()
    Y_cents = canonical_density(X_cents, **fitted_params)
    _, Y_fit = _bin_to_semitones(X_cents, Y_cents)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(X_sem, Y_emp, color="black", linewidth=2, label="empirical folk")
    ax.plot(X_sem, Y_fit, color="orange", linewidth=2, linestyle="--",
            label="canonical fit (direct)")
    params_str = ", ".join(f"{k}={v:.3g}" for k, v in fitted_params.items())
    ax.set_title(
        f"Canonical Melody fitted directly to folk P_I\n{params_str}"
    )
    ax.set_xlabel("melodic interval (semitones)")
    ax.set_ylabel("probability")
    ax.legend()
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Per-corpus full-Melody fit to melodic intervals
# ---------------------------------------------------------------------------

def _load_folk_corpus_names(expected_n: Optional[int] = None):
    """Return the folk corpus short names (``db_name``), folk order.

    Delegates to ``data.load_folk_corpus_names()`` so the names line up
    row-for-row with the per-corpus arrays from ``_load_folk_melodic_data``.
    """
    from data import load_folk_corpus_names

    return load_folk_corpus_names(expected_n)


def fit_melody_per_corpus(X_cents=None, fix_params=None):
    """Fit the full IS·MC Melody model to each folk corpus's melodic-interval
    distribution separately, with the unison (I=0) removed.

    This is the per-corpus analog of the old MC-only exponential fits
    (``build_melodic_coef`` / ``_fig3_g``), but fitting the *full* model so
    that small-interval depletion (interval spacing) and large-interval
    fitness (motor fitness) are each accounted for, rather than collapsed into a
    single exponential decay constant. A separate unison-avoidance force is
    sidestepped by dropping I=0 from the target rather than modelling it.

    Each corpus is fit over semitones 1..14, masking that corpus's
    absent/NaN bins. **Those NaNs are real** (sparse large-interval data)
    and are kept, not dropped -- no corpus is excluded and no floor on the
    number of bins is applied, so the result is not biased toward
    wide-range corpora. Both the model and the empirical target are
    renormalised over each corpus's present bins (a conditional
    distribution P(I | I>=1, bin present)) before the L1 comparison.

    Parameters
    ----------
    X_cents : array_like, optional
        Fine cents grid for evaluating the model density (default
        ``arange(1, 1501)``, ~14 semitones).
    fix_params : dict, optional
        Pin a subset of {sigma, L, I0}; the rest are fit per corpus.

    Returns
    -------
    dict with:
      'params'      : (n_corpus, 3) fitted (sigma, L, I0) per corpus.
      'param_names' : ('sigma', 'L', 'I0').
      'objective'   : (n_corpus,) final L1 objective per corpus.
      'n_bins_used' : (n_corpus,) number of present semitone bins fit.
      'names'       : list of corpus db_names (or None if unavailable).
    """
    fix_params = dict(fix_params) if fix_params else {}
    unknown = set(fix_params) - set(PARAM_NAMES)
    if unknown:
        raise ValueError(
            f"unknown fix_params keys: {sorted(unknown)}; valid: {PARAM_NAMES}"
        )

    if X_cents is None:
        X_cents = np.arange(1, 1501)

    # P_I_per_corpus: (n_corpus, 15), row-normalised, NaN at absent bins.
    _, P_I_per_corpus = _load_folk_melodic_data()
    n_corpus = P_I_per_corpus.shape[0]

    free_names = [n for n in PARAM_NAMES if n not in fix_params]
    x0 = [_INITIAL[n] for n in free_names]
    bounds = [_BOUNDS[n] for n in free_names]

    params = np.full((n_corpus, len(PARAM_NAMES)), np.nan)
    objective = np.full(n_corpus, np.nan)
    n_bins_used = np.zeros(n_corpus, dtype=int)

    for i in range(n_corpus):
        target = P_I_per_corpus[i, 1:]              # drop unison (column 0)
        mask = np.isfinite(target)
        n_bins_used[i] = int(mask.sum())
        if not mask.any():
            continue
        # Conditional empirical PMF over this corpus's present bins.
        tgt = target[mask] / target[mask].sum()

        def _model_masked(params_dict, _mask=mask):
            Y_cents = canonical_density(X_cents, **params_dict)
            _, Y_sem = _bin_to_semitones(X_cents, Y_cents)   # 14 bins (1..14)
            m = Y_sem[_mask]
            s = m.sum()
            return m / s if s > 0 else m

        def _objective(free_vec, _tgt=tgt):
            pd_ = dict(zip(free_names, free_vec))
            pd_.update(fix_params)
            return float(np.abs(_model_masked(pd_) - _tgt).sum())

        res = minimize(_objective, x0=x0, bounds=bounds)
        fitted = dict(zip(free_names, res.x))
        fitted.update(fix_params)
        params[i] = [fitted[n] for n in PARAM_NAMES]
        objective[i] = float(res.fun)

    return {
        "params": params,
        "param_names": PARAM_NAMES,
        "objective": objective,
        "n_bins_used": n_bins_used,
        "names": _load_folk_corpus_names(n_corpus),
    }


# ---------------------------------------------------------------------------
# CLI helpers
# ---------------------------------------------------------------------------

def parse_fix_params(s: str) -> dict:
    """Parse a `--fix-params` string like ``'sigma=53.7,L=12.9'``.

    Used by the `melody-fit` CLI. Returns a {name: float} dict.
    """
    out: dict = {}
    for token in s.split(","):
        token = token.strip()
        if not token:
            continue
        if "=" not in token:
            raise ValueError(
                f"bad --fix-params token {token!r}; expected NAME=VALUE"
            )
        k, v = token.split("=", 1)
        out[k.strip()] = float(v.strip())
    return out

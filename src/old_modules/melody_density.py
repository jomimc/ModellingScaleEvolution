"""Melody-model densities on the simplex for all empirical scales.

MIGRATION (post-restructure archive sweep):
    Legacy. Functionality split across the new package:

        legacy                                  new
        ──────                                  ───
        log_p_I  (Option A pushforward)     →   (dropped — user decision
                                                 2026-05-27; Option B is canonical)
        make_pe_smooth  (Option A.(c))      →   (dropped)
        log_simplex_volume                  →   src/simplex.py
        log_p_M_iid  (per-scale, V/I)       →   per_scale_evidence/e_m_only.py
        log_q_I_per_scale  (per-scale, B)   →   per_scale_evidence/e_m_only.py
        estimate_log_Z_q  (Theory)          →   normalization/z_m_only.py
        estimate_log_Z_q_pooled_vi  (V/I)   →   normalization/z_m_only.py
                                                 (V-tilted IS replaced by
                                                  uniform-R-per-scale per
                                                  user decision)
        compute_option_A                    →   (dropped)
        compute_option_B / run_all          →   pipeline-level orchestration
                                                 of the above

    Remaining consumers:
      - ``src/pipeline.py`` ``melody_density`` subcommand
        (``cmd_melody_density``).
      - ``tools/validate_stage4d.py`` (cross-check against legacy
        ``estimate_log_Z_q`` for Theory).

    Archive once ``cmd_melody_density`` retires and the validate
    script is updated (or itself archived since the rewrite is
    settled).

Computes per-scale log densities under the Melody model on the
``(N_I - 1)``-simplex {S : sum(S) = R}, in projected Lebesgue measure.
Two definitions are computed in parallel:

* **Option A — pushforward** ``p_I(S)`` (Theory only).  The actual
  distribution of scales produced by drawing steps i.i.d. from ``P_E``
  and rescaling to ``sum(S) = R``::

      p_I(S) = R ∫_0^∞ c^(N_I-1) ∏_i P_E(c S_i) dc

  Computed via log-c trapezoidal quadrature.  Two strategies for
  evaluating ``P_E`` at non-integer cents:
    - ``A_interp``  : linear interp of the cached 1-cent grid.
    - ``A_smooth``  : cached grid convolved with a Gaussian, then interp
                      from a fine grid.

  Option A is retained for Theory diagnostics only; the LR pipeline
  uses option B per the 2026-05-27 decision (see paper write-up).

* **Option B — product-on-simplex** ``q_I(S) ∝ ∏_i P_E(S_i)``.
  ``q_I`` is *not* the pushforward; it treats ``∏ P_E`` as an
  unnormalised density on the simplex and divides by ``Z_q``.
  Supports both Theory and V/I via a single dispatch in
  ``compute_option_B``:

  - **Theory** (single R = 1200): ``Z_q = V · <∏ P_E>_{uniform on Δ_R}``,
    estimated by MC with ``simplex_uniform_octave``.

  - **V/I** (R bootstrap pool):
    ``Z_q_pooled = E_R[V(R) · <∏ P_E>_{uniform on Δ_R}]``, symmetric
    to H_only's pool-averaged V (see methodology_audit §F.4).
    Estimated by V-weighted importance sampling over R: draw R from
    the V-tilted pool, then S uniformly on Δ_R, average ∏ P_E.  One
    MC per (N_I, ScaleType) cell yields M_pooled^V = Z_q_pooled / V_pooled
    directly, and ``log Z_q_pooled = log V_pooled + log M_pooled^V``.

For each option we emit:

* per-scale ``log_density`` for every Theory scale in
  ``load_all_scales()``;
* a convergence diagnostic:
    - Option A: the same density evaluated with ``2*n_quad`` nodes,
      so the absolute difference ``|log p_I^(2n) - log p_I^(n)|`` is
      a per-scale quadrature error estimate;
    - Option B: per-batch log-means of ``∏ P_E`` (one row per batch),
      so the Bessel-corrected SE on ``log Z_q`` follows the same
      pattern as ``src/normalization.py``.

Why both options?  The composite Mel+Harm vs Mel LLR cancels ``P_I``
exactly, so the choice never mattered there.  For the new
H_only-vs-Mel LLR it does matter, and we want to be able to defend
the choice empirically.  See the *Scale Probabilities for Harmony-only
Models* methods subsection of ``paper/main.tex``.

The smoothed P_E grid is a stand-in for "re-evaluate the underlying
KDE".  The original ``step_sizes_kde.npy`` was apparently fit to the
Steven-corpus Vocal step intervals only, but the source samples are
not preserved alongside the cached grid; convolving the grid with a
Gaussian is the closest deterministic reconstruction.  Worth
revisiting if the source samples ever turn up.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.special import logsumexp

from scales import load_step_kde
from log import info, progress


# ---------------------------------------------------------------------------
# P_E callables
# ---------------------------------------------------------------------------

def _padded_grid() -> Tuple[np.ndarray, np.ndarray]:
    """Cached P_E grid, sentinel-padded so np.interp returns 0 outside."""
    int_set, prob = load_step_kde()
    grid = int_set.astype(float)
    vals = prob.astype(float)
    # Pad with zeros one bin either side so np.interp's `left`/`right`
    # kwargs aren't strictly necessary, and the support is unambiguous.
    pad_lo = grid[0] - 1.0
    pad_hi = grid[-1] + 1.0
    grid = np.concatenate([[pad_lo], grid, [pad_hi]])
    vals = np.concatenate([[0.0], vals, [0.0]])
    return grid, vals


def make_pe_interp() -> Callable[[np.ndarray], np.ndarray]:
    """Option A.(a): linear interpolation of the cached 1-cent P_E grid.

    Returns a callable ``p_E(I)`` that takes a float / ndarray of cents
    and returns the interpolated density.  Zero outside the cached
    grid's support.
    """
    grid, vals = _padded_grid()

    def p_E(I: np.ndarray) -> np.ndarray:
        return np.interp(np.asarray(I, dtype=float), grid, vals, left=0.0, right=0.0)

    return p_E


def make_pe_smooth(
    bandwidth_cents: float = 10.0,
    grid_step: float = 0.1,
    pad_bandwidths: float = 6.0,
) -> Callable[[np.ndarray], np.ndarray]:
    """Option A.(c): cached P_E grid Gaussian-smoothed onto a fine grid.

    A stand-in for "re-evaluate the underlying KDE": the cached
    integer-cent grid is treated as a weighted point cloud and
    convolved with a Gaussian of width ``bandwidth_cents``.  The
    convolved density is then sampled on a fine grid (``grid_step``
    cents) and looked up by linear interpolation.

    Renormalised so that the trapezoidal integral over the fine
    grid sums to 1 (i.e. ``∫ p_E(I) dI ≈ 1``).
    """
    int_set, prob = load_step_kde()
    centers = int_set.astype(float)
    weights = prob.astype(float)

    pad = pad_bandwidths * bandwidth_cents
    x_min = float(centers.min()) - pad
    x_max = float(centers.max()) + pad
    x = np.arange(x_min, x_max + grid_step, grid_step)

    sigma = float(bandwidth_cents)
    norm = 1.0 / (math.sqrt(2.0 * math.pi) * sigma)
    # Vectorised: (n_x, n_centers) — manageable for ~9.8k x 900.
    diffs = (x[:, None] - centers[None, :]) / sigma
    gaussians = norm * np.exp(-0.5 * diffs ** 2)
    smoothed = gaussians @ weights
    # Renormalise so the fine grid integrates to 1 under trapezoidal rule.
    area = np.trapz(smoothed, x)
    smoothed = smoothed / area

    def p_E(I: np.ndarray) -> np.ndarray:
        return np.interp(np.asarray(I, dtype=float), x, smoothed, left=0.0, right=0.0)

    info(
        f"melody_density.make_pe_smooth: built smoothed P_E grid "
        f"(bw={bandwidth_cents:g}c, step={grid_step:g}c, "
        f"support=[{x_min:.1f}, {x_max:.1f}], n_x={len(x)}, area_before_norm={area:.6f})"
    )
    return p_E


# ---------------------------------------------------------------------------
# Option A: pushforward density p_I(S)
# ---------------------------------------------------------------------------

def log_p_I(
    S: np.ndarray, R: float, p_E: Callable, n_quad: int,
    log_c_lo: float = -8.0, log_c_hi: float = 4.0,
) -> float:
    """Pushforward log-density log p_I(S) on the simplex {sum S = R}.

    Evaluates ``p_I(S) = R ∫_0^∞ c^(N_I-1) ∏_i P_E(c S_i) dc`` via
    trapezoidal quadrature in ``u = log c``, in which the integrand
    becomes ``R · c^N_I · ∏ P_E(c S_i)``.

    The default ``[log_c_lo, log_c_hi]`` covers c ∈ [~3e-4, ~55], which
    contains the integrand support for any plausible Theory scale
    (octave scales with ``S_i`` in tens to hundreds of cents).  The
    integrand is zero outside the support of ``P_E`` (which is finite
    for both interp and smooth strategies), so widening this range is
    cheap insurance.

    Returns ``-inf`` if the integral is numerically zero (e.g. if the
    scale lies in a region where ``∏ P_E(c S_i)`` is zero for every
    sampled ``c``).
    """
    S = np.asarray(S, dtype=float)
    n_ints = S.size
    if n_ints < 2 or (S <= 0).any():
        return float("-inf")

    u = np.linspace(log_c_lo, log_c_hi, n_quad)
    c = np.exp(u)
    # cS: (n_quad, n_ints) — c[k] * S[i]
    cS = c[:, None] * S[None, :]
    P_vals = p_E(cS)
    # log ∏ P_E(c S_i) per quadrature node.  Nodes where any P_E = 0
    # become -inf and contribute nothing to the logsumexp.
    with np.errstate(divide="ignore"):
        log_prod = np.log(P_vals).sum(axis=1)
    # Integrand in u-space: R · c^N_I · ∏ P_E(c S_i).
    log_integrand = math.log(R) + n_ints * u + log_prod
    # Trapezoidal weights on a uniform u-grid.
    du = (log_c_hi - log_c_lo) / (n_quad - 1)
    log_weights = np.full(n_quad, math.log(du))
    log_weights[0] = math.log(du / 2.0)
    log_weights[-1] = math.log(du / 2.0)

    val = logsumexp(log_integrand + log_weights)
    return float(val) if np.isfinite(val) else float("-inf")


# ---------------------------------------------------------------------------
# Option B: product-on-simplex q_I(S) = ∏ P_E(S_i) / Z_q
# ---------------------------------------------------------------------------

def log_simplex_volume(
    n_ints: int,
    R: Optional[float] = None,
    c: float = 0.0,
    *,
    R_pool: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> float:
    """log V(R, c, N_I) = (N_I-1) log(R - N_I c)  -  log((N_I - 1)!)

    Projected Lebesgue measure on the constraining hyperplane.

    Two modes:

    * Single ``R``: analytic log-volume.  Raises if the truncated
      simplex is infeasible.
    * ``R_pool=(R_values, probs)``: returns ``log E_R[V(R, c, N_I)]``
      over the discrete bootstrap pool.  Infeasible R values (where
      ``R - N_I c <= 0``) contribute zero to the expectation.  Used
      for V/I cells where R is bootstrapped from
      ``sampling.R_bootstrap_pool``.
    """
    if R_pool is not None:
        if R is not None:
            raise ValueError("pass either R or R_pool, not both")
        R_values, probs = R_pool
        R_values = np.asarray(R_values, dtype=float)
        probs = np.asarray(probs, dtype=float)
        reduced = R_values - n_ints * c
        feasible = reduced > 0
        if not feasible.any():
            raise ValueError(
                f"no feasible R in pool for n_ints={n_ints}, c={c}: "
                f"max reduced = {reduced.max():g}"
            )
        log_V = np.full(R_values.shape, -np.inf)
        log_V[feasible] = (
            (n_ints - 1) * np.log(reduced[feasible]) - math.lgamma(n_ints)
        )
        with np.errstate(divide="ignore"):
            log_p = np.log(probs)
        return float(logsumexp(log_p + log_V))

    if R is None:
        raise ValueError("must pass R or R_pool")
    reduced = R - n_ints * c
    if reduced <= 0:
        raise ValueError(
            f"infeasible simplex: R={R}, N_I={n_ints}, c={c} → reduced={reduced}"
        )
    return (n_ints - 1) * math.log(reduced) - math.lgamma(n_ints)


def log_p_M_iid(S: np.ndarray, p_E: Callable) -> float:
    """V/I M_only log-density: ``log p_M(S) = sum_i log P_E(S_i)``.

    Treats the scale's intervals as i.i.d. draws from the cached
    step KDE.  No sum-to-R constraint, no rescaling — see §F.4 of
    ``paper/methodology_audit.md`` for the modelling caveat (H_only
    conditions on R via the bootstrap pool; M_only does not).

    Returns ``-inf`` if any ``S_i`` falls outside the support of
    ``p_E`` (where ``P_E = 0`` and ``log P_E = -inf``).
    """
    S = np.asarray(S, dtype=float)
    if S.size < 1 or (S <= 0).any():
        return float("-inf")
    P_vals = p_E(S)
    if (P_vals <= 0).any():
        return float("-inf")
    return float(np.log(P_vals).sum())


def estimate_log_Z_q(
    n_ints: int, R: float, *,
    p_E: Callable, n_scales: int, n_batches: int,
    rng: Optional[np.random.Generator] = None,
    label: str = "",
) -> Dict[str, object]:
    """Estimate Z_q = V · <∏ P_E(S_i)>_uniform on Δ_R via batched MC.

    Returns a dict with the pooled ``log_Z_q``, per-batch log-means,
    and a Bessel-corrected SE on ``log_Z_q`` across batches.

    The uniform-simplex sampler used (``simplex_uniform_octave`` in
    ``src/sampling.py``) draws by the cut-points / order-statistics
    method; the SI Methods note this is canonical.
    """
    from scale_sampler import simplex_uniform_octave  # local import to avoid cycles

    if rng is None:
        rng = np.random.default_rng(None)
    log_V = log_simplex_volume(n_ints, R)
    batch_log_means = np.empty(n_batches, dtype=float)
    t0 = time.perf_counter()
    for b in range(n_batches):
        seed = int(rng.integers(0, 2**31 - 1))
        S = simplex_uniform_octave(
            n_ints, n_scales, octave_cents=int(round(R)), seed=seed,
        )
        P_vals = p_E(S.astype(float))
        with np.errstate(divide="ignore"):
            log_prod = np.log(P_vals).sum(axis=1)
        batch_log_means[b] = logsumexp(log_prod) - math.log(n_scales)
        if (b + 1) % max(1, n_batches // 10) == 0 or b + 1 == n_batches:
            elapsed = time.perf_counter() - t0
            rate = elapsed / (b + 1)
            eta = rate * (n_batches - (b + 1))
            running_log_mean = logsumexp(batch_log_means[: b + 1]) - math.log(b + 1)
            running_se = (
                float(batch_log_means[: b + 1].std(ddof=1) / math.sqrt(b + 1))
                if b > 0 else float("nan")
            )
            info(
                f"  Z_q[{label}] n_ints={n_ints}  batch {b+1}/{n_batches}  "
                f"log<∏P_E>={running_log_mean:+.4f}  SE={running_se:.4f}  "
                f"({rate*1000:.1f}ms/batch, ETA {_fmt_eta(eta)})"
            )

    log_mean = float(logsumexp(batch_log_means) - math.log(n_batches))
    se = float(batch_log_means.std(ddof=1) / math.sqrt(n_batches))
    return {
        "n_ints": n_ints,
        "R": float(R),
        "log_V": float(log_V),
        "log_mean_prod": log_mean,
        "log_Z_q": float(log_V + log_mean),
        "se_log_Z_q": se,
        "batch_log_means": batch_log_means,
        "n_scales": int(n_scales),
        "n_batches": int(n_batches),
    }


def log_q_I_per_scale(S: np.ndarray, p_E: Callable, log_Z_q: float) -> float:
    S = np.asarray(S, dtype=float)
    if (S <= 0).any():
        return float("-inf")
    P_vals = p_E(S)
    with np.errstate(divide="ignore"):
        return float(np.log(P_vals).sum() - log_Z_q)


def estimate_log_Z_q_pooled_vi(
    n_ints: int, scale_type: str, *,
    p_E: Callable, n_scales: int, n_batches: int, nmax: int,
    rng: Optional[np.random.Generator] = None,
    label: str = "",
) -> Dict[str, object]:
    """V/I cell normaliser Z_q_pooled = E_R[V(R) M(R)] via V-weighted IS.

    The H_only side for V/I uses pool-averaged volume
    ``V_pooled = E_R[V(R)]``; option B's symmetric quantity is
    ``Z_q_pooled = E_R[V(R) M(R)]`` where
    ``M(R) = <∏ P_E(S)>_{S~uniform on Δ_R}``.  We V-tilt the bootstrap
    pool so that

        q_R = p_R · V(R) / V_pooled,    M_pooled^V := E_R^q[M(R)]
                                                    = Z_q_pooled / V_pooled

    is the expectation under the (R, S)-joint sampler "R ~ q_R, S ~
    uniform on Δ_R".  Each batch draws one R from q_R and ``n_scales``
    S's uniformly on Δ_R; the log-mean ∏ P_E within the batch is one
    sample of log M_pooled^V.  Between-batch variance captures both R
    and S noise.

    Returns the same dict shape as ``estimate_log_Z_q`` (so cells of
    either kind can sit side by side in option B's ``Z_q_by_cell``).
    """
    from R_pool import R_bootstrap_pool
    from scale_sampler import simplex_uniform_octave

    if rng is None:
        rng = np.random.default_rng(None)

    R_values, probs = R_bootstrap_pool(n_ints, scale_type, nmax)
    R_arr = np.asarray(R_values, dtype=float)
    probs = np.asarray(probs, dtype=float)

    # log V(R) per pool entry (c = 0).
    log_V_per_R = (n_ints - 1) * np.log(R_arr) - math.lgamma(n_ints)
    with np.errstate(divide="ignore"):
        log_p_R = np.log(probs)
    log_V_pooled = float(logsumexp(log_p_R + log_V_per_R))

    # V-tilted distribution over R.
    log_q_R = log_p_R + log_V_per_R - log_V_pooled
    q_R = np.exp(log_q_R)
    q_R = q_R / q_R.sum()  # safety renorm

    # One R per batch; n_scales S | R uniform on Δ_R.
    R_draws = rng.choice(R_arr, size=n_batches, p=q_R)

    batch_log_means = np.empty(n_batches, dtype=float)
    t0 = time.perf_counter()
    for b in range(n_batches):
        R_val = int(round(float(R_draws[b])))
        seed = int(rng.integers(0, 2**31 - 1))
        S = simplex_uniform_octave(
            n_ints, n_scales, octave_cents=R_val, seed=seed,
        )
        P_vals = p_E(S.astype(float))
        with np.errstate(divide="ignore"):
            log_prod = np.log(P_vals).sum(axis=1)
        batch_log_means[b] = logsumexp(log_prod) - math.log(n_scales)
        if (b + 1) % max(1, n_batches // 10) == 0 or b + 1 == n_batches:
            elapsed = time.perf_counter() - t0
            rate = elapsed / (b + 1)
            eta = rate * (n_batches - (b + 1))
            running_log_mean = logsumexp(batch_log_means[: b + 1]) - math.log(b + 1)
            running_se = (
                float(batch_log_means[: b + 1].std(ddof=1) / math.sqrt(b + 1))
                if b > 0 else float("nan")
            )
            info(
                f"  Z_q_pooled[{label}] n_ints={n_ints}  batch {b+1}/{n_batches}  "
                f"log M_pooled^V={running_log_mean:+.4f}  SE={running_se:.4f}  "
                f"({rate*1000:.1f}ms/batch, ETA {_fmt_eta(eta)})"
            )

    log_M_pooled_V = float(logsumexp(batch_log_means) - math.log(n_batches))
    log_Z_q_pooled = float(log_V_pooled + log_M_pooled_V)
    se = float(batch_log_means.std(ddof=1) / math.sqrt(n_batches))
    return {
        "n_ints": n_ints,
        "scale_type": scale_type,
        "R_pool_size": int(len(R_arr)),
        "log_V_pooled": log_V_pooled,
        "log_M_pooled_V": log_M_pooled_V,
        "log_Z_q": log_Z_q_pooled,
        "se_log_Z_q": se,
        "batch_log_means": batch_log_means,
        "n_scales": int(n_scales),
        "n_batches": int(n_batches),
        "nmax": int(nmax),
    }


def _fmt_eta(seconds: float) -> str:
    if not math.isfinite(seconds) or seconds < 0:
        return "?"
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        m, s = divmod(seconds, 60)
        return f"{int(m)}m{s:04.1f}s"
    h, rem = divmod(seconds, 3600)
    m, _ = divmod(rem, 60)
    return f"{int(h)}h{int(m):02d}m"


# ---------------------------------------------------------------------------
# Top-level: run all three estimators on the empirical Theory scales
# ---------------------------------------------------------------------------

@dataclass
class _RunSpec:
    name: str  # "A_interp" | "A_smooth" | "B"
    variant: str  # "pushforward" | "product"
    p_E: Callable
    extra: Dict[str, object] = field(default_factory=dict)


def _select_theory_scales(R_target: int = 1200) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load Theory scales and return (ScaleID, n_ints, Ints, R) arrays.

    All Theory scales are kept regardless of their cached ``scale_range``;
    we snap R to ``R_target`` because the empirical Theory scales are
    nominally one octave and the few that round to 1199 or 1201 are
    rounding artefacts in the source data.
    """
    from scales import load_all_scales

    df = load_all_scales()
    sub = df[df["ScaleType"] == "Theory"].reset_index(drop=True)
    info(f"melody_density: {len(sub)} Theory scales selected")
    ScaleID = sub["ScaleID"].to_numpy()
    n_ints = sub["n_ints"].to_numpy().astype(int)
    Ints = np.array([np.asarray(x, dtype=float) for x in sub["Ints"]], dtype=object)
    R = np.full(len(sub), float(R_target))
    return ScaleID, n_ints, Ints, R


def _select_all_scales(
    R_target_theory: int = 1200,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load Vocal+Instrumental+Theory scales for option B.

    Returns ``(ScaleID, n_ints, Ints, R, scale_type)``.  Theory rows get
    ``R = R_target_theory`` (snap as in ``_select_theory_scales``); V/I
    rows get ``R = sum(Ints)`` (the scale's own observed range).
    """
    from scales import load_all_scales

    df = load_all_scales()
    sub = df[df["ScaleType"].isin(["Vocal", "Instrumental", "Theory"])].reset_index(drop=True)
    counts = sub["ScaleType"].value_counts().to_dict()
    info(
        f"melody_density: {len(sub)} scales selected "
        f"(Theory={counts.get('Theory', 0)}, "
        f"Vocal={counts.get('Vocal', 0)}, "
        f"Instrumental={counts.get('Instrumental', 0)})"
    )
    ScaleID = sub["ScaleID"].to_numpy()
    n_ints = sub["n_ints"].to_numpy().astype(int)
    Ints = np.array([np.asarray(x, dtype=float) for x in sub["Ints"]], dtype=object)
    scale_type = sub["ScaleType"].to_numpy()
    R = np.array([
        float(R_target_theory) if st == "Theory" else float(np.sum(x))
        for st, x in zip(scale_type, Ints)
    ])
    return ScaleID, n_ints, Ints, R, scale_type


def compute_option_A(
    ScaleID: np.ndarray, n_ints: np.ndarray, Ints: np.ndarray, R: np.ndarray,
    *, p_E: Callable, n_quad: int, label: str,
) -> Dict[str, object]:
    """Per-scale log p_I and a 2*n_quad convergence comparison.

    Emits a progress line every ~1% of scales with rate / ETA, so the
    user can see whether it'll take seconds or hours.
    """
    n = len(ScaleID)
    log_pI = np.empty(n, dtype=float)
    log_pI_2x = np.empty(n, dtype=float)
    info(
        f"melody_density.compute_option_A[{label}]: n_scales={n}  "
        f"n_quad={n_quad} (+{2*n_quad} for convergence)"
    )
    every = max(1, n // 50)  # ~50 progress lines over the whole run
    for i, _ in enumerate(progress(range(n), label=f"A[{label}]", total=n, every=every)):
        S = Ints[i]
        # Snap each step to the nominal octave so sum(S) = R[i].  Tiny
        # drift on a small minority of scales (see _select_theory_scales).
        if abs(S.sum() - R[i]) > 0.5:
            S = S * (R[i] / S.sum())
        log_pI[i] = log_p_I(S, R[i], p_E, n_quad)
        log_pI_2x[i] = log_p_I(S, R[i], p_E, 2 * n_quad)

    diff = log_pI_2x - log_pI
    finite = np.isfinite(diff)
    info(
        f"  → log_p_I convergence: median |Δ|={np.nanmedian(np.abs(diff[finite])):.2e}  "
        f"p99 |Δ|={np.nanpercentile(np.abs(diff[finite]), 99):.2e}  "
        f"max |Δ|={np.nanmax(np.abs(diff[finite])):.2e}  "
        f"non-finite={int((~finite).sum())}"
    )
    return {
        "ScaleID": ScaleID,
        "n_ints": n_ints,
        "R": R,
        "log_density": log_pI,
        "log_density_2x_nodes": log_pI_2x,
        "convergence_abs_diff_log": np.abs(diff),
        "n_quad": int(n_quad),
        "variant": "pushforward",
        "label": label,
    }


def compute_option_B(
    ScaleID: np.ndarray, n_ints: np.ndarray, Ints: np.ndarray, R: np.ndarray,
    scale_type: np.ndarray,
    *, p_E: Callable, n_scales: int, n_batches: int, nmax: int = 20,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, object]:
    """Per-scale log q_I + per-cell Z_q normaliser MC, all scale types.

    Dispatch per cell:

    * **Theory** (one cell per N_I, R fixed at 1200): single-R
      ``estimate_log_Z_q`` (``Z_q = V · <∏ P_E>_uniform``).
    * **V/I** (one cell per (N_I, ScaleType), R from bootstrap pool):
      ``estimate_log_Z_q_pooled_vi`` (V-tilted IS over R).

    Per-scale ``log q_I(S) = log ∏ P_E(S_i) - log Z_q[cell]``.  For
    V/I the scale's own R does not enter the density evaluation; the
    pool-averaged normaliser absorbs the R distribution (symmetric to
    H_only's pool-averaged V; see methodology_audit §F.4).
    """
    if rng is None:
        rng = np.random.default_rng(None)
    # Cell key: (ScaleType, n_ints).  Theory has one R=1200 per N_I; V/I
    # cells average over the R bootstrap pool, so R doesn't enter the key.
    cells: Dict[Tuple[str, int], Dict[str, object]] = {}
    cell_keys: List[Tuple[str, int]] = []
    for st, ni in zip(scale_type, n_ints):
        key = (str(st), int(ni))
        if key not in cells:
            cell_keys.append(key)
            cells[key] = {}

    info(
        f"melody_density.compute_option_B: estimating log Z_q over "
        f"{len(cell_keys)} (ScaleType, n_ints) cells "
        f"(n_scales={n_scales}, n_batches={n_batches}, nmax={nmax})"
    )
    for st, ni in cell_keys:
        if st == "Theory":
            cells[(st, ni)] = estimate_log_Z_q(
                ni, 1200.0, p_E=p_E, n_scales=n_scales, n_batches=n_batches,
                rng=rng, label="Theory",
            )
        else:
            cells[(st, ni)] = estimate_log_Z_q_pooled_vi(
                ni, st, p_E=p_E, n_scales=n_scales, n_batches=n_batches,
                nmax=nmax, rng=rng, label=st,
            )

    n = len(ScaleID)
    log_qI = np.empty(n, dtype=float)
    for i in range(n):
        key = (str(scale_type[i]), int(n_ints[i]))
        S = np.asarray(Ints[i], dtype=float)
        # Theory: snap to nominal octave (rounding-artefact scales drift by ≤ 1c).
        # V/I: leave S as observed -- its R is whatever it is; the cell
        # normaliser already pool-averaged.
        if key[0] == "Theory" and abs(S.sum() - R[i]) > 0.5:
            S = S * (R[i] / S.sum())
        log_qI[i] = log_q_I_per_scale(S, p_E, float(cells[key]["log_Z_q"]))

    se_per_scale = np.array(
        [float(cells[(str(scale_type[i]), int(n_ints[i]))]["se_log_Z_q"])
         for i in range(n)]
    )
    info(
        f"  → log_q_I: median SE(log Z_q) inherited per scale = "
        f"{np.nanmedian(se_per_scale):.4f}  max = {np.nanmax(se_per_scale):.4f}"
    )
    return {
        "ScaleID": ScaleID,
        "n_ints": n_ints,
        "R": R,
        "ScaleType": scale_type,
        "log_density": log_qI,
        "se_log_density": se_per_scale,
        "Z_q_by_cell": cells,
        "variant": "product",
        "n_scales": int(n_scales),
        "n_batches": int(n_batches),
        "nmax": int(nmax),
    }


def run_all(
    *,
    n_quad: int = 400,
    n_scales: int = 1000,
    n_batches: int = 200,
    nmax: int = 20,
    bandwidth_cents: float = 10.0,
    only: Optional[List[str]] = None,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Dict[str, object]]:
    """Run all three estimators (A_interp, A_smooth, B) on Theory scales.

    Parameters
    ----------
    n_quad        Trapezoidal nodes for option A (a 2x-resolution rerun
                  is also done as a convergence check).
    n_scales,
    n_batches     Batch shape for option B's Z_q MC.  Mirrors the
                  normalization.py convention.
    bandwidth_cents
                  Gaussian width for option A.(c)'s smoothed P_E grid.
    only          Subset of {"A_interp", "A_smooth", "B"}; default = all.

    Returns
    -------
    dict keyed by run name → per-run output dict (see compute_option_A /
    compute_option_B for keys).
    """
    if rng is None:
        rng = np.random.default_rng(None)
    if only is None:
        only = ["A_interp", "A_smooth", "B"]

    pe_interp = make_pe_interp() if ("A_interp" in only or "B" in only) else None
    pe_smooth = make_pe_smooth(bandwidth_cents=bandwidth_cents) if "A_smooth" in only else None

    out: Dict[str, Dict[str, object]] = {}
    if "A_interp" in only or "A_smooth" in only:
        ScaleID_t, n_ints_t, Ints_t, R_t = _select_theory_scales(R_target=1200)
        if "A_interp" in only:
            out["A_interp"] = compute_option_A(
                ScaleID_t, n_ints_t, Ints_t, R_t,
                p_E=pe_interp, n_quad=n_quad, label="interp",
            )
        if "A_smooth" in only:
            out["A_smooth"] = compute_option_A(
                ScaleID_t, n_ints_t, Ints_t, R_t,
                p_E=pe_smooth, n_quad=n_quad, label="smooth",
            )
            out["A_smooth"]["bandwidth_cents"] = float(bandwidth_cents)
    if "B" in only:
        # B uses the interp P_E to match the rest of the pipeline.  If we
        # wanted a smoothed q_I we'd repeat with pe_smooth.
        ScaleID, n_ints, Ints, R, scale_type = _select_all_scales(R_target_theory=1200)
        out["B"] = compute_option_B(
            ScaleID, n_ints, Ints, R, scale_type, p_E=pe_interp,
            n_scales=n_scales, n_batches=n_batches, nmax=nmax, rng=rng,
        )
    return out

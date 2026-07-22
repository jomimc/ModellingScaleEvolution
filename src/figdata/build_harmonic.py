"""figdata builders for the harmonic-interval and scale-range panels.

Two caches:

``harmonic_counts``
    Per-scale count of pairwise intervals within ±50 cents of the perfect
    fourth (498 ct), fifth (702 ct), and octave (1200 ct), plus the total
    pairwise-interval count (`n_pairwise`).  Theory scales use the
    ``circular`` pairwise-interval algorithm (which excludes the octave
    from each rotation), so ``count_8ve`` for Theory counts sub-octave
    intervals that happen to land near 1200 ct.

``range_expected``
    Per-ScaleType iid-sum bootstrap null for the scale-range panel.  For
    each ``n_ints`` in ``_N_INTS_RANGE_EXPECTED``, draws ``n_rep``
    replicates of ``n`` step intervals iid from the empirical step pool
    (unconstrained — no scale_range cap, unlike ``build_null_step``),
    then records the mean and 95% CI of the sum.  Used as the expected
    linear-growth line overlaid on the scale-range boxen.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cache import load_or_compute
from scales import load_all_scales
from log import info, stage


# ±50 cents tolerance window around each harmonic target.
_TOLERANCE_CENTS: int = 25

# n_ints grid for the iid-sum range null (covers typical empirical range).
_N_INTS_RANGE_EXPECTED: np.ndarray = np.arange(2, 21)

_N_REP_DEFAULT: int = 5000


# ---------------------------------------------------------------------------
# Per-scale harmonic counts
# ---------------------------------------------------------------------------

def build_harmonic_counts(
    redo: bool = False, tol: int = _TOLERANCE_CENTS,
) -> pd.DataFrame:
    """Per-scale harmonic-interval counts cached as a DataFrame.

    Returns a DataFrame with columns:
      ScaleID, ScaleType, n_ints, n_pairwise,
      count_4th, count_5th, count_8ve

    Reuses ``_get_all_ints`` and ``_AI_ALG`` from
    ``figdata.build_intprob`` (``alg='first'`` for Vocal/Instrumental,
    ``alg='circular'`` for Theory).

    The ``tol`` window is what decides whether an interval "counts" as a
    4th/5th/8ve.  ±50 cents is permissive (the perceptual boundary where
    listeners start hearing a *different* interval); ±25 cents is stricter
    and closer to the best-fit kernel widths in the GFO/GP models.  Each
    tolerance is cached separately, so the default ±50 cache is preserved
    when a stricter window is requested.

    Parameters
    ----------
    redo : Force recompute and overwrite the cache.
    tol  : Half-width (cents) of the acceptance window around each target.
    """
    def _compute() -> pd.DataFrame:
        from figdata.build_intprob import _get_all_ints, _AI_ALG

        df = load_all_scales()
        with stage("figdata.harmonic_counts"):
            rows = []
            for _, row in df.iterrows():
                ints = np.asarray(row["Ints"], dtype=float)
                alg = _AI_ALG.get(row["ScaleType"], "first")
                all_ints = _get_all_ints(ints, alg)
                n_pairwise = len(all_ints)
                rows.append({
                    "ScaleID":    row["ScaleID"],
                    "ScaleType":  row["ScaleType"],
                    "n_ints":     int(row["n_ints"]),
                    "n_pairwise": n_pairwise,
                    "count_4th":  int(np.sum(np.abs(all_ints - 498)  <= tol)),
                    "count_5th":  int(np.sum(np.abs(all_ints - 702)  <= tol)),
                    "count_8ve":  int(np.sum(np.abs(all_ints - 1200) <= tol)),
                })
            info(f"harmonic_counts (±{tol} ct): {len(rows)} scales processed")
            return pd.DataFrame(rows)

    # Keep the original key for the default ±50 window (back-compat with the
    # existing cache); tag any other tolerance so caches don't collide.
    key = ("harmonic_counts" if tol == _TOLERANCE_CENTS
           else f"harmonic_counts_t{tol}")
    return load_or_compute(
        "figdata", key, _compute, redo=redo, ext="pkl",
    )


# ---------------------------------------------------------------------------
# iid-sum bootstrap null for scale range
# ---------------------------------------------------------------------------

def build_range_expected(
    redo: bool = False, n_rep: int = _N_REP_DEFAULT,
) -> dict:
    """iid-sum bootstrap null: expected scale range vs n_ints per ScaleType.

    For each ScaleType and each ``n`` in ``_N_INTS_RANGE_EXPECTED``, draws
    ``n_rep`` replicates of ``n`` step intervals iid from the empirical step
    pool (unconstrained — draws are NOT filtered by scale_range, unlike
    ``build_null_step``).  Returns mean and 95% CI of the iid sum.

    The result is a dict keyed by ScaleType, each value containing:
      ``n_ints``   — ``_N_INTS_RANGE_EXPECTED``
      ``expected`` — per-n mean of the iid sum (float32, cents)
      ``ci_lo``    — 2.5th percentile (float32, cents)
      ``ci_hi``    — 97.5th percentile (float32, cents)

    Parameters
    ----------
    redo : Force recompute and overwrite the cache.
    n_rep : Number of bootstrap replicates per (ScaleType, n_ints) cell.
    """
    def _compute() -> dict:
        from figdata.build_empirical import build_step_pool, SCALE_TYPES

        step_pool = build_step_pool()
        rng = np.random.default_rng()   # system entropy; no deterministic seed

        with stage("figdata.range_expected"):
            result: dict = {}
            for st in SCALE_TYPES:
                pool = step_pool[st].astype(np.float32)
                if pool.size < 2:
                    continue
                n_grid = _N_INTS_RANGE_EXPECTED
                exp   = np.zeros(len(n_grid), dtype=np.float32)
                ci_lo = np.zeros(len(n_grid), dtype=np.float32)
                ci_hi = np.zeros(len(n_grid), dtype=np.float32)
                for i, n in enumerate(n_grid):
                    # (n_rep, n) matrix of iid step draws; sum each row.
                    draws = rng.choice(pool, size=(n_rep, int(n)), replace=True)
                    sums  = draws.sum(axis=1)
                    exp[i]   = float(np.mean(sums))
                    ci_lo[i] = float(np.percentile(sums, 2.5))
                    ci_hi[i] = float(np.percentile(sums, 97.5))
                    info(f"range_expected: {st} n={n} E={exp[i]:.0f} ct")
                result[st] = {
                    "n_ints":   n_grid.copy(),
                    "expected": exp,
                    "ci_lo":    ci_lo,
                    "ci_hi":    ci_hi,
                }
        return result

    return load_or_compute(
        "figdata", "range_expected", _compute, redo=redo, ext="pkl",
    )

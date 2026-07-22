"""Stage 1: derived empirical statistics for the figure scripts.

Library module — invoke via `pipeline.py figdata` (or call `build_all`
directly from a notebook).  No `__main__`; the CLI lives in pipeline.py
so there is exactly one entry point.

Computes a handful of arrays that several main + SI figures share, and
caches each under `Cache/figdata/`.  Pure-empirical: depends only on
the prepared scales DataFrame plus the bundled per-corpus melodic-interval
file under `Data/melody/`.

Outputs
-------
`empirical_step_pool.pkl`
    Dict `{scale_type: np.ndarray}` of pooled step intervals (cents) for
    Vocal / Instrumental / Theory.  Drives fig2A/F/G and the null-step
    bootstrap below.

`empirical_step_stats.npz`
    Per (n_ints, ScaleType) summaries:
      * `mean_min_step`, `mean_max_step` — empirical Y1 in fig2C.
      * `count`                          — number of scales contributing.

`empirical_null_step.npz`
    Bootstrap null model from the empirical step pool (legacy
    `IC.estimate_stat_limit`): mean min/max over N step intervals drawn
    iid from the pool, restricted to sums ≤ scale_range.  Drives the
    "Melody" curve in fig2C and the SI variants in S8.  Per
    (n_ints, ScaleType, scale_range).

`empirical_step_kde.npz`
    Unweighted Gaussian-KDE of the step interval distribution per
    ScaleType, evaluated on `np.arange(0, 1201)` cents.  Used by
    fig2F/G and various SI panels as the empirical reference curve.

`empirical_scale_size.pkl`
    Counts table — DataFrame indexed by (Region, ScaleType, n_ints).
    Drives S22 and S23.

`empirical_gini.npz`
    Gini coefficient over the per-region scale counts, swept over
    `nmax ∈ [1, 100]`, per ScaleType.  S29 si_gini.

`empirical_melodic_coef.npy`
    Per-corpus exponential decay coefficient fit to the bundled melodic
    interval distribution (`Data/melody/melodic_interval_dist_per_corpus.npy`).
    Used by fig2D.  Port of `IC.fit_melodic_interval_distributions`.

Defer
-----
* IS_MC interval-probability fits — fast to recompute inside the figure
  script (single `minimize` call), so no cache.
* Per-region significant-interval bootstrap (`IS.get_sig_int_region`) —
  needs a proper port of the `int_prob_lognorm_*.npy` bootstrap producer
  from `interval_stats.boot_int_prob_lognorm_all`; separate work item.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from cache import load_or_compute
from config import PATH_DATA
from scales import load_all_scales


# Match the legacy SCALE_TYPE ordering.
SCALE_TYPES: Tuple[str, ...] = ("Vocal", "Instrumental", "Theory")


# ---------------------------------------------------------------------------
# Helpers (private)
# ---------------------------------------------------------------------------



def _gini(prob: np.ndarray) -> float:
    """Gini coefficient of a non-negative vector (mean-absolute-difference form).

    ``G = Σ_i (2i − n − 1) x_(i) / (n · Σ_i x_i)`` with ``x`` sorted ascending
    and ``i`` 1-indexed.  This is exactly 0 for a perfectly equal vector and
    approaches ``1 − 1/n`` for maximal inequality.

    Replaces the legacy ``scales_utils.gini`` Lorenz-area form, which prepended
    a spurious 0 and normalised the equality line by ``n + 1`` rather than ``n``;
    that version returned 0.25 (not 0) for a perfectly equal vector. Anything
    quoted from the old function (e.g. the per-ScaleType G values) must be
    recomputed.
    """
    x = np.sort(np.asarray(prob, dtype=float))
    n = x.size
    total = x.sum()
    if n == 0 or total <= 0:
        return float("nan")
    idx = np.arange(1, n + 1)
    return float(np.sum((2 * idx - n - 1) * x) / (n * total))




def _fit_exp_coef(prob_row: np.ndarray) -> float:
    """Port of `IC.fit_exp_fn`: minimise |log Y - log Y_pred| over c."""
    X = np.arange(prob_row.size)
    Y = prob_row / np.nansum(prob_row)

    def obj(c):
        """L1 distance in log-space between empirical and exponential fit."""
        Ypred = np.exp(-X / c)
        Ypred = Ypred / np.nansum(Ypred)
        with np.errstate(divide="ignore", invalid="ignore"):
            return float(np.nansum(np.abs(np.log(Y) - np.log(Ypred))))

    res = minimize(obj, [2.5], bounds=[(0.5, 10.0)])
    return float(res.x[0])


def _step_pool(df: pd.DataFrame, st: str) -> np.ndarray:
    """All step intervals (cents) pooled across scales of one ScaleType."""
    sub = df.loc[(df["ScaleType"] == st) & (df["n_notes"] > 1), "Ints"]
    if len(sub) == 0:
        return np.zeros(0)
    return np.concatenate([np.asarray(x, dtype=float) for x in sub])


# ---------------------------------------------------------------------------
# Public builders — one cache entry each
# ---------------------------------------------------------------------------









def build_step_pool(redo: bool = False) -> Dict[str, np.ndarray]:
    """Pooled step intervals (cents) per ScaleType.

    Returns a dict ``{scale_type: np.ndarray}`` concatenating every step
    interval across all scales of that ScaleType (n_notes > 1).  Drives the
    ``build_range_expected`` iid-sum bootstrap (fig2 panel E).
    """
    def _compute():
        df = load_all_scales()
        return {st: _step_pool(df, st) for st in SCALE_TYPES}

    return load_or_compute(
        "figdata", "empirical_step_pool",
        _compute, redo=redo, ext="pkl",
    )


def build_scale_size(redo: bool = False) -> pd.DataFrame:
    """Counts table: scales per (Region, ScaleType, n_ints)."""
    def _compute():
        df = load_all_scales()
        sub = df.loc[df["ScaleType"].isin(SCALE_TYPES)]
        counts = (
            sub.groupby(["Region", "ScaleType", "n_ints"])
            .size()
            .rename("count")
            .reset_index()
        )
        return counts

    return load_or_compute(
        "figdata", "empirical_scale_size",
        _compute, redo=redo, ext="pkl",
    )


def build_gini(redo: bool = False) -> dict:
    """Gini coefficient over per-region scale counts vs nmax cap."""
    def _compute():
        df = load_all_scales()
        nmax_grid = np.arange(1, 101)
        gini = np.full((len(SCALE_TYPES), nmax_grid.size), np.nan)
        for j, st in enumerate(SCALE_TYPES):
            counts = df.loc[df["ScaleType"] == st, "Region"].value_counts().to_numpy()
            if counts.size == 0:
                continue
            for k, nm in enumerate(nmax_grid):
                capped = np.minimum(counts, nm).astype(float)
                gini[j, k] = _gini(capped / capped.sum())
        return {
            "nmax": nmax_grid,
            "scale_types": np.array(SCALE_TYPES),
            "gini": gini,
        }

    return load_or_compute(
        "figdata", "empirical_gini",
        _compute, redo=redo, ext="pkl",
    )


def build_scale_degree_kde(redo: bool = False) -> dict:
    """Region-weighted scale-degree KDE per (ScaleType, n_ints).

    Reproduces legacy ``ScaleDegreeDist/{st}_{n}_20.npy`` exactly:
    ``weights.get_weighted_kde(df, st, n, nmax=20, xmin=50,
    xmax=300*n, dx=1)`` -- bandwidth 0.05, region-cap-20 per-scale weights.

    Returns
    -------
    dict ``{(scale_type, n_ints): (X_cents, density)}`` plus a ``meta``
    key recording the (nmax, bw_method, xmin, xmax_rule) provenance.

    Notes
    -----
    The legacy build (`interval_stats.scale_degree_distributions`) used
    ``xmax = 300 * n`` for n_ints=n, i.e. 21 semitones at n=7.  The
    panel-C plot only shows 0--16 semitones so the upper part of the
    grid is unused for fig4c but matches legacy for direct .npy diffing.
    """
    def _compute():
        from weights import get_weighted_kde

        df = load_all_scales()
        n_ints_grid = np.arange(2, 26)
        out: dict = {
            "meta": {
                "nmax": 20,
                "bw_method": 0.05,
                "xmin": 50,
                "xmax_rule": "300 * n_ints",
                "dx": 1,
            },
        }
        for st in SCALE_TYPES:
            for n in n_ints_grid:
                mask = (df["ScaleType"] == st) & (df["n_ints"] == n)
                if not mask.any():
                    continue
                X, Y = get_weighted_kde(
                    df, st=st, n=int(n), nmax=20,
                    xmin=50, xmax=int(300 * n), dx=1,
                )
                if Y.size == 0:
                    continue
                out[(st, int(n))] = (X.astype(np.int32), Y.astype(np.float32))
        return out

    return load_or_compute(
        "figdata", "empirical_scale_degree_kde",
        _compute, redo=redo, ext="pkl",
    )


def build_melodic_coef(redo: bool = False) -> np.ndarray:
    """Per-corpus exp-decay coefficient of the melodic interval distribution.

    Source: `Data/melody/melodic_interval_dist_per_corpus.npy`.
    """
    def _compute():
        path = Path(PATH_DATA) / "melody" / "melodic_interval_dist_per_corpus.npy"
        if not path.exists():
            raise FileNotFoundError(
                f"melodic_interval_dist_per_corpus.npy not found at {path}."
            )
        int_prob = np.load(path)
        coefs = np.array([_fit_exp_coef(row) for row in int_prob])
        return coefs

    return load_or_compute(
        "figdata", "empirical_melodic_coef",
        _compute, redo=redo,
    )






# ---------------------------------------------------------------------------

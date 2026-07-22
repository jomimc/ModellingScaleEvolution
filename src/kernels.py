"""Inner-loop kernels for the Z' estimator.

The hot path is `logmeanexp(+β · fitness, axis=scales)` over the
`(n_β × n_params × n_scales)` grid.  Doing this in plain numpy:

    log_lik = beta[:, None, None] * fitness[None, :, :]   # 16 MB alloc
    m = log_lik.max(-1, keepdims=True)                  # full pass + alloc
    return np.log(np.exp(log_lik - m).mean(-1)) + m.squeeze()

allocates several large intermediates and makes 3-4 full passes over the
data.  The fused `_lse_beta_fitness` kernel below collapses everything
into one parallel loop with no temporaries, using the standard
max-subtraction stability trick (which is essentially free in a fused
inner loop, even though it's expensive in numpy).

Numba is an optional dependency.  When unavailable we fall back to the
numpy implementation so the package still works.
"""
from __future__ import annotations

import math

import numpy as np


try:
    import numba
    from numba import njit, prange
    HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    HAVE_NUMBA = False


def _lse_beta_fitness_numpy(beta: np.ndarray, fitness: np.ndarray) -> np.ndarray:
    """Reference numpy implementation: returns logmeanexp(+β · fitness, axis=-1).

    beta: (B,); fitness: (P, S).  Output: (B, P).
    """
    x = beta[:, None, None] * fitness[None, :, :]           # (B, P, S)
    m = np.max(x, axis=-1, keepdims=True)
    m = np.where(np.isneginf(m), 0.0, m)
    return np.log(np.mean(np.exp(x - m), axis=-1)) + np.squeeze(m, axis=-1)


if HAVE_NUMBA:

    @njit(parallel=True, fastmath=True, cache=True)
    def _lse_beta_fitness_numba(
        beta: np.ndarray, fitness: np.ndarray,
    ) -> np.ndarray:
        """Fused +β·fitness + logmeanexp over scales, parallel over (β, params).

        Two passes per cell: first to find the max for the stability shift,
        second to accumulate the shifted exp sum.  No temporaries.

        NaN handling: a NaN in the fitness row propagates to NaN in the output
        (matches the numpy semantics).
        """
        B = beta.shape[0]
        P, S = fitness.shape
        out = np.empty((B, P), dtype=np.float64)
        for bi in prange(B):
            bv = beta[bi]
            for pi in range(P):
                # pass 1: max (with stability fallback for all -inf)
                m = bv * fitness[pi, 0]
                for si in range(1, S):
                    v = bv * fitness[pi, si]
                    if v > m:
                        m = v
                if m == -np.inf:
                    m = 0.0
                # pass 2: sum of exp(x - m)
                s = 0.0
                for si in range(S):
                    s += math.exp(bv * fitness[pi, si] - m)
                out[bi, pi] = math.log(s / S) + m
        return out

    lse_beta_fitness = _lse_beta_fitness_numba
else:
    lse_beta_fitness = _lse_beta_fitness_numpy


def _fitness_from_table_numpy(
    table: np.ndarray, all_ints: np.ndarray, imax: int,
    agg_is_mean: bool, fitness_sign: float,
) -> np.ndarray:
    """Reference numpy implementation of the table-lookup + aggregation."""
    out_of_range = all_ints >= imax
    safe = np.where(out_of_range, 0, all_ints)
    scores = table[..., safe]
    if out_of_range.any():
        scores = np.where(out_of_range, np.nan, scores)
    if agg_is_mean:
        per_scale = np.nanmean(scores, axis=-1)
    else:
        per_scale = np.nansum(scores, axis=-1)
    return fitness_sign * per_scale


# alg ids for the numba kernel (strings don't survive JIT well)
ALG_CIRCULAR = 0
ALG_FIRST = 1

_ALG_IDS = {"circular": ALG_CIRCULAR, "first": ALG_FIRST}


if HAVE_NUMBA:

    @njit(parallel=True, fastmath=True, cache=True)
    def _fitness_from_table_numba(
        table: np.ndarray, scales: np.ndarray, imax: int,
        alg: int, agg_is_mean: int, fitness_sign: float,
    ) -> np.ndarray:
        """Fused interval-build + table lookup + aggregation.

        table: (P, IMAX) float64
        scales: (n_scales, n_ints) int64
        alg: 0 (circular = N*(N-1) intervals) or 1 (first = N*(N+1)/2)
        agg_is_mean: 1 -> mean over per-scale intervals; 0 -> sum
        Returns: (P, n_scales) float64.

        For each (param_combo, scale) we walk the intervals once, look up
        `table[pi, interval]`, accumulate (skipping interval >= imax), then
        normalize.  No intermediate (P, S, K) lookup array.
        """
        P, IMAX = table.shape
        S, N = scales.shape
        out = np.empty((P, S), dtype=np.float64)

        for pi in prange(P):
            for si in range(S):
                total = 0.0
                count = 0
                if alg == ALG_CIRCULAR:
                    # for each rotation i, cumsum of length N-1 starting
                    # at index (i, i+1, ...) wrapping mod N
                    for i in range(N):
                        acc = 0
                        for k in range(N - 1):
                            acc += scales[si, (i + k) % N]
                            if acc < IMAX:
                                total += table[pi, acc]
                                count += 1
                else:  # ALG_FIRST
                    # for each start i in 0..N-1, cumsum of suffix
                    for i in range(N):
                        acc = 0
                        for k in range(i, N):
                            acc += scales[si, k]
                            if acc < IMAX:
                                total += table[pi, acc]
                                count += 1
                if count == 0:
                    out[pi, si] = np.nan
                else:
                    if agg_is_mean == 1:
                        out[pi, si] = fitness_sign * (total / count)
                    else:
                        out[pi, si] = fitness_sign * total
        return out


def fitness_from_table_fast(
    table: np.ndarray, scales: np.ndarray,
    *, aggregator: str = "mean", interval_alg: str = "circular",
    imax: int | None = None, fitness_sign: float = +1.0,
) -> np.ndarray:
    """Drop-in replacement for `scoring.fitness_from_table`.

    `table` shape: `(*param_shape, IMAX)`.  `scales` shape: `(n_scales,
    n_ints)`.  Returns `(*param_shape, n_scales)`.

    Routes to the numba kernel when available; falls back to numpy
    otherwise.
    """
    if imax is None:
        imax = table.shape[-1]
    if interval_alg not in _ALG_IDS:
        raise ValueError(f"unknown interval_alg {interval_alg!r}")
    if aggregator not in ("mean", "sum"):
        raise ValueError(f"unknown aggregator {aggregator!r}")

    param_shape = table.shape[:-1]
    flat_table = np.ascontiguousarray(
        table.reshape(-1, table.shape[-1]), dtype=np.float64,
    )
    sc = np.ascontiguousarray(scales, dtype=np.int64)

    if HAVE_NUMBA:
        out = _fitness_from_table_numba(
            flat_table, sc, int(imax),
            _ALG_IDS[interval_alg],
            1 if aggregator == "mean" else 0,
            float(fitness_sign),
        )
    else:
        from fitness_functions import get_all_ints
        all_ints = get_all_ints(scales, interval_alg).astype(int)
        out = _fitness_from_table_numpy(
            flat_table, all_ints, imax,
            aggregator == "mean", fitness_sign,
        ).reshape(flat_table.shape[0], scales.shape[0])

    return out.reshape(*param_shape, scales.shape[0])


def warmup() -> None:
    """Trigger numba JIT compilation up-front (small calls)."""
    if HAVE_NUMBA:
        beta = np.array([1.0, 2.0], dtype=np.float64)
        fitness = np.zeros((2, 2), dtype=np.float64)
        lse_beta_fitness(beta, fitness)
        tbl = np.ones((2, 100), dtype=np.float64)
        scl = np.ones((3, 4), dtype=np.int64) * 10
        _fitness_from_table_numba(tbl, scl, 100, ALG_CIRCULAR, 1, +1.0)
        _fitness_from_table_numba(tbl, scl, 100, ALG_FIRST, 1, +1.0)

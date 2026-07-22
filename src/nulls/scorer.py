"""Per-replicate scoring for the random-fitness null.

Core formula (one replicate b, one fitness c)
-------------------------------------------
For k pseudo-scales S_{i,b} with slot weights omega_i:

    ell_i(beta, theta) = -beta * C_theta(S_{i,b}) - log Z'(beta, theta, n_ints_i)

    bar_ell_b(beta, theta) = sum_i omega_i * ell_i / W   (W = sum_i omega_i)

    bar_ell_star_b = max_{beta, theta} bar_ell_b(beta, theta)

Factoring bar_ell by n_ints group avoids materialising a (k, n_beta,
n_params) intermediate — instead the weighted mean is accumulated
group by group:

    bar_ell_b(beta, theta) =
        -beta * (1/W) * sum_i omega_i * C_theta(S_{i,b})
        - sum_n (W_n/W) * log Z'_n(beta, theta)

where W_n = sum_{i: n_ints_i = n} omega_i.

Entry point
-----------
_score_chunk(...)
    Score a chunk of replicates under one fitness function; returns a
    (chunk_size,) array of bar_ell^* values.  Imported and driven by
    ``nulls.random_fitness``.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from kernels import fitness_from_table_fast


# ---------------------------------------------------------------------------
# Batch scorer (processes B_chunk replicates per call)
# ---------------------------------------------------------------------------

def _score_chunk(
    pseudo_batch_by_n: Dict[int, np.ndarray],
    slots_by_n: Dict[int, List[int]],
    weights: np.ndarray,
    beta_grid: np.ndarray,
    fitness_table,
    aggregator: str,
    interval_alg: str,
    z_by_n: Dict[int, np.ndarray],
    chunk_size: int,
) -> np.ndarray:
    """Score chunk_size replicates under one fitness function.

    Returns ``(chunk_size,)`` float32 array of bar_ell^* values.

    Pseudo-scales are laid out as blocks of n_s per replicate:
    ``pseudo_batch_by_n[n][b*n_s : (b+1)*n_s]`` are the n_ints=n
    scales for replicate b.  A single ``fitness_from_table_fast`` call
    evaluates all chunk_size × n_s scales at once, avoiding Python
    per-replicate overhead and halving total wall time vs a replicate
    loop.

    Memory per call (chunk_size=100, worst-case H_HP): ~25 MB per
    n_ints group; dominated by fitness_flat of shape
    (chunk_size, n_s, n_params).
    """
    n_beta = len(beta_grid)
    sample_z = next((v for v in z_by_n.values()), None)
    if sample_z is None:
        return np.full(chunk_size, np.nan, dtype=np.float32)
    n_params = int(sample_z.size // n_beta)

    # Use only the weight of n_ints groups that have Z' available.
    # This matches what compare/_aggregate.py does: scales with missing
    # Z' get NaN evidence and are excluded via the per_scale_finite mask.
    covered_groups = [
        n for n in slots_by_n
        if n in pseudo_batch_by_n and n in z_by_n
    ]
    if not covered_groups:
        return np.full(chunk_size, np.nan, dtype=np.float32)

    W = float(
        sum(weights[slots_by_n[n]].sum() for n in covered_groups)
    )
    if W == 0.0:
        return np.full(chunk_size, np.nan, dtype=np.float32)

    # mean_ell[b, beta, p] accumulated group by group.
    mean_ell = np.zeros((chunk_size, n_beta, n_params), dtype=np.float64)

    for n, slot_indices in slots_by_n.items():
        if n not in covered_groups:
            continue

        n_s = len(slot_indices)
        w_n = weights[slot_indices]   # (n_s,)
        W_n = float(w_n.sum())

        # Evaluate fitnesses for all chunk_size replicates at once.
        # pseudo_batch_by_n[n] has shape (chunk_size * n_s, n_ints).
        fitness_raw = fitness_from_table_fast(
            fitness_table, pseudo_batch_by_n[n],
            aggregator=aggregator,
            interval_alg=interval_alg,
        )                                          # (*param_shape, chunk_size * n_s)
        # Reshape: (chunk_size, n_s, n_params)
        fitness_flat = np.moveaxis(fitness_raw, -1, 0).reshape(chunk_size, n_s, -1)

        # Per-replicate weighted mean fitness: (chunk_size, n_params)
        wmc = np.einsum("s,bsp->bp", w_n, fitness_flat) / W

        # -beta × wmc  →  (chunk_size, n_beta, n_params)
        mean_ell += beta_grid[np.newaxis, :, np.newaxis] * wmc[:, np.newaxis, :]

        # -(W_n / W) × log Z'_n  →  broadcast over chunk dim
        log_z_flat = z_by_n[n].reshape(n_beta, -1)       # (n_beta, n_params)
        mean_ell -= (W_n / W) * log_z_flat[np.newaxis, :, :]

    # Max over (n_beta, n_params) per replicate.
    return mean_ell.max(axis=(1, 2)).astype(np.float32)

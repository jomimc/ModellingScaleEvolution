"""IS-reweighted scale-degree density estimation (Python backend).

Produces a per-β weighted histogram of scale-degree positions for each
(fitness, hyp, n_ints) cell by importance-sampling the uniform_simplex_constrained
proposal with the appropriate integrand.

"Scale degrees" are the cumulative step positions (prefix sums of intervals),
excluding the final position (which equals R by construction and is not an
informative interior degree).

Integrand kinds:
  H_only      — weight ∝ exp(+β · fitness(s))
  H_IS        — weight ∝ exp(+β · fitness(s) + Σ log L_IS(sᵢ))
  MH_simplex  — weight ∝ exp(+β · fitness(s) + Σ log P_M(sᵢ))
  M_only      — weight ∝ exp(Σ log P_M(sᵢ)); no β, no fitness

β handling:
  beta_mode="best"  — single β from best_params.yaml.  Output (1950,).
  beta_mode="grid"  — full LLR β grid (defaults.beta_grid()).  Output (n_β, 1950).
  M_only always returns (1950,) regardless of beta_mode.

Bins: integer-cent positions [1, 1950] inclusive, n_bins=1950.  Hardcoded.
The final cumulative position (= R) is dropped to avoid a delta spike at R;
for non-octave scales R varies across the R-pool, giving a histogram of R
rather than a model prediction.

Cache layout:
  Fitness-based:
    Cache/scale_degree_density/{fitness}__{params_str}__{hyp}__n{N}__bbest=<β:g>/
        batch_b{b:05d}_r{nrep}_s{n_scales}.npy   float32 (1950,)       [bbest]
    Cache/scale_degree_density/{fitness}__{params_str}__{hyp}__n{N}__bgrid/
        batch_b{b:05d}_r{nrep}_s{n_scales}.npy   float32 (n_β, 1950)   [bgrid]
  M_only:
    Cache/scale_degree_density_M_only/M_only__{ScaleType}__n{N}/
        batch_b{b:05d}_r{nrep}_s{n_scales}.npy   float32 (1950,)

`params_str` is formatted as `name=value,name=value` in model.params order —
same convention as step_density.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import PATH_CACHE, load_defaults, r_source_for, scale_type_names
from fitness_functions import FitnessModel
from kernels import fitness_from_table_fast
from log import stage
from precompute import build_table
from scale_sampler import sample
from normalization.z_estimator import (
    _sum_log_is_likelihood,
    _sum_log_canonical_m,
    n_ints_for_scale_types,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_STAGE_FITNESS = "scale_degree_density"
_STAGE_M_ONLY  = "scale_degree_density_M_only"
_STAGE_IS_ONLY = "scale_degree_density_IS_only"
_N_BINS        = 1950


# ---------------------------------------------------------------------------
# Cache layout helpers
# ---------------------------------------------------------------------------

def _params_str_at_index(model: FitnessModel, params_flat_index: int) -> str:
    """Format canonical params as 'name=value,...' for the cache directory key.

    Extracts values at ``params_flat_index`` from the param grid so the key
    reflects the actual canonical params rather than the first grid entry.
    """
    param_shape = tuple(model.param_shape) if model.param_shape else ()
    if param_shape:
        idx = np.unravel_index(params_flat_index, param_shape)
    else:
        idx = ()
    parts = []
    for i, (name, vals) in enumerate(model.params.items()):
        v = vals[idx[i]] if idx else vals[0]
        parts.append(f"{name}={v:g}" if isinstance(v, float) else f"{name}={v}")
    return ",".join(parts)


def _fitness_based_cell_dir(
    model: FitnessModel,
    n_ints: int,
    params_flat_index: int,
    beta_mode: str,
    best_beta: Optional[float] = None,
) -> Path:
    """Cache directory for one (fitness, hyp, n_ints, beta_mode) cell."""
    p_str = _params_str_at_index(model, params_flat_index)
    base  = PATH_CACHE / _STAGE_FITNESS
    base.mkdir(parents=True, exist_ok=True)
    if beta_mode == "best":
        if best_beta is None:
            raise ValueError("best_beta is required when beta_mode='best'")
        suffix = f"bbest={best_beta:g}"
    else:
        suffix = "bgrid"
    return base / f"{model.fitness_name}__{p_str}__{model.hypothesis_name}__n{n_ints}__{suffix}"


def _m_only_cell_dir(scale_type: str, n_ints: int) -> Path:
    """Cache directory for one M_only (scale_type, n_ints) cell."""
    base = PATH_CACHE / _STAGE_M_ONLY
    base.mkdir(parents=True, exist_ok=True)
    return base / f"M_only__{scale_type}__n{n_ints}"


def _is_only_cell_dir(scale_type: str, n_ints: int) -> Path:
    """Cache directory for one IS_only (scale_type, n_ints) cell."""
    base = PATH_CACHE / _STAGE_IS_ONLY
    base.mkdir(parents=True, exist_ok=True)
    return base / f"IS_only__{scale_type}__n{n_ints}"


def _list_batches(d: Path, nrep: int, n_scales: int) -> List[Tuple[Path, int]]:
    """Return sorted list of (path, batch_index) for matching batch files."""
    if not d.is_dir():
        return []
    pat = re.compile(rf"^batch_b(\d{{5}})_r{nrep}_s{n_scales}\.npy$")
    out = []
    for p in d.iterdir():
        m = pat.match(p.name)
        if m:
            out.append((p, int(m.group(1))))
    return sorted(out, key=lambda x: x[1])


def _next_batch_index(d: Path, nrep: int, n_scales: int) -> int:
    batches = _list_batches(d, nrep, n_scales)
    return (batches[-1][1] + 1) if batches else 0


def _batch_filename(b: int, nrep: int, n_scales: int) -> str:
    return f"batch_b{b:05d}_r{nrep}_s{n_scales}.npy"


# ---------------------------------------------------------------------------
# Core per-batch computation
# ---------------------------------------------------------------------------

def _compute_one_batch_degree(
    *,
    n_ints: int,
    nrep: int,
    n_scales: int,
    sampler_kwargs: dict,
    integrand_kind: str,
    fitness_row: Optional[np.ndarray],    # shape (imax,) or None for log_m
    beta_grid: Optional[np.ndarray],   # (n_β,) float; None for log_m
    canonical_params: Optional[dict],  # {sigma, L, I0} or None
    aggregator: str,
    interval_alg: str,
) -> np.ndarray:
    """Run one batch; return float32 degree-position histogram.

    Accumulates IS-weighted cumulative positions (prefix sums of scale
    intervals), dropping the final degree which equals R by construction.

    Returns (n_β, 1950) for fitness-based kinds, (1950,) for log_m.
    """
    is_log_m  = (integrand_kind == "log_m")
    is_log_is = (integrand_kind == "log_is")
    has_is    = (integrand_kind == "beta_fitness_plus_is")
    has_m     = (integrand_kind == "beta_fitness_plus_m")
    has_fitness  = not (is_log_m or is_log_is)

    if is_log_m or is_log_is:
        hist   = np.zeros(_N_BINS, dtype=np.float64)
        n_beta = 1
    else:
        n_beta = int(beta_grid.size)
        hist   = np.zeros((n_beta, _N_BINS), dtype=np.float64)

    fitness_table = fitness_row.reshape(1, -1) if has_fitness else None

    # n_ints-1 degree positions per scale (the final position = R is dropped).
    deg_repeat = np.repeat(np.arange(n_scales), n_ints - 1)

    for _ in range(nrep):
        scales = sample("uniform_simplex_constrained", n_ints, n_scales, **sampler_kwargs)
        # scales: (n_scales, n_ints) int32 centitone steps

        if has_is or is_log_is:
            extra_log = _sum_log_is_likelihood(
                scales, canonical_params["sigma"], canonical_params["L"]
            )  # (n_scales,)
        elif has_m or is_log_m:
            extra_log = _sum_log_canonical_m(
                scales, canonical_params["sigma"],
                canonical_params["L"], canonical_params["I0"]
            )  # (n_scales,)
        else:
            extra_log = np.zeros(n_scales, dtype=np.float64)

        if has_fitness:
            fitnesses_2d   = fitness_from_table_fast(
                fitness_table, scales,
                aggregator=aggregator, interval_alg=interval_alg,
            )
            fitnesses_flat = fitnesses_2d.reshape(-1)  # (n_scales,)

        # Cumulative degree positions, drop the final column.
        degrees  = np.cumsum(scales, axis=1)[:, :-1]    # (n_scales, n_ints-1)
        deg_flat = degrees.ravel()                        # (n_scales*(n_ints-1),)
        in_range = (deg_flat >= 1) & (deg_flat <= _N_BINS)
        bin_idx  = (deg_flat[in_range] - 1).astype(np.intp)
        src      = deg_repeat[in_range]

        if is_log_m or is_log_is:
            Mβ = extra_log.max()
            if not np.isfinite(Mβ):
                continue
            w    = np.exp(extra_log - Mβ)               # (n_scales,)
            hist += np.bincount(bin_idx, weights=w[src], minlength=_N_BINS)
        else:
            # lw[β, s] = +β·fitness(s) + extra_log(s)
            lw     = (beta_grid[:, None] * fitnesses_flat[None, :]
                      + extra_log[None, :])              # (n_β, n_scales)
            Mβ_per = lw.max(axis=1)                      # (n_β,)
            finite = np.isfinite(Mβ_per)
            if not finite.any():
                continue
            w = np.exp(lw - Mβ_per[:, None])             # (n_β, n_scales)
            for bi in range(n_beta):
                if not finite[bi]:
                    continue
                hist[bi] += np.bincount(
                    bin_idx, weights=w[bi, src], minlength=_N_BINS,
                )

    return hist.astype(np.float32)


# ---------------------------------------------------------------------------
# Public API — fitness-based
# ---------------------------------------------------------------------------

def estimate_scale_degree_density(
    model: FitnessModel,
    *,
    n_ints: int,
    params_flat_index: int = 0,
    beta_mode: str = "best",
    nrep: int | None = None,
    n_scales: int | None = None,
    n_batches: int | None = None,
    redo: bool = False,
    canonical_params: Optional[dict] = None,
    best_beta: Optional[float] = None,
    beta_grid: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Estimate IS-reweighted scale-degree density for one (model, n_ints) cell.

    Parameters
    ----------
    model : FitnessModel
        Fitness model with params pinned to canonical row (n_params_flat=1).
    n_ints : int
        Number of scale intervals.
    params_flat_index : int
        Row index into the precomputed fitness table (canonical params row).
    beta_mode : {'best', 'grid'}
        'best' — single β from best_params.yaml, output shape (1950,).
        'grid' — full LLR β grid, output shape (n_β, 1950).
    best_beta : float, optional
        Required when beta_mode='best'.  Best-fit β value from best_params.yaml.
    beta_grid : np.ndarray, optional
        Full β grid for beta_mode='grid'.  Loaded from defaults if None.

    Returns
    -------
    np.ndarray
        float32, shape (1950,) for beta_mode='best', (n_β, 1950) for 'grid'.
        Raw (unnormalised) weighted counts; normalise downstream via
        ``hist / hist.sum(axis=-1, keepdims=True)``.
    """
    from config import load_yaml
    defaults  = load_defaults()
    nrep      = nrep      or defaults.nrep
    n_scales  = n_scales  or defaults.n_scales
    n_batches = n_batches or defaults.n_batches

    if beta_mode not in ("best", "grid"):
        raise ValueError(f"beta_mode must be 'best' or 'grid', got {beta_mode!r}")
    if beta_mode == "best" and best_beta is None:
        raise ValueError("best_beta is required when beta_mode='best'")

    hyp = model.hypothesis_name or ""
    if hyp.startswith("H_IS_"):
        integrand_kind = "beta_fitness_plus_is"
    elif hyp.startswith("MH_simplex_"):
        integrand_kind = "beta_fitness_plus_m"
    else:
        integrand_kind = "beta_fitness"

    if canonical_params is None:
        y = load_yaml()
        c = ((y or {}).get("melody") or {}).get("canonical") or {}
        canonical_params = {k: float(c[k]) for k in ("sigma", "L", "I0")}

    # Build the internal beta grid.  bbest is a degenerate n_beta=1 case.
    if beta_mode == "best":
        beta_grid_internal = np.array([best_beta], dtype=np.float64)
    else:
        if beta_grid is None:
            beta_grid_internal = defaults.beta_grid().astype(np.float64)
        else:
            beta_grid_internal = np.asarray(beta_grid, dtype=np.float64)

    table = build_table(model, redo=False)
    if table is None:
        raise NotImplementedError(
            f"scale-direct fitness fn ({model.fn}) not supported; use cpp backend"
        )
    n_params_flat = int(np.prod(model.param_shape)) if model.param_shape else 1
    fitness_row      = table.reshape(n_params_flat, -1)[params_flat_index]

    cell_dir = _fitness_based_cell_dir(
        model, n_ints, params_flat_index, beta_mode, best_beta
    )
    cell_dir.mkdir(parents=True, exist_ok=True)

    existing   = _list_batches(cell_dir, nrep, n_scales)
    n_existing = len(existing)

    if n_existing >= n_batches and not redo:
        arrays = [np.load(p) for p, _ in existing[:n_batches]]
        pooled = np.stack(arrays, axis=0).sum(axis=0).astype(np.float32)
        return _squeeze_bbest(pooled, beta_mode)

    if redo:
        existing   = []
        n_existing = 0

    n_to_compute = n_batches - n_existing
    start_b      = _next_batch_index(cell_dir, nrep, n_scales)

    sampler_kwargs = dict(model.sampler_kwargs)

    for bi in range(n_to_compute):
        b = start_b + bi
        with stage(f"scale_degree_density[{cell_dir.name}] batch {b}"):
            arr = _compute_one_batch_degree(
                n_ints=n_ints, nrep=nrep, n_scales=n_scales,
                sampler_kwargs=sampler_kwargs,
                integrand_kind=integrand_kind,
                fitness_row=fitness_row,
                beta_grid=beta_grid_internal,
                canonical_params=canonical_params,
                aggregator=model.aggregator,
                interval_alg=model.interval_alg,
            )
        path = cell_dir / _batch_filename(b, nrep, n_scales)
        np.save(path, arr, allow_pickle=False)

    all_batches = _list_batches(cell_dir, nrep, n_scales)
    arrays      = [np.load(p) for p, _ in all_batches[:n_batches]]
    pooled      = np.stack(arrays, axis=0).sum(axis=0).astype(np.float32)
    return _squeeze_bbest(pooled, beta_mode)


def _squeeze_bbest(arr: np.ndarray, beta_mode: str) -> np.ndarray:
    """Collapse the leading β dimension for bbest (n_beta=1) → shape (1950,)."""
    if beta_mode == "best" and arr.ndim == 2 and arr.shape[0] == 1:
        return arr[0]
    return arr


# ---------------------------------------------------------------------------
# Public API — M_only
# ---------------------------------------------------------------------------

def estimate_scale_degree_density_M_only(
    scale_type: str,
    *,
    n_ints: int,
    nrep: int | None = None,
    n_scales: int | None = None,
    n_batches: int | None = None,
    redo: bool = False,
    canonical_params: Optional[dict] = None,
) -> np.ndarray:
    """Estimate M_only scale-degree density for one (scale_type, n_ints) cell.

    Returns float32 array of shape (1950,).
    """
    from config import load_yaml
    defaults  = load_defaults()
    nrep      = nrep      or defaults.nrep
    n_scales  = n_scales  or defaults.n_scales
    n_batches = n_batches or defaults.n_batches

    if canonical_params is None:
        y = load_yaml()
        c = ((y or {}).get("melody") or {}).get("canonical") or {}
        canonical_params = {k: float(c[k]) for k in ("sigma", "L", "I0")}

    R_source = r_source_for(scale_type)   # "fixed_1200" (octave) or "empirical", from models.yaml
    sampler_kwargs: dict = {"R_source": R_source}
    if R_source == "empirical":
        sampler_kwargs["scale_type"] = scale_type

    cell_dir = _m_only_cell_dir(scale_type, n_ints)
    cell_dir.mkdir(parents=True, exist_ok=True)

    existing   = _list_batches(cell_dir, nrep, n_scales)
    n_existing = len(existing)

    if n_existing >= n_batches and not redo:
        arrays = [np.load(p) for p, _ in existing[:n_batches]]
        return np.stack(arrays, axis=0).sum(axis=0).astype(np.float32)

    if redo:
        existing   = []
        n_existing = 0

    n_to_compute = n_batches - n_existing
    start_b      = _next_batch_index(cell_dir, nrep, n_scales)

    for bi in range(n_to_compute):
        b = start_b + bi
        with stage(f"scale_degree_density_M_only[{scale_type} n{n_ints}] batch {b}"):
            arr = _compute_one_batch_degree(
                n_ints=n_ints, nrep=nrep, n_scales=n_scales,
                sampler_kwargs=sampler_kwargs,
                integrand_kind="log_m",
                fitness_row=None, beta_grid=None,
                canonical_params=canonical_params,
                aggregator="mean",
                interval_alg="non_octave",
            )
        path = cell_dir / _batch_filename(b, nrep, n_scales)
        np.save(path, arr, allow_pickle=False)

    all_batches = _list_batches(cell_dir, nrep, n_scales)
    arrays      = [np.load(p) for p, _ in all_batches[:n_batches]]
    return np.stack(arrays, axis=0).sum(axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Public API — IS_only
# ---------------------------------------------------------------------------

def estimate_scale_degree_density_IS_only(
    scale_type: str,
    *,
    n_ints: int,
    nrep: int | None = None,
    n_scales: int | None = None,
    n_batches: int | None = None,
    redo: bool = False,
    canonical_params: Optional[dict] = None,
) -> np.ndarray:
    """Estimate IS_only scale-degree density for one (scale_type, n_ints) cell.

    IS_only weights each proposed scale by exp(Σ log L_IS(sᵢ)) — the IS
    likelihood factor alone, with no β and no fitness.

    Returns float32 array of shape (1950,).
    """
    from config import load_yaml
    defaults  = load_defaults()
    nrep      = nrep      or defaults.nrep
    n_scales  = n_scales  or defaults.n_scales
    n_batches = n_batches or defaults.n_batches

    if canonical_params is None:
        y = load_yaml()
        c = ((y or {}).get("melody") or {}).get("canonical") or {}
        canonical_params = {k: float(c[k]) for k in ("sigma", "L")}

    R_source = r_source_for(scale_type)   # "fixed_1200" (octave) or "empirical", from models.yaml
    sampler_kwargs: dict = {"R_source": R_source}
    if R_source == "empirical":
        sampler_kwargs["scale_type"] = scale_type

    cell_dir = _is_only_cell_dir(scale_type, n_ints)
    cell_dir.mkdir(parents=True, exist_ok=True)

    existing   = _list_batches(cell_dir, nrep, n_scales)
    n_existing = len(existing)

    if n_existing >= n_batches and not redo:
        arrays = [np.load(p) for p, _ in existing[:n_batches]]
        return np.stack(arrays, axis=0).sum(axis=0).astype(np.float32)

    if redo:
        existing   = []
        n_existing = 0

    n_to_compute = n_batches - n_existing
    start_b      = _next_batch_index(cell_dir, nrep, n_scales)

    for bi in range(n_to_compute):
        b = start_b + bi
        with stage(f"scale_degree_density_IS_only[{scale_type} n{n_ints}] batch {b}"):
            arr = _compute_one_batch_degree(
                n_ints=n_ints, nrep=nrep, n_scales=n_scales,
                sampler_kwargs=sampler_kwargs,
                integrand_kind="log_is",
                fitness_row=None, beta_grid=None,
                canonical_params=canonical_params,
                aggregator="mean",
                interval_alg="non_octave",
            )
        path = cell_dir / _batch_filename(b, nrep, n_scales)
        np.save(path, arr, allow_pickle=False)

    all_batches = _list_batches(cell_dir, nrep, n_scales)
    arrays      = [np.load(p) for p, _ in all_batches[:n_batches]]
    return np.stack(arrays, axis=0).sum(axis=0).astype(np.float32)


def estimate_scale_degree_density_IS_only_all_n(
    scale_type: str,
    *,
    n_ints_list: Optional[List[int]] = None,
    nrep: int | None = None,
    n_scales: int | None = None,
    n_batches: int | None = None,
    redo: bool = False,
    canonical_params: Optional[dict] = None,
) -> Dict[int, np.ndarray]:
    """Run estimate_scale_degree_density_IS_only for every n_ints in the range.

    Returns {n_ints: histogram} where each histogram is float32 (1950,).
    """
    if n_ints_list is None:
        n_ints_list = n_ints_for_scale_types(scale_type)

    results: Dict[int, np.ndarray] = {}
    for n in n_ints_list:
        results[n] = estimate_scale_degree_density_IS_only(
            scale_type, n_ints=n,
            nrep=nrep, n_scales=n_scales, n_batches=n_batches,
            redo=redo, canonical_params=canonical_params,
        )
    return results


# ---------------------------------------------------------------------------
# All-N wrappers
# ---------------------------------------------------------------------------

def estimate_scale_degree_density_all_n(
    model: FitnessModel,
    *,
    params_flat_index: int = 0,
    beta_mode: str = "best",
    best_beta: Optional[float] = None,
    n_ints_list: Optional[List[int]] = None,
    nrep: int | None = None,
    n_scales: int | None = None,
    n_batches: int | None = None,
    redo: bool = False,
    canonical_params: Optional[dict] = None,
    beta_grid: Optional[np.ndarray] = None,
) -> Dict[int, np.ndarray]:
    """Run estimate_scale_degree_density for every n_ints in the model's ScaleType range.

    Returns {n_ints: histogram}.  Each histogram is float32 (1950,) for
    beta_mode='best' or (n_β, 1950) for 'grid'.
    """
    if n_ints_list is None:
        scale_type = model.target_scale_type
        if scale_type:
            n_ints_list = n_ints_for_scale_types(scale_type)
        else:
            n_ints_list = n_ints_for_scale_types(*scale_type_names())

    results: Dict[int, np.ndarray] = {}
    for n in n_ints_list:
        results[n] = estimate_scale_degree_density(
            model, n_ints=n,
            params_flat_index=params_flat_index,
            beta_mode=beta_mode,
            best_beta=best_beta,
            nrep=nrep, n_scales=n_scales, n_batches=n_batches,
            redo=redo,
            canonical_params=canonical_params,
            beta_grid=beta_grid,
        )
    return results


def estimate_scale_degree_density_M_only_all_n(
    scale_type: str,
    *,
    n_ints_list: Optional[List[int]] = None,
    nrep: int | None = None,
    n_scales: int | None = None,
    n_batches: int | None = None,
    redo: bool = False,
    canonical_params: Optional[dict] = None,
) -> Dict[int, np.ndarray]:
    """Run estimate_scale_degree_density_M_only for every n_ints in the range.

    Returns {n_ints: histogram} where each histogram is float32 (1950,).
    """
    if n_ints_list is None:
        n_ints_list = n_ints_for_scale_types(scale_type)

    results: Dict[int, np.ndarray] = {}
    for n in n_ints_list:
        results[n] = estimate_scale_degree_density_M_only(
            scale_type, n_ints=n,
            nrep=nrep, n_scales=n_scales, n_batches=n_batches,
            redo=redo, canonical_params=canonical_params,
        )
    return results

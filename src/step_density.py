"""IS-reweighted step-size density estimation (Python backend).

Produces a per-β weighted histogram of scale step values for each
(fitness, hyp, n_ints) cell by importance-sampling the uniform_simplex_constrained
proposal with the appropriate integrand.

Integrand kinds:
  H_only      — weight ∝ exp(+β · fitness(s))
  H_IS        — weight ∝ exp(+β · fitness(s) + Σ log L_IS(sᵢ))
  MH_simplex  — weight ∝ exp(+β · fitness(s) + Σ log P_M(sᵢ))
  M_only      — weight ∝ exp(Σ log P_M(sᵢ)); no β, no fitness

The caller passes a FitnessModel with params pinned to the canonical row from
best_params.yaml (n_params_flat = 1) plus the full β grid; one batch
output covers every β at once.  Output shape is (n_β, 899) for fitness-based
kinds and (899,) for M_only.

Cache layout:
  Fitness-based:
    Cache/step_density/{fitness}__{params_str}__{hyp}__n{N}/
        batch_b{b:05d}_r{nrep}_s{n_scales}.npy   float32 (n_β, 899)
  M_only:
    Cache/step_density_M_only/M_only__{ScaleType}__n{N}/
        batch_b{b:05d}_r{nrep}_s{n_scales}.npy   float32 (899,)

`params_str` is formatted as `name=value,name=value` in the order of
`model.params.keys()` — same convention as genpop_save.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from cache import stage_dir
from config import PATH_CACHE, load_defaults, r_source_for, scale_type_names
from fitness_functions import FitnessModel
from kernels import fitness_from_table_fast
from log import info, progress, stage, warn
from precompute import build_table
from scale_sampler import sample
from normalization.z_estimator import (
    _sum_log_is_likelihood,
    _sum_log_canonical_m,
    n_ints_for_scale_types,
)


# ---------------------------------------------------------------------------
# Cache layout helpers
# ---------------------------------------------------------------------------

# Stage names must be registered in cache.py VALID_STAGES before use.
# step_density and step_density_M_only are added at the bottom of this module's
# first-import as a side-effect so callers don't need to know the list.
_STAGE_FITNESS = "step_density"
_STAGE_M_ONLY  = "step_density_M_only"
_STAGE_IS_ONLY = "step_density_IS_only"


def _params_str_at_index(model: FitnessModel, params_flat_index: int) -> str:
    """Format canonical params as 'name=value,...' for the cache directory key.

    Extracts values at ``params_flat_index`` from the param grid so the key
    reflects the actual canonical (β, params) rather than the first grid entry.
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


def parse_param_spec(spec: str) -> Dict[str, float]:
    """Parse a cache param-spec ('w=20', 'n_partials=13,rho=3') to {name: float}.

    Inverse of `_params_str_at_index` ('name={value:g}'); values are read back as
    floats so matching is robust to int/float formatting (``13`` ≡ ``13.0``).
    """
    out: Dict[str, float] = {}
    for kv in spec.split(","):
        if "=" not in kv:
            continue
        k, v = kv.split("=", 1)
        try:
            out[k] = float(v)
        except ValueError:
            out[k] = v                                   # non-numeric (unexpected)
    return out


def select_fitness_dir(dirs, fitness: str, suffix: str,
                    params: Optional[dict]) -> Optional[Path]:
    """Pick the cached cell whose param-spec matches the best-fit `params`.

    ``dirs`` are the globbed cells for one (fitness, hyp, st, n); ``suffix`` is the
    dir-name part right after the param-spec (``"__H_IS_Vocal__n7"`` for steps,
    ``"__H_IS_Theory__n7__bbest="`` for scale degrees).  Several parameter sets
    may be cached for a fitness (a swept grid, or stale data); matching ``params``
    numerically avoids the arbitrary ``glob()[0]`` pick that silently loaded the
    wrong (non-best-fit) parameter.  Falls back to the first dir (warning when
    there is a choice) if ``params`` is None or unmatched.
    """
    if not dirs:
        return None
    if params:
        target = {k: float(v) for k, v in params.items()}
        for d in dirs:
            spec = d.name.split(f"{fitness}__", 1)[-1].split(suffix, 1)[0]
            got = parse_param_spec(spec)
            if got.keys() == target.keys() and all(
                    abs(got[k] - target[k]) < 1e-6 for k in target):
                return d
        warn(f"select_fitness_dir: no cached param dir matches {params} for "
             f"{fitness}{suffix}; using {dirs[0].name}")
    elif len(dirs) > 1:
        warn(f"select_fitness_dir: {len(dirs)} param dirs for {fitness}{suffix} and no "
             f"best params; using {dirs[0].name}")
    return dirs[0]


def _fitness_based_cell_dir(model: FitnessModel, n_ints: int, params_flat_index: int = 0) -> Path:
    """Cache directory for one (fitness, hyp, n_ints) cell at the canonical params."""
    p_str = _params_str_at_index(model, params_flat_index)
    base  = PATH_CACHE / _STAGE_FITNESS
    base.mkdir(parents=True, exist_ok=True)
    return base / f"{model.fitness_name}__{p_str}__{model.hypothesis_name}__n{n_ints}"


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
    pat = re.compile(
        rf"^batch_b(\d{{5}})_r{nrep}_s{n_scales}\.npy$"
    )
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

def _compute_one_batch(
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
    """Run one batch; return float32 histogram.

    Returns (n_β, 899) for fitness-based kinds, (899,) for log_m.
    """
    is_log_m  = (integrand_kind == "log_m")
    is_log_is = (integrand_kind == "log_is")
    has_is    = (integrand_kind == "beta_fitness_plus_is")
    has_m     = (integrand_kind == "beta_fitness_plus_m")
    has_fitness  = not (is_log_m or is_log_is)

    n_bins = 899
    if is_log_m or is_log_is:
        hist = np.zeros(n_bins, dtype=np.float64)
        n_beta = 1
    else:
        n_beta = int(beta_grid.size)
        hist = np.zeros((n_beta, n_bins), dtype=np.float64)

    fitness_table = fitness_row.reshape(1, -1) if has_fitness else None

    # Pre-build a fixed (scale, step) flat index pair so per-β
    # accumulation is one np.bincount call per β.
    # scale_repeat[k] = which sampled scale step k came from.
    scale_repeat = np.repeat(np.arange(n_scales), n_ints)

    for _ in range(nrep):
        scales = sample("uniform_simplex_constrained", n_ints, n_scales, **sampler_kwargs)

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
            fitnesses_2d = fitness_from_table_fast(
                fitness_table, scales,
                aggregator=aggregator, interval_alg=interval_alg,
            )
            fitnesses_flat = fitnesses_2d.reshape(-1)  # (n_scales,)

        # Flatten (scale, step) for vectorised bin accumulation.
        step_flat = scales.ravel()                          # (n_scales*n_ints,)
        in_range  = (step_flat >= 1) & (step_flat <= 899)
        bin_idx   = (step_flat[in_range] - 1).astype(np.intp)
        src_scale = scale_repeat[in_range]

        if is_log_m or is_log_is:
            Mβ = extra_log.max()
            if not np.isfinite(Mβ):
                continue
            w = np.exp(extra_log - Mβ)                      # (n_scales,)
            hist += np.bincount(bin_idx, weights=w[src_scale], minlength=n_bins)
        else:
            # lw[β, s] = +β·fitness(s) + extra_log(s)
            lw = (beta_grid[:, None] * fitnesses_flat[None, :]
                  + extra_log[None, :])                     # (n_β, n_scales)
            Mβ_per = lw.max(axis=1)                         # (n_β,)
            finite = np.isfinite(Mβ_per)
            if not finite.any():
                continue
            w = np.exp(lw - Mβ_per[:, None])                # (n_β, n_scales)
            for bi in range(n_beta):
                if not finite[bi]:
                    continue
                hist[bi] += np.bincount(
                    bin_idx, weights=w[bi, src_scale], minlength=n_bins,
                )

    return hist.astype(np.float32)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def estimate_step_density(
    model: FitnessModel,
    *,
    n_ints: int,
    params_flat_index: int = 0,
    nrep: int | None = None,
    n_scales: int | None = None,
    n_batches: int | None = None,
    redo: bool = False,
    canonical_params: Optional[dict] = None,
    beta_grid: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Estimate IS-reweighted step density for one (model, n_ints) cell.

    ``params_flat_index`` selects which row of the precomputed fitness table to
    use (the canonical params row from best_params.yaml).  ``beta_grid`` is
    the full β grid (typically ``load_defaults().beta_grid()``); if omitted
    it is loaded from defaults.

    Returns float32 array of shape ``(n_β, 899)`` for fitness-based kinds,
    or ``(899,)`` for log_m.  Raw (unnormalised) weighted counts; normalise
    downstream as ``hist / hist.sum(axis=-1, keepdims=True)``.
    """
    from config import load_yaml
    defaults = load_defaults()
    nrep     = nrep     or defaults.nrep
    n_scales = n_scales or defaults.n_scales
    n_batches = n_batches or defaults.n_batches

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

    if beta_grid is None:
        beta_grid = defaults.beta_grid().astype(np.float64)
    else:
        beta_grid = np.asarray(beta_grid, dtype=np.float64)

    fitness_row = None
    if integrand_kind != "log_m":
        table = build_table(model, redo=False)
        if table is None:
            raise NotImplementedError(
                f"scale-direct fitness fn ({model.fn}) not supported; use cpp backend"
            )
        n_params_flat = int(np.prod(model.param_shape)) if model.param_shape else 1
        flat = table.reshape(n_params_flat, -1)
        fitness_row = flat[params_flat_index]

    cell_dir = _fitness_based_cell_dir(model, n_ints, params_flat_index)
    cell_dir.mkdir(parents=True, exist_ok=True)

    existing = _list_batches(cell_dir, nrep, n_scales)
    n_existing = len(existing)

    if n_existing >= n_batches and not redo:
        arrays = [np.load(p) for p, _ in existing[:n_batches]]
        pooled = np.stack(arrays, axis=0).sum(axis=0)
        return pooled.astype(np.float32)

    if redo:
        existing = []
        n_existing = 0

    n_to_compute = n_batches - n_existing
    start_b      = _next_batch_index(cell_dir, nrep, n_scales)

    sampler_kwargs = dict(model.sampler_kwargs)

    for bi in range(n_to_compute):
        b = start_b + bi
        with stage(f"step_density[{cell_dir.name}] batch {b}"):
            arr = _compute_one_batch(
                n_ints=n_ints, nrep=nrep, n_scales=n_scales,
                sampler_kwargs=sampler_kwargs,
                integrand_kind=integrand_kind,
                fitness_row=fitness_row,
                beta_grid=beta_grid,
                canonical_params=canonical_params,
                aggregator=model.aggregator,
                interval_alg=model.interval_alg,
            )
        path = cell_dir / _batch_filename(b, nrep, n_scales)
        np.save(path, arr, allow_pickle=False)

    all_batches = _list_batches(cell_dir, nrep, n_scales)
    arrays = [np.load(p) for p, _ in all_batches[:n_batches]]
    return np.stack(arrays, axis=0).sum(axis=0).astype(np.float32)


def estimate_step_density_M_only(
    scale_type: str,
    *,
    n_ints: int,
    nrep: int | None = None,
    n_scales: int | None = None,
    n_batches: int | None = None,
    redo: bool = False,
    canonical_params: Optional[dict] = None,
) -> np.ndarray:
    """Estimate M_only step density for one (scale_type, n_ints) cell.

    Returns float32 array of shape (899,).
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

    existing  = _list_batches(cell_dir, nrep, n_scales)
    n_existing = len(existing)

    if n_existing >= n_batches and not redo:
        arrays = [np.load(p) for p, _ in existing[:n_batches]]
        return np.stack(arrays, axis=0).sum(axis=0).astype(np.float32)

    if redo:
        existing  = []
        n_existing = 0

    n_to_compute = n_batches - n_existing
    start_b      = _next_batch_index(cell_dir, nrep, n_scales)

    for bi in range(n_to_compute):
        b = start_b + bi
        with stage(f"step_density_M_only[{scale_type} n{n_ints}] batch {b}"):
            arr = _compute_one_batch(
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
    arrays = [np.load(p) for p, _ in all_batches[:n_batches]]
    return np.stack(arrays, axis=0).sum(axis=0).astype(np.float32)


def estimate_step_density_IS_only(
    scale_type: str,
    *,
    n_ints: int,
    nrep: int | None = None,
    n_scales: int | None = None,
    n_batches: int | None = None,
    redo: bool = False,
    canonical_params: Optional[dict] = None,
) -> np.ndarray:
    """Estimate IS_only step density for one (scale_type, n_ints) cell.

    IS_only weights each proposed scale by exp(Σ log L_IS(sᵢ)) — the IS
    likelihood factor alone, with no β and no fitness.  This is the IS-factor
    component of the M_only ≈ IS_only × MC_only decomposition.

    Returns float32 array of shape (899,).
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

    existing  = _list_batches(cell_dir, nrep, n_scales)
    n_existing = len(existing)

    if n_existing >= n_batches and not redo:
        arrays = [np.load(p) for p, _ in existing[:n_batches]]
        return np.stack(arrays, axis=0).sum(axis=0).astype(np.float32)

    if redo:
        existing  = []
        n_existing = 0

    n_to_compute = n_batches - n_existing
    start_b      = _next_batch_index(cell_dir, nrep, n_scales)

    for bi in range(n_to_compute):
        b = start_b + bi
        with stage(f"step_density_IS_only[{scale_type} n{n_ints}] batch {b}"):
            arr = _compute_one_batch(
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
    arrays = [np.load(p) for p, _ in all_batches[:n_batches]]
    return np.stack(arrays, axis=0).sum(axis=0).astype(np.float32)


def estimate_step_density_IS_only_all_n(
    scale_type: str,
    *,
    n_ints_list: Optional[List[int]] = None,
    nrep: int | None = None,
    n_scales: int | None = None,
    n_batches: int | None = None,
    redo: bool = False,
    canonical_params: Optional[dict] = None,
) -> Dict[int, np.ndarray]:
    """Run estimate_step_density_IS_only for every n_ints in the ScaleType range.

    Returns ``{n_ints: histogram}`` where each histogram is float32 (899,).
    """
    if n_ints_list is None:
        n_ints_list = n_ints_for_scale_types(scale_type)

    results: Dict[int, np.ndarray] = {}
    for n in n_ints_list:
        results[n] = estimate_step_density_IS_only(
            scale_type, n_ints=n,
            nrep=nrep, n_scales=n_scales, n_batches=n_batches,
            redo=redo, canonical_params=canonical_params,
        )
    return results


def estimate_step_density_all_n(
    model: FitnessModel,
    *,
    params_flat_index: int = 0,
    n_ints_list: Optional[List[int]] = None,
    nrep: int | None = None,
    n_scales: int | None = None,
    n_batches: int | None = None,
    redo: bool = False,
    canonical_params: Optional[dict] = None,
    beta_grid: Optional[np.ndarray] = None,
) -> Dict[int, np.ndarray]:
    """Run estimate_step_density for every n_ints in the model's ScaleType range.

    Returns ``{n_ints: histogram}`` where each histogram is float32 (n_β, 899).
    """
    if n_ints_list is None:
        scale_type = model.target_scale_type
        if scale_type:
            n_ints_list = n_ints_for_scale_types(scale_type)
        else:
            n_ints_list = n_ints_for_scale_types(*scale_type_names())

    results: Dict[int, np.ndarray] = {}
    for n in n_ints_list:
        results[n] = estimate_step_density(
            model, n_ints=n,
            params_flat_index=params_flat_index,
            nrep=nrep, n_scales=n_scales, n_batches=n_batches,
            redo=redo,
            canonical_params=canonical_params, beta_grid=beta_grid,
        )
    return results


def estimate_step_density_M_only_all_n(
    scale_type: str,
    *,
    n_ints_list: Optional[List[int]] = None,
    nrep: int | None = None,
    n_scales: int | None = None,
    n_batches: int | None = None,
    redo: bool = False,
    canonical_params: Optional[dict] = None,
) -> Dict[int, np.ndarray]:
    """Run estimate_step_density_M_only for every n_ints in the ScaleType range.

    Returns ``{n_ints: histogram}`` where each histogram is float32 (899,).
    """
    if n_ints_list is None:
        n_ints_list = n_ints_for_scale_types(scale_type)

    results: Dict[int, np.ndarray] = {}
    for n in n_ints_list:
        results[n] = estimate_step_density_M_only(
            scale_type, n_ints=n,
            nrep=nrep, n_scales=n_scales, n_batches=n_batches,
            redo=redo, canonical_params=canonical_params,
        )
    return results

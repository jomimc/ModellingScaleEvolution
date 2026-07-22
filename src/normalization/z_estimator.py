"""Shared Monte Carlo core for log Z' estimation.

The generic estimator `estimate_Z_via_MC` is the engine behind every
per-model wrapper in this package. It is sampler-agnostic: the wrapper
specifies which sampler to draw scales from (and any kwargs that
sampler needs), and the core handles batching, deterministic
SeedSequence-derived seeding, multiprocessing chunking, SE
diagnostics, and append-only cache I/O.

Architecture
------------
Per-model wrappers (`z_mh.py`, `z_h_only.py`, and later `z_h_is.py` /
`z_m_only.py`) make the model-specific choices explicit:

- which sampler (and sampler_kwargs) to use,
- the n_ints range derived from the empirical data for that model's
  ScaleType filter,
- whatever model-specific assertions make sense (e.g. MH requires
  ``model.sampler in {pE_step, pE_step_octave}``).

All four model wrappers call `estimate_Z_via_MC` here.

Cache layout
------------
Append-only, per-cell::

    Cache/Z/<model_name>__n<n_ints>/
        batch_b00000_r1000_s1000.npy
        batch_b00001_r1000_s1000.npy
        ...

Re-running with a different ``(nrep, n_scales)`` adds new batches
alongside the old; everything in the directory is pooled with sample-
count weighting on read::

    Z'_pooled  = Σ_b (N_b · Z'_b) / Σ_b N_b
    log Z'_pool = logsumexp(log N_b + log Z'_b) − log(Σ_b N_b)

Seeds are derived from ``(nrep, n_scales, b, r)`` via numpy
``SeedSequence`` so two runs with different configurations never
share a seed.
"""
from __future__ import annotations

import re
from multiprocessing import Pool
from pathlib import Path
from typing import List, Tuple

import numpy as np

from cache import stage_dir
from config import load_defaults
from fitness_functions import FitnessModel
from kernels import fitness_from_table_fast, lse_beta_fitness
from log import info, progress, stage, warn
from precompute import build_table
from scale_sampler import sample
from scales import load_all_scales
from scoring import fitness_from_scale_fn, fitness_from_table


# ---------------------------------------------------------------------------
# Numerical primitives
# ---------------------------------------------------------------------------

def _logmeanexp(x: np.ndarray, axis: int) -> np.ndarray:
    """``log(mean(exp(x), axis))`` computed in a numerically stable way."""
    m = np.max(x, axis=axis, keepdims=True)
    m = np.where(np.isneginf(m), 0.0, m)
    return np.log(np.mean(np.exp(x - m), axis=axis)) + np.squeeze(m, axis=axis)


def _logsumexp(x: np.ndarray, axis: int) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    m = np.where(np.isneginf(m), 0.0, m)
    return np.log(np.sum(np.exp(x - m), axis=axis)) + np.squeeze(m, axis=axis)


def _pool_logZ(
    log_Z_b: np.ndarray, N_b: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pool per-batch log Z' values with sample-count weights N_b.

    Mean: ``log Z_pool = logsumexp(log N_b + log Z_b) − log(Σ N_b)``.
    Exact (in Z space) under the unbiasedness of each batch.

    SE: weighted standard error of {log Z_b} treating N_b as sample
    weights, with effective K = (Σ N_b)² / Σ N_b². Reduces to the
    usual std/√K when all batches share (nrep, n_scales). Strictly
    approximate in the mixed case because log is non-linear, but it
    coincides with the rigorous answer to leading order when the
    per-batch log Z' values agree to better than ~1, which is the
    regime we care about.

    log_Z_b shape: ``(K, *cell_shape)``; N_b shape: ``(K,)``.
    Returns ``(log_Z_pool, log_Z_se)`` each of shape ``(*cell_shape)``.
    """
    K = log_Z_b.shape[0]
    cell_shape = log_Z_b.shape[1:]
    if K == 0:
        raise ValueError("no batches to pool")

    log_N = np.log(N_b.astype(float))                          # (K,)
    extra = (1,) * len(cell_shape)
    log_N_b = log_N.reshape((K,) + extra)
    u = log_N_b + log_Z_b
    log_Z_pool = _logsumexp(u, axis=0) - float(_logsumexp(log_N, axis=0))

    if K < 2:
        return log_Z_pool, np.full(cell_shape, np.nan)

    w = N_b.astype(float) / N_b.sum()                          # (K,)
    w_b = w.reshape((K,) + extra)
    wm = (w_b * log_Z_b).sum(axis=0)                           # (*cell)
    dev = log_Z_b - wm
    wv = (w_b * dev * dev).sum(axis=0)
    K_eff = (N_b.sum() ** 2) / (N_b ** 2).sum()
    if K_eff <= 1:
        return log_Z_pool, np.full(cell_shape, np.nan)
    # Bessel-corrected weighted SE of the (weighted) mean.
    log_Z_se = np.sqrt(wv / (K_eff - 1))
    return log_Z_pool, log_Z_se


# ---------------------------------------------------------------------------
# Worker plumbing
# ---------------------------------------------------------------------------

# Worker-global state populated by `_worker_init` so the table doesn't
# get pickled into every chunk's input tuple (~200 KB × #chunks adds
# up).
_W_TABLE: np.ndarray | None = None
_W_BETA: np.ndarray | None = None


def _worker_init(table, beta_grid):
    global _W_TABLE, _W_BETA
    _W_TABLE = table
    _W_BETA = beta_grid


def _eval_fitness(scales, model_meta, table, model_name):
    """Evaluate fitness(S, params) per scale. Returns ``(*param_shape, n_scales)``.

    Shared by all integrand kinds that have a fitness component (everything
    except pure M_only-style log-likelihood integrals). Interval-table
    kernels use `fitness_from_table_fast` against the precomputed table;
    scale-direct kernels look up the FitnessModel by name and evaluate
    via `fitness_from_scale_fn`.
    """
    if table is not None:
        return fitness_from_table_fast(
            table, scales,
            aggregator=model_meta["aggregator"],
            interval_alg=model_meta["interval_alg"],
        )
    # Scale-direct (e.g. complexity fitnesses): need the kernel callable
    # from the registered FitnessModel.
    from config import load_models
    [m] = [m for m in load_models(include_disabled=True) if m.name == model_name]
    return fitness_from_scale_fn(m, scales, interval_alg=model_meta["interval_alg"])


def _sum_log_is_likelihood(scales, sigma, L):
    """``Σ_i log L_IS(S_i; sigma, L)`` per scale.

    Used by H_IS to add a fixed-parameter IS likelihood factor to the
    per-scale integrand. Imports `canonical_melody.is_likelihood` locally
    to avoid pulling matplotlib at module load time (canonical_melody
    imports it for the plotting helpers).

    Returns shape ``(n_scales,)``.
    """
    from canonical_melody import is_likelihood
    L_per_step = is_likelihood(scales, sigma, L)
    with np.errstate(divide="ignore"):
        return np.log(L_per_step).sum(axis=1)


def _sum_log_canonical_m(scales, sigma, L, I0):
    """``Σ_i log P_M(S_i; sigma, L, I0)`` per scale.

    Used by MH_simplex: same structure as ``_sum_log_is_likelihood`` but
    uses the full canonical Melody PMF (IS·MC product, sum-normalised on
    the 1..899 integer-cent grid) rather than the IS factor alone.

    The PMF lookup table is built once on the first call and cached in a
    module-level dict keyed by (sigma, L, I0); repeated calls with the
    same params (the common case — params are fixed per hypothesis) pay
    no rebuild fitness.

    Returns shape ``(n_scales,)``.
    """
    key = (float(sigma), float(L), float(I0))
    if key not in _M_PMF_CACHE:
        from canonical_melody import canonical_pmf
        X = np.arange(1, 900, dtype=float)
        pmf = canonical_pmf(X, sigma, L, I0)
        # Store (X_grid, log_pmf) for np.interp lookup.
        with np.errstate(divide="ignore"):
            log_pmf = np.log(pmf)
        _M_PMF_CACHE[key] = (X, log_pmf)
    X_grid, log_pmf_grid = _M_PMF_CACHE[key]
    # Evaluate log P_M at each step via interpolation; out-of-grid steps
    # get -inf (matching np.interp left=log(0)).
    S_float = scales.astype(np.float64)
    log_p_per_step = np.interp(
        S_float, X_grid, log_pmf_grid,
        left=-np.inf, right=-np.inf,
    )
    return log_p_per_step.sum(axis=1)


# Cache: (sigma, L, I0) → (X_grid, log_pmf) arrays.
# Module-level so it persists across calls within a worker process.
_M_PMF_CACHE: dict = {}


def _one_rep_logz(
    seed: int, sampler_name: str, n_ints: int, n_scales: int,
    model_name: str, table: np.ndarray | None,
    model_meta: dict, beta_grid: np.ndarray,
) -> np.ndarray:
    """One Monte-Carlo rep: returns the per-rep ``log <integrand>_S``.

    Output shape depends on ``model_meta["integrand_kind"]``:

    - ``"beta_fitness"`` (default; MH, H_only): integrand is
      ``exp(+β · fitness(S))``, result is ``(n_β, *param_shape)``.
    - ``"beta_fitness_plus_is"`` (H_IS): integrand is
      ``exp(+β · fitness(S) + Σ_i log L_IS(S_i; sigma, L))``. IS params
      come from ``model_meta["is_params"]``. Result shape matches
      beta_fitness.
    """
    sampler_kwargs = model_meta.get("sampler_kwargs", {})
    scales = sample(sampler_name, n_ints, n_scales, seed=seed, **sampler_kwargs)
    kind = model_meta.get("integrand_kind", "beta_fitness")

    if kind == "beta_fitness":
        fitness = _eval_fitness(scales, model_meta, table, model_name)
        flat_fitness = np.ascontiguousarray(
            fitness.reshape(-1, fitness.shape[-1]), dtype=np.float64,
        )
        log_z = lse_beta_fitness(beta_grid, flat_fitness)
        return log_z.reshape(len(beta_grid), *fitness.shape[:-1])

    if kind == "beta_fitness_plus_is":
        is_params = model_meta["is_params"]
        fitness = _eval_fitness(scales, model_meta, table, model_name)
        flat_fitness = np.ascontiguousarray(
            fitness.reshape(-1, fitness.shape[-1]), dtype=np.float64,
        )
        # Per-scale IS factor: Σ_i log L_IS(S_i; sigma, L).
        # Doesn't depend on β or fitness params, so compute once per scale.
        is_log = _sum_log_is_likelihood(
            scales, sigma=is_params["sigma"], L=is_params["L"],
        ).astype(np.float64)                                       # (n_scales,)
        # Per (β, p, s) integrand = +β · fitness[p, s] + is_log[s].
        # logmeanexp over scales for each (β, p):
        #     logsumexp_s(-β·fitness[p,s] + is_log[s]) - log(n_scales)
        # Loop over β to avoid materialising a (n_β, prod_p, n_s) array.
        n_s = flat_fitness.shape[1]
        log_n = float(np.log(n_s))
        out = np.empty((len(beta_grid), flat_fitness.shape[0]), dtype=np.float64)
        for i, beta in enumerate(beta_grid):
            energies = float(beta) * flat_fitness + is_log[None, :]   # (prod_p, n_s)
            out[i] = _logsumexp(energies, axis=-1) - log_n
        return out.reshape(len(beta_grid), *fitness.shape[:-1])

    if kind == "beta_fitness_plus_m":
        # MH_simplex integrand: +β·fitness(S) + Σ_i log P_M(S_i; sigma, L, I0).
        # P_M is the full canonical Melody PMF (IS·MC, sum-normalised).
        # Structure is identical to beta_fitness_plus_is; the per-scale
        # additive term uses the full PMF instead of the IS factor alone.
        m_params = model_meta["m_params"]
        fitness = _eval_fitness(scales, model_meta, table, model_name)
        flat_fitness = np.ascontiguousarray(
            fitness.reshape(-1, fitness.shape[-1]), dtype=np.float64,
        )
        m_log = _sum_log_canonical_m(
            scales,
            sigma=m_params["sigma"], L=m_params["L"], I0=m_params["I0"],
        ).astype(np.float64)                                       # (n_scales,)
        n_s = flat_fitness.shape[1]
        log_n = float(np.log(n_s))
        out = np.empty((len(beta_grid), flat_fitness.shape[0]), dtype=np.float64)
        for i, beta in enumerate(beta_grid):
            energies = float(beta) * flat_fitness + m_log[None, :]   # (prod_p, n_s)
            out[i] = _logsumexp(energies, axis=-1) - log_n
        return out.reshape(len(beta_grid), *fitness.shape[:-1])

    raise ValueError(
        f"unknown integrand_kind {kind!r}; expected one of "
        f"'beta_fitness', 'beta_fitness_plus_is', 'beta_fitness_plus_m'"
    )


def _chunk_worker(args):
    """Worker entry point: process a chunk of reps from one batch.

    Returns ``(batch_idx, chunk_size, chunk_logmeanexp)`` where the
    per-chunk logmeanexp is over the chunk's reps. The main process
    combines chunk results per batch via a (weighted, if needed)
    logmeanexp to get the per-batch log Z' value.

    Uses worker-global ``_W_TABLE`` and ``_W_BETA`` (set by
    ``_worker_init``) so those don't need to ride along in every
    chunk's input tuple.
    """
    (batch_idx, seeds, sampler_name, n_ints, n_scales,
     model_name, model_meta) = args
    table = _W_TABLE
    beta_grid = _W_BETA
    log_zs = [
        _one_rep_logz(s, sampler_name, n_ints, n_scales,
                      model_name, table, model_meta, beta_grid)
        for s in seeds
    ]
    chunk = np.stack(log_zs, axis=0)
    chunk_lme = _logmeanexp(chunk, axis=0)
    return batch_idx, len(seeds), chunk_lme


def _derive_seed(nrep: int, n_scales: int, b: int, r: int) -> int:
    """Deterministic 32-bit seed unique per ``(nrep, n_scales, b, r)`` tuple.

    Keyed on the run configuration, NOT on cell identifiers. Two
    different cells (different models / n_ints) with the same
    ``(nrep, n_scales, b, r)`` share the same seed — that's intentional
    and fine because the cell-specific bits (sampler choice, params)
    enter through the kernel and not the RNG state.
    """
    ss = np.random.SeedSequence([int(nrep), int(n_scales), int(b), int(r)])
    return int(ss.generate_state(1)[0])


# ---------------------------------------------------------------------------
# Standard-error diagnostics
# ---------------------------------------------------------------------------

# Max per-cell SE/|mean| above which the public estimator warns.
_REL_SE_WARN = 0.01
# |log Z'| below this: ratio is degenerate (β → 0 implies log Z' → 0
# exactly, so SE/|log Z'| blows up trivially).
_MEAN_FLOOR = 1.0


def _rel_se_stats(log_z_mean: np.ndarray, log_z_se: np.ndarray):
    """Return ``(max_abs_se, median_rel, max_rel)`` ignoring degenerate cells."""
    if not np.isfinite(log_z_se).any():
        return float("nan"), float("nan"), float("nan")
    max_abs = float(np.nanmax(log_z_se))
    mask = np.abs(log_z_mean) >= _MEAN_FLOOR
    if not mask.any():
        return max_abs, float("nan"), float("nan")
    rel = np.abs(log_z_se[mask]) / np.abs(log_z_mean[mask])
    return max_abs, float(np.nanmedian(rel)), float(np.nanmax(rel))


def _format_summary(label: str, K: int, N_total: int,
                    log_z_mean, log_z_se) -> str:
    if log_z_se is None or not np.isfinite(log_z_se).any():
        return (
            f"{label}: pooled {K} batch(es), {N_total:,} samples total. "
            f"Standard error not available (need at least 2 batches)."
        )
    max_abs, med_rel, max_rel = _rel_se_stats(log_z_mean, log_z_se)
    return (
        f"{label}: pooled {K} batch(es), {N_total:,} samples total. "
        f"Across the (β, params) grid, the worst absolute standard error "
        f"in log Z is {max_abs:.3g}; relative error (SE / |log Z|) has "
        f"median {med_rel:.3g} and max {max_rel:.3g}."
    )


def _suggest_more_samples(
    nrep: int, n_scales: int, max_rel: float,
) -> str:
    """Suggest how to scale nrep × n_scales to reach target SE.

    SE ~ 1/√N_total. To shrink ``max |SE/mean|`` from ``max_rel`` to
    ``_REL_SE_WARN`` requires multiplying N_total by
    ``(max_rel / target)²``. Express as a scale factor on
    nrep × n_scales (user can split however they like).
    """
    f = (max_rel / _REL_SE_WARN) ** 2
    target_product = int(np.ceil(nrep * n_scales * f))
    # Equal split between nrep and n_scales: each scaled by sqrt(f).
    eq = int(np.ceil(np.sqrt(target_product)))
    return (
        f"To reach the target, the total sample count (nrep × n_scales) "
        f"needs to grow by roughly {f:.1f}× (currently {nrep} × {n_scales} "
        f"= {nrep * n_scales:,}); for instance, raising both to {eq} "
        f"would do it."
    )


# ---------------------------------------------------------------------------
# Cache I/O
# ---------------------------------------------------------------------------

def _z_cache_dir(model_name: str, n_ints: int) -> Path:
    """Cache directory for one (model, n_ints) cell."""
    return stage_dir("Z") / f"{model_name}__n{n_ints}"


_BATCH_RE = re.compile(r"^batch_b(\d+)_r(\d+)_s(\d+)\.npy$")


def _batch_filename(b: int, nrep: int, n_scales: int) -> str:
    return f"batch_b{b:05d}_r{nrep}_s{n_scales}.npy"


def _list_batches(d: Path) -> List[Tuple[Path, int, int, int]]:
    """List ``(path, b, nrep, n_scales)`` tuples found in ``d``."""
    if not d.exists():
        return []
    out = []
    for p in sorted(d.iterdir()):
        m = _BATCH_RE.match(p.name)
        if not m:
            continue
        b, nrep, ns = (int(g) for g in m.groups())
        out.append((p, b, nrep, ns))
    return out


# ---------------------------------------------------------------------------
# Per-ScaleType n_ints range helper (used by per-model wrappers)
# ---------------------------------------------------------------------------

def n_ints_for_scale_types(*scale_types: str) -> List[int]:
    """Distinct ``n_ints`` values present in the empirical data.

    Pass one or more ScaleType filters; returns the sorted union of
    ``n_ints`` values for which at least one empirical scale exists.
    Per-model wrappers use this to derive the relevant n_ints range
    for that model's reference measure — e.g. MH_octave only needs
    n_ints in {4..9} (Theory), H_only_Vocal only the values that
    actually appear in Vocal scales.

    The "derive from data" rule is the single source of truth for
    per-hypothesis n_ints ranges; yaml does not encode them.
    """
    df = load_all_scales()
    df = df[df["ScaleType"].isin(scale_types)]
    return sorted(int(n) for n in df["n_ints"].unique() if n > 0)


# ---------------------------------------------------------------------------
# Generic per-cell estimator (the engine the per-model wrappers call)
# ---------------------------------------------------------------------------

def estimate_Z_via_MC(
    model: FitnessModel,
    *,
    sampler_name: str,
    sampler_kwargs: dict,
    n_ints: int,
    nrep: int | None = None,
    n_scales: int | None = None,
    n_batches: int | None = None,
    redo: bool = False,
    jobs: int = 1,
    return_se: bool = False,
    integrand_kind: str = "beta_fitness",
    integrand_kwargs: dict | None = None,
    load_only: bool = False,
) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
    """Estimate ``log Z'(β, params)`` for one ``(model, sampler, n_ints)`` cell.

    Ensures at least ``n_batches`` batches at the *current*
    ``(nrep, n_scales)`` exist on disk. All batches in the cache
    directory — including ones from past runs at different
    ``(nrep, n_scales)`` — are pooled into the returned mean/SE using
    sample-count (``N_b = nrep_b · n_scales_b``) weighting.

    Parameters
    ----------
    model : FitnessModel
        Provides the fitness-function spec (kernel table, params,
        aggregator, interval_alg). The cache directory is keyed on
        ``(model.name, n_ints)`` only — within a single yaml config
        that pair already identifies the cell uniquely.
    sampler_name : str
        Name of the scale sampler registered in ``scale_sampler.SAMPLERS``.
        The wrapper picks this — e.g. ``"pE_step_octave"`` for MH octave,
        ``"uniform_simplex_constrained"`` for H_only / H_IS / M_only.
    sampler_kwargs : dict
        Extra keyword arguments forwarded to the sampler. Wrappers
        typically pass ``dict(model.sampler_kwargs)`` so anything the
        yaml encoded (``R_source``, ``scale_type``, ``nmax``) reaches
        the sampler.
    n_ints, nrep, n_scales, n_batches : ints
        MC sizing. Defaults come from ``models.yaml``'s ``defaults:``
        block via ``load_defaults()``.
    redo : bool
        If True, re-compute and overwrite batches 0..K_target instead
        of appending. Older batches at the same indices are replaced
        in-place; batches at different ``(nrep, n_scales)`` are left
        alone (cache is never deleted up-front — see
        memory:never_clear_cache_unprompted).
    jobs : int
        Multiprocessing pool size. ``jobs=1`` runs in-process.
    return_se : bool
        If True, return ``(log_Z_mean, log_Z_se)`` instead of just the
        mean.
    integrand_kind : str, default ``"beta_fitness"``
        Which per-sample integrand the MC core evaluates inside
        ``exp(...)`` before averaging over scales. The MC core
        estimates ``log <exp(integrand)>_S`` per rep. Built-in kinds:

        - ``"beta_fitness"`` (MH, H_only): integrand =
          ``+β · fitness(S)``. Result shape ``(n_β, *param_shape)``.
        - ``"beta_fitness_plus_is"`` (H_IS): integrand =
          ``+β · fitness(S) + Σ_i log L_IS(S_i; sigma, L)``. Requires
          ``integrand_kwargs={"is_params": {"sigma": ..., "L": ...}}``.

        New kinds get a branch in ``_one_rep_logz`` and a docstring
        entry above.
    integrand_kwargs : dict, optional
        Extra parameters needed by the chosen ``integrand_kind``
        (e.g. IS params for ``beta_fitness_plus_is``). Merged into
        ``model_meta`` so each worker has them available; keys must
        not collide with reserved model_meta keys
        (``aggregator``, ``interval_alg``, ``sampler_kwargs``,
        ``integrand_kind``).

    Returns
    -------
    log_Z_mean (and optionally log_Z_se), both of shape
    ``(n_β, *model.param_shape)``.
    """
    defaults = load_defaults()
    beta_grid = defaults.beta_grid()

    if load_only:
        # Pool-only mode: skip everything fitness / sampler / MC related;
        # just read existing batches and return the pooled mean (+SE).
        # Used by per_scale_evidence and any other consumer that
        # needs cached Z without ever triggering computation.
        d = _z_cache_dir(model.name, n_ints)
        all_batches = _list_batches(d)
        if not all_batches:
            raise FileNotFoundError(
                f"load_only=True but no Z batches found at {d}. "
                f"Run normalization for {model.name}, n_ints={n_ints} first."
            )
        arrs, Ns = [], []
        for path, _b, r, s in all_batches:
            arrs.append(np.load(path))
            Ns.append(r * s)
        arr = np.stack(arrs, axis=0).astype(np.float64)
        N_b = np.asarray(Ns, dtype=np.int64)
        log_z_mean, log_z_se = _pool_logZ(arr, N_b)
        return (log_z_mean, log_z_se) if return_se else log_z_mean

    nrep = max(1, int(nrep if nrep is not None else defaults.nrep))
    n_scales = max(1, int(n_scales if n_scales is not None else defaults.n_scales))
    K_target = max(1, int(n_batches if n_batches is not None else defaults.n_batches))

    table = build_table(model, redo=False, jobs=jobs)
    if table is not None:
        table = table.astype(float)

    model_meta = {
        "aggregator": model.aggregator if model.aggregator != "identity" else "mean",
        "interval_alg": model.interval_alg,
        "sampler_kwargs": dict(sampler_kwargs),
        "integrand_kind": integrand_kind,
    }
    # Energy-kind-specific extras (e.g. {"is_params": {"sigma": ..., "L": ...}}
    # for H_IS) are merged in so the worker has everything it needs.
    if integrand_kwargs:
        for k, v in integrand_kwargs.items():
            if k in model_meta:
                raise ValueError(
                    f"integrand_kwargs key {k!r} collides with reserved model_meta key"
                )
            model_meta[k] = v

    d = _z_cache_dir(model.name, n_ints)
    d.mkdir(parents=True, exist_ok=True)

    # Find existing batches for the *current* (nrep, n_scales); decide
    # what indices to compute. With `redo=True` we overwrite indices
    # 0..K_target in place; any older batches at other indices or
    # other (nrep, n_scales) configs are preserved (the cache is
    # never deleted — see memory:never_clear_cache_unprompted).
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

    fresh_paths: List[Path] = []
    with stage(f"normalize[{model.name},n={n_ints}]"):
        info(
            f"estimating Z for {model.name}, n_ints={n_ints} by Monte Carlo: "
            f"target {K_target} independent batches, each averaging "
            f"exp(+β·fitness) over {nrep} reps × {n_scales} scales "
            f"(= {nrep * n_scales:,} samples per batch). "
            f"Sampling scales from '{sampler_name}', running on {jobs} worker process(es)."
        )
        info(
            f"on disk already: {existing_curr_K} batches at the current "
            f"(nrep={nrep}, n_scales={n_scales}) settings, "
            f"{len(existing_all)} batches in total across all settings."
        )

        if to_compute:
            info(
                f"need to compute {len(to_compute)} more batches "
                f"(numbered {to_compute[0]} through {to_compute[-1]})."
            )
            fresh_paths = _compute_batches(
                d, to_compute, model, sampler_name, n_ints, nrep, n_scales,
                table, model_meta, beta_grid, jobs,
                cache_dtype=defaults.cache_dtype,
            )

    # Reload everything on disk, pool, report.
    all_batches = _list_batches(d)
    if not all_batches:
        raise RuntimeError(f"no batches in {d}")

    arrs = []
    Ns = []
    for path, _b, r, s in all_batches:
        arrs.append(np.load(path))
        Ns.append(r * s)
    arr = np.stack(arrs, axis=0).astype(np.float64)
    N_b = np.asarray(Ns, dtype=np.int64)
    N_total = int(N_b.sum())
    log_z_mean, log_z_se = _pool_logZ(arr, N_b)

    # Current run = batches freshly computed this invocation. Report
    # its own pooled mean/SE separately for clarity in the log output.
    if fresh_paths:
        fresh_arrs = []
        fresh_Ns = []
        for p in fresh_paths:
            m = _BATCH_RE.match(p.name)
            if not m:
                continue
            _b, r, s = (int(g) for g in m.groups())
            fresh_arrs.append(np.load(p))
            fresh_Ns.append(r * s)
        fresh_arr = np.stack(fresh_arrs, axis=0).astype(np.float64)
        fresh_N = np.asarray(fresh_Ns, dtype=np.int64)
        cur_mean, cur_se = _pool_logZ(fresh_arr, fresh_N)
        info(_format_summary(
            f"Z estimate for {model.name}, n_ints={n_ints} (this run only)",
            len(fresh_paths), int(fresh_N.sum()), cur_mean, cur_se,
        ))

    info(_format_summary(
        f"Z estimate for {model.name}, n_ints={n_ints} "
        f"(pooling every batch on disk)",
        len(all_batches), N_total, log_z_mean, log_z_se,
    ))

    _, _, max_rel = _rel_se_stats(log_z_mean, log_z_se)
    if np.isfinite(max_rel) and max_rel > _REL_SE_WARN:
        hint = _suggest_more_samples(nrep, n_scales, max_rel)
        warn(
            f"Z estimate for {model.name}, n_ints={n_ints} has not "
            f"converged: the largest relative error (SE / |log Z|) across "
            f"the (β, params) grid is {max_rel:.2g}, which exceeds the "
            f"{_REL_SE_WARN} target.  {hint}"
        )

    if return_se:
        return log_z_mean, log_z_se
    return log_z_mean


# ---------------------------------------------------------------------------
# Multiprocessing chunking
# ---------------------------------------------------------------------------

# Target wall time per worker chunk. Chunks are sized so each call
# does enough work to amortize multiprocessing pickling overhead but
# not so much that load balancing suffers when jobs > 1.
_DEFAULT_CHUNK_REPS = 50


def _split_chunks(nrep: int, chunk_size: int) -> List[range]:
    """Partition ``[0, nrep)`` into chunks of at most ``chunk_size`` consecutive indices."""
    out = []
    start = 0
    while start < nrep:
        end = min(nrep, start + chunk_size)
        out.append(range(start, end))
        start = end
    return out


def _combine_chunks(
    chunks: List[Tuple[int, np.ndarray]],
) -> np.ndarray:
    """Combine per-chunk log-mean-exps into a single ``(n_β, *P)`` array.

    For equal chunk sizes this reduces to logmeanexp; for unequal
    (the last chunk in a batch may be smaller), do a size-weighted
    logsumexp: ``log(Σ c_i exp(lme_i)) − log(Σ c_i)``.
    """
    sizes = np.array([c for c, _ in chunks], dtype=np.int64)
    stacked = np.stack([a for _, a in chunks], axis=0)        # (Nc, n_β, *P)
    if (sizes == sizes[0]).all():
        return _logmeanexp(stacked, axis=0)
    log_sizes = np.log(sizes.astype(float))
    extra = (1,) * (stacked.ndim - 1)
    u = stacked + log_sizes.reshape((-1,) + extra)
    return _logsumexp(u, axis=0) - float(_logsumexp(log_sizes, axis=0))


def _compute_batches(
    d: Path, batch_indices: List[int],
    model: FitnessModel, sampler_name: str, n_ints: int,
    nrep: int, n_scales: int,
    table, model_meta, beta_grid: np.ndarray,
    jobs: int, cache_dtype: str,
    chunk_reps: int = _DEFAULT_CHUNK_REPS,
) -> List[Path]:
    """Compute the listed batches and save each as its own .npy file.

    Reps within each batch are split into chunks of ``chunk_reps``;
    each chunk is one task submitted to the multiprocessing pool.
    This amortizes the per-call pickling overhead (small but non-
    trivial at ~10 ms / rep) while keeping load balancing reasonable
    when ``jobs > K_target``.

    Seeds are derived per-``(nrep, n_scales, b, r)`` via SeedSequence
    so two runs with different configurations are guaranteed disjoint.
    """
    # Build chunk inputs: each tuple has (batch_idx, seeds_for_chunk, ...).
    chunk_inputs = []
    n_chunks_per_batch = {}
    for b in batch_indices:
        chunks = _split_chunks(nrep, chunk_reps)
        n_chunks_per_batch[b] = len(chunks)
        for r_range in chunks:
            seeds = [_derive_seed(nrep, n_scales, b, r) for r in r_range]
            chunk_inputs.append((
                b, seeds, sampler_name, n_ints, n_scales,
                model.name, model_meta,
            ))
    total_chunks = len(chunk_inputs)

    per_batch_chunks: dict[int, list[Tuple[int, np.ndarray]]] = {
        b: [] for b in batch_indices
    }

    label = (
        f"Z'[{model.name},n={n_ints}] "
        f"{len(batch_indices)}x{nrep} reps ({total_chunks} chunks, jobs={jobs})"
    )

    if jobs <= 1:
        _worker_init(table, beta_grid)
        for x in progress(chunk_inputs, label=label,
                          every=max(1, total_chunks // 20)):
            b, csz, clme = _chunk_worker(x)
            per_batch_chunks[b].append((csz, clme))
    else:
        pool_chunk = max(1, total_chunks // (jobs * 4))
        with Pool(
            jobs,
            initializer=_worker_init,
            initargs=(table, beta_grid),
        ) as pool:
            it = pool.imap_unordered(
                _chunk_worker, chunk_inputs, chunksize=pool_chunk,
            )
            for _ in progress(range(total_chunks), label=label,
                              every=max(1, total_chunks // 20)):
                b, csz, clme = next(it)
                per_batch_chunks[b].append((csz, clme))

    # Combine chunks within each batch -> one log Z' per batch.  Save atomically.
    out_paths: List[Path] = []
    for b in batch_indices:
        batch_logZ = _combine_chunks(per_batch_chunks[b]).astype(cache_dtype)
        final = d / _batch_filename(b, nrep, n_scales)
        tmp = final.with_name(final.name + ".tmp")
        with open(tmp, "wb") as fh:
            np.save(fh, batch_logZ, allow_pickle=False)
        tmp.replace(final)
        out_paths.append(final)
    info(f"wrote {len(batch_indices)} new batch file(s) into {d.name}/")
    return out_paths

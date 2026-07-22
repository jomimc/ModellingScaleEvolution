"""Generate and cache annealed-SMC populations for the prediction figures.

This is the stage-4 + stage-5 orchestration layer for the genpop refactor: it
drives the annealed SMC sampler (`generate_populations.run_annealed_sir`) over
the unified β grid and caches the resulting populations of scales, from which
the figure layer derives step / scale-degree / interval distributions.

It is deliberately separate from `population_experiments.py` (the legacy
JSD-calibration sweep for the MH chain) — that path stays as-is for the
supplement / cross-check; new figure work goes through here.

What one run does
-----------------
For each cell ``(fitness, params, hyp, n_ints)`` it ensures ``n_batches``
independent SMC chains exist on disk and pools them.  Each batch is one
`run_annealed_sir` chain over the β grid; batches are independent (own RNG),
so they pool by simple concatenation — and pooling many of them is what turns
the noisy single high-β chain into a converged distribution (see the genpop
refactor notes: the high-β single-chain variance is removed by the pool).

β grid (stage 4)
----------------
The grid is `config.load_defaults().beta_grid()` — the **same** LLR grid the
scoring uses (so a cell's best-fit β is always a grid point we produce).  A
low-β skip drops every ``skip_stride``-th β *below* ``skip_below`` (≈1): the
target there is near-uniform, so the larger Δβ is harmless and it halves the
cheap low end.  ``required_idx`` (e.g. the best-fit β indices) are never
skipped.  Early-stop (in `run_annealed_sir`) halts a chain once it collapses,
so the wasteful very-high-β tail is not computed.

Cache layout (stage 5)
----------------------
``Cache/genpop_pop/{fitness}__{pstr}__{hyp}__n{N}/`` holds, by default, only a
small **distribution** record (the memory-efficient product — full populations
of the whole grid would run to tens of GB):

``dist.npz`` (always) — per-β count histograms, summed over all batches:

* ``steps`` / ``degrees`` / ``intervals`` — ``(n_kept, n_bins)`` int64 counts;
* ``grid_idx`` / ``betas`` — the kept β (original `beta_grid()` indices + values);
* ``n_scales`` / ``n_batches`` — per-β contributing scale / batch counts;
* ``n_batches_total`` — batches run for the cell (drives append/redo).

``batch_{b:05d}.npz`` (only when ``save_scales=True``) — the raw int16
populations (``pops``/``grid_idx``/``betas``/``stopped_at``/diagnostics), the
poolable record `pool_population` reads.

Histograms are additive, so batches **append** (start a few, add more to shrink
pooled variance): ``--redo`` recomputes the cell from scratch, else only the
missing batches run and accumulate into ``dist.npz``.  The cache is never
deleted (memory:never_clear_cache_unprompted, memory:cpp_redo_never_deletes).
"""
from __future__ import annotations

import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from cache import stage_dir
from config import load_defaults
from fitness_functions import FitnessModel
from log import info, stage, warn

from .generate_populations import (
    _SIR_DISTINCT_FLOOR,
    _SIR_MOVE_DX_MAX,
    _SIR_MOVE_SWEEPS,
    _SIR_STEP_ESS_FLOOR,
    _score_row_for,
    matching_scale_types,
    run_annealed_sir,
    sir_integrand_kind,
)
from .population_distributions import GRID_BOUNDS, OBSERVABLES, histogram_population

# Defaults aligned to the yaml `defaults` block (n_scales=1000, n_batches=50);
# see memory:sampling_is_hard — these are load-bearing, don't shrink them.
_N_SCALES_DEFAULT = 1000
_N_BATCHES_DEFAULT = 50
_SIR_OVERSAMPLE_DEFAULT = 20

# Low-β skip: drop every other β strictly below this value (the target there
# is ~uniform, so a coarser grid is harmless).  β ≥ this are all kept.
_SKIP_BELOW_DEFAULT = 1.0
_SKIP_STRIDE_DEFAULT = 2


# ---------------------------------------------------------------------------
# β grid with low-β skip (stage 4)
# ---------------------------------------------------------------------------

def kept_beta_grid(
    *,
    skip_below: float = _SKIP_BELOW_DEFAULT,
    skip_stride: int = _SKIP_STRIDE_DEFAULT,
    required_idx: Iterable[int] = (),
) -> List[Tuple[int, float]]:
    """The annealing β grid: a subset of `defaults.beta_grid()`, ascending.

    Keeps every β ≥ ``skip_below`` and every ``skip_stride``-th β below it,
    plus any index in ``required_idx`` (e.g. a cell's best-fit β, so it is
    never dropped).  Returns ``[(orig_grid_index, β_value), ...]`` — the
    indices are positions in the full LLR grid, so the cache stays aligned to
    the scoring grid (gate 4 checks this identity).
    """
    bg = np.asarray(load_defaults().beta_grid(), dtype=float)
    required = {int(i) for i in required_idx}
    kept: List[Tuple[int, float]] = []
    low_seen = 0
    for i, b in enumerate(bg):
        if b >= skip_below:
            keep = True
        else:
            keep = (low_seen % int(skip_stride) == 0)
            low_seen += 1
        if keep or i in required:
            kept.append((i, float(b)))
    return kept


# ---------------------------------------------------------------------------
# Filesystem layout
# ---------------------------------------------------------------------------

def _params_str(model: FitnessModel, params: Dict[str, Any]) -> str:
    """Filesystem-safe ``'k=v_k=v'`` combo encoding (param-name order)."""
    return "_".join(f"{k}={params[k]}" for k in model.param_names)


def _cell_dir(
    cache_root: Path, model: FitnessModel, params: Dict[str, Any], n_ints: int,
) -> Path:
    """Directory holding one cell's batch files."""
    fitness_name = model.fitness_name or model.name
    hyp_name = model.hypothesis_name or model.name
    key = f"{fitness_name}__{_params_str(model, params)}__{hyp_name}__n{int(n_ints)}"
    return cache_root / key


def _batch_path(cell_dir: Path, b: int) -> Path:
    return cell_dir / f"batch_{int(b):05d}.npz"


def _existing_batches(cell_dir: Path) -> List[int]:
    """Sorted batch numbers already on disk for a cell."""
    if not cell_dir.exists():
        return []
    out = []
    for p in cell_dir.glob("batch_*.npz"):
        try:
            out.append(int(p.stem.split("_")[1]))
        except (IndexError, ValueError):
            continue
    return sorted(out)


# ---------------------------------------------------------------------------
# One batch = one SMC chain (multiprocessing worker)
# ---------------------------------------------------------------------------

def _run_one_batch(args) -> Dict[str, Any]:
    """Worker: run one annealed-SMC chain and return its arrays + diagnostics.

    Re-seeds the RNG to system entropy so forked workers don't share state
    (memory:no_deterministic_seeding).  Returns a dict ready to ``np.savez``.
    """
    (b, model, betas, grid_idx, n_ints, n_scales, kind, score_row,
     sir_oversample, n_move_sweeps, move_dx_max, early_stop) = args
    np.random.seed(None)

    pops, meta = run_annealed_sir(
        model=model, betas=np.asarray(betas, dtype=float), n_ints=int(n_ints),
        n_scales=int(n_scales), score_row=score_row, kind=kind,
        sir_oversample=int(sir_oversample), n_move_sweeps=int(n_move_sweeps),
        move_dx_max=int(move_dx_max), early_stop=bool(early_stop),
    )
    stopped_at = int(meta["stopped_at"])
    # Stack the reached contiguous prefix as one int16 array.
    if stopped_at < 0:
        stack = np.empty((0, int(n_scales), int(n_ints)), dtype=np.int16)
    else:
        stack = np.stack(
            [np.asarray(pops[j], dtype=np.int16) for j in range(stopped_at + 1)],
            axis=0,
        )
    return {
        "b": b,
        "pops": stack,
        "grid_idx": np.asarray(grid_idx, dtype=np.int32),
        "betas": np.asarray(betas, dtype=np.float32),
        "stopped_at": stopped_at,
        "ess": np.asarray(meta["ess"], dtype=np.float32),
        "distinct": np.asarray(meta["distinct"], dtype=np.int32),
        "accept": np.asarray(meta["accept"], dtype=np.float32),
        "stopped_reason": meta["stopped_reason"],
    }


def _save_batch(cell_dir: Path, result: Dict[str, Any]) -> Path:
    """Atomically write one batch's npz (tmp file then replace)."""
    cell_dir.mkdir(parents=True, exist_ok=True)
    final = _batch_path(cell_dir, result["b"])
    tmp = final.with_name(final.name + ".tmp")
    np.savez(
        tmp,
        pops=result["pops"],
        grid_idx=result["grid_idx"],
        betas=result["betas"],
        stopped_at=np.int64(result["stopped_at"]),
        ess=result["ess"],
        distinct=result["distinct"],
        accept=result["accept"],
    )
    # np.savez appends '.npz'; rename that to the final name.
    tmp_npz = tmp.with_name(tmp.name + ".npz")
    tmp_npz.replace(final)
    return final


# ---------------------------------------------------------------------------
# Distribution cache (the memory-efficient DEFAULT product).
#
# Instead of the full int16 populations (tens–hundreds of MB / cell), the
# default cache stores per-cell *count histograms* of the three observables
# per β — additive across batches, so pooling is summing, and ~1-2 MB / cell
# (much less compressed).  Raw populations are kept only when save_scales=True.
# ---------------------------------------------------------------------------

_DIST_FILE = "dist.npz"


def _dist_path(cell_dir: Path) -> Path:
    return Path(cell_dir) / _DIST_FILE


def _new_accumulator(n_kept: int) -> Dict[str, np.ndarray]:
    """Zeroed per-β count histograms + per-β scale/batch counters."""
    acc: Dict[str, np.ndarray] = {}
    for obs in OBSERVABLES:
        lo, hi = GRID_BOUNDS[obs]
        acc[obs] = np.zeros((n_kept, hi - lo + 1), dtype=np.int64)
    acc["n_scales"] = np.zeros(n_kept, dtype=np.int64)
    acc["n_batches"] = np.zeros(n_kept, dtype=np.int64)
    return acc


def _accumulator_from(dist: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Rebuild a mutable accumulator from a loaded ``dist.npz`` (for append)."""
    acc = {obs: dist[obs].astype(np.int64).copy() for obs in OBSERVABLES}
    acc["n_scales"] = dist["n_scales"].astype(np.int64).copy()
    acc["n_batches"] = dist["n_batches"].astype(np.int64).copy()
    return acc


def _accumulate_batch(acc: Dict[str, np.ndarray], pops: np.ndarray, alg: str) -> None:
    """Add one batch's per-β population histograms into ``acc`` in place.

    ``pops`` is ``(n_reached, N, n_ints)``; row ``pos`` is the population at
    kept-β position ``pos`` (a contiguous prefix, since a chain early-stops).
    """
    for pos in range(int(pops.shape[0])):
        ints = pops[pos]
        h = histogram_population(ints, alg)
        for obs in OBSERVABLES:
            acc[obs][pos] += h[obs]
        acc["n_scales"][pos] += int(ints.shape[0])
        acc["n_batches"][pos] += 1


def _read_dist(cell_dir: Path) -> Optional[Dict[str, np.ndarray]]:
    p = _dist_path(cell_dir)
    if not p.exists():
        return None
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def _write_dist(
    cell_dir: Path, grid_idx, betas, acc: Dict[str, np.ndarray],
    n_batches_total: int,
) -> Path:
    """Atomically (over)write the cell's ``dist.npz`` (compressed)."""
    cell_dir = Path(cell_dir)
    cell_dir.mkdir(parents=True, exist_ok=True)
    final = _dist_path(cell_dir)
    tmp = final.with_name(final.name + ".tmp")
    np.savez_compressed(
        tmp,
        grid_idx=np.asarray(grid_idx, dtype=np.int32),
        betas=np.asarray(betas, dtype=np.float32),
        steps=acc["steps"].astype(np.int64),
        degrees=acc["degrees"].astype(np.int64),
        intervals=acc["intervals"].astype(np.int64),
        n_scales=acc["n_scales"].astype(np.int64),
        n_batches=acc["n_batches"].astype(np.int64),
        n_batches_total=np.int64(n_batches_total),
    )
    tmp.with_name(tmp.name + ".npz").replace(final)
    return final


def read_dist_counts(
    cell_dir: Path, observable: str, grid_index: int,
) -> Optional[np.ndarray]:
    """Count histogram of ``observable`` at one original β grid index.

    Returns the ``(n_bins,)`` int counts for the cell at ``grid_index``, or
    ``None`` if the cell has no ``dist.npz``, the index wasn't kept, or no batch
    reached it.  The figure layer (`mixed_model_pmf`) normalises this to a PMF.
    """
    dist = _read_dist(cell_dir)
    if dist is None:
        return None
    gi = dist["grid_idx"].tolist()
    if int(grid_index) not in gi:
        return None
    pos = gi.index(int(grid_index))
    if int(dist["n_batches"][pos]) <= 0:
        return None
    return dist[observable][pos]


def _save_scales_batch(
    cell_dir: Path, b: int, pops: np.ndarray, ess, distinct, accept,
    grid_idx, betas,
) -> None:
    """Persist one batch's raw int16 populations (save_scales=True path)."""
    n_kept = len(grid_idx)
    n_reached = int(pops.shape[0])
    ess_a = np.full(n_kept, np.nan, np.float32)
    dist_a = np.zeros(n_kept, np.int32)
    acc_a = np.full(n_kept, np.nan, np.float32)
    if n_reached:
        ess_a[:n_reached] = np.asarray(ess)[:n_reached]
        dist_a[:n_reached] = np.asarray(distinct)[:n_reached]
        acc_a[:n_reached] = np.asarray(accept)[:n_reached]
    _save_batch(cell_dir, {
        "b": b, "pops": pops.astype(np.int16),
        "grid_idx": np.asarray(grid_idx, np.int32),
        "betas": np.asarray(betas, np.float32),
        "stopped_at": n_reached - 1,
        "ess": ess_a, "distinct": dist_a, "accept": acc_a,
    })


# ---------------------------------------------------------------------------
# Public: build the population cache for one model over its n_ints range
# ---------------------------------------------------------------------------

def build_population_cache(
    *,
    model: FitnessModel,
    params: Dict[str, Any],
    n_ints_list: Iterable[int],
    n_scales: int = _N_SCALES_DEFAULT,
    n_batches: int = _N_BATCHES_DEFAULT,
    jobs: int = 1,
    redo: bool = False,
    skip_below: float = _SKIP_BELOW_DEFAULT,
    skip_stride: int = _SKIP_STRIDE_DEFAULT,
    required_idx: Iterable[int] = (),
    early_stop: bool = True,
    sir_oversample: int = _SIR_OVERSAMPLE_DEFAULT,
    n_move_sweeps: int = _SIR_MOVE_SWEEPS,
    move_dx_max: int = _SIR_MOVE_DX_MAX,
    backend: str = "python",
    save_scales: bool = False,
    cache_root: Optional[Path] = None,
) -> Dict[int, Path]:
    """Ensure ``n_batches`` SMC chains exist (and are cached) per n_ints cell.

    One batch = one independent `run_annealed_sir` chain over the kept β grid.
    Batches **append**: with ``redo=False`` only the missing batches (up to
    ``n_batches``) are computed; with ``redo=True`` batches ``0..n_batches-1``
    are overwritten in place (older / extra batches are never deleted).

    ``backend="python"`` runs the reference Python sampler; ``"cpp"`` runs the
    production `population` binary (same model definition; distributional
    parity — gate 5) and repackages its output into the identical ``.npz``
    cache.  Only SIR/SMC hypotheses are supported (``sir_integrand_kind(model)``
    not None) — H_only / H_IS / MH_simplex.  ``cache_root`` overrides the cache
    directory (used by tests; production uses ``stage_dir("genpop_pop")``).

    Returns ``{n_ints: cell_dir}`` for the cells touched.
    """
    kind = sir_integrand_kind(model)
    if kind is None:
        raise ValueError(
            f"build_population_cache: {model.hypothesis_name!r} is not an "
            f"SMC hypothesis (need H_only_* / H_IS_* / MH_simplex_*)."
        )
    if model.interval_kernel is None:
        raise ValueError(
            f"build_population_cache: fitness {model.name!r} has no interval "
            f"kernel; the SMC path needs one."
        )

    root = Path(cache_root) if cache_root is not None else stage_dir("genpop_pop")
    grid = kept_beta_grid(
        skip_below=skip_below, skip_stride=skip_stride, required_idx=required_idx,
    )
    grid_idx = [i for (i, _) in grid]
    betas = [b for (_, b) in grid]
    fitness_name = model.fitness_name or model.name
    hyp_name = model.hypothesis_name or model.name

    # One score row per cell (canonical/best-fit param); workers reuse it.
    score_row = _score_row_for(model, params)

    # cpp backend: resolve the β-independent factor params once (cpp reads
    # them from the manifest); R is resolved per n_ints inside the loop.
    is_sigma = is_L = m_I0 = 0.0
    if backend == "cpp":
        if kind == "H_IS":
            from normalization.canonical_params import load_canonical_is_params
            p = load_canonical_is_params()
            is_sigma, is_L = p["sigma"], p["L"]
        elif kind == "MH_simplex":
            from normalization.canonical_params import load_canonical_m_params
            p = load_canonical_m_params()
            is_sigma, is_L, m_I0 = p["sigma"], p["L"], p["I0"]
    elif backend != "python":
        raise ValueError(f"build_population_cache: unknown backend {backend!r}")

    out: Dict[int, Path] = {}
    with stage(f"genpop_pop[{fitness_name} × {hyp_name}]"):
        info(
            f"[genpop_pop] {fitness_name} {_params_str(model, params)} × {hyp_name}: "
            f"{len(betas)} kept β (of {len(load_defaults().beta_grid())}; "
            f"skip<{skip_below:g} stride {skip_stride}), target {n_batches} "
            f"batches × {n_scales} scales, oversample {sir_oversample}, "
            f"sweeps {n_move_sweeps}, dx {move_dx_max}, "
            f"early_stop={early_stop}, jobs={jobs}"
        )
        alg = model.interval_alg
        for n_ints in n_ints_list:
            n_ints = int(n_ints)
            cell_dir = _cell_dir(root, model, params, n_ints)
            out[n_ints] = cell_dir

            # Append/redo against the distribution cache (the canonical record
            # of how many batches a cell has had — independent of save_scales).
            existing = _read_dist(cell_dir)
            n_done = int(existing["n_batches_total"]) if existing is not None else 0
            if redo:
                acc = _new_accumulator(len(grid_idx))
                start, n_run = 0, int(n_batches)
            else:
                acc = (_accumulator_from(existing) if existing is not None
                       else _new_accumulator(len(grid_idx)))
                start, n_run = n_done, max(0, int(n_batches) - n_done)

            if n_run <= 0:
                info(f"  n_ints={n_ints}: {n_done} batches present, nothing to do.")
                continue
            info(
                f"  n_ints={n_ints}: {n_done} done, computing batches "
                f"{start}..{start + n_run - 1} (backend={backend}, "
                f"save_scales={save_scales})."
            )
            t0 = time.time()

            if backend == "cpp":
                import shutil
                import tempfile
                from cpp_backend import run_cpp_population_binary
                R_source = model.sampler_kwargs.get("R_source", "fixed_1200")
                if R_source == "fixed_1200":
                    R_fixed, R_pool = 1200, None
                else:
                    from R_pool import R_bootstrap_pool
                    vals, probs = R_bootstrap_pool(
                        n_ints, model.sampler_kwargs.get("scale_type"),
                        model.sampler_kwargs.get("nmax", 20),
                    )
                    R_fixed, R_pool = 0, (vals, probs)
                # cpp writes int16 pops to a temp dir; we reduce them to the
                # distribution cache (and keep them only if save_scales).
                tmp = Path(tempfile.mkdtemp(prefix="genpop_pop_cpp_"))
                try:
                    run_cpp_population_binary(
                        run_dir=tmp, n_ints=n_ints, score_row=score_row,
                        betas=betas, kind=kind, is_sigma=is_sigma, is_L=is_L,
                        m_I0=m_I0, R_fixed=R_fixed, R_pool=R_pool,
                        # fitness_sign=-1.0: this feeds the deprecated Python
                        # population MC, which keeps the legacy energy convention
                        # (exp(-β·energy)); NOT the +1 fitness convention used by
                        # the active z_estimator / per_scale_evidence path.
                        interval_alg=alg, fitness_sign=-1.0, n_scales=n_scales,
                        oversample=sir_oversample, sweeps=n_move_sweeps,
                        dx_max=move_dx_max, min_step=1, early_stop=early_stop,
                        distinct_floor=_SIR_DISTINCT_FLOOR,
                        step_ess_floor=_SIR_STEP_ESS_FLOOR,
                        start_batch=start, n_run=n_run, jobs=jobs,
                    )
                    for b in range(start, start + n_run):
                        pops = np.load(tmp / f"cppbatch_{b:05d}_pops.npy")
                        _accumulate_batch(acc, pops, alg)
                        if save_scales:
                            meta = np.load(tmp / f"cppbatch_{b:05d}_meta.npy")
                            _save_scales_batch(
                                cell_dir, b, pops, meta[:, 0], meta[:, 1],
                                meta[:, 2], grid_idx, betas)
                finally:
                    shutil.rmtree(tmp, ignore_errors=True)
            else:
                # Python reference: one batch in memory at a time → reduce →
                # discard (no population ever hits disk unless save_scales).
                jobs_list = [
                    (b, model, betas, grid_idx, n_ints, n_scales, kind,
                     score_row, sir_oversample, n_move_sweeps, move_dx_max,
                     early_stop)
                    for b in range(start, start + n_run)
                ]
                def _reduce(res):
                    _accumulate_batch(acc, res["pops"], alg)
                    if save_scales:
                        _save_batch(cell_dir, res)
                if jobs <= 1:
                    for ja in jobs_list:
                        _reduce(_run_one_batch(ja))
                else:
                    with Pool(jobs) as pool:
                        for res in pool.imap_unordered(_run_one_batch, jobs_list):
                            _reduce(res)

            _write_dist(cell_dir, grid_idx, betas, acc, n_done + n_run)
            reached_idx = [grid_idx[p] for p in range(len(grid_idx))
                           if acc["n_batches"][p] > 0]
            info(
                f"  n_ints={n_ints}: +{n_run} batches in {time.time() - t0:.1f}s; "
                f"dist.npz covers grid-idx ≤ {max(reached_idx) if reached_idx else -1} "
                f"of {grid_idx[-1]} (early-stop trims the high-β tail)"
                + ("; scales saved." if save_scales else ".")
            )
    return out


# ---------------------------------------------------------------------------
# Pooling / reading (the figure layer's entry point)
# ---------------------------------------------------------------------------

def _read_batch(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def pool_population(
    cell_dir: Path, grid_index: int,
) -> np.ndarray:
    """Pool every batch's population at one original β grid index.

    Concatenates the ``(N, n_ints)`` int16 populations from all batches that
    reached ``grid_index`` (some may have early-stopped below it).  Returns
    ``(M, n_ints)`` int16 with ``M = (#batches reaching it) · N`` — or an empty
    ``(0, ?)`` array if no batch reached it.  Pooling is what makes the high-β
    distribution converge (single chains are noisy; the pool is not).
    """
    cell_dir = Path(cell_dir)
    chunks: List[np.ndarray] = []
    for b in _existing_batches(cell_dir):
        z = _read_batch(_batch_path(cell_dir, b))
        gi = z["grid_idx"].tolist()
        if grid_index not in gi:
            continue
        j = gi.index(int(grid_index))
        if int(z["stopped_at"]) >= j and z["pops"].shape[0] > j:
            chunks.append(z["pops"][j])
    if not chunks:
        return np.empty((0, 0), dtype=np.int16)
    return np.concatenate(chunks, axis=0)


def load_pooled(
    *,
    model: FitnessModel,
    params: Dict[str, Any],
    n_ints: int,
    beta_index: Optional[int] = None,
    beta_value: Optional[float] = None,
    cache_root: Optional[Path] = None,
) -> Tuple[np.ndarray, int, float]:
    """Pooled population for a cell at a β, addressed by grid index or value.

    Exactly one of ``beta_index`` (an original `beta_grid()` index) or
    ``beta_value`` (matched to the nearest grid β) must be given.  Returns
    ``(ints, grid_index, beta_value)``.  Raises FileNotFoundError if the cell
    has no batches; warns and returns an empty population if the requested β
    was never reached (all chains early-stopped below it).
    """
    if (beta_index is None) == (beta_value is None):
        raise ValueError("load_pooled: pass exactly one of beta_index / beta_value.")
    root = Path(cache_root) if cache_root is not None else stage_dir("genpop_pop")
    cell_dir = _cell_dir(root, model, params, int(n_ints))
    if not _existing_batches(cell_dir):
        raise FileNotFoundError(
            f"no genpop_pop batches at {cell_dir}; run `pipeline.py populations` "
            f"for this cell first."
        )
    bg = np.asarray(load_defaults().beta_grid(), dtype=float)
    if beta_index is None:
        beta_index = int(np.argmin(np.abs(bg - float(beta_value))))
    beta_index = int(beta_index)
    ints = pool_population(cell_dir, beta_index)
    if ints.shape[0] == 0:
        warn(
            f"load_pooled: no batch reached grid-idx {beta_index} "
            f"(β={bg[beta_index]:.3g}) for {cell_dir.name}; "
            f"population pooled to empty (chains early-stopped below it)."
        )
    return ints, beta_index, float(bg[beta_index])

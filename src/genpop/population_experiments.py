"""β-grid sweeps and exemplar population saves.

.. deprecated::
    Legacy orchestration for the Python population MC (`generate_populations.py`),
    superseded by the C++ population backend.  Retains the old ``logspace(-4, 2, 61)``
    β grid and the energy sign convention (``exp(-β · energy)``); its ``fitness``
    variables still hold a minimised energy.  Slated for removal at the
    GitHub-migration cleanup.

This file is the orchestration layer of `genpop`.  Everything about
*running a grid of populations and looking at the result in aggregate*
lives here; the per-population algorithm lives next door in
`generate_populations.py`.

Two public entry points, both taking an already-composed `FitnessModel`
(the caller — `pipeline.py` — does the yaml load):

* ``sweep_jsd(model, ...)`` — for every ``(params_combo × n_ints × β)`` cell,
  draw `nrep` populations and compute JSD vs the empirical scale-degree KDE.
  Aggregates over reps (mean, std) and writes one cache file per
  ``(fitness × params × hyp × n_ints)`` at ``Cache/genpop_jsd/<key>.npy``.
  Used to find the best β per ScaleType (the JSD argmin).

* ``save_populations(model, ...)`` — at a chosen β (literal, β-index, or
  auto-picked argmin from the sweep cache), draw and save the raw
  ``(nrep, n_scales, n_ints)`` arrays to
  ``Cache/genpop_save/<key>__b<β>.npy``.  Consumed by figure code to
  render exemplar populations.

β grid
------
We use a genpop-specific grid (``logspace(-4, 2, 61)``) that is *distinct*
from the LLR-side ``defaults.beta_grid()``.  See
``memory:genpop_beta_grid_distinct``.  The legacy reason is that the JSD
landscape is informative over a wider, denser β range than the LLR is —
the LLR grid is tuned for the comparison, this one for the calibration.

Cache layout
------------
``Cache/genpop_jsd/{fitness}__{params_str}__{hyp}__n{N}.npy``
    shape ``(n_st_matching, n_β, 2)`` — last axis is ``(mean, std)`` over reps.
    For ``MH_default`` the first axis is (Vocal, Instrumental); for
    ``MH_octave``, (Theory,); for ``H_only_<ST>``, (<ST>,).

``Cache/genpop_save/{fitness}__{params_str}__{hyp}__n{N}__b{β}.npy``
    shape ``(nrep, n_scales, n_ints)`` in float32.

The filename schemas are preserved bit-for-bit with the pre-rewrite
implementation so existing caches stay valid (see
``memory:never_clear_cache_unprompted``).
"""
from __future__ import annotations

import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from cache import cache_path
from fitness_functions import FitnessModel
from log import info, stage

from .generate_populations import (
    _SIR_ESS_WARN,
    _score_row_for,
    chain_worker,
    matching_scale_types,
)


# ---------------------------------------------------------------------------
# Defaults — reaffirmed at the wrapper layer (no auto-pickup from
# `defaults.yaml`; the legacy values are load-bearing and we don't want a
# stray yaml edit to change them by accident).  See
# `memory:sampling_is_hard`.
# ---------------------------------------------------------------------------

_NREP_DEFAULT = 10
_N_SCALES_DEFAULT = 10000
_BIAS_INTS_DEFAULT = True
_SIR_OVERSAMPLE_DEFAULT = 10   # n_draws = oversample * n_scales

# Genpop-specific β grid (NOT defaults.beta_grid() — see module docstring).
_GENPOP_BETA_GRID = np.logspace(-4, 2, 61)


def genpop_beta_grid() -> np.ndarray:
    """Return a fresh copy of the β grid used by both `sweep_jsd` and
    `save_populations`."""
    return _GENPOP_BETA_GRID.copy()


# ---------------------------------------------------------------------------
# Filesystem-safe naming.
# ---------------------------------------------------------------------------

def _params_str(model: FitnessModel, params: Dict[str, Any]) -> str:
    """Filesystem-safe encoding of one param-combo dict: ``'k=v_k=v'``.

    The legacy convention iterates `model.param_names` so the order is
    stable across runs — important because the resulting string is part of
    the cache filename.
    """
    return "_".join(f"{k}={params[k]}" for k in model.param_names)


def _beta_str(beta: float, beta_grid: np.ndarray) -> str:
    """Round-trip-stable string for ``beta`` against a fixed grid.

    Filename tokens want to map back to a specific β cell, so we pick the
    smallest g-format precision at which every entry on ``beta_grid``
    serialises to a distinct string and reuse it for ``beta``.
    """
    grid = np.asarray(beta_grid, dtype=float)
    for digits in range(1, 13):
        labels = [f"{b:.{digits}g}" for b in grid]
        if len(set(labels)) == len(grid):
            return f"{float(beta):.{digits}g}"
    return f"{float(beta):.13g}"


def _resolve_params(model: FitnessModel, params: Dict[str, Any]) -> Dict[str, Any]:
    """Return the canonical combo dict for ``params``, validated against ``model``.

    Raises KeyError if a required name is missing or if the combo isn't on
    the model's cartesian grid.  Used by `save_populations` to fail loudly
    rather than silently saving against a partial param spec.
    """
    missing = [k for k in model.param_names if k not in params]
    if missing:
        raise KeyError(
            f"save_populations: params missing keys {missing}; "
            f"required: {list(model.param_names)}"
        )
    canonical = {k: params[k] for k in model.param_names}
    combos = list(model.param_combos())
    if canonical not in combos:
        raise KeyError(
            f"save_populations: params {canonical} not in {model.name} grid; "
            f"valid values: { {k: model.params[k] for k in model.param_names} }"
        )
    return canonical


def _expand_params_subset(
    model: FitnessModel, params_subset: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Filter `model.param_combos()` down to combos matching ``params_subset``.

    ``params_subset=None`` (or empty) returns every combo.  A partial subset
    (e.g. ``{'n_partials': 3}``) returns every combo whose values match on
    those keys.  Raises if nothing matches (caller probably mistyped a key).
    """
    combos = list(model.param_combos())
    if not params_subset:
        return combos
    out: List[Dict[str, Any]] = []
    for combo in combos:
        if all(combo.get(k) == v for k, v in params_subset.items()):
            out.append(combo)
    if not out:
        raise KeyError(
            f"params_subset {params_subset} matched zero combos in {model.name}; "
            f"valid keys/values: "
            f"{ {k: model.params[k] for k in model.param_names} }"
        )
    return out


# ---------------------------------------------------------------------------
# β sweep: produce the JSD-vs-β grid that drives the β calibration.
# ---------------------------------------------------------------------------

def sweep_jsd(
    *,
    model: FitnessModel,
    n_ints_list: Iterable[int] = (7,),
    params_subset: Optional[Dict[str, Any]] = None,
    jobs: int = 1,
    redo: bool = False,
    nrep: int = _NREP_DEFAULT,
    n_scales: int = _N_SCALES_DEFAULT,
    bias_ints: bool = _BIAS_INTS_DEFAULT,
    sir_oversample: int = _SIR_OVERSAMPLE_DEFAULT,
    save_populations: bool = False,
) -> Dict[Tuple[str, int], np.ndarray]:
    """β sweep on one composed model: JSD per (params_combo × n_ints × β).

    For every ``(params_combo, n_ints)`` cell, runs ``nrep`` chains at each
    β on the genpop grid, computes JSD vs the empirical scale-degree KDE
    (one value per ScaleType in ``matching_scale_types(model)``), and
    aggregates over reps as ``(mean, std)``.

    The output cache file per cell is ``shape (n_st_matching, n_β, 2)``,
    saved to ``Cache/genpop_jsd/{fitness}__{params_str}__{hyp}__n{N}.npy``.

    When ``save_populations=True`` the per-(β, rep) populations are also
    written to ``Cache/genpop_save/{...}__b{β}.npy`` as each β finishes —
    same layout as the standalone ``save_populations`` command, so figure
    code can pull from either source.

    Returns ``{(params_str, n_ints): jsd_arr}`` for the cells that ran (or
    were loaded from cache).
    """
    fitness_name = model.fitness_name or model.name
    hyp_name = model.hypothesis_name or model.name
    matching = matching_scale_types(model)
    combos = _expand_params_subset(model, params_subset)
    beta_grid = genpop_beta_grid()

    out: Dict[Tuple[str, int], np.ndarray] = {}
    sweep_t0 = time.time()
    chains_run = 0
    chain_max_elapsed = 0.0
    chain_max_label = ""
    low_ess_count = 0

    with stage(f"genpop_jsd[{fitness_name} × {hyp_name}]"):
        for n_ints in n_ints_list:
            n_ints = int(n_ints)
            for combo in combos:
                pstr = _params_str(model, combo)
                cache_key = f"{fitness_name}__{pstr}__{hyp_name}__n{n_ints}"
                cache_file = cache_path("genpop_jsd", cache_key, ext="npy")

                # Cache hit short-circuit.  We still recompute if the caller
                # asked for `save_populations` since that branch produces a
                # *different* set of output files.
                if cache_file.exists() and not redo and not save_populations:
                    out[(pstr, n_ints)] = np.load(cache_file)
                    continue

                n_chains = len(beta_grid) * nrep
                info(
                    f"[genpop_jsd] {fitness_name} {pstr} × {hyp_name} "
                    f"n_ints={n_ints}: {len(beta_grid)} β × {nrep} reps "
                    f"= {n_chains} chains, jobs={jobs}, "
                    f"matching ScaleTypes={matching}, "
                    f"save_populations={save_populations}"
                )

                # Pre-slice the score table once per cell so each worker
                # doesn't have to re-load it from disk per chain.
                score_row = _score_row_for(model, combo)

                # Build the job tuples consumed by chain_worker.  Layout
                # matches the tuple unpacked at the top of chain_worker —
                # keep these in sync.
                jobs_list = [
                    (model, combo, float(beta), bi, n_ints,
                     n_scales, bias_ints, sir_oversample,
                     r, score_row, True, bool(save_populations))
                    for bi, beta in enumerate(beta_grid)
                    for r in range(nrep)
                ]

                # Per-rep JSD buffer: (n_β, nrep, n_st_matching).
                jsd_per_rep = np.full(
                    (len(beta_grid), nrep, len(matching)),
                    np.nan, dtype=float,
                )

                # Per-β population buffers, allocated lazily and written
                # then freed as soon as nrep reps complete for that β.
                # Worst-case memory footprint is bounded by the number of
                # β values with at least one rep still in flight (~ jobs
                # in practice), not the full β-grid sized array.
                pops_pending: Dict[int, Tuple[np.ndarray, int]] = {}

                def _accumulate(bi, ri, ints_out, jsd_vec, elapsed, ess):
                    nonlocal chains_run, chain_max_elapsed
                    nonlocal chain_max_label, low_ess_count
                    jsd_per_rep[bi, ri, :] = jsd_vec
                    chains_run += 1
                    if elapsed > chain_max_elapsed:
                        chain_max_elapsed = elapsed
                        chain_max_label = (
                            f"{fitness_name} {pstr} "
                            f"β={beta_grid[bi]:.3g} rep={ri} "
                            f"hyp={hyp_name} n={n_ints}"
                        )
                    ess_txt = (
                        f" ess={ess:.1f}" if np.isfinite(ess) else ""
                    )
                    info(
                        f"  [chain] {fitness_name} {pstr} "
                        f"β={beta_grid[bi]:.3g} rep={ri} "
                        f"jsd={jsd_vec.round(4).tolist()} "
                        f"elapsed={elapsed:.2f}s{ess_txt}"
                    )
                    if np.isfinite(ess) and ess < _SIR_ESS_WARN:
                        low_ess_count += 1
                        info(
                            f"  [WARN] low ESS ({ess:.1f} < "
                            f"{_SIR_ESS_WARN:g}) at {fitness_name} "
                            f"{pstr} β={beta_grid[bi]:.3g} "
                            f"rep={ri} hyp={hyp_name} -- raise "
                            f"--sir-oversample to stabilise."
                        )
                    if save_populations and ints_out is not None:
                        if bi not in pops_pending:
                            pops_pending[bi] = (
                                np.full(
                                    (nrep, n_scales, n_ints),
                                    np.nan, dtype=np.float32,
                                ),
                                0,
                            )
                        buf, cnt = pops_pending[bi]
                        if ints_out.shape == (n_scales, n_ints):
                            buf[ri] = ints_out
                        else:
                            info(
                                f"  [warn] β={beta_grid[bi]:.3g} "
                                f"rep={ri} got shape={ints_out.shape}, "
                                f"expected ({n_scales},{n_ints}); "
                                f"leaving NaN"
                            )
                        cnt += 1
                        pops_pending[bi] = (buf, cnt)
                        if cnt == nrep:
                            beta_label = _beta_str(
                                float(beta_grid[bi]), beta_grid,
                            )
                            save_key = (
                                f"{fitness_name}__{pstr}__{hyp_name}"
                                f"__n{n_ints}__b{beta_label}"
                            )
                            save_file = cache_path(
                                "genpop_save", save_key, ext="npy",
                            )
                            if save_file.exists() and not redo:
                                info(
                                    f"  [save_populations] keeping "
                                    f"existing {save_file.name}"
                                )
                            else:
                                save_file.parent.mkdir(
                                    parents=True, exist_ok=True,
                                )
                                np.save(save_file, buf)
                                info(
                                    f"  [save_populations] wrote "
                                    f"{save_file.name}: shape={buf.shape}"
                                )
                            del pops_pending[bi]

                t0 = time.time()
                if jobs <= 1:
                    for cell in jobs_list:
                        _accumulate(*chain_worker(cell))
                else:
                    with Pool(jobs) as pool:
                        for result in pool.imap_unordered(
                            chain_worker, jobs_list,
                            chunksize=max(1, len(jobs_list) // (jobs * 4)),
                        ):
                            _accumulate(*result)

                if pops_pending:
                    info(
                        f"  [warn] {len(pops_pending)} β-buffers "
                        f"did not reach nrep={nrep} reps -- "
                        f"populations for those β not saved."
                    )

                # Aggregate over reps → (n_st, n_β, 2): (mean, std).
                # jsd_per_rep is (n_β, nrep, n_st); transpose to
                # (n_st, n_β, nrep) then collapse the rep axis.
                per_st = np.transpose(jsd_per_rep, (2, 0, 1))
                mean_arr = np.nanmean(per_st, axis=-1)
                std_arr = np.nanstd(per_st, axis=-1)
                jsd_arr = np.stack(
                    [mean_arr, std_arr], axis=-1,
                ).astype(np.float32)

                cache_file.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache_file, jsd_arr)
                elapsed_cell = time.time() - t0
                info(
                    f"  [done] saved {cache_file.name}: "
                    f"shape={jsd_arr.shape}, cell_wall={elapsed_cell:.1f}s"
                )
                out[(pstr, n_ints)] = jsd_arr

    total = time.time() - sweep_t0
    summary = (
        f"[genpop_jsd] {fitness_name} × {hyp_name} sweep complete: "
        f"{chains_run} chains run, total wall={total:.1f}s, "
        f"slowest chain={chain_max_elapsed:.2f}s [{chain_max_label}]"
    )
    if low_ess_count:
        summary += f", low-ESS chains={low_ess_count}"
    info(summary)
    return out


# ---------------------------------------------------------------------------
# Exemplar population save.
#
# Three β-selection modes:
#   * caller passes `beta`         -> save one cell at that literal β
#   * caller passes `beta_index`   -> save one cell at beta_grid[index]
#   * neither given                -> auto: read `Cache/genpop_jsd/` and
#                                     save one cell per matching ScaleType
#                                     at its argmin-β (collisions skipped)
# ---------------------------------------------------------------------------

def _save_one_cell(
    *,
    model: FitnessModel,
    params: Dict[str, Any],
    n_ints: int,
    beta: float,
    beta_label: str,
    nrep: int,
    n_scales: int,
    bias_ints: bool,
    sir_oversample: int,
    jobs: int,
    redo: bool,
) -> Path:
    """Run nrep chains at one ``(model × params × n_ints × β)`` cell and
    write the population array to ``Cache/genpop_save/``.

    Returns the cache path.  Reused by both the explicit and auto code
    paths of `save_populations`.
    """
    fitness_name = model.fitness_name or model.name
    hyp_name = model.hypothesis_name or model.name
    pstr = _params_str(model, params)
    cache_key = f"{fitness_name}__{pstr}__{hyp_name}__n{n_ints}__b{beta_label}"
    cache_file = cache_path("genpop_save", cache_key, ext="npy")

    if cache_file.exists() and not redo:
        return cache_file

    score_row = _score_row_for(model, params)
    jobs_list = [
        (model, params, float(beta), 0, n_ints,
         int(n_scales), bool(bias_ints), int(sir_oversample),
         r, score_row, False, True)
        for r in range(int(nrep))
    ]

    pops = np.full((int(nrep), int(n_scales), n_ints), np.nan, dtype=np.float32)

    info(
        f"[genpop_save] {fitness_name} {pstr} × {hyp_name} "
        f"n_ints={n_ints} β={beta_label}: "
        f"{nrep} reps × {n_scales} scales, jobs={jobs}"
    )
    t0 = time.time()
    low_ess_count = 0

    def _store(_bi, ri, ints, _jsd, elapsed, ess):
        nonlocal low_ess_count
        if ints is not None and ints.ndim == 2 \
                and ints.shape == (n_scales, n_ints):
            pops[ri] = ints
        else:
            shape = None if ints is None else ints.shape
            info(
                f"  [warn] rep={ri} got shape={shape}, "
                f"expected ({n_scales},{n_ints}); leaving NaN"
            )
        ess_txt = f" ess={ess:.1f}" if np.isfinite(ess) else ""
        info(
            f"  [chain] {fitness_name} {pstr} β={beta_label} rep={ri} "
            f"elapsed={elapsed:.2f}s{ess_txt}"
        )
        if np.isfinite(ess) and ess < _SIR_ESS_WARN:
            low_ess_count += 1
            info(
                f"  [WARN] low ESS ({ess:.1f} < {_SIR_ESS_WARN:g}) -- "
                f"raise --sir-oversample to stabilise."
            )

    if jobs <= 1:
        for cell in jobs_list:
            _store(*chain_worker(cell))
    else:
        with Pool(jobs) as pool:
            for result in pool.imap_unordered(
                chain_worker, jobs_list,
                chunksize=max(1, len(jobs_list) // (jobs * 4)),
            ):
                _store(*result)

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_file, pops)
    info(
        f"  [done] saved {cache_file.name}: shape={pops.shape}, "
        f"wall={time.time() - t0:.1f}s"
        + (f", low-ESS={low_ess_count}" if low_ess_count else "")
    )
    return cache_file


def _lookup_argmin_beta(
    *,
    model: FitnessModel,
    pstr: str,
    n_ints: int,
    beta_grid: np.ndarray,
) -> Dict[str, Tuple[float, float, int]]:
    """Read the JSD-sweep cache and return argmin-β per matching ScaleType.

    Returns ``{scale_type: (β_value, jsd_mean_at_argmin, β_index)}``.
    Raises FileNotFoundError if the JSD cache for the cell is missing —
    telling the user which `pipeline.py genpop_jsd` invocation to run.
    """
    fitness_name = model.fitness_name or model.name
    hyp_name = model.hypothesis_name or model.name
    cache_key = f"{fitness_name}__{pstr}__{hyp_name}__n{n_ints}"
    path = cache_path("genpop_jsd", cache_key, ext="npy")
    if not path.exists():
        raise FileNotFoundError(
            f"missing genpop_jsd cache: {path}\n"
            f"run: python pipeline.py genpop_jsd --only {fitness_name} "
            f"--n-ints {n_ints} (and supply --params if needed)"
        )
    jsd_arr = np.load(path)
    matching = matching_scale_types(model)
    if jsd_arr.ndim != 3 or jsd_arr.shape[0] != len(matching) \
            or jsd_arr.shape[1] != len(beta_grid):
        raise ValueError(
            f"genpop_jsd cache {path.name} has shape {jsd_arr.shape}, "
            f"expected ({len(matching)}, {len(beta_grid)}, 2)"
        )
    out: Dict[str, Tuple[float, float, int]] = {}
    for i, st in enumerate(matching):
        means = jsd_arr[i, :, 0]
        if not np.isfinite(means).any():
            raise ValueError(
                f"all JSD-mean values NaN for {fitness_name} × {hyp_name} "
                f"params={pstr} ScaleType={st}"
            )
        bi = int(np.nanargmin(means))
        out[st] = (float(beta_grid[bi]), float(means[bi]), bi)
    return out


def save_populations(
    *,
    model: FitnessModel,
    params: Dict[str, Any],
    n_ints: int,
    beta: Optional[float] = None,
    beta_index: Optional[int] = None,
    nrep: int = _NREP_DEFAULT,
    n_scales: int = _N_SCALES_DEFAULT,
    bias_ints: bool = _BIAS_INTS_DEFAULT,
    sir_oversample: int = _SIR_OVERSAMPLE_DEFAULT,
    jobs: int = 1,
    redo: bool = False,
) -> List[Path]:
    """Generate and cache populations for one ``(model × params × n_ints)``.

    β is chosen by one of three modes:

      * ``beta`` given          → save one cell at that literal β
      * ``beta_index`` given    → save one cell at ``beta_grid[index]``
      * neither given           → auto: read the JSD-sweep cache and save
                                  one cell per matching ScaleType at its
                                  argmin-β

    Passing both ``beta`` and ``beta_index`` raises ValueError.

    Output: ``Cache/genpop_save/{...}__b{β}.npy`` of shape
    ``(nrep, n_scales, n_ints)`` float32 per saved cell.  In auto mode, two
    ScaleTypes that resolve to the same β share one file (the second is
    skipped, not overwritten).

    Returns the list of saved (or reused) cache paths.
    """
    if beta is not None and beta_index is not None:
        raise ValueError(
            "save_populations: pass at most one of `beta` or `beta_index`; "
            "omit both to auto-pick argmin-β per matching ScaleType."
        )

    # Validate hypothesis routing up front (matching_scale_types raises a
    # clear KeyError if the hypothesis isn't supported).
    matching_scale_types(model)

    combo = _resolve_params(model, params)
    pstr = _params_str(model, combo)
    n_ints = int(n_ints)
    beta_grid = genpop_beta_grid().astype(float)

    fitness_name = model.fitness_name or model.name
    hyp_name = model.hypothesis_name or model.name

    explicit = (beta is not None) or (beta_index is not None)
    saved: List[Path] = []
    with stage(f"genpop_save[{fitness_name} × {hyp_name}]"):
        if explicit:
            if beta_index is not None:
                bi = int(beta_index)
                if not (0 <= bi < len(beta_grid)):
                    raise IndexError(
                        f"beta_index={bi} out of range [0,{len(beta_grid)})"
                    )
                beta_val = float(beta_grid[bi])
            else:
                beta_val = float(beta)
            beta_label = _beta_str(beta_val, beta_grid)
            info(
                f"[genpop_save] explicit β: {fitness_name} {pstr} × "
                f"{hyp_name} n_ints={n_ints} β={beta_label}"
            )
            saved.append(_save_one_cell(
                model=model, params=combo, n_ints=n_ints,
                beta=beta_val, beta_label=beta_label,
                nrep=nrep, n_scales=n_scales, bias_ints=bias_ints,
                sir_oversample=sir_oversample, jobs=jobs, redo=redo,
            ))
        else:
            matching = matching_scale_types(model)
            info(
                f"[genpop_save] auto-β for {fitness_name} {pstr} × "
                f"{hyp_name} n_ints={n_ints}: "
                f"matching ScaleTypes={list(matching)}"
            )
            argmin_by_st = _lookup_argmin_beta(
                model=model, pstr=pstr, n_ints=n_ints, beta_grid=beta_grid,
            )
            for st in matching:
                beta_val, jsd_val, bi = argmin_by_st[st]
                info(
                    f"  [plan] ScaleType={st}: argmin-β = "
                    f"{_beta_str(beta_val, beta_grid)} "
                    f"(β_index={bi}, JSD_mean={jsd_val:.4f})"
                )
            # Two ScaleTypes can resolve to the same β cell — we save once
            # and re-use the file rather than overwriting (collisions are
            # noisy in the log but otherwise harmless).
            seen: Dict[str, str] = {}
            for st in matching:
                beta_val, _, _ = argmin_by_st[st]
                beta_label = _beta_str(beta_val, beta_grid)
                if beta_label in seen:
                    info(
                        f"  [reuse] ScaleType={st}: β={beta_label} matches "
                        f"{seen[beta_label]} -- single file covers both"
                    )
                    continue
                seen[beta_label] = st
                saved.append(_save_one_cell(
                    model=model, params=combo, n_ints=n_ints,
                    beta=beta_val, beta_label=beta_label,
                    nrep=nrep, n_scales=n_scales, bias_ints=bias_ints,
                    sir_oversample=sir_oversample, jobs=jobs, redo=redo,
                ))
    return saved

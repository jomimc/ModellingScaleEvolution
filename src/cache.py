"""Per-stage, per-model cache with `--redo` semantics.

Every long-lived intermediate the pipeline produces is keyed by
``(stage, key)`` and lives under ``Cache/<stage>/<key>.<ext>``.  The
single read/write API is ``load_or_compute``: on a hit it returns the
cached object; on a miss (or ``redo=True``) it calls ``fn()`` and
writes the result.

Layout under ``Cache/`` (current as of Stage 2 of the rewrite):

    empirical/all_scales.pkl                — concatenated empirical scales
    precompute/<fitness>.npy                   — one fitness table per fitness fn
    figdata/<builder>.npz                   — derived empirical stats for figures
    Z/<model>__n<N>/batch_*.npy             — Python MC log Z' batches
    Z_cpp/<model>__n<N>/batch_*.npy         — C++ MC log Z' batches
    Z_M_only/<scale_type>__n<N>__<src>/     — M_only Z' batches
    score/<model>.npy                       — per-empirical-scale fitness arrays
    compare/<fitness>__<comparison>__...pkl    — LLR aggregate per comparison
    genpop_jsd/                             — MH/SIR sweep + JSD vs empirical
    genpop_save/                            — saved MH/SIR populations
    genpop_pop/<cell>/batch_*.npz           — annealed-SMC populations (int16)
    figs/                                   — rendered PDFs

Cache behaviour rules:
  - ``--redo`` overwrites the targeted file in place.  It NEVER deletes.
  - ``--redo`` does NOT cascade upstream (see CLAUDE.md and
    ``never_clear_cache_unprompted.md`` in the memory store).
  - There is no ``clear()`` function on purpose — see the note at the
    bottom of this file.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

import config  # read config.PATH_CACHE live (honours `apply_path_overrides`)
from log import info


VALID_STAGES = (
    "empirical",
    "precompute",
    "Z",
    "Z_cpp",
    "figdata",
    "figs",
    "genpop_jsd",
    "genpop_save",
    "genpop_pop",
    "genpop_pop_cpp",
    "genpop_jsd_fit",
    "Z_M_only",
    # `score` holds per-empirical-scale fitness arrays written by
    # `per_scale_evidence.empirical_fitness.empirical_fitness`.  Kept under
    # this name (rather than folded into `per_scale_evidence`) to
    # preserve the existing `Cache/score/` files.
    "score",
    "compare",
    "nulls",
    "summary",
    "step_density",
    "step_density_M_only",
    "step_density_IS_only",
    "scale_degree_density",
    "scale_degree_density_M_only",
    "scale_degree_density_IS_only",
)


def stage_dir(stage: str) -> Path:
    """Return ``Cache/<stage>/``, creating it on demand.

    Raises if ``stage`` isn't in ``VALID_STAGES`` — typos here would
    otherwise scatter cache files under unintended directories that
    nothing later reads.
    """
    if stage not in VALID_STAGES:
        raise ValueError(f"unknown stage {stage!r}; expected one of {VALID_STAGES}")
    d = config.PATH_CACHE / stage
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_path(stage: str, key: str, ext: str = "npy") -> Path:
    """Path to a single cache file ``Cache/<stage>/<key>.<ext>``."""
    return stage_dir(stage) / f"{key}.{ext}"


def _load(path: Path) -> Any:
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False)
    if path.suffix == ".pkl":
        with open(path, "rb") as fh:
            return pickle.load(fh)
    if path.suffix == ".json":
        with open(path) as fh:
            return json.load(fh)
    raise ValueError(f"unknown cache extension {path.suffix!r}")


def _save(path: Path, obj: Any, dtype: Optional[str] = None) -> None:
    if path.suffix == ".npy":
        arr = np.asarray(obj)
        if dtype is not None and arr.dtype != np.dtype(dtype):
            arr = arr.astype(dtype, copy=False)
        np.save(path, arr, allow_pickle=False)
    elif path.suffix == ".pkl":
        with open(path, "wb") as fh:
            pickle.dump(obj, fh)
    elif path.suffix == ".json":
        with open(path, "w") as fh:
            json.dump(obj, fh, indent=2, default=str)
    else:
        raise ValueError(f"unknown cache extension {path.suffix!r}")


def load_or_compute(
    stage: str,
    key: str,
    fn: Callable[[], Any],
    *,
    redo: bool = False,
    dtype: Optional[str] = None,
    ext: str = "npy",
) -> Any:
    """Return cached object for (stage, key), computing via `fn()` if missing.

    Cache hits are silent — the only thing worth saying about a cached
    result is that it was used, and if everything is cached that turns
    into pure noise.  When a recompute is needed (cache missing, or
    ``redo=True``), `fn()` is expected to announce its own work via
    `log.stage(...)`.  We say nothing here.
    """
    path = cache_path(stage, key, ext=ext)
    if path.exists() and not redo:
        return _load(path)
    obj = fn()
    _save(path, obj, dtype=dtype)
    return obj


# NOTE: A `clear()` function used to live here.  It has been removed
# deliberately — the cache must never be deleted.  `--redo` semantics
# are implemented by `load_or_compute(..., redo=True)`, which overwrites
# the target file in place.  See memory:
#   never_clear_cache_unprompted.md

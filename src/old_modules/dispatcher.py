"""Multiprocessing dispatcher for the null-distribution stage.

Each worker handles one pool (comparison_family × scale_type × region).
Within a worker all requested cost functions are scored serially.  For
the harmony family the pool is scored twice (H_only + H_IS Z' tables)
using the same pseudo-scales.

Cache semantics
---------------
A ``.npy`` file represents all 6 cost functions for that
(comparison, scale_type, mode).  For "regions" mode all regions for
one (comparison_family, scale_type) are stacked into one file.
A file's existence is treated as "this (comparison, scale_type, mode)
is fully computed."  Partial writes are not supported.
"""
from __future__ import annotations

import os
import time
from collections import defaultdict
from multiprocessing import Pool as MPPool
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import LLR_COST_ORDER
from log import info, warn

from .cache import (
    build_summary,
    null_npy_path,
    save_null_array,
    save_regions_sidecar,
    save_summary,
)
from .jobs import PoolSpec, list_pool_specs
from .scorer import compute_pool_null


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def _worker(args: Tuple) -> Tuple[PoolSpec, Dict[str, np.ndarray]]:
    """Entry point for one pool worker; returns (spec, result_dict)."""
    spec, B, z_policy, cost_names = args
    result = compute_pool_null(spec, B, z_policy=z_policy, cost_names=cost_names)
    return spec, result


# ---------------------------------------------------------------------------
# Skip-detection helpers
# ---------------------------------------------------------------------------

def _output_comparisons(comparison_family: str) -> List[str]:
    """The comparison names that a pool family writes."""
    if comparison_family == "m_vs_mh":
        return ["m_vs_mh"]
    return ["m_vs_h", "m_vs_his"]


def _file_exists(comparison: str, scale_type: str, mode: str) -> bool:
    return null_npy_path(comparison, scale_type, mode).exists()


def _pool_is_done(spec: PoolSpec, mode: str) -> bool:
    """True if the output file(s) for this pool already exist on disk."""
    file_mode = "all" if spec.region is None else "regions"
    return all(
        _file_exists(comp, spec.scale_type, file_mode)
        for comp in _output_comparisons(spec.comparison_family)
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run(
    mode: str = "all",
    *,
    nrep: int = 10_000,
    comparison_filter: Optional[List[str]] = None,
    cost_filter: Optional[List[str]] = None,
    scale_type_filter: Optional[List[str]] = None,
    jobs: Optional[int] = None,
    redo: bool = False,
    z_policy: str = "default",
) -> None:
    """Compute null distributions and write to ``Cache/nulls/``.

    Parameters
    ----------
    mode : {"all", "regions"}
        "all"     — 18 m_vs_mh + 36 harmony null distributions.
        "regions" — region-specific m_vs_mh nulls only.
    nrep : int, default 10 000
        Bootstrap replicate count per pool.
    comparison_filter : list[str], optional
        Restrict to {"m_vs_mh", "m_vs_h", "m_vs_his"} subset.
    cost_filter : list[str], optional
        Restrict to a subset of LLR_COST_ORDER cost names.
    scale_type_filter : list[str], optional
        Restrict to {"Vocal", "Instrumental", "Theory"} subset.
    jobs : int, optional
        Worker pool size.  Default: ``min(n_pools, cpu_count // 2)``.
    redo : bool, default False
        Overwrite existing output files.
    z_policy : str, default "default"
        Z' source policy forwarded to z_source.resolve_z_source.
    """
    cost_names: List[str] = (
        [c for c in LLR_COST_ORDER if c in set(cost_filter)]
        if cost_filter else list(LLR_COST_ORDER)
    )
    if not cost_names:
        info("nulls: no costs selected after filtering; nothing to do.")
        return

    all_pools = list_pool_specs(
        mode,
        comparison_filter=comparison_filter,
        scale_type_filter=scale_type_filter,
    )
    if not all_pools:
        info("nulls: no pools selected; nothing to do.")
        return

    n_nulls = sum(
        len(cost_names) * len(_output_comparisons(p.comparison_family))
        for p in all_pools
    )
    info(
        f"nulls: {len(all_pools)} pool(s) enumerated → {n_nulls} null "
        f"distributions (nrep={nrep}, mode={mode!r}, z_policy={z_policy!r})."
    )

    # Filter to pools that still need work.
    pools_to_run = [p for p in all_pools if redo or not _pool_is_done(p, mode)]
    n_skip = len(all_pools) - len(pools_to_run)
    if n_skip:
        info(f"  skipping {n_skip} pool(s) (output files exist; pass --redo to recompute).")
    if not pools_to_run:
        info("nulls: all outputs already exist.")
        return
    info(f"  running {len(pools_to_run)} pool(s).")

    n_jobs = jobs if jobs is not None else max(1, os.cpu_count() // 2)
    n_jobs = min(n_jobs, len(pools_to_run))
    info(f"nulls: worker pool size = {n_jobs}.")

    worker_args = [(spec, nrep, z_policy, cost_names) for spec in pools_to_run]

    t_start = time.time()
    results: List[Tuple[PoolSpec, Dict[str, np.ndarray]]] = []

    if n_jobs <= 1:
        for i, args in enumerate(worker_args):
            spec = pools_to_run[i]
            pool_label = (
                f"{spec.comparison_family}/{spec.scale_type}/"
                f"{'all' if spec.region is None else spec.region}"
            )
            info(f"nulls: starting pool [{i + 1}/{len(pools_to_run)}] {pool_label}")
            t_pool = time.time()
            res = _worker(args)
            info(
                f"nulls: finished pool {pool_label} in {time.time() - t_pool:.1f}s"
            )
            results.append(res)
    else:
        with MPPool(processes=n_jobs, maxtasksperchild=1) as pool:
            for i, res in enumerate(pool.imap_unordered(_worker, worker_args)):
                spec = res[0]
                pool_label = (
                    f"{spec.comparison_family}/{spec.scale_type}/"
                    f"{'all' if spec.region is None else spec.region}"
                )
                info(
                    f"nulls: pool [{i + 1}/{len(pools_to_run)}] done — {pool_label}"
                )
                results.append(res)

    _write_cache(results, mode, nrep, cost_names, z_policy)
    info(f"nulls: stage complete in {time.time() - t_start:.1f}s.")


# ---------------------------------------------------------------------------
# Cache writing
# ---------------------------------------------------------------------------

def _write_cache(
    results: List[Tuple[PoolSpec, Dict[str, np.ndarray]]],
    mode: str,
    nrep: int,
    cost_names: List[str],
    z_policy: str,
) -> None:
    """Write null arrays and summary JSON to Cache/nulls/."""
    if mode == "all":
        _write_all(results, nrep, cost_names, z_policy)
    else:
        _write_regions(results, nrep, cost_names, z_policy)


def _write_all(
    results: List[Tuple[PoolSpec, Dict[str, np.ndarray]]],
    nrep: int,
    cost_names: List[str],
    z_policy: str,
) -> None:
    """Write "all"-mode results: one (6, nrep) .npy per (comparison, scale_type)."""
    written: List[str] = []
    for spec, res_dict in results:
        for out_key, arr in res_dict.items():
            path = save_null_array(arr, out_key, spec.scale_type, "all")
            written.append(path.name)
            summary = build_summary(
                arr, out_key, spec.scale_type, "all",
                B=nrep, k=spec.k, cost_names=cost_names, z_policy=z_policy,
            )
            save_summary(summary, out_key, spec.scale_type, "all")
    info(f"nulls: wrote {len(written)} file(s): {written}")


def _write_regions(
    results: List[Tuple[PoolSpec, Dict[str, np.ndarray]]],
    nrep: int,
    cost_names: List[str],
    z_policy: str,
) -> None:
    """Write "regions"-mode results.

    All regions for one (comparison, scale_type) are stacked into a
    single (n_reg, 6, nrep) array plus a JSON sidecar listing region
    names in axis-0 order.
    """
    # Group: {(out_key, scale_type): [(region, k, arr)]}
    grouped: Dict[Tuple[str, str], List[Tuple[str, int, np.ndarray]]] = defaultdict(list)
    for spec, res_dict in results:
        for out_key, arr in res_dict.items():
            grouped[(out_key, spec.scale_type)].append(
                (spec.region, spec.k, arr)
            )

    written: List[str] = []
    for (comparison, scale_type), entries in grouped.items():
        entries.sort(key=lambda x: x[0])  # alphabetical region order
        region_names = [reg for reg, _k, _ in entries]
        stacked = np.stack([arr for _, _, arr in entries], axis=0)  # (n_reg, 6, nrep)

        path = save_null_array(stacked, comparison, scale_type, "regions")
        written.append(path.name)
        save_regions_sidecar(region_names, comparison, scale_type)

        # Summary: one entry per region with null CI quantiles.
        region_summaries = []
        for i, (reg, k_reg, _) in enumerate(entries):
            costs_summary = {}
            for c_idx, cn in enumerate(cost_names):
                row = stacked[i, c_idx]
                q = np.nanquantile(row, [0.025, 0.50, 0.975])
                costs_summary[cn] = {
                    "null_q025":   float(q[0]),
                    "null_median": float(q[1]),
                    "null_q975":   float(q[2]),
                    # Observed bar_ell_obs for single-region is not in the
                    # compare cache (compare only computes the "all" value).
                    # Leave empty; see Section 6.2 of the task spec.
                    "bar_ell_obs": None,
                }
            region_summaries.append({"region": reg, "k": k_reg, "costs": costs_summary})

        summary = {
            "comparison": comparison,
            "scale_type": scale_type,
            "mode": "regions",
            "B": nrep,
            "z_policy": z_policy,
            "cost_order": list(cost_names),
            "regions": region_summaries,
        }
        save_summary(summary, comparison, scale_type, "regions")

    info(f"nulls: wrote {len(written)} regions file(s): {written}")

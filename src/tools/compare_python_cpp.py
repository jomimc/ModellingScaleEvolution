"""Compare pooled log Z' arrays between Python (`Cache/Z/`) and C++
(`Cache/Z_cpp/`) for a set of (fitness × hypothesis × n_ints) cells.

For each matching cell, pool batches via log-mean-exp (sample-count
weighted) on both sides and report:

    - K_py / K_cpp:    number of batches available
    - max |Δ| (mean-units): worst per-cell discrepancy in log Z' units
    - median |Δ| / σ_MC:    median discrepancy normalised by Python's
                            per-cell MC SE (so values ≪ 1 mean agreement
                            within MC noise)
    - worst cell coordinates (β index, param flat index)

A clean run produces median |Δ|/σ ≲ 1 for every cell.

Usage:
    python tools/compare_python_cpp.py \\
        --fitness H_GFO --hypothesis MH_default,MH_octave,...
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from config import PATH_CACHE, load_defaults, select_runs


PATH_Z_PY = PATH_CACHE / "Z"
PATH_Z_CPP = PATH_CACHE / "Z_cpp"


def _pool_logmeanexp(arrs: list[np.ndarray]) -> np.ndarray:
    """Pool a list of per-batch log Z' arrays by log-mean-exp."""
    if not arrs:
        return None
    stacked = np.stack([a.astype(np.float64) for a in arrs], axis=0)
    m = np.max(stacked, axis=0, keepdims=True)
    m = np.where(np.isneginf(m), 0.0, m)
    pooled = np.log(np.mean(np.exp(stacked - m), axis=0)) + np.squeeze(m, axis=0)
    return pooled


def _list_batches(d: Path) -> list[Path]:
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir()
                  if p.name.startswith("batch_") and p.suffix == ".npy")


def _pool_dir(d: Path) -> tuple[np.ndarray | None, np.ndarray | None, int]:
    """Returns (pooled_logZ, per_cell_se, K_batches)."""
    paths = _list_batches(d)
    if not paths:
        return None, None, 0
    arrs = [np.load(p) for p in paths]
    pooled = _pool_logmeanexp(arrs)
    # Per-cell SE estimate: std across batches / sqrt(K).  Crude but
    # sufficient for "within MC noise" calls.
    stacked = np.stack([a.astype(np.float64) for a in arrs], axis=0)
    se = np.std(stacked, axis=0, ddof=1) / np.sqrt(len(arrs)) \
        if len(arrs) > 1 else np.full(pooled.shape, np.nan)
    return pooled, se, len(arrs)


def _compare_one(py_dir: Path, cpp_dir: Path) -> dict | None:
    py_pool, py_se, k_py = _pool_dir(py_dir)
    cpp_pool, _,    k_cpp = _pool_dir(cpp_dir)
    if py_pool is None or cpp_pool is None:
        return None
    if py_pool.shape != cpp_pool.shape:
        return {"shape_mismatch": (py_pool.shape, cpp_pool.shape)}

    diff = py_pool - cpp_pool
    abs_diff = np.abs(diff)

    finite = np.isfinite(py_pool) & np.isfinite(cpp_pool)
    n_finite = int(finite.sum())
    if n_finite == 0:
        return None

    # Normalise diff by Python SE where SE is meaningful (>0, finite).
    have_se = finite & np.isfinite(py_se) & (py_se > 0)
    rel = np.where(have_se, abs_diff / np.maximum(py_se, 1e-300), np.nan)

    worst_idx = np.unravel_index(
        int(np.nanargmax(np.where(finite, abs_diff, -np.inf))),
        abs_diff.shape,
    )

    return {
        "k_py": k_py,
        "k_cpp": k_cpp,
        "shape": tuple(py_pool.shape),
        "n_finite": n_finite,
        "max_abs_diff": float(abs_diff[finite].max()),
        "mean_abs_diff": float(abs_diff[finite].mean()),
        "median_rel": float(np.nanmedian(rel)) if np.isfinite(rel).any() else float("nan"),
        "max_rel": float(np.nanmax(rel)) if np.isfinite(rel).any() else float("nan"),
        "worst_idx": worst_idx,
        "py_at_worst": float(py_pool[worst_idx]),
        "cpp_at_worst": float(cpp_pool[worst_idx]),
        "py_se_at_worst": float(py_se[worst_idx]),
    }


def main() -> None:
    """Compare pooled log Z' from Python and C++ backends; report discrepancy metrics."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fitness", required=True,
                    help="comma-separated fitness-function names")
    ap.add_argument("--hypothesis", required=True,
                    help="comma-separated hypothesis names")
    ap.add_argument("--n-ints", dest="n_ints", default=None,
                    help="comma-separated subset (default: all from yaml)")
    args = ap.parse_args()

    fitnesses = [x.strip() for x in args.fitness.split(",")]
    hyps = [x.strip() for x in args.hypothesis.split(",")]
    runs = select_runs(fitnesses, hyps)
    defaults = load_defaults()
    n_ints_list = (
        [int(x) for x in args.n_ints.split(",")] if args.n_ints
        else defaults.n_ints
    )

    print(f"{'cell':55s}  {'K_py':>4s} {'K_cpp':>5s}  {'max|Δ|':>10s}  "
          f"{'med|Δ|/σ':>9s}  {'max|Δ|/σ':>9s}  worst (β_idx, p_idx)")
    print("-" * 130)

    n_total = 0
    n_within = 0
    for m in runs:
        for n in n_ints_list:
            cell = f"{m.name}__n{n}"
            py = PATH_Z_PY / cell
            cpp = PATH_Z_CPP / cell
            res = _compare_one(py, cpp)
            n_total += 1
            if res is None:
                print(f"{cell:55s}   missing ({py.is_dir()}/{cpp.is_dir()})")
                continue
            if "shape_mismatch" in res:
                print(f"{cell:55s}   shape mismatch {res['shape_mismatch']}")
                continue
            within = res["median_rel"] < 2.0
            n_within += int(within)
            flag = "  " if within else "!!"
            print(f"{flag}{cell:53s}  "
                  f"{res['k_py']:>4d} {res['k_cpp']:>5d}  "
                  f"{res['max_abs_diff']:>10.4g}  "
                  f"{res['median_rel']:>9.3f}  "
                  f"{res['max_rel']:>9.3f}  "
                  f"{res['worst_idx']}")
    print("-" * 130)
    print(f"Cells comparable: {n_within}/{n_total}  "
          f"(median |Δ|/σ < 2 in each)")


if __name__ == "__main__":
    main()

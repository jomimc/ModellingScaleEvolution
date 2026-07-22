"""Thin Python wrapper around the C++ binaries (`cpp/build/{zprime,genpop}`).

Used by `pipeline.py {normalize,genpop_jsd} --backend cpp`.  Replaces what
`cpp_normalize.sh` used to do; the bash script remains on disk for any
external callers still sourcing it but pipeline.py no longer needs it.

Two entry points, both run the export → build → per-cell binary loop:

    run_cpp_normalize(fitness_names, hyp_names, *,
                      n_ints_list, n_batches, n_scales, nrep,
                      jobs, redo)

    run_cpp_genpop(fitness_names, hyp_names, *,
                   n_ints_list, params_subset,
                   nrep, n_scales, sir_oversample,
                   bias_ints, save_populations,
                   jobs, redo)

`jobs` is forwarded as OMP_NUM_THREADS to the binary; the binaries
parallelise via OpenMP internally and ignore Python's multiprocessing
pool size.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Optional, Sequence

_SRC = Path(__file__).resolve().parent
_CPP_DIR = _SRC / "cpp"
_BUILD_DIR = _CPP_DIR / "build"

_BINARIES = {
    "zprime":                _BUILD_DIR / "zprime",
    "genpop":                _BUILD_DIR / "genpop",
    "step_density":          _BUILD_DIR / "step_density",
    "scale_degree_density":  _BUILD_DIR / "scale_degree_density",
    "population":            _BUILD_DIR / "population",
}


def _build_if_missing(binary: str) -> Path:
    """Configure and build cpp/build/{binary} via cmake if absent."""
    if binary not in _BINARIES:
        raise KeyError(f"unknown cpp binary {binary!r}; known: {list(_BINARIES)}")
    path = _BINARIES[binary]
    if path.exists() and os.access(path, os.X_OK):
        return path
    print(f"[cpp_backend] {binary} binary not present; building...")
    subprocess.run(
        ["cmake", "-S", str(_CPP_DIR), "-B", str(_BUILD_DIR),
         "-DCMAKE_BUILD_TYPE=Release"],
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", str(_BUILD_DIR), "-j"],
        check=True,
    )
    if not path.exists():
        raise RuntimeError(f"cpp build finished but {path} is still missing")
    return path


def _run_binary_per_cell(
    binary_path: Path,
    cell_dirs: Sequence[Path],
    *,
    threads: int,
) -> int:
    """Invoke the binary once per cell dir.  Returns number of cells run.

    Skips dirs without manifest.txt (debris from a crashed export, or
    empirical-skip cells the exporter chose not to populate).
    """
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(max(1, int(threads)))

    n_ran = 0
    for d in cell_dirs:
        if not d.is_dir():
            continue
        if not (d / "manifest.txt").exists():
            continue
        print(f"[cpp_backend] {binary_path.name}  {d}")
        subprocess.run(
            [str(binary_path), str(d)],
            check=True,
            env=env,
        )
        n_ran += 1
    return n_ran


def _csv(items: Iterable) -> str:
    return ",".join(str(x) for x in items)


def _run_export(script_path: Path, args: list[str]) -> None:
    print(f"[cpp_backend] export  {script_path.name}  {' '.join(args)}")
    subprocess.run(
        [sys.executable, str(script_path), *args],
        check=True,
        cwd=str(_SRC),
    )


# ---------------------------------------------------------------------------
# normalize (Z')
# ---------------------------------------------------------------------------

def run_cpp_normalize(
    fitness_names: Sequence[str],
    hyp_names: Sequence[str],
    *,
    n_ints_list: Optional[Sequence[int]] = None,
    n_batches: Optional[int] = None,
    n_scales: Optional[int] = None,
    nrep: Optional[int] = None,
    jobs: int = 8,
    redo: bool = False,
) -> None:
    """Build/refresh `Cache/Z_cpp/` for the requested (fitness × hyp) cells.

    Mirrors `cpp_normalize.sh` but driven from Python so callers can
    share a single CLI surface.
    """
    from tools.export_for_cpp import PATH_Z_CPP

    binary = _build_if_missing("zprime")

    # --- Export inputs (manifests + shared inputs) ---------------------
    export_script = _SRC / "tools" / "export_for_cpp.py"
    export_args = ["--fitness", _csv(fitness_names), "--hypothesis", _csv(hyp_names)]
    if n_ints_list:
        export_args += ["--n-ints", _csv(n_ints_list)]
    if n_batches is not None:
        export_args += ["--n-batches", str(int(n_batches))]
    if n_scales is not None:
        export_args += ["--n-scales", str(int(n_scales))]
    if nrep is not None:
        export_args += ["--nrep", str(int(nrep))]
    if redo:
        export_args += ["--redo"]
    _run_export(export_script, export_args)

    # --- Run zprime per cell ------------------------------------------
    matched: list[Path] = []
    for c in fitness_names:
        for h in hyp_names:
            if n_ints_list:
                for n in n_ints_list:
                    d = PATH_Z_CPP / f"{c}__{h}__n{int(n)}"
                    if d.is_dir():
                        matched.append(d)
            else:
                matched.extend(PATH_Z_CPP.glob(f"{c}__{h}__n*"))

    n_ran = _run_binary_per_cell(
        binary, sorted(set(matched)), threads=jobs,
    )
    if n_ran == 0:
        sys.exit("[cpp_backend] error: no Z_cpp cells were processed")
    print(f"[cpp_backend] normalize done; ran {n_ran} cell(s)")


# ---------------------------------------------------------------------------
# genpop_jsd
# ---------------------------------------------------------------------------

def run_cpp_genpop(
    fitness_names: Sequence[str],
    hyp_names: Sequence[str],
    *,
    n_ints_list: Sequence[int],
    params_subset: Optional[str] = None,
    nrep: int = 10,
    n_scales: int = 10000,
    sir_oversample: int = 10,
    bias_ints: bool = True,
    save_populations: bool = False,
    jobs: int = 8,
    redo: bool = False,
) -> None:
    """Build/refresh `Cache/genpop_jsd_cpp/` for the requested cells."""
    from tools.export_for_cpp_genpop import PATH_GENPOP_CPP

    binary = _build_if_missing("genpop")

    # --- Export inputs -------------------------------------------------
    export_script = _SRC / "tools" / "export_for_cpp_genpop.py"
    export_args = [
        "--fitness", _csv(fitness_names),
        "--hypothesis", _csv(hyp_names),
        "--n-ints", _csv(n_ints_list),
        "--nrep", str(int(nrep)),
        "--n-scales", str(int(n_scales)),
        "--sir-oversample", str(int(sir_oversample)),
    ]
    if params_subset:
        export_args += ["--params", params_subset]
    if bias_ints:
        export_args += ["--bias-ints"]
    else:
        export_args += ["--no-bias-ints"]
    if save_populations:
        export_args += ["--save-populations"]
    if redo:
        export_args += ["--redo"]
    _run_export(export_script, export_args)

    # --- Run genpop per cell ------------------------------------------
    matched: list[Path] = []
    for c in fitness_names:
        for h in hyp_names:
            for n in n_ints_list:
                # No exhaustive params filter here; the exporter already
                # restricted to params_subset.  Glob anything matching
                # the fitness/hyp/n_ints prefix.
                pattern = f"{c}__*__{h}__n{int(n)}"
                matched.extend(PATH_GENPOP_CPP.glob(pattern))

    n_ran = _run_binary_per_cell(
        binary, sorted(set(matched)), threads=jobs,
    )
    if n_ran == 0:
        sys.exit("[cpp_backend] error: no genpop_jsd_cpp cells were processed")
    print(f"[cpp_backend] genpop_jsd done; ran {n_ran} cell(s)")


# ---------------------------------------------------------------------------
# step_density
# ---------------------------------------------------------------------------

def run_cpp_step_density(
    fitness_names: Sequence[str],
    hyp_families: Sequence[str],
    scale_types: Sequence[str],
    *,
    n_ints_list: Optional[Sequence[int]] = None,
    n_batches: Optional[int] = None,
    n_scales: Optional[int] = None,
    nrep: Optional[int] = None,
    jobs: int = 8,
    redo: bool = False,
) -> None:
    """Build/refresh step_density cell dirs for the requested cells.

    Runs export_for_cpp_step_density.py then invokes the step_density
    binary once per cell directory.
    """
    from tools.export_for_cpp_step_density import (
        PATH_STEP_DENSITY_CPP,
        PATH_STEP_DENSITY_M_CPP,
        PATH_STEP_DENSITY_IS_CPP,
        _HYP_FAMILIES,
    )

    binary = _build_if_missing("step_density")

    export_script = _SRC / "tools" / "export_for_cpp_step_density.py"
    export_args   = []
    if fitness_names:
        export_args += ["--fitness", _csv(fitness_names)]
    if hyp_families:
        export_args += ["--hypothesis", _csv(hyp_families)]
    if scale_types:
        export_args += ["--scale-type", _csv(scale_types)]
    if n_ints_list:
        export_args += ["--n-ints", _csv(n_ints_list)]
    if n_batches is not None:
        export_args += ["--n-batches", str(int(n_batches))]
    if n_scales is not None:
        export_args += ["--n-scales", str(int(n_scales))]
    if nrep is not None:
        export_args += ["--nrep", str(int(nrep))]
    if redo:
        export_args += ["--redo"]
    _run_export(export_script, export_args)

    # Glob cell dirs.
    matched: list[Path] = []
    has_m_only  = "M_only"  in hyp_families
    has_is_only = "IS_only" in hyp_families
    fitness_based_hyps = [h for h in hyp_families if h not in ("M_only", "IS_only")]

    for st in scale_types:
        if has_m_only:
            if n_ints_list:
                for n in n_ints_list:
                    d = PATH_STEP_DENSITY_M_CPP / f"M_only__{st}__n{int(n)}"
                    if d.is_dir():
                        matched.append(d)
            else:
                matched.extend(PATH_STEP_DENSITY_M_CPP.glob(f"M_only__{st}__n*"))

        if has_is_only:
            if n_ints_list:
                for n in n_ints_list:
                    d = PATH_STEP_DENSITY_IS_CPP / f"IS_only__{st}__n{int(n)}"
                    if d.is_dir():
                        matched.append(d)
            else:
                matched.extend(PATH_STEP_DENSITY_IS_CPP.glob(f"IS_only__{st}__n*"))

        for hyp in fitness_based_hyps:
            for c in fitness_names:
                hyp_with_st = f"{hyp}_{st}"
                if n_ints_list:
                    for n in n_ints_list:
                        matched.extend(
                            PATH_STEP_DENSITY_CPP.glob(f"{c}__*__{hyp_with_st}__n{int(n)}")
                        )
                else:
                    matched.extend(
                        PATH_STEP_DENSITY_CPP.glob(f"{c}__*__{hyp_with_st}__n*")
                    )

    n_ran = _run_binary_per_cell(
        binary, sorted(set(matched)), threads=jobs,
    )
    if n_ran == 0:
        # All requested cells may have been skipped (null best_params) — not an error.
        print("[cpp_backend] step_density: no cell dirs found to process (all skipped?)")
    else:
        print(f"[cpp_backend] step_density done; ran {n_ran} cell(s)")


# ---------------------------------------------------------------------------
# scale_degree_density
# ---------------------------------------------------------------------------

def run_cpp_scale_degree_density(
    fitness_names: Sequence[str],
    hyp_families: Sequence[str],
    scale_types: Sequence[str],
    *,
    beta_mode: str = "best",
    n_ints_list: Optional[Sequence[int]] = None,
    n_batches: Optional[int] = None,
    n_scales: Optional[int] = None,
    nrep: Optional[int] = None,
    jobs: int = 8,
    redo: bool = False,
) -> None:
    """Build/refresh scale_degree_density cell dirs for the requested cells.

    Runs export_for_cpp_scale_degree_density.py then invokes the
    scale_degree_density binary once per cell directory.
    """
    from tools.export_for_cpp_scale_degree_density import (
        PATH_SCALE_DEG_CPP,
        PATH_SCALE_DEG_M_CPP,
        PATH_SCALE_DEG_IS_CPP,
        _HYP_FAMILIES,
    )

    binary = _build_if_missing("scale_degree_density")

    export_script = _SRC / "tools" / "export_for_cpp_scale_degree_density.py"
    export_args   = ["--beta-mode", beta_mode]
    if fitness_names:
        export_args += ["--fitness", _csv(fitness_names)]
    if hyp_families:
        export_args += ["--hypothesis", _csv(hyp_families)]
    if scale_types:
        export_args += ["--scale-type", _csv(scale_types)]
    if n_ints_list:
        export_args += ["--n-ints", _csv(n_ints_list)]
    if n_batches is not None:
        export_args += ["--n-batches", str(int(n_batches))]
    if n_scales is not None:
        export_args += ["--n-scales", str(int(n_scales))]
    if nrep is not None:
        export_args += ["--nrep", str(int(nrep))]
    if redo:
        export_args += ["--redo"]
    _run_export(export_script, export_args)

    # Glob cell dirs.
    matched: list[Path] = []
    has_m_only      = "M_only"  in hyp_families
    has_is_only     = "IS_only" in hyp_families
    fitness_based_hyps = [h for h in hyp_families if h not in ("M_only", "IS_only")]

    # Beta-mode suffix for globbing fitness-based cell dirs.
    beta_suffix = "bbest=*" if beta_mode == "best" else "bgrid"

    for st in scale_types:
        if has_m_only:
            if n_ints_list:
                for n in n_ints_list:
                    d = PATH_SCALE_DEG_M_CPP / f"M_only__{st}__n{int(n)}"
                    if d.is_dir():
                        matched.append(d)
            else:
                matched.extend(PATH_SCALE_DEG_M_CPP.glob(f"M_only__{st}__n*"))

        if has_is_only:
            if n_ints_list:
                for n in n_ints_list:
                    d = PATH_SCALE_DEG_IS_CPP / f"IS_only__{st}__n{int(n)}"
                    if d.is_dir():
                        matched.append(d)
            else:
                matched.extend(PATH_SCALE_DEG_IS_CPP.glob(f"IS_only__{st}__n*"))

        for hyp in fitness_based_hyps:
            for c in fitness_names:
                hyp_with_st = f"{hyp}_{st}"
                if n_ints_list:
                    for n in n_ints_list:
                        matched.extend(
                            PATH_SCALE_DEG_CPP.glob(
                                f"{c}__*__{hyp_with_st}__n{int(n)}__{beta_suffix}"
                            )
                        )
                else:
                    matched.extend(
                        PATH_SCALE_DEG_CPP.glob(
                            f"{c}__*__{hyp_with_st}__n*__{beta_suffix}"
                        )
                    )

    n_ran = _run_binary_per_cell(
        binary, sorted(set(matched)), threads=jobs,
    )
    if n_ran == 0:
        print(
            "[cpp_backend] scale_degree_density: "
            "no cell dirs found to process (all skipped?)"
        )
    else:
        print(f"[cpp_backend] scale_degree_density done; ran {n_ran} cell(s)")


# ---------------------------------------------------------------------------
# population (annealed-SMC cache, genpop stage 7)
# ---------------------------------------------------------------------------

def run_cpp_population_binary(
    *,
    run_dir,
    n_ints: int,
    score_row,
    betas,
    kind: str,
    is_sigma: float,
    is_L: float,
    m_I0: float,
    R_fixed: int,
    R_pool,                       # (values, probs) tuple or None
    interval_alg: str,
    fitness_sign: float,
    n_scales: int,
    oversample: int,
    sweeps: int,
    dx_max: int,
    min_step: int,
    early_stop: bool,
    distinct_floor: int,
    step_ess_floor: float,
    start_batch: int,
    n_run: int,
    jobs: int = 1,
) -> None:
    """Run the cpp ``population`` binary for one cell into ``run_dir``.

    Writes the manifest + npy inputs, then runs ``n_run`` annealed-SMC chains
    (batch indices ``start_batch..start_batch+n_run-1``).  The binary leaves
    ``cppbatch_{b:05d}_pops.npy`` (int16) + ``_meta.npy`` in ``run_dir``; the
    caller (`population_cache.build_population_cache`) reduces those to the
    distribution cache and/or persists the scales.  cpp-vs-python parity is
    distributional (gate 5).
    """
    import numpy as np

    binary = _build_if_missing("population")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    np.save(run_dir / "score_row.npy", np.asarray(score_row, dtype=np.float32))
    np.save(run_dir / "beta_grid.npy", np.asarray(betas, dtype=np.float64))
    R_pool_line = ""
    if R_pool is not None:
        vals, probs = R_pool
        pairs = np.stack(
            [np.asarray(vals, float), np.asarray(probs, float)], axis=1,
        )
        np.save(run_dir / "R_pool.npy", pairs)
        R_pool_line = "R_pool_path=R_pool.npy\n"

    manifest = (
        f"n_ints={n_ints}\n"
        f"n_scales={n_scales}\n"
        f"n_batches={n_run}\n"
        f"start_batch={start_batch}\n"
        f"oversample={oversample}\n"
        f"sweeps={sweeps}\n"
        f"dx_max={dx_max}\n"
        f"min_step={min_step}\n"
        f"kind={kind}\n"
        f"R_fixed={int(R_fixed)}\n"
        f"alg={interval_alg}\n"
        f"fitness_sign={float(fitness_sign)}\n"
        f"is_sigma={float(is_sigma)}\n"
        f"is_L={float(is_L)}\n"
        f"m_I0={float(m_I0)}\n"
        f"early_stop={1 if early_stop else 0}\n"
        f"distinct_floor={int(distinct_floor)}\n"
        f"step_ess_floor={float(step_ess_floor)}\n"
        f"score_row_path=score_row.npy\n"
        f"beta_grid_path=beta_grid.npy\n"
        + R_pool_line
    )
    manifest_path = run_dir / "manifest.txt"
    manifest_path.write_text(manifest)

    env = dict(os.environ)
    if jobs and jobs > 1:
        env["OMP_NUM_THREADS"] = str(jobs)
    subprocess.run([str(binary), str(manifest_path)], check=True, env=env)

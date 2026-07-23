"""Command-line entry point for the "Evolution of Musical Scales" analysis.

This one program runs the whole study.  It is the **only** Python
entry point: every stage is a subcommand of this script, and the
library modules it calls (``config``, ``scales``, ``normalization/``,
``compare/`` …) only expose functions — they have no ``__main__`` of
their own.  The shell script ``run_pipeline.sh`` (in the repository
root) simply calls these subcommands in order; reading it top-to-bottom
is the quickest way to see how the pieces fit together.

Running it
----------
Run the entire pipeline from the repository root::

    bash run_pipeline.sh

or run a single stage yourself, e.g.::

    python src/pipeline.py figs --main

Every stage saves its results to ``./Cache`` and, on a second run,
reuses them instead of recomputing — so re-running is cheap and only
fills in what's missing.  Add ``--redo`` to a stage to force it to
recompute (it overwrites that stage's cache in place and never deletes;
it does NOT re-run earlier stages).  A couple of stages (``normalize``,
``populations``) are very expensive — if you have the shared cache
checkpoints, don't pass them ``--redo``.

Main pipeline stages, in the order ``run_pipeline.sh`` runs them:
  prepare         load + cache the empirical scale datasets (run first)
  precompute      tabulate each harmonicity/interference model's interval
                  scores so later stages are fast
  normalize       estimate the normalising constant log Z' per
                  (harmonicity/interference model × hypothesis × scale size)
                  — the heavy step
  compare         the three headline model comparisons
                  (m_vs_mh, m_vs_h, m_vs_his)
  summary         pick best-fit parameters per model; write best_params.yaml
  step-density    score models on the steps between adjacent scale notes
  populations     simulate populations of scales evolving under each model
                  (input to Figures 3 and 4) — also expensive
  nulls           random-fitness null distributions for significance tests
  figdata         distil the cached results into per-figure summary tables
  figs            render the paper / supplement PDFs and the .tex tables

Auxiliary subcommands (not part of the default run):
  Melodic model
    melody-explore   2×2 grid of empirical step-size distributions
    melody-fit       refit the melodic model (sigma, L, I0); paste into models.yaml
    melody-fit-intervals  fit the melodic model to folk melodic-interval data
    melody-check     validate the melodic model against folk interval data
  Population sweeps (fig3 / fig4 support)
    genpop-jsd       population sweep + JSD vs empirical
    genpop-jsd-fit   best-fit selection strength β by JSD vs empirical
    genpop-save      save one cell's population to disk
  Extra scoring / diagnostics
    degree-density   like step-density, but for the scale-degree density
    step-density-eval   pool step-density cells; report LLR vs uniform baseline
    validate         diff the current log Z' against the legacy cluster outputs
  Introspection
    list-fitness / list-hypotheses / list-runs   inspect what models.yaml defines

Cache semantics
---------------
Every stage is cache-aware: if the output it would write is already on
disk, it reads it and returns.  ``--redo`` forces overwrite of the
current stage's outputs (never deletes; only overwrites in place).
``--redo`` does NOT cascade upstream: ``normalize --redo`` re-runs the
Z' estimate but reuses cached fitness tables / R bootstrap pools etc.
The ``compare`` stage is an exception — it always recomputes its
aggregation because per-scale evidence stays cached separately and the
aggregation is cheap.

Backend selection
-----------------
``normalize`` defaults to cpp for MH/H_only/H_IS (the production C++
binary is much faster than the Python MC) and python for M_only
(no cpp backend; it's fast enough in python).  Override with
``--backend python|cpp``.  The cpp binary at ``src/cpp/build/zprime``
is built automatically by ``cpp_backend.py`` if missing.

Example invocations:
  python src/pipeline.py prepare
  python src/pipeline.py precompute
  python src/pipeline.py normalize --fitness H_HP --hypothesis MH_default,MH_octave
  python src/pipeline.py normalize --hypothesis M_only_Vocal --source kde
  python src/pipeline.py figdata
  python src/pipeline.py compare --comparison m_vs_mh
  python src/pipeline.py compare --comparison m_vs_h --source kde
  python src/pipeline.py figs --main
  python src/pipeline.py list-fitness
  python src/pipeline.py list-runs --fitness H_HP --hypothesis MH_default,MH_octave

Common flags (added to every subcommand by ``_common``):
  --redo                 ignore cache for this stage; overwrite outputs
  --jobs N               python-side multiprocessing pool size
                         (cpp uses OMP_NUM_THREADS=jobs internally)
  --config path.yaml     override the default models.yaml path
  --quiet                suppress per-iter progress lines
  --nrep / --n-scales / --n-batches    override Z'-estimator sizing
  --n-ints csv           restrict to a subset of scale sizes
"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from typing import List

import numpy as np

import config
from config import DEFAULT_MODELS_YAML, load_yaml, load_defaults, load_fitnesses, load_hypotheses, scale_type_names, select_runs
from fitness_functions import FitnessModel
from log import info, set_quiet, stage, warn


# --- Helpers ---------------------------------------------------------------

def _parse_csv(s: str | None) -> List[str]:
    if s is None:
        return []
    return [x.strip() for x in s.split(",") if x.strip()]


def _parse_int_list(s: str | None) -> List[int] | None:
    if s is None:
        return None
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _select(args) -> List[FitnessModel]:
    """Compose FitnessModels for the explicit (--fitness × --hypothesis) product.

    fitness_names defaults to all enabled fitnesses if --fitness is None.
    hypothesis names are always required at parse time.
    """
    fitness_names = _parse_csv(args.fitness)
    if not fitness_names:
        # Default to all enabled fitnesses.
        fitness_names = sorted(load_fitnesses(path=Path(args.config), include_disabled=False))
    hyp_names = _parse_csv(args.hypothesis)
    if not hyp_names:
        sys.exit(
            "error: --hypothesis is required.  "
            "Run `pipeline.py list-hypotheses` to see available names."
        )
    try:
        return select_runs(fitness_names, hyp_names, path=Path(args.config))
    except KeyError as e:
        sys.exit(str(e))


# --- Subcommands -----------------------------------------------------------

def cmd_prepare(args):
    """Stage 0: load and cache the empirical scale data.

    Reads the three source pickles under ``Data/scales/sources/`` (Vocal,
    Instrumental, Theory), applies the errata fixes hard-coded in
    ``scales.py``, adds derived columns (``n_ints``, ``Ints``), and
    pickles the result to ``Cache/empirical/all_scales.pkl``.  Downstream
    stages call ``scales.load_all_scales()`` which short-circuits on the
    cache.

    Also (re)writes the checked-in canonical ``Data/scales/`` artifacts —
    ``scales_master.csv`` plus one per-type slice per ``models.yaml``'s
    ``scales:`` block — so reproducers without the source pickles can
    still load the corpus. These are stored as CSV (not pickle) so they
    load on any pandas version. Idempotent: an existing file is left alone
    unless it's missing or ``--redo`` is passed, so a shipped canonical
    is never silently clobbered.
    """
    import pandas as pd

    from cache import cache_path
    from config import PATH_DATA, load_scales_config
    from scales import load_all_scales, write_scales_csv

    load_all_scales(redo=args.redo)
    # Read back the raw (pre `_clean_country`) frame that `load_all_scales`
    # just cached — this, not its post-processed return value, is what
    # `scales_master.csv` must match (see docs/tasks/03_data_consolidation.md D7).
    df = pd.read_pickle(cache_path("empirical", "all_scales", ext="pkl"))
    info(f"loaded {len(df)} empirical scales from the three source datasets")

    # Write each corpus file in BOTH formats: the CSV is what the pipeline
    # loads (pandas-version-independent), the `.pkl` twin is a convenience for
    # anyone using the data outside the pipeline who wants the array columns
    # (`Scale`, `Ints`) back as numpy arrays with no JSON decoding.
    def _write_both(frame, csv_path):
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_scales_csv(frame, csv_path)
        frame.to_pickle(csv_path.with_suffix(".pkl"))
        info(f"wrote {csv_path.relative_to(PATH_DATA)} (+ .pkl twin)")

    cfg = load_scales_config()
    master_path = PATH_DATA / cfg.master
    if not master_path.exists() or args.redo:
        _write_both(df, master_path)
    for scale_type, spec in cfg.types.items():
        type_path = PATH_DATA / spec.file
        if type_path.exists() and not args.redo:
            continue
        _write_both(df.loc[df["ScaleType"] == scale_type], type_path)


def cmd_figdata(args):
    """Stage 1: derived empirical statistics for the figure scripts."""
    from figdata import BUILDERS, build_all
    builders = _parse_csv(args.builders) if args.builders else None
    if builders:
        unknown = [n for n in builders if n not in BUILDERS]
        if unknown:
            sys.exit(
                f"figdata: unknown builder(s) {unknown}; "
                f"valid: {list(BUILDERS)}"
            )
    build_all(redo=args.redo, only=tuple(builders) if builders else None)


def cmd_figs(args):
    """Stage 6/7: render paper figures."""
    import inspect
    from figs import FIGURES, MAIN_FIGS, SI_FIGS, TABLES

    # Figures and supplement tables share one dispatch: `--name` resolves
    # against both, so `--name table_scale_counts` works alongside
    # `--name fig2`.  The groups (--main/--si/--tables) stay separate.
    ALL = {**FIGURES, **TABLES}

    if args.main:
        targets = list(MAIN_FIGS)
    elif args.si:
        targets = list(SI_FIGS)
    elif args.tables:
        targets = list(TABLES)
    elif args.name:
        targets = _parse_csv(args.name)
    else:
        sys.exit(
            "figs: pass one of --name <fig> | --main | --si | --tables.  "
            f"Known: {list(ALL)}"
        )

    unknown = [n for n in targets if n not in ALL]
    if unknown:
        sys.exit(
            f"figs: unknown figure(s) {unknown}; valid: {list(ALL)}"
        )
    if not targets:
        info("figs: nothing to do (empty target list)")
        return
    for name in targets:
        fn = ALL[name]
        kwargs = {"redo": args.redo}
        sig_params = inspect.signature(fn).parameters
        # Forward --fitness and --mh-simplex to figure functions that declare them.
        fitness_arg = getattr(args, "fig_fitness", None)
        if fitness_arg and "fitness" in sig_params:
            kwargs["fitness"] = fitness_arg
        mh_simplex_arg = getattr(args, "fig_mh_simplex", False)
        if mh_simplex_arg and "mh_simplex" in sig_params:
            kwargs["mh_simplex"] = mh_simplex_arg
        norm_arg = getattr(args, "fig_normalisation", None)
        if norm_arg and "normalisation" in sig_params:
            kwargs["normalisation"] = norm_arg
        hyp_arg = getattr(args, "fig_hypothesis", None)
        if hyp_arg and "hypothesis" in sig_params:
            kwargs["hypothesis"] = hyp_arg
        n_ints_arg = getattr(args, "fig_n_ints", None)
        if n_ints_arg is not None and "n_ints" in sig_params:
            kwargs["n_ints"] = n_ints_arg
        # Figures with a `save` switch default to save=False (so they can
        # be returned live in ipython); the pipeline always wants the PDF.
        if "save" in sig_params:
            kwargs["save"] = True
        path = fn(**kwargs)
        info(f"figs[{name}] -> {path}")


def cmd_precompute(args):
    """Build one fitness table per fitness function.

    Fitness tables are functions of *interval value* only — they do not
    depend on hypothesis.  Octave / non-octave is a downstream
    distinction (which intervals get summed when scoring a scale),
    not a property of the table.  So this stage just iterates fitnesses
    and builds (or caches) one table each.
    """
    from precompute import build_table
    from fitness_functions import FitnessModel

    fitness_names = _parse_csv(args.fitness) if args.fitness else None
    fitnesses = load_fitnesses(
        path=Path(args.config),
        only=fitness_names,
        include_disabled=False,
    )
    if not fitnesses:
        sys.exit("precompute: no fitness functions selected.")

    info(f"precompute: {len(fitnesses)} fitness function(s) → {sorted(fitnesses)}")
    for name, spec in fitnesses.items():
        # Wrap the FitnessFnSpec in a minimal FitnessModel so build_table
        # has the param grid it expects.  Cache key is `fitness_name`.
        model = FitnessModel(
            name=name,
            fn=spec.fn,
            octave=False,           # irrelevant for the table itself
            params=spec.params,
            aggregator=spec.aggregator,
            enabled=spec.enabled,
            description=spec.description,
            fitness_name=name,
            hypothesis_name=None,
        )
        build_table(model, redo=args.redo, jobs=args.jobs)


def _default_backend_for_hypothesis(hyp_name: str) -> str:
    """Default --backend for a given hypothesis.

    MH, H_only and H_IS are cpp-by-default (production cpp binary
    available); M_only is python-only; unknown names fall back to python.
    """
    if hyp_name.startswith(("MH_", "H_only_", "H_IS_")):
        return "cpp"
    return "python"


def cmd_normalize(args):
    """Estimate log Z' for one or more (fitness × hypothesis) cells.

    Handles all model types via a single CLI:

      * ``MH_*``, ``H_only_*``, ``H_IS_*`` — supplied via
        ``--fitness <X> --hypothesis <Y>``; routes through the standard
        fitness-based MC.
      * ``M_only_<ScaleType>`` — supplied via
        ``--hypothesis M_only_<ScaleType>``, ``--fitness`` is ignored.
        M_only has no β-tilted fitness, so it skips the (fitness ×
        hypothesis) build_model path entirely and calls
        ``estimate_Z_M_only_all_n`` directly. ``--source kde|canonical``
        picks the P_E source.

    ``--backend`` defaults per hypothesis (see
    ``_default_backend_for_hypothesis``); explicit ``--backend``
    overrides. cpp is available for MH_*, H_only_* and H_IS_*;
    M_only is python-only and errors out if cpp is requested.
    """
    n_ints_list = _parse_int_list(args.n_ints)
    explicit_backend = getattr(args, "backend", None)
    hyp_names = _parse_csv(args.hypothesis)

    # Scalar-integrand branches: M_only_*, IS_only_*, MC_only_*.
    # None of these have a fitness function or yaml hypothesis entry; they
    # are parsed purely by name prefix and dispatched to z_m_only with
    # the appropriate source string.
    _SCALAR_PREFIXES = {
        "M_only_":   None,          # source chosen by --source flag
        "IS_only_":  "canonical_is",
        "MC_only_":  "canonical_mc",
    }

    def _scalar_prefix(h: str):
        for pfx in _SCALAR_PREFIXES:
            if h.startswith(pfx):
                return pfx
        return None

    scalar_hyps = [h for h in hyp_names if _scalar_prefix(h) is not None]
    if scalar_hyps:
        if len(scalar_hyps) != len(hyp_names):
            sys.exit(
                "normalize: cannot mix M_only_* / IS_only_* / MC_only_* "
                "hypotheses with other hypotheses in one call. Run them separately."
            )
        # Ensure all are the same family (don't allow M_only + IS_only mixed).
        families = {_scalar_prefix(h) for h in scalar_hyps}
        if len(families) > 1:
            sys.exit(
                f"normalize: cannot mix different scalar-model families "
                f"{sorted(families)} in one call."
            )
        backend = explicit_backend or "python"
        if backend != "python":
            sys.exit(
                f"normalize: M_only_* / IS_only_* / MC_only_* hypotheses have "
                f"no {backend!r} backend (python only)."
            )
        from normalization.z_m_only import estimate_Z_M_only_all_n
        pfx = next(iter(families))
        fixed_source = _SCALAR_PREFIXES[pfx]   # None for M_only_*
        cli_source = getattr(args, "source", "kde")
        source = fixed_source if fixed_source is not None else cli_source
        for h in scalar_hyps:
            scale_type = h[len(pfx):]
            estimate_Z_M_only_all_n(
                scale_type,
                source=source,
                nrep=args.nrep,
                n_scales=args.n_scales,
                n_batches=args.n_batches,
                redo=args.redo,
            )
        return

    # Fitness-based path. Backend defaults per (first) hypothesis name;
    # mixing hypotheses of different default-backends is fine —
    # they all run under the user's --backend choice or, absent
    # that, the default of the first hypothesis (with a warn if any
    # other hypothesis would default differently).
    models = _select(args)
    if explicit_backend:
        backend = explicit_backend
    else:
        defaults = {_default_backend_for_hypothesis(m.hypothesis_name) for m in models}
        if len(defaults) > 1:
            warn(
                f"normalize: mixed hypotheses default to different backends "
                f"({sorted(defaults)}); using 'cpp' for all. Pass --backend "
                f"explicitly to override."
            )
            backend = "cpp"
        else:
            backend = next(iter(defaults))


    if backend == "cpp":
        from cpp_backend import run_cpp_normalize
        # Use the fitness names `_select()` already resolved: with --fitness omitted
        # it defaults to all enabled fitnesses.  Re-reading the raw flag here would
        # be empty, so the cpp export would process zero cells and abort with
        # "no Z_cpp cells were processed".
        fitness_names = sorted({m.fitness_name for m in models})
        run_cpp_normalize(
            fitness_names=fitness_names,
            hyp_names=hyp_names,
            n_ints_list=n_ints_list,
            n_batches=args.n_batches,
            n_scales=args.n_scales,
            nrep=args.nrep,
            jobs=args.jobs,
            redo=args.redo,
        )
        return

    from normalization import estimate_Z_all_n
    for m in models:
        estimate_Z_all_n(
            m,
            n_ints_list=n_ints_list,
            nrep=args.nrep,
            n_scales=args.n_scales,
            n_batches=args.n_batches,
            redo=args.redo,
            jobs=args.jobs,
        )


def cmd_compare(args):
    """Run a named comparison over the enabled fitness set.

    ``m_vs_mh``: MH vs M_only direct ratio.  Reads MH evidence from
    the cached z_source resolved per (fitness, hypothesis) via z_policy.

    ``m_vs_h``, ``m_vs_his``, and ``m_vs_mh_simplex``: H_only vs M_only,
    H_IS vs M_only, and MH_simplex vs M_only respectively (decomposed).
    Reads numerator + M_only per-scale evidence and pools the difference
    into a regional-weighted log-LR per ScaleType.

    No ``--fitness``: iterates over every enabled fitness in models.yaml
    (or the ``--fitness`` subset if specified). Hypothesis routing is
    fixed per comparison.
    """
    comparison = args.comparison
    fitness_names = _parse_csv(args.fitness) if args.fitness else None
    if comparison == "m_vs_mh":
        from compare.m_vs_mh import run_m_vs_mh
        run_m_vs_mh(
            only=fitness_names, z_policy=args.z_policy,
            redo=args.redo, jobs=args.jobs,
        )
    elif comparison == "m_vs_h":
        from compare.m_vs_h import run_m_vs_h
        run_m_vs_h(
            only=fitness_names,
            m_only_source=args.source,
            z_policy=args.z_policy,
            redo=args.redo, jobs=args.jobs,
        )
    elif comparison == "m_vs_his":
        from compare.m_vs_his import run_m_vs_his
        run_m_vs_his(
            only=fitness_names,
            m_only_source=args.source,
            z_policy=args.z_policy,
            redo=args.redo, jobs=args.jobs,
        )
    elif comparison == "m_vs_mh_simplex":
        from compare.m_vs_mh_simplex import run_m_vs_mh_simplex
        run_m_vs_mh_simplex(
            only=fitness_names,
            m_only_source=args.source,
            z_policy=args.z_policy,
            redo=args.redo, jobs=args.jobs,
        )
    else:
        sys.exit(
            f"compare: --comparison must be one of "
            f"m_vs_mh, m_vs_h, m_vs_his, m_vs_mh_simplex; got {comparison!r}"
        )


def cmd_summary(args):
    """Run the vs-uniform summary stage over the enabled fitness set.

    Computes regionally-weighted mean LLR-vs-uniform for all four models
    (M_only, H_only, H_IS, MH) per ScaleType and per enabled fitness.
    The m_vs_mh compare pickle must already exist for each requested fitness;
    this stage does not trigger upstream recomputation.

    Run ``compare --comparison m_vs_mh`` before this stage.

    ``--write-best-params`` additionally writes
    ``Cache/summary/best_params.yaml`` with the best-fit (β, params) per
    (ScaleType, fitness, hyp_family).  This file is required by
    ``step-density``.
    """
    from compare.summary import run_summary
    fitness_names = _parse_csv(args.fitness) if args.fitness else None
    run_summary(
        only=fitness_names,
        m_only_source=args.source,
        z_policy=args.z_policy,
        redo=args.redo,
        jobs=args.jobs,
        nmax=args.nmax,
        write_best_params=getattr(args, "write_best_params", False),
    )


def cmd_nulls(args):
    """Random-fitness parametric-bootstrap null for the three β=0-nested comparisons.

    Produces null distributions for uniform vs H_only, IS_only vs H_IS, and
    M_only vs MH_simplex across Vocal/Instrumental/Theory scale types. For each
    (comparison × scale_type), the sampler draws B pseudo-scales from the
    comparison's β=0 baseline, refits the model exactly as for real data (max
    over β and fitness parameters), and records the maximised bar_ell*. Outputs go
    to ``Cache/nulls/random_fitness/`` (one .npz per comparison × scale_type).

    ``--nrep`` sets B (bootstrap replicate count, default 10 000).
    """
    from nulls import compute as _rf_compute
    B = args.nrep if args.nrep is not None else 10_000
    _rf_compute(B=B, redo=args.redo)


def cmd_step_density(args):
    """IS-reweighted step-size density per (fitness × hyp × N).

    Reads the canonical (β, params) from ``Cache/summary/best_params.yaml``
    (written by ``summary --write-best-params``) and runs the step-density
    estimator for each requested (fitness, hyp_family, scale_type, n_ints) cell.

    For each cell, the sampler is ``uniform_simplex_constrained`` (same
    reference measure as the scale-LLR pipeline).  The output is a per-β
    weighted histogram of step values on the [1, 899] integer-cent grid,
    stored under ``Cache/step_density/`` (python) or
    ``Cache/step_density_cpp/`` (cpp).

    M_only cells write shape (899,); all others write (n_β, 899) — the
    fitness table is pinned at the canonical params (from best_params.yaml)
    but the full β grid is swept.

    Prerequisite: ``pipeline.py summary --write-best-params``.
    """
    import yaml
    from config import PATH_CACHE

    best_params_path = PATH_CACHE / "summary" / "best_params.yaml"
    if not best_params_path.exists():
        sys.exit(
            "step-density: Cache/summary/best_params.yaml not found.\n"
            "Run first:  python pipeline.py summary --write-best-params"
        )

    fitness_names   = _parse_csv(args.fitness) if args.fitness else None
    hyp_families = _parse_csv(args.hypothesis) if args.hypothesis else [
        "H_only", "H_IS", "MH_simplex", "M_only", "IS_only"
    ]
    scale_types  = _parse_csv(args.scale_type) if args.scale_type else list(scale_type_names())
    n_ints_list  = _parse_int_list(args.n_ints)

    # Default fitness names from enabled fitnesses if not supplied.
    if fitness_names is None:
        fitness_names = sorted(load_fitnesses(path=Path(args.config), include_disabled=False))

    backend = getattr(args, "backend", None) or "cpp"

    # Check which fitness-based cells have valid best_params; warn about the rest.
    with open(best_params_path) as fh:
        best_params = yaml.safe_load(fh)

    _no_best_params_needed = {"M_only", "IS_only"}
    null_cells: list = []
    for st in scale_types:
        for fitness in fitness_names:
            for hyp in [h for h in hyp_families if h not in _no_best_params_needed]:
                entry = best_params.get(st, {}).get(fitness, {}).get(hyp, {})
                beta_idx = entry.get("beta_index") if entry else None
                pfidx    = entry.get("params_flat_index") if entry else None
                if beta_idx is None or pfidx is None:
                    null_cells.append(f"{st}/{fitness}/{hyp}")
    if null_cells:
        warn(
            "step-density: the following cells have null best_params "
            "(no Z’ was computed upstream) and will be skipped:\n"
            + "\n".join(f"  {c}" for c in null_cells)
        )

    if backend == "cpp":
        from cpp_backend import run_cpp_step_density
        run_cpp_step_density(
            fitness_names=fitness_names,
            hyp_families=hyp_families,
            scale_types=scale_types,
            n_ints_list=n_ints_list,
            n_batches=args.n_batches,
            n_scales=args.n_scales,
            nrep=args.nrep,
            jobs=args.jobs,
            redo=args.redo,
        )
        return

    # Python backend.
    from config import build_model, load_hypotheses
    from step_density import (
        estimate_step_density_all_n,
        estimate_step_density_M_only_all_n,
        estimate_step_density_IS_only_all_n,
    )

    fitnesses_yaml = load_fitnesses(path=Path(args.config), include_disabled=False)
    hyps_yaml  = load_hypotheses(path=Path(args.config), include_disabled=False)

    from config import load_yaml, load_defaults
    y = load_yaml(path=Path(args.config))
    canonical = ((y or {}).get("melody") or {}).get("canonical") or {}
    canonical_params = {k: float(canonical[k]) for k in ("sigma", "L", "I0")}
    beta_grid = load_defaults(path=Path(args.config)).beta_grid()

    for st in scale_types:
        for hyp in hyp_families:
            if hyp == "M_only":
                estimate_step_density_M_only_all_n(
                    st,
                    n_ints_list=n_ints_list,
                    nrep=args.nrep,
                    n_scales=args.n_scales,
                    n_batches=args.n_batches,
                    redo=args.redo,
                    canonical_params=canonical_params,
                )
                continue
            if hyp == "IS_only":
                estimate_step_density_IS_only_all_n(
                    st,
                    n_ints_list=n_ints_list,
                    nrep=args.nrep,
                    n_scales=args.n_scales,
                    n_batches=args.n_batches,
                    redo=args.redo,
                    canonical_params={k: float(canonical[k]) for k in ("sigma", "L")},
                )
                continue
            for fitness in fitness_names:
                entry = best_params.get(st, {}).get(fitness, {}).get(hyp, {})
                pfidx = entry.get("params_flat_index") if entry else None
                if pfidx is None:
                    continue
                params_flat_idx = int(pfidx)
                hyp_name = f"{hyp}_{st}"
                if fitness not in fitnesses_yaml or hyp_name not in hyps_yaml:
                    continue
                model = build_model(fitnesses_yaml[fitness], hyps_yaml[hyp_name])
                estimate_step_density_all_n(
                    model,
                    params_flat_index=params_flat_idx,
                    n_ints_list=n_ints_list,
                    nrep=args.nrep,
                    n_scales=args.n_scales,
                    n_batches=args.n_batches,
                    redo=args.redo,
                    canonical_params=canonical_params,
                    beta_grid=beta_grid,
                )


def cmd_degree_density(args):
    """IS-reweighted scale-degree density per (fitness × hyp × N).

    Like ``step-density`` but accumulates cumulative interval positions
    (scale degrees) rather than raw step values.  Bins [1, 1950] cents,
    hardcoded.  The final degree (= R) is dropped.

    Reads canonical (β, params) from ``Cache/summary/best_params.yaml``
    and runs the estimator for each (fitness, hyp_family, scale_type, n_ints)
    cell.

    Output shape:
      --beta-mode best (default): (1950,) per cell   [bbest = best_β from yaml]
      --beta-mode grid:           (n_β, 1950) per cell [full LLR β sweep]
      M_only:                     always (1950,)

    Prerequisite: ``pipeline.py summary --write-best-params``.
    """
    import yaml
    from config import PATH_CACHE

    best_params_path = PATH_CACHE / "summary" / "best_params.yaml"
    if not best_params_path.exists():
        sys.exit(
            "degree-density: Cache/summary/best_params.yaml not found.\n"
            "Run first:  python pipeline.py summary --write-best-params"
        )

    fitness_names   = _parse_csv(args.fitness) if args.fitness else None
    hyp_families = _parse_csv(args.hypothesis) if args.hypothesis else [
        "H_only", "H_IS", "MH_simplex", "M_only", "IS_only"
    ]
    scale_types  = _parse_csv(args.scale_type) if args.scale_type else list(scale_type_names())
    n_ints_list  = _parse_int_list(args.n_ints)
    beta_mode    = getattr(args, "beta_mode", "best") or "best"

    if fitness_names is None:
        fitness_names = sorted(load_fitnesses(path=Path(args.config), include_disabled=False))

    backend = getattr(args, "backend", None) or "cpp"

    with open(best_params_path) as fh:
        best_params = yaml.safe_load(fh)

    # Warn about fitness-based cells with null best_params — they will be skipped.
    _no_best_params_needed_deg = {"M_only", "IS_only"}
    null_cells: list = []
    for st in scale_types:
        for fitness in fitness_names:
            for hyp in [h for h in hyp_families if h not in _no_best_params_needed_deg]:
                entry    = best_params.get(st, {}).get(fitness, {}).get(hyp, {})
                beta_idx = entry.get("beta_index") if entry else None
                pfidx    = entry.get("params_flat_index") if entry else None
                if beta_idx is None or pfidx is None:
                    null_cells.append(f"{st}/{fitness}/{hyp}")
    if null_cells:
        warn(
            "degree-density: the following cells have null best_params "
            "(no Z' was computed upstream) and will be skipped:\n"
            + "\n".join(f"  {c}" for c in null_cells)
        )

    if backend == "cpp":
        from cpp_backend import run_cpp_scale_degree_density
        run_cpp_scale_degree_density(
            fitness_names=fitness_names,
            hyp_families=hyp_families,
            scale_types=scale_types,
            beta_mode=beta_mode,
            n_ints_list=n_ints_list,
            n_batches=args.n_batches,
            n_scales=args.n_scales,
            nrep=args.nrep,
            jobs=args.jobs,
            redo=args.redo,
        )
        return

    # Python backend.
    from config import build_model, load_hypotheses
    from scale_degree_density import (
        estimate_scale_degree_density_all_n,
        estimate_scale_degree_density_M_only_all_n,
        estimate_scale_degree_density_IS_only_all_n,
    )

    fitnesses_yaml = load_fitnesses(path=Path(args.config), include_disabled=False)
    hyps_yaml  = load_hypotheses(path=Path(args.config), include_disabled=False)

    from config import load_yaml, load_defaults
    y = load_yaml(path=Path(args.config))
    canonical = ((y or {}).get("melody") or {}).get("canonical") or {}
    canonical_params = {k: float(canonical[k]) for k in ("sigma", "L", "I0")}
    beta_grid_arr = load_defaults(path=Path(args.config)).beta_grid()

    for st in scale_types:
        for hyp in hyp_families:
            if hyp == "M_only":
                # M_only has no β — beta_mode is irrelevant.
                estimate_scale_degree_density_M_only_all_n(
                    st,
                    n_ints_list=n_ints_list,
                    nrep=args.nrep,
                    n_scales=args.n_scales,
                    n_batches=args.n_batches,
                    redo=args.redo,
                    canonical_params=canonical_params,
                )
                continue
            if hyp == "IS_only":
                # IS_only has no β — beta_mode is irrelevant.
                estimate_scale_degree_density_IS_only_all_n(
                    st,
                    n_ints_list=n_ints_list,
                    nrep=args.nrep,
                    n_scales=args.n_scales,
                    n_batches=args.n_batches,
                    redo=args.redo,
                    canonical_params={k: float(canonical[k]) for k in ("sigma", "L")},
                )
                continue
            for fitness in fitness_names:
                entry      = best_params.get(st, {}).get(fitness, {}).get(hyp, {})
                pfidx      = entry.get("params_flat_index") if entry else None
                beta_val   = entry.get("beta_value") if entry else None
                if pfidx is None or beta_val is None:
                    continue
                params_flat_idx = int(pfidx)
                best_beta       = float(beta_val)
                hyp_name = f"{hyp}_{st}"
                if fitness not in fitnesses_yaml or hyp_name not in hyps_yaml:
                    continue
                model = build_model(fitnesses_yaml[fitness], hyps_yaml[hyp_name])
                estimate_scale_degree_density_all_n(
                    model,
                    params_flat_index=params_flat_idx,
                    beta_mode=beta_mode,
                    best_beta=best_beta,
                    n_ints_list=n_ints_list,
                    nrep=args.nrep,
                    n_scales=args.n_scales,
                    n_batches=args.n_batches,
                    redo=args.redo,
                    canonical_params=canonical_params,
                    beta_grid=beta_grid_arr,
                )


def cmd_step_density_eval(args):
    """Pool step-density cells and report LLR vs the uniform reference baseline.

    Reads cached step-density batches (written by ``step-density``), pools
    them, normalises the PMF, and computes a pooled log-likelihood ratio
    against the closed-form uniform simplex baseline.

    Prints per-ScaleType tables of LLR @ best_β per (fitness, hyp), the M_only
    LLR, and a ``|LLR(full) − LLR(half)|`` batch-convergence diagnostic.

    Prerequisites
    -------------
    * ``pipeline.py summary --write-best-params``
    * ``pipeline.py step-density`` (at least 2 batches for the convergence
      diagnostic to be meaningful)
    """
    from step_eval import step_density_llr_table

    fitness_names = _parse_csv(args.fitness) if args.fitness else sorted(
        load_fitnesses(path=Path(args.config), include_disabled=False)
    )
    hyp_families = _parse_csv(args.hypothesis) if args.hypothesis else [
        "H_only", "H_IS", "MH_simplex", "M_only", "IS_only"
    ]
    scale_types = _parse_csv(args.scale_type) if args.scale_type else list(scale_type_names())
    backend = args.backend or "cpp"
    normalisation = getattr(args, "normalisation", "per_step") or "per_step"

    tbl = step_density_llr_table(
        fitness_names=fitness_names,
        hyp_families=hyp_families,
        scale_types=scale_types,
        n_batches=args.n_batches,
        backend=backend,
        normalisation=normalisation,
    )

    # Unpack index
    sts       = tbl["index"]["scale_types"]
    fitnesses_idx = tbl["index"]["fitness_names"]
    hyps_idx  = tbl["index"]["hyp_families"]  # excludes M_only
    beta_grid = tbl["index"]["beta_grid"]

    fitness_llr   = tbl["fitness_based"]     # (n_st, n_c, n_h, n_β)
    m_only     = tbl["M_only"]         # (n_st,)
    is_only    = tbl.get("IS_only", np.full(len(sts), np.nan))  # (n_st,)
    melody_pmf = tbl.get("Melody_PMF", np.full(len(sts), np.nan))  # (n_st,)
    best_bi    = tbl["best_beta_index"]  # (n_st, n_c, n_h), -1 if null
    conv       = tbl["convergence"]    # (n_st, n_c, n_h, n_β)

    # Print per-ScaleType summary tables.
    for si, st in enumerate(sts):
        print()
        print(f"{'='*72}")
        print(f"  ScaleType: {st}    baseline LL = {tbl['baseline_LL'][si]:.4g}    [normalisation={tbl['normalisation']}]")
        print(f"{'='*72}")

        col_w = 12
        header = f"  {'fitness':10s}" + "".join(f"{h:>{col_w}s}" for h in hyps_idx)
        if "M_only" in hyp_families:
            header += f"{'M_only':>{col_w}s}"
        if "IS_only" in hyp_families:
            header += f"{'IS_only':>{col_w}s}"
        header += f"{'Melody_PMF':>{col_w}s}"
        print(header)
        n_scalar_cols = (1 if "M_only" in hyp_families else 0) + (1 if "IS_only" in hyp_families else 0) + 1
        print("  " + "-" * (10 + col_w * (len(hyps_idx) + n_scalar_cols)))

        for ci, fitness in enumerate(fitnesses_idx):
            # LLR at best_β for each hyp
            row_vals = []
            for hi in range(len(hyps_idx)):
                bi = int(best_bi[si, ci, hi])
                if bi < 0:
                    row_vals.append("  n/a")
                else:
                    v = fitness_llr[si, ci, hi, bi]
                    row_vals.append(f"{v:{col_w}.4f}" if np.isfinite(v) else f"{'NaN':>{col_w}s}")

            row = f"  {fitness:10s}" + "".join(row_vals)
            if "M_only" in hyp_families:
                mv = m_only[si]
                row += f"{mv:{col_w}.4f}" if np.isfinite(mv) else f"{'NaN':>{col_w}s}"
            if "IS_only" in hyp_families:
                isv = is_only[si]
                row += f"{isv:{col_w}.4f}" if np.isfinite(isv) else f"{'NaN':>{col_w}s}"
            # Melody_PMF is the same for every fitness row within a ScaleType
            mp = melody_pmf[si]
            row += f"{mp:{col_w}.4f}" if np.isfinite(mp) else f"{'NaN':>{col_w}s}"
            print(row)

        print()
        print("  Convergence diagnostic  |LLR(full) - LLR(half)| @ best_β:")
        for ci, fitness in enumerate(fitnesses_idx):
            parts = []
            for hi, hyp in enumerate(hyps_idx):
                bi = int(best_bi[si, ci, hi])
                if bi < 0:
                    parts.append(f"{hyp}=n/a")
                else:
                    d = conv[si, ci, hi, bi]
                    parts.append(f"{hyp}={d:.4f}" if np.isfinite(d) else f"{hyp}=NaN")
            print(f"    {fitness:10s}  " + "  ".join(parts))

    # Optionally dump the full table.
    if args.out:
        np.savez(
            args.out,
            fitness_based=fitness_llr,
            M_only=m_only,
            IS_only=is_only,
            Melody_PMF=melody_pmf,
            baseline_LL=tbl["baseline_LL"],
            best_beta_index=best_bi,
            convergence=conv,
            beta_grid=beta_grid,
            scale_types=np.array(sts),
            fitness_names=np.array(fitnesses_idx),
            hyp_families=np.array(hyps_idx),
            normalisation=np.array(tbl["normalisation"]),
            N_steps=tbl["N_steps"],
            weight_sum=tbl["weight_sum"],
        )
        info(f"step-density-eval: saved full table to {args.out}")


def cmd_list_fitness(args):
    """Print one row per fitness function defined in models.yaml.

    Includes disabled fitnesses (the ``enabled`` flag is shown explicitly).
    The ``combos`` column is the product of all param-grid sizes — i.e.
    how many (β, params) cells normalize/compare have to handle per
    n_ints, per hypothesis.
    """
    fitnesses = load_fitnesses(path=Path(args.config), include_disabled=True)
    print(f"{'name':16s} {'fn':30s} {'enabled':7s} {'combos':>7s}  description")
    print("-" * 100)
    for name, c in fitnesses.items():
        n_combos = 1
        for v in c.params.values():
            n_combos *= len(v)
        print(
            f"{name:16s} {c.fn:30s} "
            f"{('y' if c.enabled else 'n'):7s} {n_combos:7d}  {c.description}"
        )


def cmd_list_hypotheses(args):
    """Print one row per hypothesis defined in models.yaml.

    Includes disabled entries.  ``sampler`` is the effective sampler
    name resolved per the ``octave`` flag when not overridden in yaml.
    ``target`` is the ScaleType filter for the aggregate output
    (``<any>`` when unset — the LR is reported for all ScaleTypes).
    """
    hyps = load_hypotheses(path=Path(args.config), include_disabled=True)
    print(f"{'name':22s} {'sampler':30s} {'octave':6s} {'target':14s} {'enabled':7s}  description")
    print("-" * 120)
    for name, h in hyps.items():
        # Reconstruct the effective sampler the way `FitnessModel.sampler` would.
        if h.sampler is not None:
            sampler = h.sampler
        else:
            sampler = "pE_step_octave" if h.octave else "pE_step"
        target = h.target_scale_type or "<any>"
        print(
            f"{name:22s} {sampler:30s} "
            f"{('y' if h.octave else 'n'):6s} {target:14s} "
            f"{('y' if h.enabled else 'n'):7s}  {h.description}"
        )

    # Scalar (name-prefix) hypotheses have no models.yaml entry — `normalize`
    # synthesises them from the "<family>_<ScaleType>" name and they take no
    # --fitness.  List them here so they're discoverable (they never appeared
    # above because the loop only sees yaml entries).  M_only's P_E source is
    # chosen by --source (kde|canonical); IS_only / MC_only pin it internally.
    _SCALAR_FAMILIES = (
        ("M_only",  "P_E via --source (kde|canonical); no fitness function"),
        ("IS_only", "interval-spacing factor only (canonical sigma, L)"),
        ("MC_only", "motor-constraint factor only (canonical I0)"),
    )
    print()
    print("  scalar hypotheses (no models.yaml entry; normalize-only, no --fitness):")
    for fam, desc in _SCALAR_FAMILIES:
        for st in scale_type_names():
            name = f"{fam}_{st}"
            print(
                f"{name:22s} {'python':30s} "
                f"{'-':6s} {st:14s} {'y':7s}  {desc}"
            )


def cmd_list_runs(args):
    """Show every (--fitness × --hypothesis) composition.

    If --fitness and/or --hypothesis are omitted, defaults to all enabled fitnesses
    and all enabled hypotheses.
    """
    models = _select(args)
    print(f"{'composed name':45s} {'fn':28s} {'sampler':30s} {'combos':>7s}")
    print("-" * 115)
    for m in models:
        print(
            f"{m.name:45s} {m.fn:28s} "
            f"{(m.sampler or '-'):30s} {m.n_combos:7d}"
        )


def cmd_validate(args):
    """Compare current MC log Z' against the legacy HPC artifacts (read-only).

    If --fitness and/or --hypothesis are omitted, defaults to all enabled fitnesses
    and all enabled hypotheses.
    """
    from legacy import legacy_log_z, read_current_log_z
    models = _select(args)
    n_ints_list = _parse_int_list(args.n_ints) or load_defaults().n_ints

    for m in models:
        for n in n_ints_list:
            cur_mean, cur_se, K, N = read_current_log_z(m, n)
            if cur_mean is None:
                info(
                    f"[{m.name}, n_ints={n}] skipping: no Python Z cache "
                    f"found.  Run `pipeline.py normalize` first to populate "
                    f"Cache/Z/."
                )
                continue
            try:
                leg = legacy_log_z(m, n)
            except FileNotFoundError as e:
                info(
                    f"[{m.name}, n_ints={n}] skipping: no legacy file "
                    f"available.  ({e})"
                )
                continue
            except NotImplementedError as e:
                info(
                    f"[{m.name}, n_ints={n}] skipping: legacy lookup not "
                    f"supported here.  ({e})"
                )
                continue
            except KeyError as e:
                info(
                    f"[{m.name}, n_ints={n}] skipping: YAML parameter "
                    f"values do not match the legacy grid.  ({e})"
                )
                continue
            _report_validation(m, n, K, N, cur_mean, cur_se, leg,
                               save=args.save)


def _report_validation(model, n_ints, K, N_total, cur_mean, cur_se, legacy,
                       *, save=None):
    """Per-cell |diff| vs SE; print summary."""
    import numpy as np

    defaults = load_defaults()
    beta_grid = defaults.beta_grid()

    diff = cur_mean - legacy
    abs_diff = np.abs(diff)

    finite = np.isfinite(legacy) & np.isfinite(cur_mean)
    valid_se = np.isfinite(cur_se) & (cur_se > 0)
    comparable = finite & valid_se

    n_total_cells = comparable.size
    n_comp = int(comparable.sum())
    n_inf_legacy = int((~np.isfinite(legacy)).sum())

    print()
    print(f"=== validate: {model.name}, n_ints={n_ints}, "
          f"interval_alg={model.interval_alg} ===")
    print(f"current cache: K={K} batches  N_total={N_total}")
    print(f"comparable cells: {n_comp}/{n_total_cells} "
          f"({100.0 * n_comp / n_total_cells:.1f}%)   "
          f"(legacy +inf: {n_inf_legacy}; remaining {n_total_cells - n_comp - n_inf_legacy} "
          f"masked for SE/finite reasons)")
    if n_comp == 0:
        print("  -> no comparable cells, skipping report")
        return

    rel_se = np.where(comparable, abs_diff / cur_se, np.nan)

    tight = comparable & (np.abs(cur_se / np.maximum(np.abs(cur_mean), 1.0)) < 0.05)
    n_tight = int(tight.sum())

    def pct_within(mask, k):
        """Percentage of cells in mask where |diff|/SE < k."""
        m = mask & (rel_se < k)
        return 100.0 * np.sum(m) / max(np.sum(mask), 1)

    print()
    print("  Agreement (|cur - legacy| / SE):")
    print(f"    all comparable cells ({n_comp}):")
    print(f"      within 2×SE: {pct_within(comparable, 2.0):5.1f}%   "
          f"within 5×SE: {pct_within(comparable, 5.0):5.1f}%")
    if n_tight > 0:
        print(f"    converged subset ({n_tight} cells, |SE/mean|<0.05):")
        print(f"      within 2×SE: {pct_within(tight, 2.0):5.1f}%   "
              f"within 5×SE: {pct_within(tight, 5.0):5.1f}%")
    else:
        print("    converged subset: 0 cells (run more batches before drawing conclusions)")

    masked_rel = np.where(comparable, rel_se, -np.inf)
    worst_idx = np.unravel_index(np.argmax(masked_rel), masked_rel.shape)
    worst_ratio = float(rel_se[worst_idx])
    worst_abs = float(abs_diff[worst_idx])

    print()
    print(f"  Worst comparable cell:  |diff|/SE = {worst_ratio:.2f}   "
          f"|diff| = {worst_abs:.3g}")
    print(f"    β = {beta_grid[worst_idx[0]]:.3g}")
    param_names = list(model.params.keys())
    for i, name in enumerate(param_names):
        idx = worst_idx[1 + i] if 1 + i < len(worst_idx) else None
        if idx is not None:
            val = model.params[name][idx]
            print(f"    {name} = {val}  (index {idx})")
    print(f"    cur = {cur_mean[worst_idx]:.4g}   "
          f"legacy = {legacy[worst_idx]:.4g}   "
          f"cur SE = {cur_se[worst_idx]:.3g}")

    if save:
        np.savez(
            save,
            beta_grid=beta_grid,
            diff=diff, abs_diff=abs_diff, rel_se=rel_se,
            comparable=comparable, tight=tight,
            cur_mean=cur_mean, cur_se=cur_se, legacy=legacy,
        )
        print(f"  saved diff arrays to {save}")


def _parse_params_kv(s: str | None) -> dict | None:
    """Parse `--params 'k=v,k=v'` into a dict.  Empty/None -> None.

    Values are coerced to int → float → str in that order so that the
    YAML param grids (which are typed) match.
    """
    if not s:
        return None
    out: dict = {}
    for piece in s.split(","):
        piece = piece.strip()
        if not piece:
            continue
        if "=" not in piece:
            sys.exit(f"--params item {piece!r} is missing '='; expected 'k=v'")
        k, v = piece.split("=", 1)
        k, v = k.strip(), v.strip()
        for cast in (int, float):
            try:
                out[k] = cast(v)
                break
            except ValueError:
                continue
        else:
            out[k] = v
    return out


def cmd_genpop_jsd(args):
    """Sweep MH populations over the active β grid × param grid for every
    enabled fitness × routed hypothesis at the given n_ints.  Cache the JSD
    vector per cell at `Cache/genpop_jsd/` (python backend) or
    `Cache/genpop_jsd_cpp/` (cpp backend)."""
    fitness_names = _parse_csv(args.fitness) if args.fitness else None
    n_ints_list = _parse_int_list(args.n_ints) or [7]
    params_subset = _parse_params_kv(args.params)
    backend = getattr(args, "backend", "python")

    if backend == "cpp":
        from cpp_backend import run_cpp_genpop
        _HYPS = {
            "mh":     ("MH_default", "MH_octave"),
            "h_only": ("H_only_Vocal", "H_only_Instrumental", "H_only_Theory"),
        }
        if args.reference not in _HYPS:
            sys.exit(
                f"--reference must be one of {list(_HYPS)}; got {args.reference!r}"
            )
        if fitness_names is None:
            from config import load_fitnesses
            fitness_names = sorted(load_fitnesses(include_disabled=False))
        run_cpp_genpop(
            fitness_names=fitness_names,
            hyp_names=list(_HYPS[args.reference]),
            n_ints_list=list(n_ints_list),
            params_subset=args.params,
            nrep=args.nrep_genpop,
            n_scales=args.n_scales_genpop,
            sir_oversample=args.sir_oversample,
            bias_ints=args.bias_ints,
            save_populations=args.save_populations,
            jobs=args.jobs,
            redo=args.redo,
        )
        return

    from genpop import sweep_jsd
    from config import build_model, load_fitnesses, load_hypotheses

    # Hypothesis routing — same tuples as the cpp branch above.
    _HYPS = {
        "mh":     ("MH_default", "MH_octave"),
        "h_only": ("H_only_Vocal", "H_only_Instrumental", "H_only_Theory"),
    }
    if args.reference not in _HYPS:
        sys.exit(
            f"--reference must be one of {list(_HYPS)}; got {args.reference!r}"
        )
    hyp_tuple = _HYPS[args.reference]

    # Yaml load happens here so genpop's `sweep_jsd` can stay decoupled
    # from config: it takes already-composed FitnessModels.
    fitnesses = load_fitnesses(include_disabled=False)
    if fitness_names is not None:
        unknown = sorted(set(fitness_names) - fitnesses.keys())
        if unknown:
            sys.exit(
                f"unknown fitness(s): {unknown}; known: {sorted(fitnesses)}"
            )
        fitnesses = {k: v for k, v in fitnesses.items() if k in set(fitness_names)}

    hyps = load_hypotheses(include_disabled=True)
    for needed in hyp_tuple:
        if needed not in hyps:
            sys.exit(f"models.yaml is missing hypothesis {needed!r}")

    # Sweep one (fitness × hyp) at a time so progress logs stay readable and
    # so a failure in one cell doesn't block the rest.
    for fitness_name, fitness_spec in fitnesses.items():
        for hyp_name in hyp_tuple:
            model = build_model(fitness_spec, hyps[hyp_name])
            sweep_jsd(
                model=model,
                n_ints_list=tuple(n_ints_list),
                params_subset=params_subset,
                jobs=args.jobs,
                redo=args.redo,
                nrep=args.nrep_genpop,
                n_scales=args.n_scales_genpop,
                bias_ints=args.bias_ints,
                sir_oversample=args.sir_oversample,
                save_populations=args.save_populations,
            )


def cmd_genpop_save(args):
    """Save one (fitness × params × hyp × n_ints) MH population, choosing β
    one of three ways:

      * neither --beta nor --beta-index given -> auto: read
        `Cache/genpop_jsd/` and save one cell per matching ScaleType
        at its argmin-β.
      * --beta-index N  -> save one cell at beta_grid[N].
      * --beta V        -> save one cell at literal β=V.

    Passing both --beta and --beta-index raises.

    Writes `(nrep, n_scales, n_ints)` arrays to
    `Cache/genpop_save/{fitness}__{params}__{hyp}__n{N}__b{β}.npy`.
    """
    from genpop import save_populations
    from config import build_model, load_fitnesses, load_hypotheses

    if args.n_ints is None:
        sys.exit("genpop-save: --n-ints is required (no default).")
    n_ints_list = _parse_int_list(args.n_ints)
    if len(n_ints_list) != 1:
        sys.exit("genpop-save: --n-ints must be a single integer.")
    n_ints = int(n_ints_list[0])

    if not args.fitness:
        sys.exit("genpop-save: --fitness is required.")
    if not args.hypothesis:
        sys.exit("genpop-save: --hypothesis is required.")

    params = _parse_params_kv(args.params)
    if params is None:
        sys.exit(
            "genpop-save: --params must specify a complete combo "
            "(e.g. 'n_partials=3,rho=1')."
        )

    if args.beta is not None and args.beta_index is not None:
        sys.exit(
            "genpop-save: pass at most one of --beta or --beta-index; "
            "omit both for auto-β (argmin per matching ScaleType)."
        )

    # Compose the model from yaml here so genpop's `save_populations`
    # only ever sees a fully-resolved FitnessModel.
    fitnesses = load_fitnesses(include_disabled=False)
    if args.fitness not in fitnesses:
        sys.exit(f"unknown fitness {args.fitness!r}; known: {sorted(fitnesses)}")
    hyps = load_hypotheses(include_disabled=True)
    if args.hypothesis not in hyps:
        sys.exit(
            f"unknown hypothesis {args.hypothesis!r}; known: {sorted(hyps)}"
        )
    model = build_model(fitnesses[args.fitness], hyps[args.hypothesis])

    save_populations(
        model=model,
        params=params,
        n_ints=n_ints,
        beta=args.beta,
        beta_index=args.beta_index,
        nrep=args.nrep_genpop,
        n_scales=args.n_scales_genpop,
        bias_ints=args.bias_ints,
        sir_oversample=args.sir_oversample,
        jobs=args.jobs,
        redo=args.redo,
    )


def cmd_populations(args):
    """Generate + cache annealed-SMC populations of scales per (fitness, hyp, n).

    The stage-4/5 backbone: for every selected SIR model (H_only / H_IS /
    MH_simplex), runs `n_batches` independent annealed-SMC chains over the
    unified β grid (`defaults.beta_grid()` with the low-β skip) and caches the
    per-β int16 populations under `Cache/genpop_pop/`.  Batches append; the
    figure layer pools them and reads the population at each cell's best-fit β.

    Params + the best-fit β (kept un-skipped) come from
    `Cache/summary/best_params.yaml` unless `--params` pins a combo.
    """
    import yaml
    from config import PATH_CACHE, build_model
    from genpop import build_population_cache
    from genpop.generate_populations import sir_integrand_kind, matching_scale_types
    from normalization.z_estimator import n_ints_for_scale_types

    fitnesses = load_fitnesses(path=Path(args.config), include_disabled=True)
    hyps = load_hypotheses(path=Path(args.config), include_disabled=True)

    fitness_names = _parse_csv(args.fitness) if args.fitness else sorted(
        load_fitnesses(path=Path(args.config), include_disabled=False)
    )
    hyp_names = _parse_csv(args.hypothesis) if args.hypothesis else [
        h for h in hyps
        if (h or "").startswith(("H_only_", "H_IS_", "MH_simplex_"))
    ]

    explicit_params = _parse_params_kv(args.params)

    # best_params.yaml (for per-cell params + the best-fit β to keep un-skipped).
    best_params: dict = {}
    bp_path = PATH_CACHE / "summary" / "best_params.yaml"
    if bp_path.exists():
        with open(bp_path) as fh:
            best_params = yaml.safe_load(fh) or {}
    elif explicit_params is None:
        sys.exit(
            "populations: need either --params, or "
            "Cache/summary/best_params.yaml (run "
            "`python pipeline.py summary --write-best-params`)."
        )

    n_ints_override = _parse_int_list(args.n_ints)

    built = 0
    for fitness in fitness_names:
        if fitness not in fitnesses:
            warn(f"populations: unknown fitness {fitness!r}, skipping.")
            continue
        for hyp in hyp_names:
            if hyp not in hyps:
                warn(f"populations: unknown hypothesis {hyp!r}, skipping.")
                continue
            model = build_model(fitnesses[fitness], hyps[hyp])
            kind = sir_integrand_kind(model)
            if kind is None or model.interval_kernel is None:
                continue  # not an interval-kernel SIR model
            st = matching_scale_types(model)[0]

            # Resolve the param combo + the best-fit β index to protect.
            required_idx: tuple = ()
            if explicit_params is not None:
                params = explicit_params
            else:
                entry = best_params.get(st, {}).get(fitness, {}).get(kind, {})
                params = entry.get("params")
                if params is None:
                    warn(
                        f"populations: no best_params for {st}/{fitness}/{kind}; "
                        f"pass --params to generate this cell. Skipping."
                    )
                    continue
                bi = entry.get("beta_index")
                if bi is not None:
                    required_idx = (int(bi),)

            n_ints_list = n_ints_override or n_ints_for_scale_types(st)

            build_population_cache(
                model=model, params=params, n_ints_list=n_ints_list,
                n_scales=args.n_scales or 1000,
                n_batches=args.n_batches or 50,
                jobs=args.jobs, redo=args.redo,
                skip_below=args.skip_below, skip_stride=args.skip_stride,
                required_idx=required_idx,
                early_stop=not args.no_early_stop,
                sir_oversample=args.oversample,
                n_move_sweeps=args.sweeps, move_dx_max=args.dx_max,
                backend=args.backend, save_scales=args.save_scales,
            )
            built += 1

    if built == 0:
        warn("populations: nothing matched the fitness/hypothesis selection.")


def cmd_genpop_jsd_fit(args):
    """JSD goodness-of-fit β search over the genpop distribution cache.

    For every (model × ScaleType × H/I fitness) cell, scans β and reports the
    best-fit β + Jensen-Shannon distance for step-sizes, scale-degrees, and
    scale-intervals (the new analogue of the legacy `evaluate jsd`).  Prints a
    table and caches the result to `Cache/genpop_jsd_fit/results.yaml`.
    """
    import yaml
    from config import PATH_CACHE
    from genpop.jsd_fit import run_jsd_fit, HI_FITNESSES, SMC_MODELS, SCALE_TYPES

    fitnesses = _parse_csv(args.fitness) if args.fitness else list(HI_FITNESSES)
    models = _parse_csv(args.model) if args.model else list(SMC_MODELS)
    scale_types = _parse_csv(args.scale_type) if args.scale_type else list(SCALE_TYPES)

    results = run_jsd_fit(models=models, scale_types=scale_types, fitnesses=fitnesses,
                          bw=args.bw)

    # Printed table: one row per (model, ScaleType, fitness), columns per observable.
    print(f"\n{'model':12s} {'ScaleType':12s} {'fitness':7s} "
          f"{'steps β/JSD':>16s} {'degrees β/JSD':>16s} {'intervals β/JSD':>16s}")
    for model in models:
        for st in scale_types:
            for fitness in fitnesses:
                res = results.get(model, {}).get(st, {}).get(fitness)
                if not res:
                    continue
                cells = []
                for obs in ("steps", "degrees", "intervals"):
                    r = res.get(obs)
                    cells.append(f"{r['best_beta']:.2g}/{r['jsd']:.3f}" if r else "—")
                print(f"{model:12s} {st:12s} {fitness:7s} "
                      f"{cells[0]:>16s} {cells[1]:>16s} {cells[2]:>16s}")

    out_dir = PATH_CACHE / "genpop_jsd_fit"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else out_dir / "results.yaml"
    with open(out_path, "w") as fh:
        yaml.safe_dump(results, fh, default_flow_style=False, sort_keys=True)
    info(f"[genpop-jsd-fit] wrote {out_path}")


def cmd_melody_explore(args):
    """Show the 2x2 grid of empirical step-size distributions for the
    canonical-Melody decision (4 subsets × 4 sampling strategies overlaid).
    """
    import matplotlib.pyplot as plt
    from canonical_melody import explore_distributions
    from scales import load_all_scales
    df = load_all_scales()
    explore_distributions(df, nmax=args.nmax)
    plt.show()


def cmd_melody_check(args):
    """Validate canonical Melody I₀ against folk melodic interval data.

    Convolves the empirical Vocal step-size KDE with the folk-mean P(k)
    (distribution of scale steps spanned per melodic interval) to produce
    a zero-free-parameter prediction of the melodic interval distribution,
    then overlays it against the empirical folk corpus mean and a pure
    exp(-I/i0_overlay) reference.

    The key diagnostic is `i0_predicted_tail`: the exponential decay
    constant fitted to the convolution-mixture prediction.  If the model
    is self-consistent it should land near the empirically measured ~207 ct.
    """
    import matplotlib.pyplot as plt
    from canonical_melody import (
        melody_check, melody_check_mean_k,
        parse_fix_params, plot_melody_check, plot_melody_check_mean_k,
    )
    from scales import load_all_scales

    df = load_all_scales()

    if args.mode == "mean-k":
        fix = parse_fix_params(args.fix_params) if args.fix_params else None
        result = melody_check_mean_k(
            df,
            subset=args.subset,
            strategy=args.strategy,
            i0_overlay=args.i0_overlay,
            refit=args.refit,
            fix_params=fix,
            nmax=args.nmax,
        )
        print()
        print("=" * 64)
        print("Melody self-consistency check (mean-k scaling)")
        print(f"  mean_k:   {result['mean_k']:.3f}  (expect ≈ 1.6)")
        print(f"  i0_overlay: {result['i0_overlay']:.1f} cents")
        if args.refit:
            print("  refit params (fit to Y_predicted):")
            for k, v in result["refit_params"].items():
                print(f"    {k}: {v:.6g}")
        print("=" * 64)
        plot_melody_check_mean_k(result)
    else:
        fix = parse_fix_params(args.fix_params) if args.fix_params else None
        result = melody_check(
            df,
            subset=args.subset,
            strategy=args.strategy,
            i0_overlay=args.i0_overlay,
            refit=args.refit,
            fix_params=fix,
            nmax=args.nmax,
            use_empirical_ps=args.use_empirical_ps,
        )
        print()
        print("=" * 64)
        print("Melody self-consistency check (convolution)")
        print(f"  P_S source:         {result['ps_source']}")
        print(f"  mean_k:             {result['mean_k']:.3f}  (expect ≈ 1.6)")
        print(f"  i0_overlay:         {result['i0_overlay']:.1f} cents")
        print(f"  i0_predicted_tail:  {result['i0_predicted_tail']:.1f} cents")
        if args.refit:
            print("  refit params (fit to Y_predicted):")
            for k, v in result["refit_params"].items():
                print(f"    {k}: {v:.6g}")
        print("=" * 64)
        plot_melody_check(result)

    plt.show()


def cmd_melody_fit(args):
    """Fit the canonical Melody model and print fitted parameters.

    Defaults: subset='Vocal', strategy='region_scale' (regional cap
    × 1/n_intervals).  Use ``--fix-params`` to pin one or more of
    sigma/L/I0 at known values; the rest are optimised.  ``--plot``
    overlays the empirical KDE and the fitted density (caller closes
    the window).
    """
    import matplotlib.pyplot as plt
    from canonical_melody import fit, parse_fix_params, plot_fit
    from scales import load_all_scales

    df = load_all_scales()
    fix = parse_fix_params(args.fix_params) if args.fix_params else None
    fitted, result = fit(
        df,
        subset=args.subset,
        strategy=args.strategy,
        fix_params=fix,
        nmax=args.nmax,
    )

    print()
    print("=" * 64)
    print("Canonical Melody fit")
    print(f"  subset:   {args.subset}")
    print(f"  strategy: {args.strategy}")
    if fix:
        print(f"  fixed:    {fix}")
    print()
    print("  Fitted parameters (copy into models.yaml under `melody.canonical`):")
    for k in ("sigma", "L", "I0"):
        print(f"    {k}: {fitted[k]:.6g}")
    print()
    print("  Optimizer status:")
    print(f"    success:    {result.success}")
    print(f"    message:    {result.message}")
    print(f"    objective:  {result.fun:.6g}")
    print(f"    iterations: {result.nit}")
    print()
    print("=" * 64)

    if args.plot:
        plot_fit(df, args.subset, args.strategy, fitted, nmax=args.nmax)
        plt.show()


def cmd_melody_fit_intervals(args):
    """Fit canonical Melody directly to the folk melodic-interval distribution.

    Independent of the scale-step-size fit. Empirical target is the
    folk-mean P_I over semitones 1..14 (I=0 excluded). Useful as a
    second I₀ estimate from melody data alone.
    """
    import matplotlib.pyplot as plt
    from canonical_melody import (
        fit_to_melodic_intervals, parse_fix_params,
        plot_fit_to_melodic_intervals,
    )

    fix = parse_fix_params(args.fix_params) if args.fix_params else None
    fitted, result = fit_to_melodic_intervals(fix_params=fix)

    print()
    print("=" * 64)
    print("Canonical Melody fit — direct to folk melodic intervals")
    if fix:
        print(f"  fixed:    {fix}")
    print()
    print("  Fitted parameters:")
    for k in ("sigma", "L", "I0"):
        print(f"    {k}: {fitted[k]:.6g}")
    print()
    print("  Optimizer status:")
    print(f"    success:    {result.success}")
    print(f"    message:    {result.message}")
    print(f"    objective:  {result.fun:.6g}")
    print(f"    iterations: {result.nit}")
    print("=" * 64)

    if args.plot:
        plot_fit_to_melodic_intervals(fitted)
        plt.show()


# --- Argparse --------------------------------------------------------------

# ----- arg-parser builders -------------------------------------------------
#
# One builder per subcommand.  Each builder gets the subparser, adds its
# own flags, and is wired up in `build_parser` below.  Shared flags live
# in `_common` and `_fitness_hyp`.
#
# Style: keep each `add_argument` to one or two lines.  Help text is a
# short phrase — long explanations belong in the cmd_*() docstrings.

def _common(p: argparse.ArgumentParser) -> None:
    """Flags every subcommand accepts."""
    p.add_argument("--redo", action="store_true", help="ignore cache; overwrite outputs")
    p.add_argument("--jobs", type=int, default=1, help="multiprocessing pool size")
    p.add_argument("--config", default=str(DEFAULT_MODELS_YAML), help="path to models.yaml")
    # Reproducer / custom-scale-type overrides.  Unset (the default) leaves the
    # repo's Cache/ and Data/ roots exactly as they were.  `main()` applies all
    # three via config.apply_path_overrides before any stage runs, so every
    # downstream loader (yaml defaults, cache dirs, scale corpus) follows them.
    p.add_argument("--cache-dir", dest="cache_dir", default=None,
                   help="override the Cache/ root (default: repo Cache/)")
    p.add_argument("--data-dir", dest="data_dir", default=None,
                   help="override the Data/ root (default: repo Data/)")
    p.add_argument("--quiet", action="store_true", help="suppress per-iter progress")
    # Z'-estimator knobs: override the yaml defaults.  Used by normalize
    # and any subcommand that calls into the Z machinery.
    p.add_argument("--nrep", type=int, default=None, help="reps per batch (default: yaml)")
    p.add_argument("--n-scales", dest="n_scales", type=int, default=None, help="scales/rep (default: yaml)")
    p.add_argument("--n-batches", dest="n_batches", type=int, default=None, help="batches for SE (default: yaml)")
    p.add_argument("--n-ints", dest="n_ints", default=None, help="subset of n_ints, csv (default: all)")
    p.add_argument(
        "--z-source", dest="z_source", default="legacy",
        choices=("legacy", "python", "cpp"),
        help="where downstream stages read log Z from",
    )


def _fitness_hyp(p: argparse.ArgumentParser, *, fitness_required: bool = False, hyp_required: bool = False) -> None:
    """The shared (fitness × hypothesis) selectors.

    Both default to optional (None), which triggers defaults in the cmd_* function.
    """
    p.add_argument("--fitness", required=fitness_required, default=None, help="csv fitness names (default: all enabled)")
    p.add_argument("--hypothesis", required=hyp_required, default=None, help="csv hypothesis names (default: all enabled)")


def _no_fitness_hyp_defaults(p: argparse.ArgumentParser) -> None:
    """Stub so _select() doesn't blow up for fitness/hyp-less subcommands."""
    p.set_defaults(fitness=None, hypothesis=None)


def _add_prepare(sub):
    p = sub.add_parser("prepare", help="load + cache empirical scales")
    _common(p); _no_fitness_hyp_defaults(p)
    p.set_defaults(func=cmd_prepare)


def _add_precompute(sub):
    # No hypothesis: fitness tables are functions of interval value only.
    p = sub.add_parser("precompute", help="build fitness tables (one per fitness fn)")
    _common(p)
    p.add_argument("--fitness", default=None, help="csv fitness names (default: all enabled)")
    p.set_defaults(hypothesis=None, func=cmd_precompute)


def _add_figdata(sub):
    p = sub.add_parser("figdata", help="derived empirical stats for figs")
    _common(p); _no_fitness_hyp_defaults(p)
    p.add_argument("--builders", default=None, help="csv subset of figdata builders")
    p.set_defaults(func=cmd_figdata)


def _add_figs(sub):
    p = sub.add_parser("figs", help="render paper / SI figures")
    _common(p); _no_fitness_hyp_defaults(p)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--name", default=None, help="csv figure/table name(s)")
    g.add_argument("--main", action="store_true", help="render every main-paper figure")
    g.add_argument("--si", action="store_true", help="render every supplement figure")
    g.add_argument("--tables", action="store_true",
                   help="write every supplement .tex table into paper/tables/")
    p.set_defaults(func=cmd_figs)


def _add_normalize(sub):
    # --fitness is required at runtime for fitness-based hypotheses; M_only_*
    # have no fitness so cmd_normalize lets it be omitted there.
    p = sub.add_parser("normalize", help="estimate log Z' per (fitness × hypothesis × N)")
    _fitness_hyp(p, fitness_required=False, hyp_required=True)
    _common(p)
    p.add_argument("--backend", default=None, choices=("python", "cpp"),
                   help="MC backend; default = per-hypothesis (cpp for MH/H_only, python otherwise)")
    p.add_argument("--source", default="canonical", choices=("kde", "canonical"),
                   help="(M_only_* only) P_E source: legacy step KDE or canonical Melody PMF")
    p.set_defaults(func=cmd_normalize)


def _add_compare(sub):
    p = sub.add_parser("compare", help="named LLR comparison over enabled fitnesses")
    _common(p); _no_fitness_hyp_defaults(p)
    p.add_argument("--comparison", required=True,
                   choices=("m_vs_mh", "m_vs_h", "m_vs_his", "m_vs_mh_simplex"),
                   help="m_vs_mh (direct), m_vs_h (decomposed), m_vs_his (decomposed), m_vs_mh_simplex (decomposed)")
    p.add_argument("--fitness", default=None, help="csv subset of fitness names (default: all enabled)")
    p.add_argument("--z-policy", dest="z_policy", default="default",
                   choices=("default", "always-new", "always-old"),
                   help="log Z source policy (see src/z_source.py)")
    p.add_argument("--source", dest="source", default="canonical",
                   choices=("kde", "canonical"),
                   help="(m_vs_h, m_vs_his, m_vs_mh_simplex) P_E source for M_only")
    p.set_defaults(func=cmd_compare)


def _add_list_fitness(sub):
    p = sub.add_parser("list-fitness", help="list fitness functions from models.yaml")
    _common(p); _no_fitness_hyp_defaults(p)
    p.set_defaults(func=cmd_list_fitness)


def _add_list_hypotheses(sub):
    p = sub.add_parser("list-hypotheses", help="list hypotheses from models.yaml")
    _common(p); _no_fitness_hyp_defaults(p)
    p.set_defaults(func=cmd_list_hypotheses)


def _add_list_runs(sub):
    p = sub.add_parser("list-runs", help="list (fitness × hypothesis) compositions")
    _fitness_hyp(p, fitness_required=False, hyp_required=False)
    _common(p)
    p.set_defaults(func=cmd_list_runs)


def _add_genpop_jsd(sub):
    p = sub.add_parser("genpop-jsd", help="MH/SIR sweep + JSD vs empirical")
    _common(p); _no_fitness_hyp_defaults(p)
    p.add_argument("--fitness", default=None, help="csv subset of fitness names (default: all enabled)")
    p.add_argument("--params", default=None, help="restrict params, e.g. 'n_partials=3,rho=1'")
    p.add_argument("--nrep-genpop", dest="nrep_genpop", type=int, default=10,
                   help="MH reps per cell (legacy default 10)")
    p.add_argument("--n-scales-genpop", dest="n_scales_genpop", type=int, default=10000,
                   help="scales per MH rep (legacy default 10000)")
    p.add_argument("--bias-ints", dest="bias_ints", action="store_true", default=True,
                   help="MH proposal biases steps from P_E (default on)")
    p.add_argument("--no-bias-ints", dest="bias_ints", action="store_false",
                   help="MH proposal samples steps uniformly")
    p.add_argument("--reference", default="mh", choices=("mh", "h_only"),
                   help="reference hypothesis set: 'mh' or 'h_only'")
    p.add_argument("--save-populations", dest="save_populations", action="store_true",
                   help="also write per-(β,rep) populations to Cache/genpop_save/")
    p.add_argument("--sir-oversample", dest="sir_oversample", type=int, default=10,
                   help="SIR raw-draw multiplier for H_only (default 10)")
    p.add_argument("--backend", default="python", choices=("python", "cpp"),
                   help="'python' in-process MC; 'cpp' uses src/cpp/build/genpop")
    p.set_defaults(func=cmd_genpop_jsd)


def _add_genpop_save(sub):
    # β is one of: --beta, --beta-index, or neither (auto argmin per matching ScaleType).
    p = sub.add_parser("genpop-save", help="save one cell's MH/SIR population")
    _common(p)
    p.add_argument("--fitness", default=None, help="fitness-function name (required)")
    p.add_argument("--hypothesis", default=None, help="hypothesis name (required)")
    p.add_argument("--params", default=None, help="full param combo, e.g. 'n_partials=3,rho=1'")
    p.add_argument("--beta", type=float, default=None, help="literal β (exclusive with --beta-index)")
    p.add_argument("--beta-index", dest="beta_index", type=int, default=None,
                   help="index into beta_grid (exclusive with --beta)")
    p.add_argument("--nrep-genpop", dest="nrep_genpop", type=int, default=10,
                   help="MH reps per cell (legacy default 10)")
    p.add_argument("--n-scales-genpop", dest="n_scales_genpop", type=int, default=10000,
                   help="scales per MH rep (legacy default 10000)")
    p.add_argument("--bias-ints", dest="bias_ints", action="store_true", default=True,
                   help="MH proposal biases steps from P_E (default on)")
    p.add_argument("--no-bias-ints", dest="bias_ints", action="store_false",
                   help="MH proposal samples steps uniformly")
    p.add_argument("--sir-oversample", dest="sir_oversample", type=int, default=10,
                   help="SIR raw-draw multiplier for H_only (default 10)")
    p.set_defaults(func=cmd_genpop_save)


def _add_populations(sub):
    p = sub.add_parser(
        "populations",
        help="generate + cache annealed-SMC populations (genpop_pop)",
    )
    _common(p)
    p.add_argument("--fitness", default=None, help="csv fitness names (default: all enabled)")
    p.add_argument("--hypothesis", default=None,
                   help="csv SIR hypothesis names (default: all H_only_/H_IS_/MH_simplex_)")
    p.add_argument("--params", default=None,
                   help="pin a param combo, e.g. 'w=2'; default reads best_params.yaml")
    p.add_argument("--oversample", type=int, default=20,
                   help="SMC base-draw multiplier (n_draws = oversample × n_scales)")
    p.add_argument("--sweeps", type=int, default=10,
                   help="rejuvenation Metropolis sweeps per β")
    p.add_argument("--dx-max", dest="dx_max", type=int, default=50,
                   help="max cents per rejuvenation transfer move")
    p.add_argument("--skip-below", dest="skip_below", type=float, default=1.0,
                   help="low-β skip threshold (drop every other β below this)")
    p.add_argument("--skip-stride", dest="skip_stride", type=int, default=2,
                   help="keep every Nth β below --skip-below (2 = every other)")
    p.add_argument("--no-early-stop", dest="no_early_stop", action="store_true",
                   help="force the full β grid (don't stop on population collapse)")
    p.add_argument("--backend", default="cpp", choices=("python", "cpp"),
                   help="'cpp' = production annealed-SMC binary; 'python' = reference")
    p.add_argument("--save-scales", dest="save_scales", action="store_true",
                   help="also persist the raw int16 populations (default: distributions only)")
    p.set_defaults(func=cmd_populations)


def _add_genpop_jsd_fit(sub):
    p = sub.add_parser(
        "genpop-jsd-fit",
        help="best-fit β by JSD vs empirical (steps/degrees/intervals) over genpop dist",
    )
    _common(p)
    p.add_argument("--fitness", default=None,
                   help="csv H/I fitness names (default: H_GP,H_GFO,H_HP,I_HK,I_SE,I_BE)")
    p.add_argument("--model", default=None,
                   help="csv models (default: H_only,H_IS,MH_simplex)")
    p.add_argument("--scale-type", dest="scale_type", default=None,
                   help="csv ScaleTypes (default: Vocal,Instrumental,Theory)")
    p.add_argument("--bw", type=float, default=0.025,
                   help="Gaussian smoothing bandwidth factor (× empirical std)")
    p.add_argument("--out", default=None,
                   help="output yaml path (default: Cache/genpop_jsd_fit/results.yaml)")
    p.set_defaults(func=cmd_genpop_jsd_fit)


def _add_melody_check(sub):
    p = sub.add_parser(
        "melody-check",
        help="validate canonical Melody via folk melodic interval data",
    )
    _common(p); _no_fitness_hyp_defaults(p)
    p.add_argument("--mode", default="convolution",
                   choices=("convolution", "mean-k"),
                   help=(
                       "convolution: full P_k convolution mixture vs empirical; "
                       "mean-k: average of per-corpus mean_k-scaled P_S vs empirical"
                   ))
    p.add_argument("--subset", default="Vocal",
                   choices=("Vocal", "Instrumental", "Theory", "Recording"),
                   help="step-size KDE subset (canonical: Vocal)")
    p.add_argument("--strategy", default="region_scale",
                   choices=("scale_size", "scale", "region", "region_scale"),
                   help="weighting strategy (canonical: region_scale)")
    p.add_argument("--i0-overlay", dest="i0_overlay", type=float, default=207.0,
                   help="(convolution mode) exponential overlay constant in cents")
    p.add_argument("--refit", action="store_true",
                   help="(convolution mode) also fit canonical Melody params to Y_predicted")
    p.add_argument("--use-empirical-ps", dest="use_empirical_ps",
                   action="store_true",
                   help=("(convolution mode) use empirical Vocal step-size KDE "
                         "as P_S instead of the canonical Melody model PMF "
                         "(default). The empirical path is a coherence check; "
                         "the model path is the actual model test."))
    p.add_argument("--fix-params", dest="fix_params", default=None,
                   help="NAME=VALUE,... params to pin (only meaningful with --refit)")
    p.add_argument("--nmax", type=int, default=20, help="regional sample cap")
    p.set_defaults(func=cmd_melody_check)


def _add_melody_explore(sub):
    p = sub.add_parser("melody-explore", help="2x2 grid of empirical step-size distributions")
    _common(p); _no_fitness_hyp_defaults(p)
    p.add_argument("--nmax", type=int, default=20, help="regional sample cap")
    p.set_defaults(func=cmd_melody_explore)


def _add_melody_fit(sub):
    p = sub.add_parser("melody-fit", help="fit canonical Melody model + print params")
    _common(p); _no_fitness_hyp_defaults(p)
    p.add_argument("--subset", default="Vocal",
                   choices=("Vocal", "Instrumental", "Theory", "Recording"),
                   help="empirical subset (canonical: Vocal)")
    p.add_argument("--strategy", default="region_scale",
                   choices=("scale_size", "scale", "region", "region_scale"),
                   help="weighting strategy (canonical: region_scale)")
    p.add_argument("--fix-params", dest="fix_params", default=None,
                   help="NAME=VALUE,... params to pin during fit")
    p.add_argument("--plot", action="store_true", help="overlay KDE + fit (plt.show)")
    p.add_argument("--nmax", type=int, default=20, help="regional sample cap")
    p.set_defaults(func=cmd_melody_fit)


def _add_melody_fit_intervals(sub):
    p = sub.add_parser(
        "melody-fit-intervals",
        help="fit canonical Melody directly to folk melodic-interval data",
    )
    _common(p); _no_fitness_hyp_defaults(p)
    p.add_argument("--fix-params", dest="fix_params", default=None,
                   help="NAME=VALUE,... params to pin during fit")
    p.add_argument("--plot", action="store_true",
                   help="overlay empirical + fit (plt.show)")
    p.set_defaults(func=cmd_melody_fit_intervals)


def _add_validate(sub):
    p = sub.add_parser("validate", help="diff new vs legacy log Z arrays")
    _fitness_hyp(p, fitness_required=False, hyp_required=False)
    _common(p)
    p.add_argument("--save", default=None, help="optional path to dump diff arrays (.npz)")
    p.set_defaults(func=cmd_validate)


def _add_summary(sub):
    p = sub.add_parser("summary", help="vs-uniform LLR decomposition for all four models")
    _common(p); _no_fitness_hyp_defaults(p)
    p.add_argument("--fitness", default=None, help="csv subset of fitness names (default: all enabled)")
    p.add_argument("--source", dest="source", default="canonical",
                   choices=("canonical", "kde"),
                   help="P_E source for M_only (default: canonical)")
    p.add_argument("--z-policy", dest="z_policy", default="default",
                   choices=("default", "always-new", "always-old"),
                   help="Z' source policy (see src/z_source.py)")
    p.add_argument("--nmax", type=int, default=20, help="regional sample cap")
    p.add_argument(
        "--write-best-params", dest="write_best_params", action="store_true",
        default=False,
        help=(
            "additionally write Cache/summary/best_params.yaml with the "
            "best-fit (beta, params) per (ScaleType, fitness, hyp_family); "
            "required by the step-density subcommand"
        ),
    )
    p.set_defaults(func=cmd_summary)


def _add_step_density(sub):
    p = sub.add_parser(
        "step-density",
        help="IS-reweighted step-size density per (fitness × hyp × N)",
    )
    _fitness_hyp(p, fitness_required=False, hyp_required=False)
    _common(p)
    p.add_argument("--scale-type", dest="scale_type", default=None,
                   help="csv subset of {Vocal,Instrumental,Theory}")
    p.add_argument("--backend", default=None, choices=("python", "cpp"),
                   help="MC backend (default: cpp)")
    p.set_defaults(func=cmd_step_density)


def _add_degree_density(sub):
    p = sub.add_parser(
        "degree-density",
        help="IS-reweighted scale-degree density per (fitness × hyp × N)",
    )
    _fitness_hyp(p, fitness_required=False, hyp_required=False)
    _common(p)
    p.add_argument("--scale-type", dest="scale_type", default=None,
                   help="csv subset of {Vocal,Instrumental,Theory}")
    p.add_argument("--beta-mode", dest="beta_mode", default="best",
                   choices=("best", "grid"),
                   help="'best' = single best β per cell (default); "
                        "'grid' = full LLR β sweep")
    p.add_argument("--backend", default=None, choices=("python", "cpp"),
                   help="MC backend (default: cpp)")
    p.set_defaults(func=cmd_degree_density)


def _add_step_density_eval(sub):
    p = sub.add_parser(
        "step-density-eval",
        help="Pool step-density cells and report LLR vs uniform baseline.",
    )
    _fitness_hyp(p, fitness_required=False, hyp_required=False)
    _common(p)
    p.add_argument("--scale-type", dest="scale_type", default=None,
                   help="csv subset of {Vocal,Instrumental,Theory}")
    p.add_argument("--backend", default=None, choices=("python", "cpp"),
                   help="which cache tree to read (default: cpp)")
    p.add_argument("--out", default=None,
                   help="optional path to save the full LLR table as .npz")
    p.add_argument(
        "--normalisation", default="per_step",
        choices=("per_step", "raw", "weighted_mean"),
        help="how to scale the printed/saved LLR (default: per_step).",
    )
    p.set_defaults(func=cmd_step_density_eval)


def _add_nulls(sub):
    p = sub.add_parser("nulls", help="random-fitness parametric-bootstrap null distributions")
    _common(p)
    # --nrep from _common sets B (bootstrap replicate count; default 10 000 when
    # omitted, handled in cmd_nulls).
    p.set_defaults(func=cmd_nulls)


# Order is the order subcommands appear in --help.
_SUBCOMMANDS = (
    _add_prepare,
    _add_precompute,
    _add_figdata,
    _add_normalize,
    _add_compare,
    _add_summary,
    _add_step_density,
    _add_step_density_eval,
    _add_degree_density,
    _add_nulls,
    _add_figs,
    _add_genpop_jsd,
    _add_genpop_save,
    _add_populations,
    _add_genpop_jsd_fit,
    _add_melody_check,
    _add_melody_explore,
    _add_melody_fit,
    _add_melody_fit_intervals,
    _add_validate,
    _add_list_fitness,
    _add_list_hypotheses,
    _add_list_runs,
)


def build_parser() -> argparse.ArgumentParser:
    """Construct and return the CLI argument parser with all subcommands."""
    p = argparse.ArgumentParser(prog="pipeline.py")
    sub = p.add_subparsers(dest="cmd", required=True)
    for add in _SUBCOMMANDS:
        add(sub)
    return p


def main(argv=None) -> None:
    """Parse CLI arguments and dispatch to the appropriate subcommand handler."""
    args = build_parser().parse_args(argv)
    # Redirect the config/cache/data roots BEFORE any stage runs, so the
    # override reaches every lazily-imported loader.  In production all three
    # resolve to their historical defaults (`--config` defaults to the repo
    # yaml; `--cache-dir`/`--data-dir` default to None = no change).
    config.apply_path_overrides(
        models=getattr(args, "config", None),
        cache_dir=getattr(args, "cache_dir", None),
        data_dir=getattr(args, "data_dir", None),
    )
    set_quiet(bool(args.quiet))
    args.func(args)


if __name__ == "__main__":
    main()

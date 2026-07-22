"""Generate populations of scales and calibrate β by matching empirical KDEs.

Two files split the work along its natural logical seam:

* ``generate_populations.py`` — *how* one population is drawn at a single
  (model, params, β, n_ints) cell.  Owns the MH chain (`ScaleGenerator`, a
  verbatim port of the legacy class) and the SIR alternative used by the
  H_only_* hypotheses.  Pure algorithm — no yaml, no caches.

* ``population_experiments.py`` — *what we do with grids of them*.  Owns
  the β sweep (`sweep_jsd`, used to find the β where generated populations
  best match empirical scale-degree distributions per ScaleType) and the
  exemplar save (`save_populations`, used by fig 4c).  Owns the cache file
  layout under ``Cache/genpop_jsd/`` and ``Cache/genpop_save/``.

Public API
----------
``generate_one_population(model, params, beta, n_ints, ...)``
    Draw one population.  Dispatches MH vs SIR via `model.hypothesis_name`.

``population_jsd(ints, empirical_kdes, scale_types)``
    Jensen-Shannon divergence of a population's scale-degree KDE against
    each empirical ScaleType's KDE.

``sweep_jsd(model, ...)``
    Run the (params × n_ints × β) sweep on one composed model; cache the
    aggregated JSD array per cell.

``save_populations(model, params, n_ints, beta=...)``
    Save the raw populations at one β (literal, indexed, or argmin from
    the sweep cache).

``genpop_beta_grid()``
    The genpop β grid (``logspace(-4, 2, 61)``) — distinct from
    ``defaults.beta_grid()`` (see ``memory:genpop_beta_grid_distinct``).

``matching_scale_types(model)``
    Which empirical ScaleTypes a generated population is compared against.

``chain_worker(args)``
    Multiprocessing entry point.  Exposed so `population_experiments`
    can pickle it into a worker pool; not part of the user-facing API.

Backends
--------
This package contains the pure-Python implementation, which is also the
reference for the C++ port (``src/cpp/{mh_chain,sir,jsd,kde}.hpp``).  The
C++ backend is the production fast path; ``pipeline.py``'s
``--backend cpp|python`` flag picks between ``cpp_backend.run_cpp_genpop``
and the Python ``sweep_jsd`` here.  See the project root's CLAUDE.md for
the cpp/python policy.
"""
from .generate_populations import (
    NMAX,
    P1a, P1b, P1c, P2a, P2b, DX_MAX, NSTEP,
    ScaleGenerator,
    chain_worker,
    generate_one_population,
    is_h_only,
    matching_scale_types,
    population_jsd,
    run_annealed_sir,
    sir_integrand_kind,
)
from .population_experiments import (
    genpop_beta_grid,
    save_populations,
    sweep_jsd,
)
from .population_cache import (
    build_population_cache,
    kept_beta_grid,
    load_pooled,
    pool_population,
)
from .population_distributions import (
    mixed_model_pmf,
    pmf_on_grid,
    scale_degrees_from_population,
    scale_intervals_from_population,
    steps_from_population,
)
from .jsd_fit import fit_cell, run_jsd_fit

__all__ = [
    # Algorithm layer
    "ScaleGenerator",
    "generate_one_population",
    "population_jsd",
    "matching_scale_types",
    "is_h_only",
    "sir_integrand_kind",
    "run_annealed_sir",
    "chain_worker",
    # Orchestration layer (legacy JSD calibration)
    "sweep_jsd",
    "save_populations",
    "genpop_beta_grid",
    # Orchestration layer (annealed-SMC population cache)
    "build_population_cache",
    "kept_beta_grid",
    "pool_population",
    "load_pooled",
    # Distribution-derivation layer (stage 6)
    "steps_from_population",
    "scale_degrees_from_population",
    "scale_intervals_from_population",
    "pmf_on_grid",
    "mixed_model_pmf",
    # JSD goodness-of-fit β search
    "fit_cell",
    "run_jsd_fit",
    # Legacy constants (re-exported so external comparisons against the
    # legacy module find them at the package's top level).
    "NMAX", "P1a", "P1b", "P1c", "P2a", "P2b", "DX_MAX", "NSTEP",
]

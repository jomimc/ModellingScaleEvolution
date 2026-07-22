"""Figure data builders and orchestrator.

This module is the central registry for all figdata builders — modules that
compute and cache derived data used by the figure-rendering pipeline.

Two kinds of builder:
  * Standard builders (registered in BUILDERS, run by default via `build_all`).
  * Opt-in builders (in BUILDERS but excluded from the default sweep by
    `_OPT_IN_BUILDERS`) — heavier computations used only in specialized cases.

The builders themselves live in separate modules (build_empirical.py,
build_harmonic.py, build_intprob.py, etc.); this module just orchestrates
which ones run and in what order.

Entry point: `build_all(redo=False, only=None)` — call directly from a notebook
or via `pipeline.py figdata`.
"""
from __future__ import annotations

from typing import Tuple

from log import info, stage

# Import the builder functions and their dependencies.
from figdata.build_empirical import (
    build_step_pool,
    build_scale_degree_kde,
    build_scale_size,
    build_gini,
    build_melodic_coef,
)
from figdata.build_intprob import (
    build_global as build_int_prob_lognorm_global,
)
from figdata.build_harmonic import (
    build_harmonic_counts,
    build_range_expected,
)
from figdata.build_hi_scoring_examples import build_hi_scoring_examples
from figdata.build_step_distill import build_step_llr


# Every builder here has at least one live consumer.  Five others were retired
# in the 2026-07-15 restructure (they ran on every invocation but nothing read
# their caches) and now live in `old_modules/figdata_orphaned_builders.py`:
# step_stats, null_step, step_kde, corpus_scale_degrees, and the opt-in
# int_prob_lognorm_region.  (step_pool was archived alongside them but is a
# live dependency of build_range_expected, so it was restored on 2026-07-21.)
BUILDERS = {
    # Pooled empirical step intervals per ScaleType; consumed by range_expected.
    "step_pool":         build_step_pool,          # -> build_range_expected
    # Core empirical statistics for main and SI figures.
    "scale_degree_kde":  build_scale_degree_kde,   # -> genpop.generate_populations
    "scale_size":        build_scale_size,         # -> si_figs.make_si_scale_size_*
    "gini":              build_gini,               # -> si_figs.make_si_gini
    "melodic_coef":      build_melodic_coef,       # -> canonical_melody
    "int_prob_lognorm":  build_int_prob_lognorm_global,   # -> fig2 panel D

    # Harmonic counts and range expected: formerly lazy-called from fig2,
    # now pre-buildable via the pipeline.
    "harmonic_counts":   build_harmonic_counts,    # -> fig2, si_harmonic_counts
    "range_expected":    build_range_expected,     # -> fig2 panel E
    "hi_scoring_examples": build_hi_scoring_examples,  # -> si_figs.make_si_hi_scoring_examples

    # Distilled step-size LLR table: pools the multi-GB step_density_cpp tree
    # once into a few-KB pickle so the fig4/fig5 LLR heatmaps render in Tier 1
    # without the heavy caches (see figdata.build_step_distill).
    "step_llr":          build_step_llr,           # -> step_eval.step_density_llr_table
}


# Opt-in only: heavier builders skipped by a plain `build_all()` sweep.  Must
# be requested explicitly via `only=(...)`.  Empty since the only member
# (int_prob_lognorm_region) was retired; kept because `build_all` still honours
# it and the next heavy builder will want it.
_OPT_IN_BUILDERS: Tuple[str, ...] = ()


def build_all(redo: bool = False, only: Tuple[str, ...] | None = None) -> None:
    """Run all registered figure-data builders (unless overridden).

    Parameters
    ----------
    redo
        If True, recompute and overwrite all caches. If False, skip any that
        already exist.
    only
        If given, build only these named builders (e.g. ``only=("step_pool",)``).
        Even opt-in builders can be forced via `only`.
    """
    targets = only or tuple(n for n in BUILDERS if n not in _OPT_IN_BUILDERS)
    # Label is "figdata" (not "figdata.build_empirical" as it was when this
    # orchestrator lived inside that module) — it now sweeps every builder.
    with stage("figdata"):
        for name in targets:
            if name not in BUILDERS:
                raise KeyError(f"unknown builder {name!r}; valid: {list(BUILDERS)}")
            info(f"building figure-data cache: {name}")
            BUILDERS[name](redo=redo)

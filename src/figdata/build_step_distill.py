"""Distil the step-size LLR table into a small figure-data artifact.

`step_eval.step_density_llr_table` produces a tiny (few-KB) table of
log-likelihood ratios — but only by pooling the multi-gigabyte
``step_density_cpp`` tree (the frozen output of the heavy step-density MC).
The fig4 / fig5 step-size LLR *heatmaps* read that table at render time, which
would otherwise make them un-renderable without the Tier 2 heavy caches.

This builder pools that table **once** over the full canonical superset (every
enabled H/I fitness x every hyp family x every ScaleType) and caches the result
under ``figdata/step_llr__<normalisation>.pkl``.  `step_density_llr_table`
then slices whatever subset a figure asks for straight out of this cache, so
the heatmaps render in Tier 1 from figure-data alone.

It runs as part of the normal ``pipeline.py figdata`` sweep (registered in
`figdata/__init__.py`).  Because it goes through `cache.load_or_compute`, a
machine that already has the ``.pkl`` (i.e. any Tier 1 reproducer) returns it
without ever touching ``step_density_cpp``; only a first build or an explicit
``--redo`` on a machine that owns the heavy caches re-pools it.

Only the ``per_step`` normalisation is built by default — it is the only mode
any figure requests.  The other modes (``raw`` / ``weighted_mean``) stay
available on demand: asking for one just falls through to the raw-cache
computation in `step_density_llr_table`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

from cache import load_or_compute
from config import load_fitnesses, scale_type_names
from log import info

# The full set of cells to pool, so any figure's request is a subset of it.
# Fitness list is read live from models.yaml (enabled fitnesses only) so it stays in
# step with the rest of the pipeline; the hyp families and ScaleTypes mirror
# the defaults `pipeline.py step-density-eval` uses.
_HYP_FAMILIES: Tuple[str, ...] = ("H_only", "H_IS", "MH_simplex", "M_only", "IS_only")

# Normalisation modes to distil.  Keep this to what figures actually read;
# see the module docstring.
_NORMALISATIONS: Tuple[str, ...] = ("per_step",)


def build_step_llr(
    redo: bool = False,
    normalisations: Tuple[str, ...] = _NORMALISATIONS,
    config_path: Path | None = None,
) -> None:
    """Build (or load) the distilled step-size LLR superset table(s).

    Parameters
    ----------
    redo
        Recompute and overwrite even if the cache exists.  This re-pools the
        heavy ``step_density_cpp`` tree, so only pass it on a machine that
        owns those caches (see `heavy_cache_frozen_no_reruns` — this reads the
        frozen MC output, it does not re-run the MC).
    normalisations
        Which normalisation modes to distil (default ``("per_step",)``).
    config_path
        Optional models.yaml path forwarded to `load_fitnesses`; defaults to the
        pipeline's standard config.
    """
    # Imported here (not at module load) so `figdata` stays importable without
    # pulling in the step-evaluation stack until this builder actually runs.
    from step_eval import step_density_llr_table

    fitnesses = sorted(load_fitnesses(path=config_path, include_disabled=False))
    scale_types = list(scale_type_names())

    for norm in normalisations:
        def _compute(norm: str = norm):
            info(f"distilling step-size LLR table (normalisation={norm}) "
                 f"from step_density_cpp — fitnesses={fitnesses}")
            # allow_distilled=False forces the raw-cache pooling, so the
            # distiller never reads the very file it is about to write.
            return step_density_llr_table(
                fitness_names=fitnesses,
                hyp_families=list(_HYP_FAMILIES),
                scale_types=scale_types,
                normalisation=norm,
                allow_distilled=False,
            )

        load_or_compute("figdata", f"step_llr__{norm}", _compute, redo=redo, ext="pkl")

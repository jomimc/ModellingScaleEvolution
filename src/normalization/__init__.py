"""Monte Carlo log Z' estimation.

One file per model type:

- ``z_estimator`` — shared MC core called by every wrapper.  Handles
  batching, deterministic SeedSequence seeding, multiprocessing
  chunking, append-only cache I/O, SE diagnostics and pooled-mean
  reporting.  Branches on ``integrand_kind`` to handle either
  ``+β·fitness(S)`` (MH, H_only) or ``+β·fitness(S) + Σ_i log L_IS(S_i; σ, L)``
  (H_IS) per scale.
- ``z_mh`` — Melody+Harmony reference measure.  Uses the
  ``pE_step`` / ``pE_step_octave`` sampler (legacy step KDE; cpp now
  uses the canonical Melody PMF — see ``src/cpp/README.md``).
- ``z_h_only`` — Harmony-only reference measure
  (``uniform_simplex_constrained`` sampler with R from the empirical
  R | N bootstrap pool or fixed at 1200 for Theory).
- ``z_h_is`` — H_only sampler + a fixed-parameter IS likelihood
  factor on the per-scale integrand.  IS params (σ, L) come from
  ``models.yaml`` under ``melody.canonical``.
- ``z_m_only`` — standalone (no shared MC loop).  Same sampler as
  H_only but the integrand is ``Σ_i log P_E(S_i)`` (no β, no
  fitness-params) so it's a 0-d scalar per batch.  See the docstring
  in that file for why this is intentionally separate.

The dispatcher ``estimate_Z_all_n`` below routes by ``model.sampler``
(and, for ``uniform_simplex_constrained``, by hypothesis prefix) so
callers don't need to know which per-model file handles which kind
of model.  M_only doesn't go through this dispatcher because it has
no FitnessModel — ``pipeline.cmd_normalize`` calls
``estimate_Z_M_only_all_n`` directly when it sees an ``M_only_*``
hypothesis.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from fitness_functions import FitnessModel


def estimate_Z_all_n(
    model: FitnessModel,
    *,
    sampler: str | None = None,          # accepted for back-compat; ignored
    n_ints_list: List[int] | None = None,
    nrep: int | None = None,
    n_scales: int | None = None,
    n_batches: int | None = None,
    redo: bool = False,
    jobs: int = 1,
) -> Dict[int, np.ndarray]:
    """Estimate log Z' for every relevant n_ints — dispatches by model type.

    Routes to the per-model wrapper that owns this model's sampler:

    - ``pE_step`` / ``pE_step_octave`` → ``z_mh.estimate_Z_MH_all_n``
    - ``uniform_simplex_constrained`` + hypothesis ``H_IS_*`` →
      ``z_h_is.estimate_Z_H_IS_all_n``
    - ``uniform_simplex_constrained`` + anything else (i.e. ``H_only_*``) →
      ``z_h_only.estimate_Z_H_only_all_n``

    M_only is intentionally NOT routed here — it has no FitnessModel.
    Callers handle M_only separately by calling
    ``z_m_only.estimate_Z_M_only_all_n`` with the ScaleType directly.

    If ``n_ints_list`` is None, the wrapper derives the range from
    the empirical data per its ScaleType filter.
    """
    if model.sampler in ("pE_step", "pE_step_octave"):
        from .z_mh import estimate_Z_MH_all_n
        return estimate_Z_MH_all_n(
            model,
            n_ints_list=n_ints_list,
            nrep=nrep,
            n_scales=n_scales,
            n_batches=n_batches,
            redo=redo,
            jobs=jobs,
        )
    if model.sampler == "uniform_simplex_constrained":
        # H_only, H_IS, and MH_simplex all share this sampler.
        # Distinguish by hypothesis name prefix; MH_simplex_ must be
        # checked before H_only / H_IS because it starts with "MH_".
        hyp = model.hypothesis_name or ""
        if hyp.startswith("MH_simplex_"):
            from .z_mh_simplex import estimate_Z_MH_simplex_all_n
            return estimate_Z_MH_simplex_all_n(
                model,
                n_ints_list=n_ints_list,
                nrep=nrep,
                n_scales=n_scales,
                n_batches=n_batches,
                redo=redo,
                jobs=jobs,
            )
        if hyp.startswith("H_IS_"):
            from .z_h_is import estimate_Z_H_IS_all_n
            return estimate_Z_H_IS_all_n(
                model,
                n_ints_list=n_ints_list,
                nrep=nrep,
                n_scales=n_scales,
                n_batches=n_batches,
                redo=redo,
                jobs=jobs,
            )
        from .z_h_only import estimate_Z_H_only_all_n
        return estimate_Z_H_only_all_n(
            model,
            n_ints_list=n_ints_list,
            nrep=nrep,
            n_scales=n_scales,
            n_batches=n_batches,
            redo=redo,
            jobs=jobs,
        )
    raise ValueError(
        f"estimate_Z_all_n: cannot dispatch model {model.name!r} "
        f"with sampler {model.sampler!r}; supported samplers are "
        f"'pE_step', 'pE_step_octave', 'uniform_simplex_constrained'"
    )

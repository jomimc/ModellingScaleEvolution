"""log Z' estimation for the Melody+Harmony (MH) reference measure.

MH samples step intervals i.i.d. from the empirical step KDE
(``pE_step`` for non-octave V/I cells; ``pE_step_octave`` for Theory
cells rescaled to sum=1200). The fitness is then ``+β · fitness(S)`` for each
of the six harmony fitness functions; ``estimate_Z_via_MC`` averages
``exp(+β·fitness)`` over the MC sample to give log Z'(β, params, n_ints).

The n_ints range is derived from the empirical data:

- ``model.octave == False`` (Vocal / Instrumental cells): the union of
  n_ints values across V and I scales.
- ``model.octave == True`` (Theory cells): the n_ints values present
  in Theory scales (in practice {4..9}).

No yaml field encodes these — they come from
``z_estimator.n_ints_for_scale_types`` reading
``scales.load_all_scales()``.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from config import scale_types_with_octave
from fitness_functions import FitnessModel

from .z_estimator import (
    estimate_Z_via_MC,
    n_ints_for_scale_types,
)


def _check_is_mh(model: FitnessModel) -> None:
    """Raise if ``model`` doesn't look like an MH model."""
    if model.sampler not in ("pE_step", "pE_step_octave"):
        raise ValueError(
            f"estimate_Z_MH: expected a Melody+Harmony model "
            f"(sampler in {{'pE_step', 'pE_step_octave'}}); "
            f"got {model.sampler!r} for {model.name!r}"
        )


def estimate_Z_MH(
    model: FitnessModel,
    *,
    n_ints: int,
    nrep: int | None = None,
    n_scales: int | None = None,
    n_batches: int | None = None,
    redo: bool = False,
    jobs: int = 1,
    return_se: bool = False,
    load_only: bool = False,
) -> np.ndarray:
    """Estimate log Z' for one MH cell ``(model, n_ints)``.

    Picks the sampler from ``model.octave`` (``pE_step_octave`` for
    octave-closed Theory, ``pE_step`` otherwise). ``model.sampler_kwargs``
    is passed through verbatim (empty by default for MH).
    """
    _check_is_mh(model)
    return estimate_Z_via_MC(
        model,
        sampler_name=model.sampler,
        sampler_kwargs=dict(model.sampler_kwargs),
        n_ints=n_ints,
        nrep=nrep,
        n_scales=n_scales,
        n_batches=n_batches,
        redo=redo,
        jobs=jobs,
        return_se=return_se,
        load_only=load_only,
    )


def estimate_Z_MH_all_n(
    model: FitnessModel,
    *,
    n_ints_list: List[int] | None = None,
    nrep: int | None = None,
    n_scales: int | None = None,
    n_batches: int | None = None,
    redo: bool = False,
    jobs: int = 1,
    load_only: bool = False,
) -> Dict[int, np.ndarray]:
    """Estimate log Z' for every n_ints in this MH model's natural range.

    If ``n_ints_list`` is None, the range is derived from the
    empirical data: V+I for non-octave MH, Theory for octave MH.
    """
    _check_is_mh(model)
    if n_ints_list is None:
        # The MH reference spans every ScaleType that shares this octave-ness
        # (non-octave = V/I today, octave = Theory), read from models.yaml.
        scale_types = scale_types_with_octave(bool(model.octave))
        n_ints_list = n_ints_for_scale_types(*scale_types)
    out: Dict[int, np.ndarray] = {}
    for n in n_ints_list:
        out[n] = estimate_Z_MH(
            model,
            n_ints=n,
            nrep=nrep,
            n_scales=n_scales,
            n_batches=n_batches,
            redo=redo,
            jobs=jobs,
            load_only=load_only,
        )
    return out

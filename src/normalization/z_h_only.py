"""log Z' estimation for the Harmony-only (H_only) reference measure.

H_only samples scales uniformly on the truncated simplex
``{S : sum(S) = R}`` where R is either fixed at 1200 cents (Theory)
or drawn per-sample from the regional-weighted empirical ``R | N``
bootstrap pool (V/I). Fitness is ``+β · fitness(S)``; ``estimate_Z_via_MC``
averages ``exp(+β·fitness)`` to give log Z'(β, params, n_ints) for each
ScaleType-specific hypothesis.

H_only is paired with M_only and H_IS in the new H/M log-likelihood
ratio: all three models share this sampler so the ``log V`` term
factors out cleanly in the LR (see ``paper/methodology_audit.md``
§F). The split between Theory (R=1200) and V/I (R bootstrap) is
encoded in ``model.sampler_kwargs`` from the yaml hypothesis entry
(``H_only_Theory`` uses ``R_source: fixed_1200``; ``H_only_Vocal`` /
``H_only_Instrumental`` use ``R_source: empirical`` with the matching
``scale_type``).

The n_ints range is derived from the empirical data filtered to
``model.target_scale_type`` — e.g. ``H_only_Theory`` loops over Theory's
n_ints {4..9}; ``H_only_Vocal`` loops over Vocal's range.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from config import scale_type_names
from fitness_functions import FitnessModel

from .z_estimator import (
    estimate_Z_via_MC,
    n_ints_for_scale_types,
)


def _check_is_h_only(model: FitnessModel) -> None:
    """Raise if ``model`` doesn't look like an H_only model."""
    if model.sampler != "uniform_simplex_constrained":
        raise ValueError(
            f"estimate_Z_H_only: expected an H_only model "
            f"(sampler='uniform_simplex_constrained'); "
            f"got {model.sampler!r} for {model.name!r}"
        )


def estimate_Z_H_only(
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
    """Estimate log Z' for one H_only cell ``(model, n_ints)``.

    Uses the ``uniform_simplex_constrained`` sampler with
    ``model.sampler_kwargs`` (R_source, scale_type, nmax) from the
    yaml hypothesis entry.
    """
    _check_is_h_only(model)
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


def estimate_Z_H_only_all_n(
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
    """Estimate log Z' for every n_ints in this H_only model's natural range.

    If ``n_ints_list`` is None, the range is derived from the
    empirical data filtered to ``model.target_scale_type``. Models
    without a target_scale_type fall back to the union of all three.
    """
    _check_is_h_only(model)
    if n_ints_list is None:
        st = model.target_scale_type
        scale_types = (st,) if st else scale_type_names()
        n_ints_list = n_ints_for_scale_types(*scale_types)
    out: Dict[int, np.ndarray] = {}
    for n in n_ints_list:
        out[n] = estimate_Z_H_only(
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

"""log Z' estimation for the H_IS (Harmony + Interval-Spacing) model.

H_IS is the Harmony fitness ``C_H`` β-tilted on the same truncated-simplex
reference measure as H_only, with an additional fixed-parameter
interval-spacing likelihood factor multiplying the integrand::

    Z_H_IS(β, params) = E_S[ exp(+β · fitness(S)) · ∏_i L_IS(S_i; σ, L) ]

where the sample distribution over S is uniform on
``Δ_R`` with R drawn from the bootstrap pool (V/I) or fixed at 1200
(Theory) — exactly H_only's reference measure.

The IS parameters ``(σ, L)`` are **fixed at the canonical Melody fit**
read from ``models.yaml`` under ``melody.canonical``. Run
``pipeline.py melody-fit`` first and copy the printed numbers into
that block; the loader raises a helpful error if they're missing.

Per-sample integrand (in log space)::

    log integrand(S) = +β · fitness(S) + Σ_i log L_IS(S_i; σ, L)

The IS factor doesn't depend on β or fitness params, so it's computed
once per sample and broadcast inside the MC core (see
``z_estimator._one_rep_logz`` with ``integrand_kind='beta_fitness_plus_is'``).

The n_ints range is derived from the empirical data filtered to
``model.target_scale_type`` — same as H_only.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from config import scale_type_names
from fitness_functions import FitnessModel

from .z_estimator import (
    estimate_Z_via_MC,
    n_ints_for_scale_types,
)


def _check_is_h_is(model: FitnessModel) -> None:
    """Raise if ``model`` doesn't look like an H_IS model.

    H_IS shares H_only's sampler (``uniform_simplex_constrained``); the
    distinguishing mark is the hypothesis name starting with ``H_IS_``.
    Both checks are enforced so a misrouted call surfaces early.
    """
    if model.sampler != "uniform_simplex_constrained":
        raise ValueError(
            f"estimate_Z_H_IS: expected an H_IS model "
            f"(sampler='uniform_simplex_constrained'); "
            f"got {model.sampler!r} for {model.name!r}"
        )
    if not (model.hypothesis_name or "").startswith("H_IS_"):
        raise ValueError(
            f"estimate_Z_H_IS: expected an H_IS_* hypothesis; "
            f"got {model.hypothesis_name!r} for {model.name!r}"
        )


def load_canonical_is_params() -> Dict[str, float]:
    """Read ``melody.canonical.{sigma, L}`` from ``models.yaml``.

    Thin wrapper around ``canonical_params.load_canonical_is_params``
    kept here so existing ``from normalization.z_h_is import
    load_canonical_is_params`` imports keep working.
    """
    from .canonical_params import load_canonical_is_params as _load
    return _load()


def estimate_Z_H_IS(
    model: FitnessModel,
    *,
    n_ints: int,
    is_params: Optional[Dict[str, float]] = None,
    nrep: int | None = None,
    n_scales: int | None = None,
    n_batches: int | None = None,
    redo: bool = False,
    jobs: int = 1,
    return_se: bool = False,
    load_only: bool = False,
) -> np.ndarray:
    """Estimate log Z' for one H_IS cell ``(model, n_ints)``.

    Uses the same sampler as H_only (``uniform_simplex_constrained``)
    with ``model.sampler_kwargs`` from the yaml hypothesis entry. The
    extra IS likelihood factor uses ``(σ, L)`` from ``is_params`` if
    given, else loaded from ``melody.canonical`` in yaml.

    Parameters
    ----------
    is_params : dict, optional
        ``{"sigma": float, "L": float}``. If None, loaded from
        ``models.yaml`` via ``load_canonical_is_params``. Passing
        explicit values is useful for testing (e.g. setting
        ``L=0, sigma=1e6`` to make the IS factor trivial and recover
        the H_only result).
    """
    _check_is_h_is(model)
    if is_params is None:
        is_params = load_canonical_is_params()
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
        integrand_kind="beta_fitness_plus_is",
        integrand_kwargs={"is_params": dict(is_params)},
        load_only=load_only,
    )


def estimate_Z_H_IS_all_n(
    model: FitnessModel,
    *,
    is_params: Optional[Dict[str, float]] = None,
    n_ints_list: List[int] | None = None,
    nrep: int | None = None,
    n_scales: int | None = None,
    n_batches: int | None = None,
    redo: bool = False,
    jobs: int = 1,
    load_only: bool = False,
) -> Dict[int, np.ndarray]:
    """Estimate log Z' for every n_ints in this H_IS model's natural range.

    n_ints range derived from the empirical data filtered to
    ``model.target_scale_type`` (mirrors H_only). IS params loaded
    once and reused across the n_ints loop.
    """
    _check_is_h_is(model)
    if is_params is None:
        is_params = load_canonical_is_params()
    if n_ints_list is None:
        st = model.target_scale_type
        scale_types = (st,) if st else scale_type_names()
        n_ints_list = n_ints_for_scale_types(*scale_types)
    out: Dict[int, np.ndarray] = {}
    for n in n_ints_list:
        out[n] = estimate_Z_H_IS(
            model,
            n_ints=n,
            is_params=is_params,
            nrep=nrep,
            n_scales=n_scales,
            n_batches=n_batches,
            redo=redo,
            jobs=jobs,
            load_only=load_only,
        )
    return out

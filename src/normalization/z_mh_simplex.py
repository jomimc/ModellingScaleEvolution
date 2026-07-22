"""log Z' estimation for the MH_simplex (Melody+Harmony on simplex) model.

MH_simplex is the **exact** LLR-vs-uniform analogue of the main MH model.
It uses the same uniform-on-truncated-simplex reference measure as H_only
and H_IS (so log V cancels exactly), with a per-scale integrand that
includes the full canonical Melody PMF:

    Z_MH_simplex(β, params) = E_S[ exp(+β · fitness(S)) · P_M(S) ]

where P_M is the **sum-normalised canonical Melody PMF** — the IS·MC
product evaluated on the integer-cent grid and renormalised to sum to 1
— with (σ, L, I0) fixed at ``melody.canonical`` from ``models.yaml``.

Unlike the existing ``MH_default``/``MH_octave`` hypotheses (which use
the pE_step reference measure and require an approximation for LLR vs
uniform), MH_simplex shares the uniform-simplex reference measure so:

    LLR(MH_simplex vs uniform) = e_MH_simplex(S) + log V_cell

is exact, the same identity that holds for H_only, H_IS and M_only.

Integrand in log space::

    log integrand(S) = +β · fitness(S) + Σ_j log P_M(S_j; σ, L, I0)

This is ``integrand_kind="beta_fitness_plus_m"`` in ``z_estimator``.

Parameter conventions
---------------------
- n_ints range: derived from the empirical data filtered to
  ``model.target_scale_type``, exactly as H_only and H_IS do.
- m_params: ``{"sigma": float, "L": float, "I0": float}``.
  If None, loaded from yaml via ``load_canonical_m_params()``.
- Best-(β, params) selection at summary time follows the same
  ``aggregate_by_scale_type`` path as H_IS — each ScaleType picks its
  own best cell from the regional-weighted mean LR.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from config import scale_type_names
from fitness_functions import FitnessModel

from .canonical_params import load_canonical_m_params
from .z_estimator import (
    estimate_Z_via_MC,
    n_ints_for_scale_types,
)


def _check_is_mh_simplex(model: FitnessModel) -> None:
    """Raise if ``model`` doesn't look like an MH_simplex model."""
    if model.sampler != "uniform_simplex_constrained":
        raise ValueError(
            f"estimate_Z_MH_simplex: expected sampler='uniform_simplex_constrained'; "
            f"got {model.sampler!r} for {model.name!r}"
        )
    if not (model.hypothesis_name or "").startswith("MH_simplex_"):
        raise ValueError(
            f"estimate_Z_MH_simplex: expected an MH_simplex_* hypothesis; "
            f"got {model.hypothesis_name!r} for {model.name!r}"
        )


def estimate_Z_MH_simplex(
    model: FitnessModel,
    *,
    n_ints: int,
    m_params: Optional[Dict[str, float]] = None,
    nrep: int | None = None,
    n_scales: int | None = None,
    n_batches: int | None = None,
    redo: bool = False,
    jobs: int = 1,
    return_se: bool = False,
    load_only: bool = False,
) -> np.ndarray:
    """Estimate log Z' for one MH_simplex cell ``(model, n_ints)``.

    Uses the same sampler as H_IS (``uniform_simplex_constrained``)
    with ``model.sampler_kwargs`` from the yaml hypothesis entry. The
    per-scale additive factor uses the full canonical Melody PMF (IS·MC)
    with params from ``m_params`` if given, else from yaml.

    Parameters
    ----------
    m_params : dict, optional
        ``{"sigma": float, "L": float, "I0": float}``. If None, loaded
        from ``models.yaml`` via ``load_canonical_m_params``.
    """
    _check_is_mh_simplex(model)
    if m_params is None:
        m_params = load_canonical_m_params()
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
        integrand_kind="beta_fitness_plus_m",
        integrand_kwargs={"m_params": dict(m_params)},
        load_only=load_only,
    )


def estimate_Z_MH_simplex_all_n(
    model: FitnessModel,
    *,
    m_params: Optional[Dict[str, float]] = None,
    n_ints_list: List[int] | None = None,
    nrep: int | None = None,
    n_scales: int | None = None,
    n_batches: int | None = None,
    redo: bool = False,
    jobs: int = 1,
    load_only: bool = False,
) -> Dict[int, np.ndarray]:
    """Estimate log Z' for every n_ints in this MH_simplex model's natural range.

    n_ints range derived from the empirical data filtered to
    ``model.target_scale_type`` (mirrors H_only / H_IS). M params loaded
    once and reused across the n_ints loop.
    """
    _check_is_mh_simplex(model)
    if m_params is None:
        m_params = load_canonical_m_params()
    if n_ints_list is None:
        st = model.target_scale_type
        scale_types = (st,) if st else scale_type_names()
        n_ints_list = n_ints_for_scale_types(*scale_types)
    out: Dict[int, np.ndarray] = {}
    for n in n_ints_list:
        out[n] = estimate_Z_MH_simplex(
            model,
            n_ints=n,
            m_params=m_params,
            nrep=nrep,
            n_scales=n_scales,
            n_batches=n_batches,
            redo=redo,
            jobs=jobs,
            load_only=load_only,
        )
    return out

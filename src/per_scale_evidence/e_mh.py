"""Per-empirical-scale log p_MH for one MH model.

Per-scale formula (legacy convention; see package docstring)::

    log p_MH(S_i; β, params) = +β · fitness(S_i, params) - log Z_MH(β, params, N_i)

The step density ``p_E_step(S_i)`` is omitted from this expression on
purpose — it cancels in the m_vs_mh direct-ratio LR, so
the legacy LLR machinery in `model_comparison.py` never materialises
it. The new code keeps that contract.

Scales whose octave-ness doesn't match ``model.octave`` are NaN: a
non-octave MH model has nothing to say about Theory scales, and vice
versa.

Z source
--------
``log Z_MH`` for MH fitnesses has three possible sources (see
``z_source.py``):

- ``"legacy"`` (default policy for everything but I_BE): pre-computed
  HPC artifacts under ``MinimalFigs/Precompute/CostFn/
  AverageLikeNorm_Model/``.
- ``"cpp"``: ``Cache/Z_cpp/`` (default policy for ``I_BE`` only —
  legacy artifact has the buggy Berezovsky formula).
- ``"python"``: ``Cache/Z/``, the in-process MC sampler. Testing only.

The source is resolved per ``(fitness_name, hypothesis_name)`` via
``z_source.resolve_z_source(... policy=z_policy)``. Pass ``z_policy``
through from ``compare/m_vs_mh.py``. The resolved source name enters
the per-scale-evidence cache key so different sources don't collide.
"""
from __future__ import annotations

import numpy as np

from typing import Optional, Tuple, Union

from config import load_defaults, scale_types_with_octave
from fitness_functions import FitnessModel
from log import info, stage
from normalization.z_estimator import n_ints_for_scale_types
from per_scale_evidence.empirical_fitness import empirical_fitness
from scales import load_all_scales
from z_source import VALID_SOURCES, load_log_z_with_se, resolve_z_source


def per_scale_evidence_MH(
    model: FitnessModel,
    *,
    z_policy: str = "default",
    z_source_override: Optional[str] = None,
    redo: bool = False,
    jobs: int = 1,
    return_se: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Optional[np.ndarray]]]:
    """Compute ``log p_MH(S_i; β, params)`` for every empirical scale.

    Parameters
    ----------
    model : FitnessModel
        An MH model (sampler ``pE_step`` or ``pE_step_octave``).
    z_policy : str, default ``"default"``
        Routing policy for log Z. Forwarded to
        ``z_source.resolve_z_source``. Default routes to ``"legacy"``
        for most MH fitnesses, ``"cpp"`` for I_BE.
    z_source_override : str or None, default None
        If set (``"legacy"`` / ``"python"`` / ``"cpp"``), bypass policy
        resolution and read log Z from this source directly. Intended
        for validation scripts that prime a specific cache.
    redo : bool
        If True, recompute and overwrite the cached array.
    jobs : int
        Forwarded to ``per_scale_evidence.empirical_fitness.empirical_fitness`` for the
        per-scale fitness evaluation.
    return_se : bool, default False
        If True, return ``(mean_array, se_array)``. ``se_array`` is
        ``None`` when the resolved z_source carries no SE (currently
        only ``"legacy"``).

    Returns
    -------
    (n_emp_scales, n_β, *model.param_shape) float32 array, or
    a ``(mean, se)`` tuple if ``return_se`` is True. NaN out of scope.

    Fitness is deterministic, so the per-scale SE equals the matching
    cell's ``log Z_se`` (broadcast over the scales sharing that
    ``n_ints``).
    """
    if z_source_override is not None:
        if z_source_override not in VALID_SOURCES:
            raise ValueError(
                f"z_source_override must be one of {VALID_SOURCES}; "
                f"got {z_source_override!r}"
            )
        z_source_name = z_source_override
    else:
        z_source_name = resolve_z_source(
            fitness_name=model.fitness_name or model.name,
            hypothesis_name=model.hypothesis_name or "",
            policy=z_policy,
        )
    defaults = load_defaults()

    def _compute() -> dict:
        df = load_all_scales()
        fitnesses, _meta = empirical_fitness(model, redo=redo, jobs=jobs)
        beta_grid = defaults.beta_grid()
        n_beta = len(beta_grid)
        param_shape = tuple(model.param_shape)
        n_emp = len(df)

        # n_ints range from empirical data — same rule as normalization/z_mh.py:
        # every ScaleType sharing this model's octave-ness (from models.yaml).
        scale_types_for_range = scale_types_with_octave(bool(model.octave))
        n_ints_list = n_ints_for_scale_types(*scale_types_for_range)

        with stage(f"per_scale_evidence[{model.name}]: load Z (source={z_source_name})"):
            z_by_n: dict = {}
            z_se_by_n: dict = {}
            any_se = False
            for n in n_ints_list:
                try:
                    mean, se = load_log_z_with_se(model, n, source=z_source_name)
                except FileNotFoundError:
                    continue
                z_by_n[n] = mean
                if se is not None:
                    z_se_by_n[n] = se
                    any_se = True

        # In scope: every ScaleType sharing this model's octave-ness.
        in_scope = df["ScaleType"].isin(
            scale_types_with_octave(bool(model.octave))
        ).to_numpy()

        out_mean = np.full((n_emp, n_beta, *param_shape), np.nan, dtype=float)
        out_se = (
            np.full((n_emp, n_beta, *param_shape), np.nan, dtype=float)
            if any_se else None
        )
        beta_broadcast = beta_grid.reshape((-1,) + (1,) * len(param_shape))
        n_ints_arr = df["n_ints"].to_numpy()

        with stage(f"per_scale_evidence[{model.name}]: combine"):
            for i in range(n_emp):
                if not in_scope[i]:
                    continue
                n_i = int(n_ints_arr[i])
                if n_i not in z_by_n:
                    continue
                fitness_i = fitnesses[i]
                if np.isnan(fitness_i).any():
                    continue
                out_mean[i] = beta_broadcast * fitness_i - z_by_n[n_i]
                if out_se is not None and n_i in z_se_by_n:
                    # Fitness is deterministic — SE comes entirely from log Z.
                    out_se[i] = z_se_by_n[n_i]

        info(
            f"per_scale_evidence[MH:{model.name}, zsrc={z_source_name}]: "
            f"{int(np.isfinite(out_mean[:, 0]).all(axis=tuple(range(1, out_mean.ndim - 1))).sum())} "
            f"of {n_emp} empirical scales evaluated"
            + (" (with SE)" if any_se else " (no SE for this source)")
        )
        return {
            "mean": out_mean.astype(defaults.cache_dtype),
            "se": (
                out_se.astype(defaults.cache_dtype) if out_se is not None else None
            ),
        }

    result = _compute()
    if return_se:
        return result["mean"], result.get("se")
    return result["mean"]

"""Per-empirical-scale log p_H_only for one H_only model.

Per-scale formula::

    log p_H_only(S_i; β, params) = +β · fitness(S_i, params)
                                   − log V_cell(T_i, N_i)
                                   − log Z_H_only(β, params, N_i)

``log V_cell`` is cell-level (not per-scale): analytic ``log V(1200, N_i)``
for Theory, ``log V_pooled`` over the empirical R bootstrap pool for V/I.

Scales whose ``ScaleType`` doesn't match ``model.target_scale_type``
are NaN.
"""
from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np

from config import load_defaults, r_source_for
from fitness_functions import FitnessModel
from log import info, stage
from normalization.z_estimator import n_ints_for_scale_types
from per_scale_evidence.empirical_fitness import empirical_fitness
from R_pool import R_bootstrap_pool
from scales import load_all_scales
from simplex import log_simplex_volume
from z_source import VALID_SOURCES, load_log_z_with_se, resolve_z_source


def _log_V_for_cell(scale_type: str, n_ints: int, nmax: int = 20) -> float:
    """log V for one (scale_type, n_ints) cell.

    R_source ``fixed_1200`` (octave types): analytic V(R=1200). R_source
    ``empirical`` (non-octave types): V_pooled over the regional-weighted
    empirical R bootstrap pool. The branch keys on the ScaleType's
    ``R_source`` from models.yaml (``config.r_source_for``) since V depends
    on how R is drawn.
    """
    if r_source_for(scale_type) == "fixed_1200":
        return log_simplex_volume(n_ints, R=1200.0, c=0.0)
    R_values, probs = R_bootstrap_pool(n_ints, scale_type, nmax)
    return log_simplex_volume(n_ints, R_pool=(R_values, probs), c=0.0)


def per_scale_evidence_H_only(
    model: FitnessModel,
    *,
    z_policy: str = "default",
    z_source_override: Optional[str] = None,
    redo: bool = False,
    jobs: int = 1,
    nmax: int = 20,
    return_se: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Optional[np.ndarray]]]:
    """Compute ``log p_H_only(S_i; β, params)`` for every empirical scale.

    Z source resolved per (fitness, hypothesis) via
    ``z_source.resolve_z_source(... policy=z_policy)``. H_only_*
    hypotheses always route to ``"cpp"`` regardless of policy (no
    legacy artifacts exist) — so SE is always available. Pass
    ``z_source_override`` (``"legacy"`` / ``"python"`` / ``"cpp"``)
    to bypass policy resolution; intended for validation scripts that
    prime a specific cache.

    Returns ``(n_emp_scales, n_β, *param_shape)`` float32 array of the
    mean evidence, or ``(mean, se)`` tuple if ``return_se`` is True
    (fitness and log V are deterministic so the per-scale SE equals the
    cell's log Z_se). NaN for scales outside
    ``model.target_scale_type``.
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

        target = model.target_scale_type
        n_ints_list = n_ints_for_scale_types(target)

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

        in_scope = (df["ScaleType"] == target).to_numpy()

        # Precompute log V per n_ints for the target ScaleType (cell-level).
        log_V_by_n = {n: _log_V_for_cell(target, n, nmax=nmax) for n in z_by_n}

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
                out_mean[i] = beta_broadcast * fitness_i - log_V_by_n[n_i] - z_by_n[n_i]
                if out_se is not None and n_i in z_se_by_n:
                    out_se[i] = z_se_by_n[n_i]

        info(
            f"per_scale_evidence[H_only:{model.name}, zsrc={z_source_name}]: "
            f"{int(in_scope.sum())} of {n_emp} empirical scales in scope"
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

"""Per-empirical-scale log p_H_IS for one H_IS model.

Per-scale formula::

    log p_H_IS(S_i; β, params) = +β · fitness(S_i, params)
                                  + Σ_j log L_IS(S_i,j; σ, L)
                                  − log V_cell(T_i, N_i)
                                  − log Z_H_IS(β, params, N_i)

IS params ``(σ, L)`` come from ``melody.canonical`` in ``models.yaml``
(populated by ``pipeline.py melody-fit``). They're the same params
that were used in the Z_H_IS MC, so the per-scale evidence and the
normalisation match.

Scales whose ``ScaleType`` doesn't match ``model.target_scale_type``
are NaN.
"""
from __future__ import annotations

import numpy as np

from typing import Optional, Tuple, Union

from canonical_melody import is_likelihood
from config import load_defaults
from fitness_functions import FitnessModel
from log import info, stage
from normalization.z_estimator import n_ints_for_scale_types
from normalization.z_h_is import load_canonical_is_params
from per_scale_evidence.empirical_fitness import empirical_fitness
from scales import load_all_scales
from z_source import load_log_z_with_se, resolve_z_source

from .e_h_only import _log_V_for_cell


def per_scale_evidence_H_IS(
    model: FitnessModel,
    *,
    z_policy: str = "default",
    redo: bool = False,
    jobs: int = 1,
    nmax: int = 20,
    return_se: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Optional[np.ndarray]]]:
    """Compute ``log p_H_IS(S_i; β, params)`` for every empirical scale.

    Z source resolved per (fitness, hypothesis) via
    ``z_source.resolve_z_source(... policy=z_policy)``. H_IS_*
    hypotheses route to ``"python"`` regardless of policy (no legacy
    or cpp artifacts for the H_IS integrand) — so SE is always
    available.

    Returns the mean array, or ``(mean, se)`` if ``return_se``. Fitness,
    log V, and the IS factor are all deterministic, so the per-scale
    SE equals the cell's log Z_se.
    """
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

        is_params = load_canonical_is_params()
        sigma = is_params["sigma"]
        L = is_params["L"]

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
        log_V_by_n = {n: _log_V_for_cell(target, n, nmax=nmax) for n in z_by_n}

        # Precompute Σ_j log L_IS(S_i,j) per empirical scale. The IS
        # factor doesn't depend on β or fitness params.
        ints_per_scale = df["Ints"].values
        is_log_sum = np.full(n_emp, np.nan, dtype=float)
        for i in range(n_emp):
            if not in_scope[i]:
                continue
            steps = np.asarray(ints_per_scale[i], dtype=float)
            L_vals = is_likelihood(steps, sigma, L)
            with np.errstate(divide="ignore"):
                is_log_sum[i] = float(np.log(L_vals).sum())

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
                if np.isnan(fitness_i).any() or not np.isfinite(is_log_sum[i]):
                    continue
                out_mean[i] = (
                    beta_broadcast * fitness_i
                    + is_log_sum[i]
                    - log_V_by_n[n_i]
                    - z_by_n[n_i]
                )
                if out_se is not None and n_i in z_se_by_n:
                    out_se[i] = z_se_by_n[n_i]

        info(
            f"per_scale_evidence[H_IS:{model.name}, zsrc={z_source_name}]: "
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

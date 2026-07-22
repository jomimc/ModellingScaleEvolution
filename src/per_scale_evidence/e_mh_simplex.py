"""Per-empirical-scale log p_MH_simplex for one MH_simplex model.

Per-scale formula::

    log p_MH_simplex(S_i; β, params) = +β · fitness(S_i, params)
                                        + Σ_j log P_M(S_i,j; σ, L, I0)
                                        − log V_cell(T_i, N_i)
                                        − log Z_MH_simplex(β, params, N_i)

P_M is the sum-normalised canonical Melody PMF (IS·MC product) with
(σ, L, I0) from ``melody.canonical`` in ``models.yaml``.

The formula is structurally identical to ``e_h_is.py``; the difference
is:

- The per-scale additive term uses the full P_M PMF (IS·MC) instead of
  the IS factor alone.
- The Z source resolves to ``"cpp"`` by default (same routing as H_IS),
  since the cpp backend handles MH_simplex via
  ``integrand_kind="beta_fitness_plus_m"``.

Scales whose ``ScaleType`` doesn't match ``model.target_scale_type``
are NaN.
"""
from __future__ import annotations

import numpy as np

from typing import Optional, Tuple, Union

from config import load_defaults
from fitness_functions import FitnessModel
from log import info, stage
from normalization.z_estimator import n_ints_for_scale_types
from normalization.canonical_params import load_canonical_m_params
from per_scale_evidence.empirical_fitness import empirical_fitness
from scales import load_all_scales
from z_source import load_log_z_with_se, resolve_z_source

from .e_h_only import _log_V_for_cell


def per_scale_evidence_MH_simplex(
    model: FitnessModel,
    *,
    z_policy: str = "default",
    redo: bool = False,
    jobs: int = 1,
    nmax: int = 20,
    return_se: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Optional[np.ndarray]]]:
    """Compute ``log p_MH_simplex(S_i; β, params)`` for every empirical scale.

    Z source resolved via ``z_source.resolve_z_source``; MH_simplex_*
    hypotheses route to ``"cpp"`` by default (same as H_IS).

    Returns the mean array, or ``(mean, se)`` if ``return_se``. Fitness,
    log V, and the canonical M factor are deterministic, so the
    per-scale SE equals the cell's log Z_se.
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

        m_params = load_canonical_m_params()
        sigma = m_params["sigma"]
        L = m_params["L"]
        I0 = m_params["I0"]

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

        # Precompute Σ_j log P_M(S_i,j) per empirical scale (same for every
        # (β, params) combination, so do it once outside the inner loop).
        from canonical_melody import canonical_pmf
        X_grid = np.arange(1, 900, dtype=float)
        pmf = canonical_pmf(X_grid, sigma, L, I0)
        with np.errstate(divide="ignore"):
            log_pmf_grid = np.log(pmf)

        ints_per_scale = df["Ints"].values
        m_log_sum = np.full(n_emp, np.nan, dtype=float)
        for i in range(n_emp):
            if not in_scope[i]:
                continue
            steps = np.asarray(ints_per_scale[i], dtype=float)
            log_p = np.interp(steps, X_grid, log_pmf_grid,
                              left=-np.inf, right=-np.inf)
            if np.isfinite(log_p).all():
                m_log_sum[i] = float(log_p.sum())
            else:
                m_log_sum[i] = -np.inf   # any step outside [1, 899] ⇒ impossible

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
                if np.isnan(fitness_i).any() or not np.isfinite(m_log_sum[i]):
                    continue
                out_mean[i] = (
                    beta_broadcast * fitness_i
                    + m_log_sum[i]
                    - log_V_by_n[n_i]
                    - z_by_n[n_i]
                )
                if out_se is not None and n_i in z_se_by_n:
                    out_se[i] = z_se_by_n[n_i]

        info(
            f"per_scale_evidence[MH_simplex:{model.name}, zsrc={z_source_name}]: "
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

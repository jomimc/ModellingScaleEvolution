"""Per-empirical-scale log p_M_only.

Per-scale formula::

    log p_M_only(S_i; source) = Σ_j log P_E(S_i,j; source)
                                − log V_cell(T_i, N_i)
                                − log Z_M_only(T_i, N_i, source)

No β, no fitness params — output is a single scalar per empirical scale.
Each scale uses its own ``ScaleType`` to look up the matching
``log V_cell`` and ``log Z_M_only`` cell.

Two P_E sources, same as the M_only normalisation:
- ``"kde"`` (default): legacy step KDE.
- ``"canonical"``: canonical Melody PMF from yaml.

Output spans every empirical scale (no filter): each scale gets its
own ScaleType's terms. Not cached — recomputed on every call.
"""
from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np

from config import load_defaults
from log import info, stage
from normalization.z_m_only import _make_p_e, estimate_Z_M_only
from scales import load_all_scales

from .e_h_only import _log_V_for_cell


def per_scale_evidence_M_only(
    *,
    source: str = "kde",
    redo: bool = False,
    nmax: int = 20,
    return_se: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Optional[np.ndarray]]]:
    """Compute ``log p_M_only(S_i; source)`` for every empirical scale.

    Returns ``(n_emp_scales,)`` float32 array of mean evidence, or
    ``(mean, se)`` tuple if ``return_se``. Σ log P_E and log V are
    both deterministic, so per-scale SE equals the cell's
    ``log Z_M_only_se``. M_only always has SE (python source).
    """
    defaults = load_defaults()

    def _compute() -> dict:
        df = load_all_scales()
        n_emp = len(df)

        p_e_eval = _make_p_e(source)
        ints_per_scale = df["Ints"].values
        scale_types = df["ScaleType"].to_numpy()
        n_ints_arr = df["n_ints"].to_numpy()

        # Compute Σ_j log P_E(S_i,j) per scale.
        log_p_e_sum = np.full(n_emp, np.nan, dtype=float)
        for i in range(n_emp):
            steps = np.asarray(ints_per_scale[i], dtype=float)
            P = p_e_eval(steps)
            with np.errstate(divide="ignore"):
                log_p_e_sum[i] = float(np.log(P).sum())

        # Cache (scale_type, n_ints) → (log V, log Z, log Z_se). Each
        # cell is touched once and reused across all scales in that cell.
        cell_cache: dict[tuple[str, int], tuple[float, float, float]] = {}

        def _get_cell(st: str, n: int) -> tuple[float, float, float]:
            k = (st, n)
            if k not in cell_cache:
                log_V = _log_V_for_cell(st, n, nmax=nmax)
                z_mean, z_se = estimate_Z_M_only(
                    st, n_ints=n, source=source,
                    load_only=True, return_se=True,
                )
                cell_cache[k] = (log_V, float(z_mean), float(z_se))
            return cell_cache[k]

        out_mean = np.full(n_emp, np.nan, dtype=float)
        out_se = np.full(n_emp, np.nan, dtype=float)
        with stage(f"per_scale_evidence[M_only:{source}]: combine"):
            for i in range(n_emp):
                st = str(scale_types[i])
                n = int(n_ints_arr[i])
                if st not in ("Vocal", "Instrumental", "Theory"):
                    continue
                if not np.isfinite(log_p_e_sum[i]):
                    continue
                try:
                    log_V, log_Z, log_Z_se = _get_cell(st, n)
                except Exception:
                    continue
                out_mean[i] = log_p_e_sum[i] - log_V - log_Z
                out_se[i] = log_Z_se

        info(
            f"per_scale_evidence[M_only:{source}]: "
            f"{int(np.isfinite(out_mean).sum())} of {n_emp} empirical "
            f"scales evaluated (with SE)."
        )
        return {
            "mean": out_mean.astype(defaults.cache_dtype),
            "se":   out_se.astype(defaults.cache_dtype),
        }

    result = _compute()
    if return_se:
        return result["mean"], result.get("se")
    return result["mean"]

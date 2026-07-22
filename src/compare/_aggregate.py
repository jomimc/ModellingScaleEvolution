"""Shared post-evidence aggregation for the three named comparisons.

Given a per-scale LR array ``log_lr_per_scale`` of shape
``(n_emp_scales, n_β, *param_shape)``, this module's
``aggregate_by_scale_type`` returns the per-ScaleType regional-
weighted mean LR grid, best ``(β, params)`` cell, ``frac_log_lr > 0``,
``n_used``, and ΔBIC.

The three comparisons differ only in how they build ``log_lr_per_scale``:

- ``m_vs_mh`` (direct ratio, MH vs M_only) takes it from
  ``per_scale_evidence_MH`` (merged across the two MH models).
- ``m_vs_h`` (decomposed, H_only vs M_only) builds it as
  ``e_H_only[i] − e_M_only[i]`` (with the three target-ScaleType
  H_only models merged per scale by ``ScaleType``).
- ``m_vs_his`` (decomposed, H_IS vs M_only) — same as ``m_vs_h``
  with H_IS in place of H_only.

This module knows nothing about how the per-scale LR was built; the
per-comparison files own that.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import norm

from config import valid_scale_types
from scales import load_all_scales
from weights import regional_weights


# "All" (pooled) plus the configured ScaleTypes, from models.yaml.  For the
# shipped three-type config this is ("All", "Vocal", "Instrumental", "Theory")
# — unchanged.  NB: the decomposed comparisons (compare/_decomposed.py,
# compare/summary.py) still hard-code the three per-ScaleType numerator
# hypotheses, so a non-three-type config is not yet supported end-to-end for
# compare/summary (task 04 was scoped to normalize + genpop); this list stays
# data-driven so those loops don't silently disagree with the config.
SCALE_TYPES: Tuple[str, ...] = valid_scale_types()


def _empty_result(beta_grid: np.ndarray, param_shape: tuple, with_se: bool) -> dict:
    """All-NaN scaffold for a ScaleType with no weighted support."""
    out = {
        "weighted_mean_log_lr": np.full(
            (len(beta_grid), *param_shape), np.nan, dtype=np.float32,
        ),
        "weighted_mean_log_lr_se": (
            np.full((len(beta_grid), *param_shape), np.nan, dtype=np.float32)
            if with_se else None
        ),
        "best": {
            "log_lr":           float("nan"),
            "log_lr_se":        float("nan") if with_se else None,
            "beta_idx":         -1,
            "beta":             float("nan"),
            "param_idx":        tuple(-1 for _ in param_shape),
            "params":           {},
            "n_used":           0,
            "frac_log_lr_gt0":  float("nan"),
            "bic_delta":        float("nan"),
            # Legacy p-value (see aggregate_by_scale_type).  NaN when
            # there's no weighted support.
            "p_legacy":         float("nan"),
            "weight_sum_used":  0.0,
        },
    }
    return out


def _pool_se_within_cells(
    log_lr_per_scale_se: np.ndarray,
    effective_w: np.ndarray,
    n_ints_arr: np.ndarray,
) -> Optional[np.ndarray]:
    """Pool per-scale SE per (β, params) cell into a weighted-mean SE.

    Per-scale SE comes from the per_scale_evidence layer. All scales
    sharing the same ``n_ints`` (within a ScaleType) share the same
    log Z_se value — their SE contributions are perfectly correlated,
    not independent. The correct variance formula groups by n_ints:

        Var[weighted_mean] = Σ_n (W_n / W)² · σ_n²

    where ``W_n = Σ_{i: n_ints[i] = n} w_i`` and ``σ_n`` is the SE
    common to all scales in that cell. Cells with different n_ints
    have independent log Z's (separate MC runs) so the variances add.
    """
    W = effective_w.sum()
    if W == 0:
        return None
    var_total: Optional[np.ndarray] = None
    for n in np.unique(n_ints_arr):
        mask = (n_ints_arr == n) & (effective_w > 0)
        if not mask.any():
            continue
        W_n = effective_w[mask].sum()
        # All scales with this n_ints share the same SE — pick any.
        i0 = int(np.where(mask)[0][0])
        se_n = log_lr_per_scale_se[i0].astype(np.float64)
        if not np.isfinite(se_n).all():
            # Fall back: skip this cell's contribution rather than
            # poison the whole SE with NaN.
            continue
        var_n = (W_n / W) ** 2 * se_n ** 2
        var_total = var_n if var_total is None else var_total + var_n
    if var_total is None:
        return None
    return np.sqrt(var_total)


def _pool_1d_se(
    se_arr: np.ndarray,
    effective_w: np.ndarray,
    n_ints_arr: np.ndarray,
) -> float:
    """Pool a per-scale 1D SE (constant within n_ints) into a weighted-mean SE.

    Same variance formula as ``_pool_se_within_cells`` but for a scalar
    SE per scale rather than an (n_β, *params) array.  Used to compute
    SE for component means (M_only or H_only numerator at a fixed
    best (β, params) cell).
    """
    W = float(effective_w.sum())
    if W == 0:
        return float("nan")
    var = 0.0
    for n in np.unique(n_ints_arr):
        mask = (n_ints_arr == n) & (effective_w > 0)
        if not mask.any():
            continue
        W_n = float(effective_w[mask].sum())
        i0 = int(np.where(mask)[0][0])
        se_n = float(se_arr[i0])
        if not np.isfinite(se_n):
            continue
        var += (W_n / W) ** 2 * se_n ** 2
    return float(np.sqrt(var)) if var > 0 else float("nan")


def aggregate_by_scale_type(
    log_lr_per_scale: np.ndarray,
    beta_grid: np.ndarray,
    param_shape: tuple,
    param_names: List[str],
    param_values: List[list],
    n_free: int,
    *,
    nmax: int = 20,
    log_lr_per_scale_se: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Regional-weighted aggregation per ScaleType.

    Parameters
    ----------
    log_lr_per_scale
        Shape ``(n_emp_scales, n_β, *param_shape)`` with NaN for
        out-of-scope scales.
    beta_grid
        Shape ``(n_β,)``; from `defaults.beta_grid()`.
    param_shape
        Tuple of fitness-parameter axis sizes.
    param_names, param_values
        Names + values for each fitness-parameter axis. Used to label
        the best (β, params) cell.
    n_free
        Number of "free" parameters for BIC: count of fitness-parameter
        axes that were swept (size > 1) plus 1 for β.
    nmax
        Regional sample cap; forwarded to
        `weights.regional_weights`.
    log_lr_per_scale_se
        Optional per-scale SE array, same shape as
        ``log_lr_per_scale``. When provided, the result dict carries
        ``weighted_mean_log_lr_se`` per ScaleType (pooled via
        ``_pool_se_within_cells``) and ``best.log_lr_se`` at the
        winning cell. When None, both SE fields are None.

    Returns
    -------
    ``{scale_type: {"weighted_mean_log_lr",
                    "weighted_mean_log_lr_se",
                    "best"}}`` for ``scale_type in
    ("All", "Vocal", "Instrumental", "Theory")``.
    """
    with_se = log_lr_per_scale_se is not None
    df = load_all_scales()
    n_ints_arr = df["n_ints"].to_numpy()
    by_st: Dict[str, Any] = {}
    for st in SCALE_TYPES:
        w = regional_weights(df, st, nmax=nmax)                    # (n_emp,)
        # Mask scales whose per-scale LR is NaN.
        per_scale_finite = np.isfinite(log_lr_per_scale).all(
            axis=tuple(range(1, log_lr_per_scale.ndim))
        )
        effective_w = (w * per_scale_finite).astype(np.float64)
        if effective_w.sum() == 0:
            by_st[st] = _empty_result(beta_grid, param_shape, with_se)
            continue
        w_norm = effective_w / effective_w.sum()

        # Weighted mean of LR over scales. shape: (n_β, *param_shape).
        w_b = w_norm.reshape((-1,) + (1,) * (1 + len(param_shape)))
        mean_lr = np.nansum(w_b * log_lr_per_scale, axis=0)

        # Pooled SE per (β, params) cell (or None).
        mean_lr_se = (
            _pool_se_within_cells(log_lr_per_scale_se, effective_w, n_ints_arr)
            if with_se else None
        )

        flat = np.nanargmax(mean_lr)
        best_unravel = np.unravel_index(flat, mean_lr.shape)
        beta_idx = int(best_unravel[0])
        param_idx = tuple(int(i) for i in best_unravel[1:])
        params_at_best = {
            name: param_values[i][param_idx[i]]
            for i, name in enumerate(param_names)
        }
        best_log_lr = float(mean_lr[best_unravel])

        # Per-scale LR at best (β, params) — for n_used / frac_gt0.
        idx_best = (slice(None), beta_idx) + param_idx
        per_scale_at_best = log_lr_per_scale[idx_best]
        in_use = (effective_w > 0) & np.isfinite(per_scale_at_best)
        n_used = int(in_use.sum())
        frac_gt0 = (
            float((per_scale_at_best[in_use] > 0).sum() / n_used)
            if n_used > 0 else float("nan")
        )

        # ΔBIC vs reference: 2 · N · mean_LLR − k · log(N).
        if n_used > 0:
            bic_delta = 2.0 * n_used * best_log_lr - n_free * np.log(n_used)
        else:
            bic_delta = float("nan")

        best_log_lr_se = (
            float(mean_lr_se[best_unravel]) if mean_lr_se is not None else None
        )

        # Legacy p-value: under H0 (β=0), the regional-weighted mean
        # LLR is asymptotically N(0, 1/W) with W = Σ_i ω_i (effective
        # weight sum).  This is the main-text "LLR > 2/√W" threshold
        # (two-sided): p = 2·(1 − Φ(|LLR|·√W)).  See
        # ``backup_src/src/model_comparison.py`` line ~714.
        W = float(effective_w.sum())
        if W > 0.0 and np.isfinite(best_log_lr):
            p_legacy = float(2.0 * norm.sf(abs(best_log_lr) * np.sqrt(W)))
        else:
            p_legacy = float("nan")

        by_st[st] = {
            "weighted_mean_log_lr":    mean_lr.astype(np.float32),
            "weighted_mean_log_lr_se": (
                mean_lr_se.astype(np.float32) if mean_lr_se is not None else None
            ),
            "best": {
                "log_lr":           best_log_lr,
                "log_lr_se":        best_log_lr_se,
                "beta_idx":         beta_idx,
                "beta":             float(beta_grid[beta_idx]),
                "param_idx":        param_idx,
                "params":           params_at_best,
                "n_used":           n_used,
                "frac_log_lr_gt0":  frac_gt0,
                "bic_delta":        float(bic_delta),
                "p_legacy":         p_legacy,
                "weight_sum_used":  W,
            },
        }
    return by_st


def free_param_count(param_values: List[list]) -> int:
    """``n_free`` for BIC: count of fitness-param axes that varied plus 1 for β."""
    return sum(1 for v in param_values if len(v) > 1) + 1

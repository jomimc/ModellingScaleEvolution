"""Half-vs-full QC for the regional-weighted log-LR.

Mirrors ``step_density_eval``'s convergence diagnostic at the compare
level: pool only the first ⌊K/2⌋ Z' batches, recompute the per-
ScaleType weighted mean log-LR at the same best (β, params) cell that
the full pool picked, and report ``|mean_LR(full) − mean_LR(half)|`` as
a basic sanity check on batch convergence.

This complements the pooled SE that ``compare`` already prints. The SE
is the right uncertainty estimator when the per-batch ``log Z'``
distribution is well-behaved, but it can underestimate when that
distribution is long-tailed (which happens for some cells). The half-
vs-full delta is distribution-free and serves as a coarse independent
check on the SE.

Algebraic shortcut
------------------
Per-scale log-LR splits as ``-β·fitness − Z'`` minus a denominator that is
not batched (M_only KDE or the MH ratio formulation in which the
denominator collapses to zero). So::

    log_LR_full[i, β, p] − log_LR_half[i, β, p] = z_half[n_i, β, p]
                                                  − z_full[n_i, β, p]

and the weighted-mean difference at the best cell is::

    mean_LR_full − mean_LR_half = Σ_i w_i / W · (z_half − z_full)

evaluated at the full-pool best ``(β*, p*)``.  No need to rebuild the
per-scale LR array.

The diagnostic is ``None`` when:
* every model's resolved z_source is ``'legacy'`` (no batches), or
* every relevant ``(model, n_ints)`` cache holds fewer than 2 batches,
* or the best cell has no weighted support (empty / dropped ScaleType).
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from fitness_functions import FitnessModel
from scales import load_all_scales
from weights import regional_weights
from z_source import load_log_z_half, load_log_z_with_se, resolve_z_source


def attach_log_lr_half_qc(
    result: dict,
    model_by_scale_type: Dict[str, FitnessModel],
    *,
    z_policy: str = "default",
    nmax: int = 20,
) -> None:
    """Attach ``best['log_lr_half_qc']`` (signed) to each ScaleType in place.

    ``model_by_scale_type`` maps ``"Vocal"``/``"Instrumental"``/``"Theory"``
    to the ``FitnessModel`` whose ``Z'`` batches drive the per-scale
    numerator for scales of that ScaleType.  For ``m_vs_mh`` this is the
    octave-routed MH model (V/I → ``MH_default``, T → ``MH_octave``);
    for the decomposed comparisons it is the matching ``H_only_*`` /
    ``H_IS_*`` model.

    The stored value is ``mean_LR_full − mean_LR_half`` (signed); the
    summary printer abs-formats it for display.  ``None`` when the
    diagnostic isn't available for that ScaleType.
    """
    by_st = result["by_scale_type"]
    log_lr_full = np.asarray(result["log_lr_per_scale"])

    df = load_all_scales()
    n_ints_arr = df["n_ints"].to_numpy()
    scale_type_arr = df["ScaleType"].to_numpy()

    # Pre-load (z_full, z_half) per (model, n_ints) we might need.  If no
    # half pool is available for any model, the diagnostic is N/A for
    # every ScaleType and we can bail without iterating.
    z_cache: Dict[Tuple[str, int], Tuple[np.ndarray, Optional[np.ndarray]]] = {}
    needed_ns = sorted({int(n) for n in n_ints_arr.tolist()})
    any_half = False
    for model in model_by_scale_type.values():
        source = resolve_z_source(
            fitness_name=getattr(model, "fitness_name", None) or model.name,
            hypothesis_name=getattr(model, "hypothesis_name", "") or "",
            policy=z_policy,
        )
        for n in needed_ns:
            key = (model.name, n)
            if key in z_cache:
                continue
            try:
                z_full, _ = load_log_z_with_se(model, n, source=source)
            except FileNotFoundError:
                continue
            try:
                z_half = load_log_z_half(model, n, source=source)
            except FileNotFoundError:
                z_half = None
            if z_half is not None:
                any_half = True
            z_cache[key] = (z_full, z_half)

    if not any_half:
        for st_block in by_st.values():
            st_block["best"]["log_lr_half_qc"] = None
        return

    for st, st_block in by_st.items():
        best = st_block["best"]
        beta_idx = int(best.get("beta_idx", -1))
        if beta_idx < 0:
            best["log_lr_half_qc"] = None
            continue
        param_idx = tuple(int(i) for i in best.get("param_idx", ()))
        cell = (beta_idx,) + param_idx
        per_scale_at_best = log_lr_full[(slice(None), beta_idx) + param_idx]

        w = regional_weights(df, st, nmax=nmax).astype(np.float64)
        finite = np.isfinite(per_scale_at_best)
        effective_w = w * finite
        W = float(effective_w.sum())
        if W <= 0.0:
            best["log_lr_half_qc"] = None
            continue

        # Σ_i w_i · (z_half − z_full) at the full-pool best cell, grouped
        # implicitly by (model, n_ints) via the per-scale lookup.  Scales
        # whose (model, n_ints) cache lacks a half pool are skipped — the
        # diagnostic is still informative for the rest if any contribute.
        diff = 0.0
        any_contrib = False
        for i in np.where(effective_w > 0.0)[0]:
            model_i = model_by_scale_type.get(scale_type_arr[i])
            if model_i is None:
                continue
            entry = z_cache.get((model_i.name, int(n_ints_arr[i])))
            if entry is None:
                continue
            z_full_arr, z_half_arr = entry
            if z_half_arr is None:
                continue
            diff += float(effective_w[i]) * (
                float(z_half_arr[cell]) - float(z_full_arr[cell])
            )
            any_contrib = True
        best["log_lr_half_qc"] = float(diff / W) if any_contrib else None

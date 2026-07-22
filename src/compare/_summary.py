"""Pretty-print model-comparison results.

``print_summary(result)`` prints the full per-ScaleType metric block
for one comparison-result dict (as returned by ``compare_m_vs_mh`` /
``compare_m_vs_h`` / ``compare_m_vs_his``).  Called from each
``compare_*`` wrapper unconditionally — including on cache hits — so a
re-run always shows the metrics even when nothing was recomputed.

Reports per ScaleType:
  - mean log-LR per scale (+SE if available)
  - For decomposed comparisons: separate mean log p_H (numerator) and
    mean log p_M (M_only) components
  - n scales averaged
  - frac log-LR > 0
  - ΔBIC vs reference (and the BIC k)
  - legacy p-value (two-sided gaussian on the regional-weight floor)
  - best β
  - best params
"""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np

from log import info


def _fmt_se(best: dict) -> str:
    se = best.get("log_lr_se")
    if se is None:
        return ""
    if not np.isfinite(se):
        return ""
    return f"  ± {se:.4f}"


def _fmt_half_qc(best: dict) -> str:
    """Half-vs-full QC line, or '' when the diagnostic is unavailable.

    Returned as a full pre-formatted line (indented to align under the
    SE line) so the caller can drop it in unconditionally.
    """
    qc = best.get("log_lr_half_qc")
    if qc is None or not np.isfinite(qc):
        return ""
    # Distribution-free batch-convergence check (mirrors step_density_eval).
    return f"    QC |mean_LR(full) − mean_LR(half)|:  {abs(qc):.4f}"


def _fmt_p(p: float) -> str:
    """Compact p-value formatting.  Matches legacy ``{:.3g}`` style."""
    if not np.isfinite(p):
        return "nan"
    return f"{p:.3g}"


def print_summary(
    result: dict,
    *,
    scale_types: Optional[Iterable[str]] = None,
) -> None:
    """Log one comparison-result's per-ScaleType metrics.

    ``scale_types`` lets callers restrict to a subset (default: every
    ScaleType in the result, which is ``("All", "Vocal", "Instrumental",
    "Theory")``).
    """
    kind = result.get("kind", "?")
    comparison = result.get("comparison", "?")
    fitness_name = result.get("fitness_name", "?")
    n_free = result.get("n_free_params", float("nan"))

    by_st = result.get("by_scale_type", {})
    if scale_types is None:
        scale_types = result.get(
            "scale_types", ("All", "Vocal", "Instrumental", "Theory"),
        )

    info(f"[{comparison}] {fitness_name}  (kind={kind})")
    for st in scale_types:
        st_block = by_st.get(st)
        if st_block is None:
            info(f"  {st:<13s} (no result)")
            continue
        best = st_block.get("best", {})
        log_lr   = best.get("log_lr", float("nan"))
        if not np.isfinite(log_lr) or best.get("beta_idx", -1) < 0:
            info(f"  {st:<13s} (no weighted support — dropped)")
            continue

        n_used   = best.get("n_used", 0)
        frac_gt0 = best.get("frac_log_lr_gt0", float("nan"))
        bic      = best.get("bic_delta", float("nan"))
        beta     = best.get("beta", float("nan"))
        params   = best.get("params", {})

        info(f"  {st}:")
        info(f"    mean log-LR per scale:  {log_lr:+.4f}{_fmt_se(best)}")
        qc_line = _fmt_half_qc(best)
        if qc_line:
            info(qc_line)

        # Decomposed comparisons: also print the separate H / M
        # components and their difference (== mean LR up to per-scale
        # finiteness masking).
        if kind == "decomposed":
            mean_e_num   = best.get("mean_log_e_num",   float("nan"))
            mean_e_denom = best.get("mean_log_e_denom", float("nan"))
            num_se   = best.get("mean_log_e_num_se")
            denom_se = best.get("mean_log_e_denom_se")
            num_label = result.get("numerator", "H")
            den_label = result.get("denominator", "M_only")
            num_se_str   = f" ± {num_se:.4f}"   if (num_se   is not None and np.isfinite(num_se))   else ""
            denom_se_str = f" ± {denom_se:.4f}" if (denom_se is not None and np.isfinite(denom_se)) else ""
            info(
                f"      = mean log p_{num_label} {mean_e_num:+.4f}{num_se_str}  "
                f"− mean log p_{den_label} {mean_e_denom:+.4f}{denom_se_str}"
            )

        info(f"    n scales averaged:      {n_used}")
        info(f"    frac log-LR > 0:        {frac_gt0:.3f}")
        info(f"    ΔBIC vs reference:      {bic:+.2f}  (k={n_free})")
        info(f"    best β:                 {beta:.3g}")
        if params:
            params_txt = ", ".join(f"{k}={v}" for k, v in params.items())
            info(f"    best params:            {params_txt}")

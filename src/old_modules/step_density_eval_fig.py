# ARCHIVED 2026-07-15 — figs/figdata restructure.  NOT LIVE CODE.
# Nothing imports this module; it is kept for provenance only.
# Plan: docs/figs_restructure_plan_2026-07-15.md
#
# MIGRATION:
#     Archived: diagnostic, not a paper figure. Not cited in `main.tex` or
#         `supplement.tex`. The underlying table is still live via
#         `step_eval.step_density_llr_table`, which paper Fig 4 uses.

"""Figure: step_density_eval — LLR vs β per ScaleType, one PDF per cost.

Three-row layout (Vocal / Instrumental / Theory), shared log-β x-axis.
Each row shows LLR curves for the cost-based hypotheses and a dotted
horizontal line for M_only.  Best-β positions are marked with a dot.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from config import PATH_CACHE, load_costs
from log import info
from step_eval import step_density_llr_table


HYP_COST = ("H_only", "H_IS", "MH_simplex")
SCALE_TYPES = ("Vocal", "Instrumental", "Theory")


def make_step_density_eval(
    out_path: Optional[Path] = None,
    redo: bool = False,
    cost: Optional[str] = None,
    normalisation: str = "per_step",
) -> Path:
    """3-row LLR-vs-β figure per cost, M_only as dotted horizontal line.

    Parameters
    ----------
    out_path : Path, optional
        Output path when a single cost is specified.  Ignored when cost is None
        (one PDF per enabled cost is written to ``Cache/figs/``).
    redo : bool
        Passed for API consistency; this figure has no cache to skip.
    cost : str, optional
        Render only this cost.  When None, render one PDF per enabled cost
        and return the last path written.
    normalisation : str
        Forwarded to ``step_density_llr_table``.
    """
    if cost is not None:
        costs = [cost]
    else:
        costs = sorted(load_costs(include_disabled=False).keys())

    tbl = step_density_llr_table(
        cost_names=costs,
        hyp_families=list(HYP_COST) + ["M_only", "IS_only"],
        scale_types=list(SCALE_TYPES),
        backend="cpp",
        normalisation=normalisation,
    )
    beta = tbl["index"]["beta_grid"]
    last_path: Optional[Path] = None
    for ci, c in enumerate(tbl["index"]["cost_names"]):
        path = (
            Path(out_path)
            if (cost is not None and out_path is not None)
            else PATH_CACHE / "figs" / f"step_density_eval__{c}.pdf"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        _render_one(tbl, ci, beta, c, normalisation, path)
        info(f"figs[step_density_eval] -> {path}")
        last_path = path
    return last_path  # type: ignore[return-value]


def _render_one(tbl, ci, beta, cost_name, normalisation, out_path):
    fig, axes = plt.subplots(3, 1, figsize=(6.5, 8.5), sharex=True)
    for si, st in enumerate(SCALE_TYPES):
        ax = axes[si]
        for hi, hyp in enumerate(HYP_COST):
            llr = tbl["cost_based"][si, ci, hi, :]
            if np.isfinite(llr).any():
                ax.plot(beta, llr, label=hyp, lw=1.2)
                bi = int(tbl["best_beta_index"][si, ci, hi])
                if bi >= 0 and np.isfinite(llr[bi]):
                    ax.plot([beta[bi]], [llr[bi]], "o", ms=4)
        m = tbl["M_only"][si]
        if np.isfinite(m):
            ax.axhline(m, ls=":", color="k", lw=1.0, label="M_only")
        is_v = tbl.get("IS_only", np.array([np.nan] * len(SCALE_TYPES)))[si]
        if np.isfinite(is_v):
            ax.axhline(is_v, ls="--", color="grey", lw=1.0, label="IS_only")
        ax.set_xscale("log")
        ax.set_title(st)
        ax.set_ylabel(_ylabel(normalisation))
        ax.set_ylim(0, ax.get_ylim()[1])
        ax.grid(True, alpha=0.3)
        if si == 0:
            ax.legend(loc="best", fontsize=8)
    axes[-1].set_xlabel("β")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _ylabel(mode: str) -> str:
    return {
        "per_step":      "LLR per step vs uniform-step",
        "raw":           "LLR (weighted sum)",
        "weighted_mean": "LLR per unit weight",
    }[mode]

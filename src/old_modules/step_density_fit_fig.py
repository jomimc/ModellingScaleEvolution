# ARCHIVED 2026-07-15 — figs/figdata restructure.  NOT LIVE CODE.
# Nothing imports this module; it is kept for provenance only.
# Plan: docs/figs_restructure_plan_2026-07-15.md
#
# MIGRATION:
#     Archived: the *rendering* half only (`make_step_density_fit`, `_render_hyp`,
#         `_render_cost`) — a diagnostic that no paper figure cites.
#
#         The *library* half was the real payload and is LIVE at
#         `figdata/model_pmf.py`, under public names now that it crosses a module
#         boundary:
#             _load_best_params      -> load_best_params_strict
#             _precompute_per_st     -> precompute_per_st
#             _mixture_weights       -> _mixture_weights (still private)
#             _load_and_sum_batches  -> load_and_sum_batches
#             _select_cost_dir       -> select_cost_dir
#             genpop_mixed_pmf       -> genpop_mixed_pmf
#             _pred_pmf_*            -> pred_pmf_*
#         Paper Fig 4 imports those from `figdata.model_pmf`, not from here.

"""Figure: step_density_fit — predicted vs empirical step-size PMFs.

Two complementary groupings, both 3 rows (ScaleType) of step-size PMFs:

  * by hypothesis (``step_density_fit__<hyp>.pdf``): one predicted line per
    H/I cost (at best β from best_params.yaml); M_only/IS_only show the
    sampler PMF.
  * by cost (``step_density_fit__<cost>.pdf``): one predicted line per
    hypothesis (H_only, H_IS, MH_simplex, M_only, IS_only) for that single
    cost, plus the null (the IS-sampler reference measure — the β=0 baseline
    the step-size LLR scores against).

All predicted PMFs are mixed across n_ints with the empirical
region/scale weighting (matches canonical_melody `region_scale`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import yaml

from config import PATH_CACHE, load_costs, load_yaml
from log import info, warn
from canonical_melody import (
    DEFAULT_X, canonical_pmf, empirical_density,
)
from step_eval import collect_empirical_steps
# Param-spec parsing + best-fit cache-dir selection live in step_density (which
# owns the cache naming); aliased here under the names the figs already import.
from step_density import (
    parse_param_spec as _parse_param_spec,            # noqa: F401  (re-export)
    select_cost_dir as _select_cost_dir,
)


HYPS_COST = ("H_only", "H_IS", "MH_simplex")
ALL_HYPS = HYPS_COST + ("M_only", "IS_only")
SCALE_TYPES = ("Vocal", "Instrumental", "Theory")


def make_step_density_fit(
    out_path: Optional[Path] = None,
    redo: bool = False,
    hypothesis: Optional[str] = None,
    cost: Optional[str] = None,
) -> Path:
    """Render step_density_fit PDFs; return the last path written.

    Two groupings, selected by which selector (if any) is passed:
      * ``cost`` given       — one by-cost PDF (all hypotheses + null) for that
        cost; honours ``out_path``.
      * ``hypothesis`` given — one by-hypothesis PDF (all costs) for that hyp;
        honours ``out_path``.
      * neither               — render the full set both ways into Cache/figs/:
        one PDF per hypothesis (HYPS_COST + M_only + IS_only) and one PDF per
        cost.

    ``cost`` and ``hypothesis`` are mutually exclusive; ``cost`` wins if both
    are somehow supplied.
    """
    costs = sorted(load_costs(include_disabled=False).keys())
    bp = _load_best_params()

    from scales import load_all_scales
    df = load_all_scales()

    # Precompute per-ScaleType mixture weights and shared lines.
    per_st = {st: _precompute_per_st(df, st) for st in SCALE_TYPES}

    figs_dir = PATH_CACHE / "figs"

    # Single by-cost render (all hypotheses + null for one cost).
    if cost is not None:
        path = (Path(out_path) if out_path is not None
                else figs_dir / f"step_density_fit__{cost}.pdf")
        path.parent.mkdir(parents=True, exist_ok=True)
        _render_cost(df, cost, bp, per_st, path)
        info(f"figs[step_density_fit] -> {path}")
        return path

    # Single by-hypothesis render (all costs for one hyp).
    if hypothesis is not None:
        path = (Path(out_path) if out_path is not None
                else figs_dir / f"step_density_fit__{hypothesis}.pdf")
        path.parent.mkdir(parents=True, exist_ok=True)
        _render_hyp(df, hypothesis, costs, bp, per_st, path)
        info(f"figs[step_density_fit] -> {path}")
        return path

    # Neither selector: render the full set both ways.
    last_path: Optional[Path] = None
    for hyp in ALL_HYPS:
        path = figs_dir / f"step_density_fit__{hyp}.pdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        _render_hyp(df, hyp, costs, bp, per_st, path)
        info(f"figs[step_density_fit] -> {path}")
        last_path = path
    for c in costs:
        path = figs_dir / f"step_density_fit__{c}.pdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        _render_cost(df, c, bp, per_st, path)
        info(f"figs[step_density_fit] -> {path}")
        last_path = path
    return last_path  # type: ignore[return-value]


# -- helpers ---------------------------------------------------------------

def _load_best_params() -> dict:
    bp_path = PATH_CACHE / "summary" / "best_params.yaml"
    if not bp_path.exists():
        raise FileNotFoundError(
            f"best_params.yaml not found at {bp_path}. "
            "Run: python pipeline.py summary --write-best-params"
        )
    with open(bp_path) as fh:
        return yaml.safe_load(fh) or {}


def _precompute_per_st(df, st: str) -> dict:
    """Per-ScaleType: empirical KDE, canonical PMF, and n→W_n mixture weights.

    Degenerate n_ints<2 "scales" (e.g. the 17 two-note Vocal sets) are dropped:
    their single step is the whole range — a near-delta spike — and the
    step-size LLR already excludes them (`step_baseline.baseline_pmf` is
    undefined for n<2).  Filtering here keeps the empirical KDE, the model
    mixture, and the null all on the same n>=2 population.
    """
    X = DEFAULT_X
    df = df[df["n_ints"] >= 2].reset_index(drop=True)
    _, y_emp = empirical_density(df, st, "region_scale", X=X, nmax=20)
    canon = (load_yaml() or {}).get("melody", {}).get("canonical") or {}
    for k in ("sigma", "L", "I0"):
        if canon.get(k) is None:
            raise RuntimeError(
                f"melody.canonical.{k} missing from models.yaml; "
                "run `pipeline.py melody-fit`."
            )
    y_canon = canonical_pmf(X, float(canon["sigma"]),
                            float(canon["L"]), float(canon["I0"]))
    W_n = _mixture_weights(df, st)
    return {"X": X, "Y_emp": y_emp, "Y_canon": y_canon, "W_n": W_n}


def _mixture_weights(df, st: str) -> Dict[int, float]:
    """W_n = Σ scale_w over scales of size n in ScaleType / total, normalised.

    Matches `region_scale` aggregation: each scale contributes its
    regional-cap weight, irrespective of n_ints. Excluded scale IDs
    zeroed (mirrors step_eval.collect_empirical_steps).
    """
    from weights import regional_weights, _EXCLUDED_SCALE_IDS
    w_all = regional_weights(df, st, nmax=20)
    excl_pos = df.index[df["ScaleID"].isin(_EXCLUDED_SCALE_IDS)].to_numpy()
    if excl_pos.size:
        w_all[excl_pos] = 0.0
    st_mask = (df["ScaleType"] == st).to_numpy()
    n_keys = sorted(collect_empirical_steps(st).keys())
    raw = {n: float(w_all[st_mask & (df["n_ints"] == n).to_numpy()].sum())
           for n in n_keys}
    total = sum(raw.values())
    if total <= 0:
        return {}
    return {n: w / total for n, w in raw.items() if w > 0}


def _load_and_sum_batches(cell_dir: Path) -> Optional[np.ndarray]:
    """Sum all batch_*.npy in cell_dir. Returns None if dir missing/empty."""
    if not cell_dir.is_dir():
        return None
    paths = sorted(p for p in cell_dir.iterdir()
                   if p.name.startswith("batch_") and p.suffix == ".npy")
    if not paths:
        return None
    return np.stack([np.load(p) for p in paths], axis=0).sum(axis=0)


def genpop_mixed_pmf(
    observable: str, cost: str, hyp: str, st: str,
    W_n: Dict[int, float], params: Optional[dict] = None,
    beta_index: Optional[int] = None, cache_root: Optional[Path] = None,
) -> Optional[np.ndarray]:
    """Mixed model PMF for a SIR cell from the genpop ``dist.npz`` cache.

    The preferred source for H_only / H_IS / MH_simplex predicted
    distributions (steps / degrees / intervals): the annealed-SMC sampler,
    mixed over n_ints with ``W_n`` and read at the cell's best-fit β.  Returns
    ``None`` — so the caller falls back to the legacy density cache — when the
    cell isn't a genpop SIR model, has no ``dist.npz`` yet, or best_params is
    missing.  Any error is swallowed (figures must not crash) and falls back.
    """
    try:
        import yaml
        from config import PATH_CACHE as _PC, build_model, load_costs, load_hypotheses
        from genpop.generate_populations import sir_integrand_kind
        from genpop.population_distributions import mixed_model_pmf
        hyp_full = f"{hyp}_{st}"
        hyps = load_hypotheses(include_disabled=True)
        if hyp_full not in hyps:
            return None
        model = build_model(load_costs(include_disabled=True)[cost], hyps[hyp_full])
        if sir_integrand_kind(model) is None:
            return None
        if beta_index is None:
            bp_path = _PC / "summary" / "best_params.yaml"
            if not bp_path.exists():
                return None
            with open(bp_path) as fh:
                bp = yaml.safe_load(fh) or {}
            entry = bp.get(st, {}).get(cost, {}).get(hyp, {})
            beta_index = entry.get("beta_index")
            if params is None:
                params = entry.get("params")
            if beta_index is None:
                return None
        _, pmf, _ = mixed_model_pmf(
            observable=observable, model=model, params=params or {},
            n_weights=W_n, beta_index=int(beta_index), cache_root=cache_root,
        )
        return pmf
    except Exception as e:  # never let a figure die on a cache miss
        warn(f"genpop dist unavailable for ({st},{hyp},{cost}) {observable}: "
             f"{e}; using legacy density cache")
        return None


def _pred_pmf_cost(st: str, hyp: str, cost: str,
                   beta_index: int, W_n: Dict[int, float],
                   params: Optional[dict] = None) -> Optional[np.ndarray]:
    """Mixed per-n PMF at best β for a cost-based cell, or None if all missing.

    Prefers the genpop annealed-SMC distribution cache (`genpop_mixed_pmf`);
    falls back to the legacy ``step_density_cpp`` cache.  `params` (the best-fit
    ``{name: value}`` from best_params.yaml) selects the matching cached
    parameter dir via `_select_cost_dir`; without it, the first glob hit is
    used (warning if several exist).
    """
    g = genpop_mixed_pmf("steps", cost, hyp, st, W_n, params, beta_index)
    if g is not None:
        return g

    cost_cache = PATH_CACHE / "step_density_cpp"
    accum = np.zeros(899, dtype=np.float64)
    w_used = 0.0
    dropped = []
    for n, w in W_n.items():
        dirs = sorted(cost_cache.glob(f"{cost}__*__{hyp}_{st}__n{n}"))
        cell = _select_cost_dir(dirs, cost, f"__{hyp}_{st}__n{n}", params)
        if cell is None:
            dropped.append(n); continue
        hist = _load_and_sum_batches(cell)
        if hist is None:
            dropped.append(n); continue
        row = hist[beta_index]
        tot = float(row.sum())
        if tot <= 0:
            dropped.append(n); continue
        accum += w * (row / tot)
        w_used += w
    if w_used <= 0:
        return None
    if dropped:
        warn(f"step_density_fit: ({st}, {hyp}, {cost}) "
             f"dropped n_ints={dropped}; renormalising surviving weights")
    return accum / w_used


def _pred_pmf_m_only(st: str, W_n: Dict[int, float]) -> Optional[np.ndarray]:
    m_only_cache = PATH_CACHE / "step_density_M_only_cpp"
    accum = np.zeros(899, dtype=np.float64)
    w_used = 0.0
    dropped = []
    for n, w in W_n.items():
        hist = _load_and_sum_batches(m_only_cache / f"M_only__{st}__n{n}")
        if hist is None:
            dropped.append(n); continue
        tot = float(hist.sum())
        if tot <= 0:
            dropped.append(n); continue
        accum += w * (hist / tot)
        w_used += w
    if w_used <= 0:
        return None
    if dropped:
        warn(f"step_density_fit: ({st}, M_only) dropped n_ints={dropped}; "
             "renormalising surviving weights")
    return accum / w_used


def _pred_pmf_is_only(st: str, W_n: Dict[int, float]) -> Optional[np.ndarray]:
    is_only_cache = PATH_CACHE / "step_density_IS_only_cpp"
    accum = np.zeros(899, dtype=np.float64)
    w_used = 0.0
    dropped = []
    for n, w in W_n.items():
        hist = _load_and_sum_batches(is_only_cache / f"IS_only__{st}__n{n}")
        if hist is None:
            dropped.append(n); continue
        tot = float(hist.sum())
        if tot <= 0:
            dropped.append(n); continue
        accum += w * (hist / tot)
        w_used += w
    if w_used <= 0:
        return None
    if dropped:
        warn(f"step_density_fit: ({st}, IS_only) dropped n_ints={dropped}; "
             "renormalising surviving weights")
    return accum / w_used


def _pred_pmf_null(st: str, W_n: Dict[int, float]) -> Optional[np.ndarray]:
    """Mixed null (IS-sampler reference-measure) PMF over n, weighted by W_n.

    The null is the step-size marginal of a uniform draw over scale space
    (Beta(1, n-1) per step; see `step_baseline.baseline_pmf`) — the same β=0
    reference the step-size LLR scores against.  Mixed across n with the
    empirical region/scale weights, exactly like the predicted PMFs, so it sits
    on the same footing in the plot.
    """
    from step_baseline import baseline_pmf
    accum = np.zeros(899, dtype=np.float64)
    w_used = 0.0
    dropped = []
    for n, w in W_n.items():
        try:
            pmf = baseline_pmf(n, st)            # already normalised on [1, 899]
        except (NotImplementedError, ValueError):
            dropped.append(n); continue
        accum += w * pmf
        w_used += w
    if w_used <= 0:
        return None
    if dropped:
        warn(f"step_density_fit: ({st}, null) dropped n_ints={dropped}; "
             "renormalising surviving weights")
    return accum / w_used


def _render_hyp(df, hyp, costs, bp, per_st, out_path):
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 9.0), sharex=True)
    for si, st in enumerate(SCALE_TYPES):
        ax = axes[si]
        ctx = per_st[st]
        X = ctx["X"]
        ax.plot(X, ctx["Y_emp"], color="black", lw=2.0, label="empirical")
        ax.plot(X, ctx["Y_canon"], color="grey", lw=1.5, ls="--",
                label="canonical Melody")

        if hyp == "M_only":
            y = _pred_pmf_m_only(st, ctx["W_n"])
            if y is not None:
                ax.plot(X, y, lw=1.4, label="M_only sampler")
        elif hyp == "IS_only":
            y = _pred_pmf_is_only(st, ctx["W_n"])
            if y is not None:
                ax.plot(X, y, lw=1.4, label="IS_only sampler")
        else:
            for cost in costs:
                entry = (bp.get(st) or {}).get(cost, {}).get(hyp, {})
                bi = entry.get("beta_index")
                if bi is None:
                    continue
                y = _pred_pmf_cost(st, hyp, cost, int(bi), ctx["W_n"],
                                   params=entry.get("params"))
                if y is not None:
                    ax.plot(X, y, lw=1.2, label=cost)

        ax.set_title(st)
        ax.set_ylabel("P(step)")
        ax.grid(True, alpha=0.3)
        if si == 0:
            ax.legend(loc="best", fontsize=8)
    axes[-1].set_xlabel("step size (cents)")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _render_cost(df, cost, bp, per_st, out_path):
    """One PDF for a single H/I cost: every hypothesis' predicted step PMF
    (the three cost-based hyps at best β, plus the cost-independent M_only and
    IS_only samplers) overlaid per ScaleType, against the empirical PMF, the
    canonical-Melody reference, and the null (IS-sampler reference measure)."""
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 9.0), sharex=True)
    for si, st in enumerate(SCALE_TYPES):
        ax = axes[si]
        ctx = per_st[st]
        X = ctx["X"]
        ax.plot(X, ctx["Y_emp"], color="black", lw=2.0, label="empirical")
        ax.plot(X, ctx["Y_canon"], color="grey", lw=1.5, ls="--",
                label="canonical Melody")
        # Null: the β=0 IS-sampler reference measure (uniform over scale space).
        y_null = _pred_pmf_null(st, ctx["W_n"])
        if y_null is not None:
            ax.plot(X, y_null, color="0.6", lw=1.2, ls=":", label="null")

        # The three cost-based hypotheses at their best β for this (st, cost).
        for hyp in HYPS_COST:
            entry = (bp.get(st) or {}).get(cost, {}).get(hyp, {})
            bi = entry.get("beta_index")
            if bi is None:
                continue
            y = _pred_pmf_cost(st, hyp, cost, int(bi), ctx["W_n"],
                               params=entry.get("params"))
            if y is not None:
                ax.plot(X, y, lw=1.2, label=hyp)

        # Cost-independent sampler models (identical across all by-cost figures).
        y_m = _pred_pmf_m_only(st, ctx["W_n"])
        if y_m is not None:
            ax.plot(X, y_m, lw=1.4, label="M_only")
        y_is = _pred_pmf_is_only(st, ctx["W_n"])
        if y_is is not None:
            ax.plot(X, y_is, lw=1.4, label="IS_only")

        ax.set_title(st)
        ax.set_ylabel("P(step)")
        ax.grid(True, alpha=0.3)
        if si == 0:
            ax.legend(loc="best", fontsize=8)
    axes[-1].set_xlabel("step size (cents)")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

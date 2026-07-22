"""Model PMF prediction machinery for rendering figures.

This module assembles functions lifted verbatim from step_density_fit_fig.py
and jsd_fit_fig.py. These predict probability mass functions (PMFs) for
step-size, degree, and interval distributions under various hypotheses and
fitness functions.

Two kinds of predictors:
  * genpop-based (mixed_model_pmf) — annealed-SMC sampler results
  * legacy cache-based — from step_density_cpp, step_density_M_only_cpp, etc.

Also the façade for `genpop` reads used by figure modules (`grid_bounds`,
`empirical_hist_and_weights`) — `figs/` modules should import genpop-derived
data from here rather than reaching into `genpop.*` directly, so a reader can
follow a figure's data path without opening the sampler internals.

Functions here have no output side effects; they read caches and return arrays
or None.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import yaml

from config import PATH_CACHE, load_yaml
from log import warn
from step_eval import collect_empirical_steps

# Param-spec parsing + best-fit cache-dir selection live in step_density (which
# owns the cache naming); re-exported here for consumers.
from step_density import (
    parse_param_spec,
    select_fitness_dir,
)


# ===========================================================================
# Best-params loaders — two implementations with different error handling
# ===========================================================================

def load_best_params_strict() -> dict:
    """Load best_params.yaml; raise FileNotFoundError if missing.

    Lifted from step_density_fit_fig._load_best_params (strict version).
    Used when best_params is required (e.g., LLR table assembly).
    """
    bp_path = PATH_CACHE / "summary" / "best_params.yaml"
    if not bp_path.exists():
        raise FileNotFoundError(
            f"best_params.yaml not found at {bp_path}. "
            "Run: python pipeline.py summary --write-best-params"
        )
    with open(bp_path) as fh:
        return yaml.safe_load(fh) or {}


def load_best_params_lenient() -> dict:
    """Load best_params.yaml; return {} if missing (silent).

    Lifted from jsd_fit_fig._load_best_params (lenient version).
    Used when best_params is optional (e.g., rendering curves for missing cells).
    """
    p = PATH_CACHE / "summary" / "best_params.yaml"
    if not p.exists():
        return {}
    with open(p) as fh:
        return yaml.safe_load(fh) or {}


# ===========================================================================
# JSD-fit result loader
# ===========================================================================

def load_results(results_path: Optional[Path] = None) -> dict:
    """Load genpop_jsd_fit results; return {} if missing.

    Lifted from jsd_fit_fig._load_results.
    """
    p = Path(results_path) if results_path else PATH_CACHE / "genpop_jsd_fit" / "results.yaml"
    if not p.exists():
        warn(f"model_pmf.load_results: no results at {p}; "
             "run `pipeline.py genpop-jsd-fit` first.")
        return {}
    with open(p) as fh:
        return yaml.safe_load(fh) or {}


# ===========================================================================
# Mixture weights and precomputation
# ===========================================================================

def precompute_per_st(df, st: str) -> dict:
    """Per-ScaleType: empirical KDE, canonical PMF, and n→W_n mixture weights.

    Degenerate n_ints<2 "scales" (e.g. the 17 two-note Vocal sets) are dropped:
    their single step is the whole range — a near-delta spike — and the
    step-size LLR already excludes them (`step_baseline.baseline_pmf` is
    undefined for n<2).  Filtering here keeps the empirical KDE, the model
    mixture, and the null all on the same n>=2 population.

    Lifted from step_density_fit_fig._precompute_per_st.
    """
    from canonical_melody import (
        DEFAULT_X, canonical_pmf, empirical_density,
    )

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

    Lifted from step_density_fit_fig._mixture_weights.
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


# ===========================================================================
# Thin genpop re-exports — the façade so figure modules never import
# `genpop.*` directly (audit §4: fig4 used to reach into
# genpop.population_distributions/jsd_fit for these three names).
# ===========================================================================

def grid_bounds(observable: str) -> tuple:
    """(lo, hi) integer-cent grid bounds for an observable ("steps" /
    "intervals" / "degrees"). Re-exports genpop.population_distributions.GRID_BOUNDS."""
    from genpop.population_distributions import GRID_BOUNDS
    return GRID_BOUNDS[observable]


def empirical_hist_and_weights(st: str, observable: str, *, nmax: int = 20):
    """Region-weighted empirical count histogram + per-n mixing mass W_n.

    Re-exports genpop.jsd_fit.empirical_hist_and_weights.
    """
    from genpop.jsd_fit import empirical_hist_and_weights as _ehw
    return _ehw(st, observable, nmax=nmax)


# ===========================================================================
# Cache loaders and PMF builders
# ===========================================================================

def load_and_sum_batches(cell_dir: Path) -> Optional[np.ndarray]:
    """Sum all batch_*.npy in cell_dir. Returns None if dir missing/empty.

    Lifted from step_density_fit_fig._load_and_sum_batches.
    """
    if not cell_dir.is_dir():
        return None
    paths = sorted(p for p in cell_dir.iterdir()
                   if p.name.startswith("batch_") and p.suffix == ".npy")
    if not paths:
        return None
    return np.stack([np.load(p) for p in paths], axis=0).sum(axis=0)


def genpop_mixed_pmf(
    observable: str, fitness: str, hyp: str, st: str,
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

    Lifted from step_density_fit_fig.genpop_mixed_pmf.
    """
    try:
        from config import build_model, load_fitnesses, load_hypotheses
        from genpop.generate_populations import sir_integrand_kind
        from genpop.population_distributions import mixed_model_pmf
        hyp_full = f"{hyp}_{st}"
        hyps = load_hypotheses(include_disabled=True)
        if hyp_full not in hyps:
            return None
        model = build_model(load_fitnesses(include_disabled=True)[fitness], hyps[hyp_full])
        if sir_integrand_kind(model) is None:
            return None
        if beta_index is None:
            bp_path = PATH_CACHE / "summary" / "best_params.yaml"
            if not bp_path.exists():
                return None
            with open(bp_path) as fh:
                bp = yaml.safe_load(fh) or {}
            entry = bp.get(st, {}).get(fitness, {}).get(hyp, {})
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
        warn(f"genpop dist unavailable for ({st},{hyp},{fitness}) {observable}: "
             f"{e}; using legacy density cache")
        return None


def pred_pmf_fitness(st: str, hyp: str, fitness: str,
                  beta_index: int, W_n: Dict[int, float],
                  params: Optional[dict] = None) -> Optional[np.ndarray]:
    """Mixed per-n PMF at best β for a fitness-based cell, or None if all missing.

    Prefers the genpop annealed-SMC distribution cache (`genpop_mixed_pmf`);
    falls back to the legacy ``step_density_cpp`` cache.  `params` (the best-fit
    ``{name: value}`` from best_params.yaml) selects the matching cached
    parameter dir via `select_fitness_dir`; without it, the first glob hit is
    used (warning if several exist).

    Lifted from step_density_fit_fig._pred_pmf_fitness.
    """
    g = genpop_mixed_pmf("steps", fitness, hyp, st, W_n, params, beta_index)
    if g is not None:
        return g

    fitness_cache = PATH_CACHE / "step_density_cpp"
    accum = np.zeros(899, dtype=np.float64)
    w_used = 0.0
    dropped = []
    for n, w in W_n.items():
        dirs = sorted(fitness_cache.glob(f"{fitness}__*__{hyp}_{st}__n{n}"))
        cell = select_fitness_dir(dirs, fitness, f"__{hyp}_{st}__n{n}", params)
        if cell is None:
            dropped.append(n); continue
        hist = load_and_sum_batches(cell)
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
        warn(f"model_pmf.pred_pmf_fitness: ({st}, {hyp}, {fitness}) "
             f"dropped n_ints={dropped}; renormalising surviving weights")
    return accum / w_used


def pred_pmf_m_only(st: str, W_n: Dict[int, float]) -> Optional[np.ndarray]:
    """Mixed M_only PMF over n, weighted by W_n.

    Lifted from step_density_fit_fig._pred_pmf_m_only.
    """
    m_only_cache = PATH_CACHE / "step_density_M_only_cpp"
    accum = np.zeros(899, dtype=np.float64)
    w_used = 0.0
    dropped = []
    for n, w in W_n.items():
        hist = load_and_sum_batches(m_only_cache / f"M_only__{st}__n{n}")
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
        warn(f"model_pmf.pred_pmf_m_only: ({st}, M_only) dropped n_ints={dropped}; "
             "renormalising surviving weights")
    return accum / w_used


def pred_pmf_is_only(st: str, W_n: Dict[int, float]) -> Optional[np.ndarray]:
    """Mixed IS_only PMF over n, weighted by W_n.

    Lifted from step_density_fit_fig._pred_pmf_is_only.
    """
    is_only_cache = PATH_CACHE / "step_density_IS_only_cpp"
    accum = np.zeros(899, dtype=np.float64)
    w_used = 0.0
    dropped = []
    for n, w in W_n.items():
        hist = load_and_sum_batches(is_only_cache / f"IS_only__{st}__n{n}")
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
        warn(f"model_pmf.pred_pmf_is_only: ({st}, IS_only) dropped n_ints={dropped}; "
             "renormalising surviving weights")
    return accum / w_used


def pred_pmf_null(st: str, W_n: Dict[int, float]) -> Optional[np.ndarray]:
    """Mixed null (IS-sampler reference-measure) PMF over n, weighted by W_n.

    The null is the step-size marginal of a uniform draw over scale space
    (Beta(1, n-1) per step; see `step_baseline.baseline_pmf`) — the same β=0
    reference the step-size LLR scores against.  Mixed across n with the
    empirical region/scale weights, exactly like the predicted PMFs, so it sits
    on the same footing in the plot.

    Lifted from step_density_fit_fig._pred_pmf_null.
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
        warn(f"model_pmf.pred_pmf_null: ({st}, null) dropped n_ints={dropped}; "
             "renormalising surviving weights")
    return accum / w_used


# ===========================================================================
# KDE smoothing
# ===========================================================================

def kde_smooth(pmf, grid, bw=22.0):
    """Smooth a PMF with ``scipy.stats.gaussian_kde`` at ``bw_method=bw``.

    Mirrors ``gaussian_kde(grid, weights=pmf, bw_method=bw)(grid)``: the curve is
    treated as a weighted point cloud on ``grid`` and smoothed by ``bw · its own
    weighted std``.  This is the key difference from the previous shared-kernel
    smoothing — a narrow *predicted* distribution is no longer over-smoothed by
    the (wider) *empirical* bandwidth, so the genpop curves render at the same
    tightness as a stand-alone ``gaussian_kde`` of that distribution.

    Fixed-bandwidth detail: the 22-cent KDE (bw=22.0) is applied to empirical
    **and** model curves alike; only the null is drawn raw.

    Lifted from jsd_fit_fig._kde_smooth.
    """
    if pmf is None:
        return None
    p = np.asarray(pmf, float)
    s = p.sum()
    if s <= 0:
        return None
    # gaussian_kde needs >1 distinct support point (else a singular covariance);
    # a single-bin spike is already maximally "smooth", so just return it.
    support = grid[p > 0]
    if support.size < 2 or np.ptp(support) == 0:
        return p / s

    # Gaussian kernel smoothing.
    z = (grid[:, None] - grid[None, :]) / bw
    return (
        np.exp(-0.5 * z**2)
        @ p
        / (np.sqrt(2*np.pi) * bw)
    )

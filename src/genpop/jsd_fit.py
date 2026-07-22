"""JSD goodness-of-fit search over β for the genpop model distributions.

The new analogue of the legacy ``evaluate_populations`` JSD calibration: for a
fixed (best-fit) fitness parameter, scan β over the genpop grid and find the β
whose *predicted* distribution best matches the *empirical* one (minimum
Jensen-Shannon distance), separately for step-sizes, scale-degrees, and
scale-intervals.  Run for every (model × ScaleType × H/I fitness) cell.

Weighting (predicted n-mixing AND empirical), per the project convention:

* **steps**     — region- and size-weighted (each step weighted by its scale's
  regional cap ÷ n_ints; per-n mixing mass = Σ cap).
* **degrees**   — region-only (each interior degree weighted by the scale's
  regional cap; per-n mass = Σ (n−1)·cap).
* **intervals** — region-only (each pairwise interval weighted by the scale's
  regional cap; per-n mass = Σ n_pairwise·cap), I_A definition (``get_all_ints``;
  ``circular`` for Theory, ``first`` for Vocal/Instrumental).

Each distribution is smoothed *per curve* with a ``gaussian_kde``-equivalent
kernel at ``bw_method = bw`` (``bw = 0.025``): the bandwidth is ``bw · std`` of
*that* curve, so a peaky predicted distribution is not over-smoothed by the
(wider) empirical bandwidth.  (NB: because empirical and model can now carry
different bandwidths, the JSD reflects bandwidth as well as shape — this is the
deliberate per-curve choice, replacing the earlier shared empirical kernel.)
The β search is over the genpop *kept* grid (low-β skipped — best-fit βs are
well above the skip), restricted to the β range all contributing n_ints
actually reached (early-stop trims the tail).
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import jensenshannon

from cache import stage_dir
from config import octave_for, scale_type_names
from fitness_functions import get_all_ints

from .population_cache import _cell_dir, _read_dist
from .population_distributions import GRID_BOUNDS, OBSERVABLES

DEFAULT_BW = 22.0 #0.025
HI_FITNESSES = ("H_GP", "H_GFO", "H_HP", "I_HK", "I_SE", "I_BE")
SMC_MODELS = ("H_only", "H_IS", "MH_simplex")
SCALE_TYPES = scale_type_names()   # configured ScaleTypes, from models.yaml


def _alg_for(st: str) -> str:
    """Pairwise-interval algorithm: circular for octave ScaleTypes, else first.

    Octave-ness is read from models.yaml (``config.octave_for``).
    """
    return "circular" if octave_for(st) else "first"


def _kde_density(hist: np.ndarray, grid: np.ndarray, bw: float) -> Optional[np.ndarray]:
    """Normalise a count histogram and smooth it like ``gaussian_kde`` at
    ``bw_method=bw`` — each curve by its *own* bandwidth ``bw · std(curve)``.

    Equivalent to ``gaussian_kde(grid, weights=hist, bw_method=bw)(grid)`` on a
    regular 1-cent grid, but implemented with ``gaussian_filter1d`` at that
    bandwidth: the two are the same convolution (verified to ~1e-6) while the
    filter is O(N) rather than the KDE's O(N^2) evaluation.  This runs inside
    the per-β search (~10^4 calls), so the fast form is used here; the figure
    (`jsd_fit_fig._kde_smooth`) calls ``gaussian_kde`` literally.
    """
    h = np.asarray(hist, dtype=float)
    s = h.sum()
    if s <= 0:
        return None
    p = h / s
    # Per-curve bandwidth: bw · std of THIS distribution (not the empirical's).
    mean = float(np.sum(grid * p))
#   sigma = bw * float(np.sqrt(max(np.sum(p * (grid - mean) ** 2), 1.0)))
#   sm = gaussian_filter1d(p, max(sigma, 1e-3), mode="constant")
    sm = gaussian_filter1d(p, bw, mode="constant")
    ss = sm.sum()
    return sm / ss if ss > 0 else None


def empirical_hist_and_weights(
    st: str, observable: str, *, nmax: int = 20,
) -> Tuple[np.ndarray, Dict[int, float]]:
    """Weighted empirical count histogram + per-n mixing mass ``W_n``.

    Reuses the canonical regional-cap weighting (``regional_weights``) and the
    excluded-scale list, applying the per-observable weighting above.  Returns
    ``(hist, W_n)`` on the observable's ``GRID_BOUNDS`` grid; ``W_n`` is the
    empirical mass of each n_ints (used to mix the model over n on the same
    footing).
    """
    from scales import load_all_scales
    from weights import regional_weights, _EXCLUDED_SCALE_IDS

    df = load_all_scales()
    w_all = np.asarray(regional_weights(df, st, nmax=nmax), dtype=float)
    excl = df.index[df["ScaleID"].isin(_EXCLUDED_SCALE_IDS)].to_numpy()
    if excl.size:
        w_all[excl] = 0.0
    st_mask = (df["ScaleType"] == st).to_numpy()
    alg = _alg_for(st)
    lo, hi = GRID_BOUNDS[observable]
    bins = np.arange(lo, hi + 2)
    hist = np.zeros(hi - lo + 1, dtype=float)
    Wn: Dict[int, float] = defaultdict(float)

    for i in np.where(st_mask)[0]:
        cap = w_all[i]
        if cap <= 0:
            continue
        steps = np.asarray(df.iloc[i]["Ints"], dtype=np.int64)
        n = int(len(steps))
        if n < 2:
            continue
        if observable == "steps":
            vals = steps
            wt = cap / n                     # region + size
        elif observable == "degrees":
            vals = np.cumsum(steps)[:-1]      # interior degrees
            wt = cap                          # region only
        else:  # intervals (I_A)
            vals = np.rint(
                get_all_ints(steps[None, :].astype(float), alg).ravel()
            ).astype(np.int64)
            wt = cap                          # region only
        vals = vals[(vals >= lo) & (vals <= hi)]
        if vals.size == 0:
            continue
        h, _ = np.histogram(vals, bins=bins)
        hist += wt * h
        Wn[n] += wt * vals.size               # per-n empirical mass
    return hist, dict(Wn)


def fit_cell(
    fitness: str, model_family: str, st: str, *, params: Optional[dict],
    bw: float = DEFAULT_BW, nmax: int = 20, cache_root: Optional[Path] = None,
) -> Dict[str, dict]:
    """Best-fit β + JSD per observable for one (fitness, model, ScaleType) cell.

    Scans β over the genpop kept grid (common reached range across n_ints),
    mixing the model dist over n with the empirical ``W_n`` and smoothing both
    sides identically.  Returns ``{observable: {"best_beta", "best_beta_index",
    "jsd"}}`` — empty for observables with no genpop dist cache yet.
    """
    from config import build_model, load_fitnesses, load_hypotheses, load_defaults

    hyp_full = f"{model_family}_{st}"
    hyps = load_hypotheses(include_disabled=True)
    if hyp_full not in hyps:
        return {}
    model = build_model(load_fitnesses(include_disabled=True)[fitness], hyps[hyp_full])
    root = Path(cache_root) if cache_root is not None else stage_dir("genpop_pop")
    bg = np.asarray(load_defaults().beta_grid(), dtype=float)

    out: Dict[str, dict] = {}
    for obs in OBSERVABLES:
        emp_hist, Wn = empirical_hist_and_weights(st, obs, nmax=nmax)
        if emp_hist.sum() <= 0 or not Wn:
            continue
        # Each curve (empirical + every model β) smoothed by its OWN gaussian_kde
        # bandwidth (bw · its std), so a peaky model is not over-smoothed.
        grid = np.arange(1, emp_hist.size + 1)
        emp = _kde_density(emp_hist, grid, bw)
        if emp is None:
            continue

        # Load the per-n distribution cells that exist.
        dists = {}
        for n in Wn:
            d = _read_dist(_cell_dir(root, model, params or {}, int(n)))
            if d is not None:
                dists[int(n)] = d
        if not dists:
            continue

        # β positions reached by EVERY contributing n (contiguous prefix).
        gi = dists[next(iter(dists))]["grid_idx"]
        common = len(gi)
        for d in dists.values():
            reached = np.where(d["n_batches"] > 0)[0]
            common = min(common, int(reached.max()) + 1 if reached.size else 0)
        if common <= 0:
            continue

        best: Optional[Tuple[float, int, float]] = None
        for pos in range(common):
            mixed = np.zeros(emp_hist.size, dtype=float)
            wsum = 0.0
            for n, d in dists.items():
                c = d[obs][pos].astype(float)
                tot = c.sum()
                if tot <= 0:
                    continue
                mixed += Wn[n] * (c / tot)
                wsum += Wn[n]
            if wsum <= 0:
                continue
            mp = _kde_density(mixed, grid, bw)
            if mp is None:
                continue
            j = float(jensenshannon(mp, emp))
            if np.isfinite(j) and (best is None or j < best[2]):
                best = (float(bg[gi[pos]]), int(gi[pos]), j)
        if best is not None:
            out[obs] = {
                "best_beta": best[0], "best_beta_index": best[1], "jsd": best[2],
            }
    return out


def run_jsd_fit(
    *,
    models=SMC_MODELS, scale_types=SCALE_TYPES, fitnesses=HI_FITNESSES,
    bw: float = DEFAULT_BW, nmax: int = 20, cache_root: Optional[Path] = None,
) -> Dict[str, dict]:
    """Run the JSD-β fit for every (model × ScaleType × fitness) cell.

    Params per cell are the best-fit values from ``best_params.yaml`` (the
    parameter the genpop dist was generated with).  Returns a nested dict
    ``{model: {scale_type: {fitness: {observable: {best_beta, best_beta_index,
    jsd}}}}}``; cells with no dist cache are omitted.
    """
    import yaml
    from config import PATH_CACHE
    from log import info

    bp_path = PATH_CACHE / "summary" / "best_params.yaml"
    bp = {}
    if bp_path.exists():
        with open(bp_path) as fh:
            bp = yaml.safe_load(fh) or {}

    results: Dict[str, dict] = {}
    for model in models:
        for st in scale_types:
            for fitness in fitnesses:
                params = (bp.get(st, {}).get(fitness, {}).get(model, {}) or {}).get("params")
                res = fit_cell(fitness, model, st, params=params, bw=bw, nmax=nmax,
                               cache_root=cache_root)
                if res:
                    results.setdefault(model, {}).setdefault(st, {})[fitness] = res
                    info(f"[jsd-fit] {model} {st} {fitness}: " + ", ".join(
                        f"{o}: β={r['best_beta']:.3g} JSD={r['jsd']:.4f}"
                        for o, r in res.items()))
    return results

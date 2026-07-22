"""Random-fitness null for the three beta=0-equivalent model comparisons.

Optimising the selection strength beta (and the fitness parameters) guarantees
delta log P > 0 even for a fitness with no real signal.  To calibrate, we
compare each model against the delta log P the SAME fit produces from scales
that carry no structure the fitness could exploit.

Each comparison contrasts a model with the baseline it reduces to at beta = 0
(so the two are nested and delta log P measures exactly the value of adding the
fitness):

    1. uniform  vs  H_only        (beta=0 baseline: uniform on the simplex)
    2. IS_only  vs  H_IS          (beta=0 baseline: interval-spacing only)
    3. M_only   vs  MH_simplex    (beta=0 baseline: melody only)

The null draws pseudo-scales from each comparison's beta=0 baseline.  Because
the uniform-on-simplex density is constant, the IS_only and M_only baselines
are just uniform reweighted by the (fixed) interval-spacing / melody factor, so
we obtain faithful draws by importance-resampling a uniform pool by that factor
(SIR).  For each replicate we refit the model exactly as for the real data
(``scorer._score_chunk``: max over beta and the fitness parameters of the
regionally-weighted mean LLR) and record the maximised value ``bar_ell*``.

The beta=0 normaliser (``logZ0``) is a per-(comparison x scale-type) constant
that cancels between the observed statistic and the null, so the p-value is
computed on the raw ``bar_ell*`` scale.  For the *reported* delta log P we use
the exact observed value from ``compare/summary`` (the interpretable effect
size) and shift the null threshold onto that scale by the same constant.

Outputs (one ``.npz`` per comparison x scale-type) go to
``Cache/random_fitness/``.  ``random_fitness_report`` reads them, forms the
raw one-sided Monte-Carlo p-values, applies a Benjamini-Hochberg
false-discovery-rate correction across the whole table (many comparisons), and
returns a tidy DataFrame.  The heavy compute lives here; the figure/table code
only reads the cache.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from cache import stage_dir
from config import (LLR_FITNESS_ORDER, build_model, load_fitnesses, load_defaults,
                    load_hypotheses, octave_for, r_source_for,
                    scale_type_names)
from log import info
from precompute import build_table
from scale_sampler import uniform_simplex_constrained
from scales import load_all_scales
from weights import regional_weights
from z_source import load_log_z_with_se, resolve_z_source

from .jobs import list_pool_specs
from .scorer import _score_chunk

# comparison label -> (numerator hypothesis prefix, beta=0 baseline factor).
#   "uniform" -> factor 1;  "is" -> interval-spacing L_IS;  "m" -> full melody PMF.
COMPARISONS = [
    ("uniform_vs_H_only", "H_only",     "uniform"),
    ("IS_only_vs_H_IS",   "H_IS",       "is"),
    ("M_only_vs_MH",      "MH_simplex", "m"),
]
SCALE_TYPES = scale_type_names()   # configured ScaleTypes, from models.yaml

_POOL = 200_000   # SIR proposal pool per scale size
_CHUNK = 100      # null replicates scored per _score_chunk call


def _cache_dir():
    d = stage_dir("nulls") / "random_fitness"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _npz_path(comparison: str, scale_type: str):
    return _cache_dir() / f"{comparison}_{scale_type.lower()}.npz"


def _carrier(scale_type: str) -> str:
    """Neutral hypothesis carrier for the fitness table.

    The fitness's interval algorithm must be octave (circular) for octave
    ScaleTypes; MH_octave / MH_default supply that flag without touching the
    fitness.  Octave-ness is read from models.yaml (``config.octave_for``).
    """
    return "MH_octave" if octave_for(scale_type) else "MH_default"


def _rsrc(scale_type: str) -> dict:
    """Scale-range source for the simplex sampler, per ScaleType's R_source."""
    if r_source_for(scale_type) == "fixed_1200":
        return dict(R_source="fixed_1200")
    return dict(R_source="empirical", scale_type=scale_type)


def _load_Z(fitness_name: str, hyp_prefix: str, scale_type: str,
            n_list: List[int]) -> Dict[int, np.ndarray]:
    """Load log Z'(beta, params) for one (fitness, hypothesis, scale-type)."""
    hyp = f"{hyp_prefix}_{scale_type}"
    fitnesses = load_fitnesses(include_disabled=False)
    hyps = load_hypotheses(include_disabled=False)
    model = build_model(fitnesses[fitness_name], hyps[hyp])
    src = resolve_z_source(fitness_name=fitness_name, hypothesis_name=hyp, policy="default")
    z: Dict[int, np.ndarray] = {}
    for n in n_list:
        try:
            mean, _se = load_log_z_with_se(model, n, source=src)
            z[n] = mean
        except (FileNotFoundError, KeyError):
            pass
    return z


def _observed_dlogP(fitness_name: str, scale_type: str) -> Dict[str, float]:
    """Exact observed delta log P vs each beta=0 baseline, from compare/summary.

    delta log P(model vs baseline) = (model vs uniform) - (baseline vs uniform),
    since both are reported against the uniform-simplex null.
    """
    from compare.summary import summary_for_fitness
    r = summary_for_fitness(fitness_name, m_only_source="canonical", z_policy="default", redo=False)
    bt = r["by_scale_type"][scale_type]
    g = lambda k: float(bt[k]["mean_lr"])
    return {
        "uniform_vs_H_only": g("H_only_vs_uniform"),
        "IS_only_vs_H_IS":   g("H_IS_vs_uniform") - g("IS_only_vs_uniform"),
        "M_only_vs_MH":      g("MH_simplex_vs_uniform") - g("M_only_vs_uniform"),
    }


def compute(B: int = 10_000, redo: bool = False, pool_size: int = _POOL) -> None:
    """Run the random-fitness null for all comparisons x scale types; cache to npz.

    Each ``.npz`` holds ``null_barell`` (n_fitnesses, B), ``obs_barell`` (n_fitnesses,),
    ``dlogP_obs`` (n_fitnesses, the exact compare value), and ``fitness_order``.  A file
    that already exists is skipped unless ``redo`` is True.
    """
    from scipy.special import logsumexp  # noqa: F401  (kept: cheap, avoids re-impl)

    df = load_all_scales()
    rng = np.random.default_rng()   # system entropy; do not seed from cell ids

    for st in SCALE_TYPES:
        # Pool spec (empirical slot structure) is identical across comparisons.
        spec = next(s for s in list_pool_specs("all", comparison_filter=["m_vs_his"],
                                               scale_type_filter=[st]) if s.region is None)
        w = regional_weights(df, st, nmax=20)
        mask = (df["ScaleType"] == st).to_numpy() & (np.asarray(w) > 0)
        sub = df[mask].reset_index(drop=True)
        ints = [np.asarray(x, dtype=float) for x in sub["Ints"].to_numpy()]
        real_by_n = {n: np.stack([ints[i] for i in sl], 0)
                     for n, sl in spec.slots_by_n.items()}
        n_list = sorted(spec.slots_by_n.keys())

        # SIR pools: draw a uniform pool per scale size once, and the resampling
        # probabilities that turn it into the IS_only / M_only baseline.
        need = {c: not _npz_path(c, st).exists() or redo for c, _, _ in COMPARISONS}
        if not any(need.values()):
            info(f"random_fitness[{st}]: all cached; skip (pass redo to recompute).")
            continue

        from normalization.z_estimator import (_sum_log_is_likelihood,
                                                _sum_log_canonical_m)
        from normalization.canonical_params import (load_canonical_is_params,
                                                    load_canonical_m_params)
        isp = load_canonical_is_params()
        mp = load_canonical_m_params()

        t0 = time.time()
        pools: Dict[int, np.ndarray] = {}
        prob: Dict[str, Dict[int, np.ndarray]] = {"uniform": {}, "is": {}, "m": {}}
        ess = {}
        for n in n_list:
            P = uniform_simplex_constrained(n, pool_size, seed=int(rng.integers(0, 2**31)),
                                            **_rsrc(st))
            pools[n] = P
            raw = {"uniform": np.zeros(pool_size),
                   "is": _sum_log_is_likelihood(P, isp["sigma"], isp["L"]),
                   "m":  _sum_log_canonical_m(P, mp["sigma"], mp["L"], mp["I0"])}
            for kind, lw in raw.items():
                a = np.exp(lw - lw.max()); a = a / a.sum()
                prob[kind][n] = a
                if kind == "is":
                    ess[n] = 1.0 / float(np.sum(a ** 2))
        info(f"random_fitness[{st}]: pools drawn ({time.time()-t0:.0f}s); "
             f"min ESS(is) = {min(ess.values()):.0f}/{pool_size}.")

        obs_summary = {cn: _observed_dlogP(cn, st) for cn in LLR_FITNESS_ORDER}
        fitnesses = load_fitnesses(include_disabled=False)
        hyps = load_hypotheses(include_disabled=False)
        beta = load_defaults().beta_grid()

        for comp, hyp_pref, kind in COMPARISONS:
            if not need[comp]:
                continue
            n_c = len(LLR_FITNESS_ORDER)
            null_barell = np.full((n_c, B), np.nan, np.float32)
            obs_barell = np.full(n_c, np.nan, np.float64)
            dlogP_obs = np.full(n_c, np.nan, np.float64)
            for ci, cn in enumerate(LLR_FITNESS_ORDER):
                z = _load_Z(cn, hyp_pref, st, n_list)
                if not z:
                    continue
                model = build_model(fitnesses[cn], hyps[_carrier(st)])
                table = build_table(model, redo=False)
                agg = model.aggregator if model.aggregator != "identity" else "mean"

                obs_barell[ci] = float(_score_chunk(
                    real_by_n, spec.slots_by_n, spec.weights, beta,
                    table, agg, model.interval_alg, z, 1)[0])
                dlogP_obs[ci] = obs_summary[cn][comp]

                for b0 in range(0, B, _CHUNK):
                    cs = min(_CHUNK, B - b0)
                    batch = {n: pools[n][rng.choice(pool_size, size=cs * len(sl),
                                                    p=prob[kind][n])]
                             for n, sl in spec.slots_by_n.items()}
                    null_barell[ci, b0:b0 + cs] = _score_chunk(
                        batch, spec.slots_by_n, spec.weights, beta,
                        table, agg, model.interval_alg, z, cs)
            path = _npz_path(comp, st)
            np.savez(path, null_barell=null_barell, obs_barell=obs_barell,
                     dlogP_obs=dlogP_obs,
                     fitness_order=np.array(list(LLR_FITNESS_ORDER)), B=np.int64(B))
            info(f"random_fitness[{st}]: wrote {path.name} "
                 f"({time.time()-t0:.0f}s elapsed).")


def random_fitness_report(fdr_method: str = "bh") -> pd.DataFrame:
    """Tidy per-cell table with raw and FDR-corrected p-values.

    Reads the cached npz files, forms the one-sided Monte-Carlo p-value per cell
    (fraction of null replicates that reach or beat the observed bar_ell*), the
    p=0.005 threshold on the delta-log-P scale, and a Benjamini-Hochberg FDR
    correction (``scipy.stats.false_discovery_control``) across the WHOLE table
    — we run many comparisons here, so the correction spans them all.

    Columns: comparison, scale_type, fitness, dlogP_obs, null_thr_p005, p_raw, p_fdr.
    Raises FileNotFoundError if the cache is missing (run ``compute`` first).
    """
    from scipy.stats import false_discovery_control

    rows = []
    for comp, _, _ in COMPARISONS:
        for st in SCALE_TYPES:
            path = _npz_path(comp, st)
            if not path.exists():
                raise FileNotFoundError(
                    f"{path} missing — run nulls.random_fitness.compute() "
                    f"(or `pipeline.py nulls`) first."
                )
            d = np.load(path, allow_pickle=True)
            B = int(d["B"])
            fitnesses = [str(c) for c in d["fitness_order"]]
            for ci, cn in enumerate(fitnesses):
                null = d["null_barell"][ci]
                null = null[np.isfinite(null)]
                obs = float(d["obs_barell"][ci])
                dobs = float(d["dlogP_obs"][ci])
                if null.size == 0 or not np.isfinite(obs):
                    continue
                p_raw = (int(np.sum(null >= obs)) + 1) / (null.size + 1)
                # null threshold on the interpretable delta-logP scale: the
                # constant logZ0 (= dobs - obs) cancels in the p-value but is
                # restored here so the threshold is comparable to dlogP_obs.
                thr = float(np.quantile(null, 0.995)) + (dobs - obs)
                rows.append(dict(comparison=comp, scale_type=st, fitness=cn,
                                 dlogP_obs=dobs, null_thr_p005=thr, p_raw=p_raw))

    out = pd.DataFrame(rows)
    # FDR across every test in the table (Benjamini-Hochberg).
    out["p_fdr"] = false_discovery_control(out["p_raw"].to_numpy(), method=fdr_method)
    return out

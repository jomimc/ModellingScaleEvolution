"""Cache I/O for the null-distribution stage.

Layout under ``Cache/nulls/``
-------------------------------
m_vs_mh_vocal_all.npy            shape (6, nrep)   float32
m_vs_mh_vocal_regions.npy        shape (n_reg, 6, nrep)
m_vs_mh_vocal_regions.json       sidecar: region names in axis-0 order
m_vs_mh_instrumental_all.npy
... (same pattern for instrumental, theory)
m_vs_h_vocal_all.npy             shape (6, nrep)
m_vs_his_vocal_all.npy           shape (6, nrep)
... (same pattern for all three harmony comparisons × three scale types)

Each .npy is accompanied by a <stem>_summary.json with CI quantiles and
the matching observed bar_ell^* (from the compare cache).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from cache import stage_dir
from config import LLR_COST_ORDER


def _nulls_dir() -> Path:
    """Return ``Cache/nulls/``, creating it on demand."""
    return stage_dir("nulls")


# ---------------------------------------------------------------------------
# Filename helpers
# ---------------------------------------------------------------------------

def null_npy_path(comparison: str, scale_type: str, mode: str) -> Path:
    """Path for the main null array file.

    Parameters
    ----------
    comparison : {"m_vs_mh", "m_vs_h", "m_vs_his"}
    scale_type : {"Vocal", "Instrumental", "Theory"}
    mode : {"all", "regions"}
    """
    st = scale_type.lower()
    return _nulls_dir() / f"{comparison}_{st}_{mode}.npy"


def null_regions_json_path(comparison: str, scale_type: str) -> Path:
    """Sidecar JSON listing region names for the regions .npy (axis-0 order)."""
    st = scale_type.lower()
    return _nulls_dir() / f"{comparison}_{st}_regions.json"


def null_summary_json_path(comparison: str, scale_type: str, mode: str) -> Path:
    """Path for the companion summary JSON."""
    st = scale_type.lower()
    return _nulls_dir() / f"{comparison}_{st}_{mode}_summary.json"


# ---------------------------------------------------------------------------
# Array I/O
# ---------------------------------------------------------------------------

def save_null_array(
    arr: np.ndarray,
    comparison: str,
    scale_type: str,
    mode: str,
) -> Path:
    """Write null array to ``Cache/nulls/`` as float32.

    For "all" mode: ``arr`` shape ``(6, nrep)``.
    For "regions" mode: ``arr`` shape ``(n_reg, 6, nrep)``.
    """
    arr = arr.astype(np.float32, copy=False)
    path = null_npy_path(comparison, scale_type, mode)
    np.save(path, arr, allow_pickle=False)
    return path


def load_null_array(
    comparison: str,
    scale_type: str,
    mode: str,
) -> Optional[np.ndarray]:
    """Load a null array; return None if the file does not exist."""
    path = null_npy_path(comparison, scale_type, mode)
    if not path.exists():
        return None
    return np.load(path, allow_pickle=False)


def save_regions_sidecar(
    region_names: List[str],
    comparison: str,
    scale_type: str,
) -> Path:
    """Write the region-name sidecar JSON for a regions null file."""
    path = null_regions_json_path(comparison, scale_type)
    path.write_text(json.dumps(region_names, indent=2))
    return path


# ---------------------------------------------------------------------------
# Summary I/O
# ---------------------------------------------------------------------------

def build_summary(
    null_arr: np.ndarray,
    comparison: str,
    scale_type: str,
    mode: str,
    B: int,
    k: int,
    cost_names: List[str],
    z_policy: str,
) -> Dict[str, Any]:
    """Build the companion summary dict for one null array.

    Parameters
    ----------
    null_arr : (6, B) or (n_reg, 6, B) float32 array
    comparison : {"m_vs_mh", "m_vs_h", "m_vs_his"}
    scale_type : {"Vocal", "Instrumental", "Theory"}
    mode : {"all", "regions"}
    B : int  number of replicates
    k : int  empirical scale count for this pool
    cost_names : list[str]  axis-0 labels (must match LLR_COST_ORDER)
    z_policy : str  the z_policy used when computing this null

    Returns a dict suitable for ``json.dumps``.
    """
    summary: Dict[str, Any] = {
        "comparison": comparison,
        "scale_type": scale_type,
        "mode": mode,
        "B": B,
        "k": k,
        "z_policy": z_policy,
        "cost_order": list(cost_names),
        "costs": {},
    }

    if mode == "all":
        # null_arr shape: (6, B)
        arr = null_arr
        for c_idx, cn in enumerate(cost_names):
            row = arr[c_idx]
            finite = row[np.isfinite(row)]
            q = np.nanquantile(row, [0.025, 0.50, 0.975])
            obs = compute_observed_bar_ell(comparison, cn, scale_type, z_policy)
            # One-sided Monte-Carlo p-value: how often the null (random
            # scales, β and θ optimised) reaches or beats the observed
            # statistic.  The +1/(B+1) form is the standard bias-corrected
            # estimator; it never returns exactly 0, so "0 of B" is
            # reported honestly as p = 1/(B+1) rather than an impossible 0.
            if obs is not None and finite.size:
                n_ge = int(np.sum(finite >= obs))
                p_val = (n_ge + 1) / (finite.size + 1)
            else:
                n_ge, p_val = None, None
            summary["costs"][cn] = {
                "null_q025": float(q[0]),
                "null_median": float(q[1]),
                "null_q975": float(q[2]),
                "bar_ell_obs": obs,
                "n_null_ge_obs": n_ge,
                "n_null_finite": int(finite.size),
                "p_value": p_val,
            }

    return summary


# comparison out_key -> (comparison_family, numerator) understood by the scorer.
_COMPARISON_TO_FAMILY_NUM = {
    "m_vs_mh":  ("m_vs_mh", "MH"),
    "m_vs_h":   ("harmony", "H_only"),
    "m_vs_his": ("harmony", "H_IS"),
}


def compute_observed_bar_ell(
    comparison: str,
    cost_name: str,
    scale_type: str,
    z_policy: str,
) -> Optional[float]:
    """Observed bar_ell^* for the real scales, on the null's own scale.

    The null distribution and the observed statistic MUST be built with
    the identical formula, because bar_ell^* carries a model- and
    n_ints-dependent additive offset (e.g. the H_IS numerator's
    interval-spacing baseline pushes the whole distribution up to ~4.8
    nats even under random scales).  Reading the observed value off the
    melody-baselined ``compare`` cache would put it on a *different*
    baseline, so the tail comparison — and hence the p-value — would be
    meaningless.  Instead we push the real scales through the same
    ``scorer._score_chunk`` the null uses (one "replicate" = the observed
    data); the offset then cancels in the p-value.

    Returns the observed statistic, or None if Z' is unavailable for this
    cell (in which case no p-value can be formed).

    CAVEAT for ``comparison == "m_vs_his"`` (the H_IS / Harmony model): the
    scorer's per-scale term is ``-β·C - log Z'`` only, but the H_IS model's
    numerator also carries a fixed interval-spacing factor ``L_IS(S_i)``
    (folded into ``Z'`` but NOT into the per-scale term).  Observed and null
    are still on the same scale, so their comparison is internally valid, but
    the statistic is the cost component under an H_IS normalisation, NOT the
    full H_IS δ log P — so the m_vs_his p-value must NOT be read as the
    significance of the Harmony model's δ log P.  The m_vs_h (H_only, vs
    uniform simplex) and m_vs_mh (full, vs the melodic reference) branches
    have no such extra factor and ARE the true model δ log P.
    """
    from config import build_model, load_costs, load_defaults, load_hypotheses
    from precompute import build_table
    from scales import load_all_scales
    from weights import regional_weights

    from .jobs import list_pool_specs
    from .scorer import _load_z_tables, _score_chunk

    if comparison not in _COMPARISON_TO_FAMILY_NUM:
        return None
    family, numerator = _COMPARISON_TO_FAMILY_NUM[comparison]

    # The pooled ("all"-region) pool for this scale type; its slot order
    # is what we must align the real scales to.
    specs = list_pool_specs(
        "all", comparison_filter=[comparison], scale_type_filter=[scale_type],
    )
    spec = next((s for s in specs if s.region is None), None)
    if spec is None:
        return None

    # Real step-interval arrays in the SAME slot order jobs._build_pool_spec
    # used (mask = this scale type AND positive regional weight).
    df = load_all_scales()
    w = regional_weights(df, scale_type, nmax=20)
    mask = (df["ScaleType"] == scale_type).to_numpy() & (np.asarray(w) > 0)
    sub = df[mask].reset_index(drop=True)
    ints = [np.asarray(x, dtype=float) for x in sub["Ints"].to_numpy()]
    real_by_n = {
        n: np.stack([ints[i] for i in slots], axis=0)
        for n, slots in spec.slots_by_n.items()
    }

    n_ints_list = sorted(spec.slots_by_n.keys())
    z_by_n = _load_z_tables(
        cost_name, family, scale_type, numerator, n_ints_list, z_policy,
    )
    if not z_by_n:
        return None

    # Cost table built with a neutral hypothesis carrier, exactly as
    # scorer.compute_pool_null does (the cost is hypothesis-independent).
    costs_yaml = load_costs(include_disabled=False)
    hyps_yaml = load_hypotheses(include_disabled=False)
    model = build_model(costs_yaml[cost_name], hyps_yaml["MH_default"])
    table = build_table(model, redo=False)
    agg = model.aggregator if model.aggregator != "identity" else "mean"

    obs = _score_chunk(
        real_by_n, spec.slots_by_n, spec.weights,
        load_defaults().beta_grid(), table, agg, model.interval_alg,
        z_by_n, 1,
    )
    val = float(obs[0])
    return val if np.isfinite(val) else None


def save_summary(
    summary: Dict[str, Any],
    comparison: str,
    scale_type: str,
    mode: str,
) -> Path:
    """Write the summary dict as JSON."""
    path = null_summary_json_path(comparison, scale_type, mode)
    path.write_text(json.dumps(summary, indent=2, default=str))
    return path

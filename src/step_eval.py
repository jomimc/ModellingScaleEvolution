"""Pooled log-likelihood evaluation for step_density model PMFs.

Three public functions build the LLR table that compares IS-reweighted
step-size predictions against the closed-form uniform baseline:

``pooled_step_log_likelihood(pmf, steps, weights)``
    Weighted log-likelihood of an empirical step set under a PMF.  Raises
    on zero-mass bins so MC-coverage problems surface immediately.

``collect_empirical_steps(scale_type)``
    Collect empirical steps and per-scale region weights, grouped by n_ints,
    following the same regional-cap convention as compare/summary.py.

``step_density_llr_table(fitness_names, hyp_families, scale_types, normalisation='per_step')``
    Pool cached step_density batches, normalise PMFs, evaluate weighted LL,
    subtract the closed-form baseline LL, and return the full LLR table.
"""
from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import yaml

from config import PATH_CACHE, load_defaults
from log import warn
from step_density import select_fitness_dir


# ---------------------------------------------------------------------------
# Public: pooled log-likelihood
# ---------------------------------------------------------------------------

def pooled_step_log_likelihood(
    pmf: np.ndarray,
    steps: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Weighted log-likelihood of observed steps under a PMF.

    Parameters
    ----------
    pmf : (n_β, 899) or (899,) float ndarray
        Model PMF(s) normalised along the step axis.  Bin ``i`` corresponds
        to step value ``i + 1`` cents (1-indexed in the original grid).
    steps : (n_obs,) int ndarray
        Observed step values in cents.
    weights : (n_obs,) float ndarray
        Per-step region weights (parent scale's weight, not divided by n_ints).

    Returns
    -------
    ll : (n_β,) ndarray  or  float (scalar 0-D) for 1-D pmf
        Weighted sum ``Σ w · log pmf[step - 1]`` over in-range observations.

    Notes
    -----
    Observations outside [1, 899] are silently dropped — this matches the
    sampler-side truncation in step_density.cpp.

    Zero mass at an observed step raises ValueError: this indicates
    insufficient MC coverage and should not silently produce -inf.
    """
    steps = np.asarray(steps, dtype=np.intp)
    weights = np.asarray(weights, dtype=np.float64)
    pmf = np.asarray(pmf, dtype=np.float64)

    # Drop out-of-range observations
    mask = (steps >= 1) & (steps <= 899)
    steps = steps[mask]
    weights = weights[mask]
    if steps.size == 0:
        if pmf.ndim == 1:
            return 0.0
        return np.zeros(pmf.shape[0])

    bin_idx = steps - 1  # 0-indexed into the (899,) bin axis

    is_1d = pmf.ndim == 1
    pmf2d = pmf[np.newaxis, :] if is_1d else pmf  # (n_β, 899)

    # Check for zero mass at any observed step across all β rows
    pmf_at = pmf2d[:, bin_idx]  # (n_β, n_obs)
    zero_rows, zero_obs = np.where(pmf_at == 0)
    if zero_rows.size > 0:
        bad_bins = sorted(set(int(bin_idx[k]) + 1 for k in zero_obs))
        raise ValueError(
            f"zero mass at observed step bins {bad_bins} "
            f"(in {zero_rows.size} (β-row, obs) pairs); "
            "MC coverage is insufficient — wipe these batches and rerun."
        )

    ll = (np.log(pmf_at) * weights[np.newaxis, :]).sum(axis=1)  # (n_β,)
    if is_1d:
        return float(ll[0])
    return ll


# ---------------------------------------------------------------------------
# Public: empirical step collector
# ---------------------------------------------------------------------------

def collect_empirical_steps(
    scale_type: str,
    *,
    n_ints_subset: Optional[Iterable[int]] = None,
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """Empirical steps and region weights for one ScaleType, grouped by n_ints.

    Replicates the regional-cap weighting from ``compare/summary.py``
    (``regional_weights(df, scale_type, nmax=20)``): one weight per scale,
    the same weight applied to all steps of that scale.  Weight is NOT
    divided by n_ints.

    Parameters
    ----------
    scale_type : str
        One of ``'Vocal'``, ``'Instrumental'``, ``'Theory'``.
    n_ints_subset : iterable of int, optional
        Restrict to these n_ints values.  Default: all n_ints present.

    Returns
    -------
    dict
        ``{n_ints: (steps, weights)}`` where ``steps`` is a flat int64 array
        of all step values in cents from all scales with that n_ints, and
        ``weights`` is the corresponding float64 per-step weight (parent
        scale's region weight, NOT divided by n_ints).  Scales with zero
        weight (excluded IDs or regions outside the cap) are omitted.
    """
    from scales import load_all_scales
    from weights import regional_weights, _EXCLUDED_SCALE_IDS

    df = load_all_scales()

    # Per-scale region-capped weights across the whole ScaleType; non-target
    # rows get weight 0.  This matches the convention in compare/summary.py.
    w_all = regional_weights(df, scale_type, nmax=20)

    # Zero out the three known-pathological scale IDs.
    excl_pos = df.index[df["ScaleID"].isin(_EXCLUDED_SCALE_IDS)].to_numpy()
    if excl_pos.size:
        w_all[excl_pos] = 0.0

    st_mask = (df["ScaleType"] == scale_type).to_numpy()

    n_subset = None if n_ints_subset is None else set(int(x) for x in n_ints_subset)
    n_vals = sorted(int(x) for x in df.loc[st_mask, "n_ints"].unique())
    if n_subset is not None:
        n_vals = [n for n in n_vals if n in n_subset]

    result: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for n in n_vals:
        mask = st_mask & (df["n_ints"] == n).to_numpy()
        idx = np.where(mask)[0]
        if not idx.size:
            continue

        scale_w = w_all[idx]
        nz = scale_w > 0
        if not nz.any():
            continue
        idx = idx[nz]
        scale_w = scale_w[nz]

        # Each step in a scale gets the parent scale's weight unchanged.
        steps_list: List[np.ndarray] = []
        w_list: List[np.ndarray] = []
        for row_i, sw in zip(idx, scale_w):
            ints = df.iloc[row_i]["Ints"]
            steps_list.append(np.asarray(ints, dtype=np.int64))
            w_list.append(np.full(len(ints), sw, dtype=np.float64))

        result[n] = (np.concatenate(steps_list), np.concatenate(w_list))

    return result


# ---------------------------------------------------------------------------
# Internal batch-loading helpers
# ---------------------------------------------------------------------------

def _batch_sort_key(p: Path) -> int:
    m = re.search(r"batch_b(\d+)", p.name)
    return int(m.group(1)) if m else 0


def _load_cell_batches(cell_dir: Path, n_batches: Optional[int] = None) -> List[np.ndarray]:
    """Load .npy batch files from *cell_dir* in ascending batch-index order."""
    if not cell_dir.is_dir():
        return []
    paths = sorted(
        [p for p in cell_dir.iterdir() if p.name.startswith("batch_") and p.suffix == ".npy"],
        key=_batch_sort_key,
    )
    if n_batches is not None:
        paths = paths[:n_batches]
    return [np.load(p) for p in paths]


def _normalize_2d(hist: np.ndarray) -> np.ndarray:
    """Row-wise normalise (n_β, 899) histogram.  Rows with zero sum become NaN."""
    row_sums = hist.sum(axis=1, keepdims=True)      # (n_β, 1)
    safe_sums = np.where(row_sums > 0, row_sums, 1.0)
    pmf = hist / safe_sums
    pmf[row_sums[:, 0] <= 0] = np.nan
    return pmf


def _ll_2d_safe(pmf: np.ndarray, steps: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Vectorised LL across β rows.  NaN pmf rows or zero-mass bins → NaN."""
    mask = (steps >= 1) & (steps <= 899)
    s = steps[mask].astype(np.intp) - 1  # 0-indexed bins
    w = weights[mask]
    if s.size == 0:
        return np.zeros(pmf.shape[0])

    pmf_at = pmf[:, s]                              # (n_β, n_obs)
    # Rows where any pmf value is NaN or ≤ 0 are invalid.
    row_valid = np.isfinite(pmf_at).all(axis=1) & (pmf_at > 0).all(axis=1)

    if not row_valid.any():
        return np.full(pmf.shape[0], np.nan)

    ll = np.full(pmf.shape[0], np.nan)
    ll[row_valid] = (np.log(pmf_at[row_valid]) * w[np.newaxis, :]).sum(axis=1)
    return ll


def _ll_1d_safe(pmf: np.ndarray, steps: np.ndarray, weights: np.ndarray) -> float:
    """Scalar LL for a 1-D normalised PMF.  Returns NaN on zero/NaN mass."""
    mask = (steps >= 1) & (steps <= 899)
    s = steps[mask].astype(np.intp) - 1
    w = weights[mask]
    if s.size == 0:
        return 0.0
    pmf_at = pmf[s]
    if not (np.isfinite(pmf_at).all() and (pmf_at > 0).all()):
        return float("nan")
    return float((np.log(pmf_at) * w).sum())


# ---------------------------------------------------------------------------
# Public: LLR table builder
# ---------------------------------------------------------------------------

# Where the distilled superset table lives (one per normalisation mode).  This
# is a small (few-KB) figure-data artifact built by
# `figdata.build_step_distill`; it lets the LLR heatmaps render in Tier 1
# without the multi-GB `step_density_cpp` tree.  See docs/adr/0001.
def _distilled_step_llr_path(normalisation: str) -> Path:
    return PATH_CACHE / "figdata" / f"step_llr__{normalisation}.pkl"


def _load_distilled_step_llr(normalisation: str) -> Optional[dict]:
    """Load the distilled superset LLR table for `normalisation`, or None.

    Returns the full-superset result dict (all enabled fitnesses x all hyp
    families x all ScaleTypes) written by `figdata.build_step_distill`, from
    which `step_density_llr_table` slices whatever subset a caller asks for.
    """
    path = _distilled_step_llr_path(normalisation)
    if not path.exists():
        return None
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _subset_step_llr_table(
    full: dict,
    fitness_names: List[str],
    hyp_families: List[str],
    scale_types: List[str],
) -> Optional[dict]:
    """Slice a superset LLR table down to the requested cells, same schema.

    Every requested name is looked up by position in the cached table's
    ``index`` and the arrays are re-indexed accordingly (so the returned
    dict is byte-for-byte what `_compute_step_density_llr_table` would have
    produced for that subset).  Returns None if any requested name is absent
    from the superset, so the caller falls back to recomputing from cache.
    """
    idx = full["index"]
    full_sts, full_fitnesses = list(idx["scale_types"]), list(idx["fitness_names"])
    full_hyps = list(idx["hyp_families"])            # fitness hyps only (no M/IS_only)
    fitness_hyps = [h for h in hyp_families if h not in ("M_only", "IS_only")]
    try:
        st_i = [full_sts.index(s) for s in scale_types]
        c_i = [full_fitnesses.index(c) for c in fitness_names]
        h_i = [full_hyps.index(h) for h in fitness_hyps]
    except ValueError:
        return None                                  # superset misses a request

    # M_only / IS_only are only populated when their family is requested — the
    # raw computation leaves them NaN otherwise, so mirror that exactly (else a
    # caller that omits them would see distilled != raw).  Melody_PMF is always
    # computed in the raw path, so it always carries through.
    nan_st = np.full(len(st_i), np.nan)
    st_ix = np.ix_(st_i, c_i, h_i)                   # broadcasts over first 3 axes
    return {
        # fitness_based / convergence keep their trailing beta axis untouched.
        "fitness_based":       full["fitness_based"][st_ix],
        "convergence":      full["convergence"][st_ix],
        "best_beta_index":  full["best_beta_index"][st_ix],
        "M_only":           full["M_only"][st_i]  if "M_only"  in hyp_families else nan_st,
        "IS_only":          full["IS_only"][st_i] if "IS_only" in hyp_families else nan_st,
        "Melody_PMF":       full["Melody_PMF"][st_i],
        "baseline_LL":      full["baseline_LL"][st_i],
        "N_steps":          full["N_steps"][st_i],
        "weight_sum":       full["weight_sum"][st_i],
        "normalisation":    full["normalisation"],
        "index": {
            "scale_types":  list(scale_types),
            "fitness_names":   list(fitness_names),
            "hyp_families": list(fitness_hyps),
            "beta_grid":    idx["beta_grid"],
        },
    }


def step_density_llr_table(
    fitness_names: Iterable[str],
    hyp_families: Iterable[str],
    scale_types: Iterable[str],
    *,
    n_batches: Optional[int] = None,
    backend: str = "cpp",
    normalisation: str = "per_step",
    allow_distilled: bool = True,
) -> dict:
    """Return the LLR-vs-baseline table, from the distilled cache if possible.

    Serves the small distilled superset table (built by
    `figdata.build_step_distill`) whenever it applies — i.e. the default
    read path (``backend='cpp'``, all batches) and the requested cells are a
    subset of the superset.  This is what lets the fig4/fig5 step-size LLR
    heatmaps render in Tier 1 without the multi-GB ``step_density_cpp`` tree.
    Any non-default read (``backend='python'``, a batch cap, an unbuilt
    normalisation, or a cell outside the superset) falls through to
    `_compute_step_density_llr_table`, which pools the raw caches directly.

    Pass ``allow_distilled=False`` to force the raw-cache computation — this
    is exactly how the distiller itself builds the superset (so it never
    reads its own output).  All other parameters are documented on
    `_compute_step_density_llr_table`.
    """
    fitness_names = list(fitness_names)
    hyp_families = list(hyp_families)
    scale_types = list(scale_types)

    # The distilled table is built from the full cpp caches with all batches,
    # so it only stands in for that same read; anything else recomputes.
    if allow_distilled and backend == "cpp" and n_batches is None:
        full = _load_distilled_step_llr(normalisation)
        if full is not None:
            sub = _subset_step_llr_table(full, fitness_names, hyp_families, scale_types)
            if sub is not None:
                return sub

    return _compute_step_density_llr_table(
        fitness_names, hyp_families, scale_types,
        n_batches=n_batches, backend=backend, normalisation=normalisation,
    )


def _compute_step_density_llr_table(
    fitness_names: Iterable[str],
    hyp_families: Iterable[str],
    scale_types: Iterable[str],
    *,
    n_batches: Optional[int] = None,
    backend: str = "cpp",
    normalisation: str = "per_step",
) -> dict:
    """Pool step_density caches, normalise PMFs, and return LLR vs baseline.

    For each (ScaleType, fitness, hyp_family) cell the cached batches are
    pooled, normalised to a PMF on [1, 899] cents, and evaluated against
    the empirical step set.  The closed-form uniform baseline LL (from
    ``step_baseline.baseline_pmf``) is subtracted to give the LLR.

    A convergence diagnostic ``|LLR(all_batches) − LLR(first_half_batches)|``
    is computed per β for each fitness-based cell.

    Parameters
    ----------
    fitness_names, hyp_families, scale_types : iterables of str
        Cells to include.  ``hyp_families`` may include ``'M_only'`` and/or
        ``'IS_only'`` (handled separately); the fitness-based axis excludes both.
    n_batches : int, optional
        Maximum batches to pool per cell.  ``None`` → use all on disk.
    backend : ``'cpp'`` or ``'python'``
        Selects which cache tree to read (``step_density_cpp`` vs
        ``step_density``).
    normalisation : ``'per_step'``, ``'raw'``, or ``'weighted_mean'``
        How to scale the reported LLRs.  ``'per_step'`` divides by the
        in-range step count N_steps (default); ``'raw'`` returns the
        weighted sum; ``'weighted_mean'`` divides by the sum of weights.

    Returns
    -------
    dict with keys:

    ``fitness_based`` : (n_st, n_fitness, n_hyp_fitness, n_β) float64
        LLR at each β for fitness-based hyps.  NaN where cache missing.
    ``M_only`` : (n_st,) float64
        Scalar LLR per ScaleType.  NaN where cache missing.
    ``IS_only`` : (n_st,) float64
        Scalar IS-only LLR per ScaleType.  NaN where cache missing.
    ``Melody_PMF`` : (n_st,) float64
        Scalar LLR per ScaleType from canonical Melody PMF (no R, no β).
    ``baseline_LL`` : (n_st,) float64
        Absolute LL under the uniform baseline (subtracted from all LLRs).
    ``best_beta_index`` : (n_st, n_fitness, n_hyp_fitness) int
        β index of the best fit per cell from ``best_params.yaml``.  −1
        where null.
    ``convergence`` : (n_st, n_fitness, n_hyp_fitness, n_β) float64
        ``|LLR(full) − LLR(first_half)|`` per β.  NaN where not enough
        batches or cache missing.
    ``normalisation`` : str
        The normalisation mode that was applied.
    ``N_steps`` : (n_st,) int64
        In-range (step ∈ [1, 899]) step count per ScaleType — denominator
        for ``'per_step'`` normalisation.
    ``weight_sum`` : (n_st,) float64
        ``Σ w_step`` per ScaleType — denominator for ``'weighted_mean'``.
    ``index`` : dict
        ``{'scale_types', 'fitness_names', 'hyp_families', 'beta_grid'}``
        (``hyp_families`` here excludes M_only).
    """
    from step_baseline import baseline_pmf
    from canonical_melody import DEFAULT_X, canonical_pmf
    from config import load_yaml

    fitness_names = list(fitness_names)
    scale_types = list(scale_types)
    hyp_families = list(hyp_families)
    fitness_hyp_families = [h for h in hyp_families if h not in ("M_only", "IS_only")]
    has_m_only  = "M_only"  in hyp_families
    has_is_only = "IS_only" in hyp_families

    defaults = load_defaults()
    beta_grid = defaults.beta_grid()
    n_β = len(beta_grid)

    # Load canonical β choices per (ScaleType, fitness, hyp)
    bp_path = PATH_CACHE / "summary" / "best_params.yaml"
    if not bp_path.exists():
        raise FileNotFoundError(
            f"best_params.yaml not found at {bp_path}. "
            "Run: python pipeline.py summary --write-best-params"
        )
    with open(bp_path) as fh:
        best_params: dict = yaml.safe_load(fh) or {}

    # Select cache root directories based on backend.
    if backend == "cpp":
        fitness_cache   = PATH_CACHE / "step_density_cpp"
        m_only_cache = PATH_CACHE / "step_density_M_only_cpp"
        is_only_cache = PATH_CACHE / "step_density_IS_only_cpp"
    else:
        fitness_cache   = PATH_CACHE / "step_density"
        m_only_cache = PATH_CACHE / "step_density_M_only"
        is_only_cache = PATH_CACHE / "step_density_IS_only"

    # Collect empirical steps per ScaleType.
    empirical: Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray]]] = {}
    for st in scale_types:
        empirical[st] = collect_empirical_steps(st)

    # Count in-range steps and weight sums per ScaleType for normalisation.
    n_st = len(scale_types)
    n_c = len(fitness_names)
    n_h = len(fitness_hyp_families)

    n_steps_per_st = np.zeros(n_st, dtype=np.int64)
    weight_sum_per_st = np.zeros(n_st, dtype=np.float64)
    for si, st in enumerate(scale_types):
        for steps, weights in empirical[st].values():
            mask = (steps >= 1) & (steps <= 899)
            n_steps_per_st[si] += int(mask.sum())
            weight_sum_per_st[si] += float(weights[mask].sum())

    baseline_ll = np.zeros(n_st, dtype=np.float64)
    for si, st in enumerate(scale_types):
        for n, (steps, weights) in empirical[st].items():
            try:
                pmf_b = baseline_pmf(n, st)
            except (NotImplementedError, ValueError) as e:
                warn(f"baseline_pmf({n}, {st!r}): {e}; skipping n_ints={n}")
                continue
            baseline_ll[si] += _ll_1d_safe(pmf_b, steps, weights)

    # Capture baseline_ll before normalisation so Melody_PMF can use the raw value.
    baseline_ll_raw = baseline_ll.copy()

    # Output arrays.
    fitness_based_llr = np.full((n_st, n_c, n_h, n_β), np.nan)
    m_only_llr  = np.full(n_st, np.nan)
    is_only_llr = np.full(n_st, np.nan)
    melody_pmf_llr = np.full(n_st, np.nan)
    best_beta_idx = np.full((n_st, n_c, n_h), -1, dtype=int)
    convergence = np.full((n_st, n_c, n_h, n_β), np.nan)

    # --- fitness-based hyps ---
    for si, st in enumerate(scale_types):
        emp = empirical[st]
        if not emp:
            continue
        for ci, fitness in enumerate(fitness_names):
            for hi, hyp in enumerate(fitness_hyp_families):
                # best_beta_index from best_params.yaml
                entry = (best_params.get(st) or {}).get(fitness, {}).get(hyp, {})
                bi = entry.get("beta_index") if entry else None
                best_beta_idx[si, ci, hi] = int(bi) if bi is not None else -1

                # Accumulate LL contributions across n_ints.
                ll_full = np.zeros(n_β, dtype=np.float64)
                ll_half = np.zeros(n_β, dtype=np.float64)
                any_data = False

                for n, (steps, weights) in emp.items():
                    # Cache dir: {fitness}__<params>__{hyp}_{st}__n{n}.  Select the
                    # dir matching the best-fit params (multiple parameter sets
                    # may be cached); a bare glob()[0] silently scored the wrong
                    # (non-best-fit) parameter for the ~3 fitnesses with a swept grid.
                    dirs = sorted(fitness_cache.glob(f"{fitness}__*__{hyp}_{st}__n{n}"))
                    cell_dir = select_fitness_dir(
                        dirs, fitness, f"__{hyp}_{st}__n{n}", entry.get("params"))
                    if cell_dir is None:
                        continue

                    batches = _load_cell_batches(cell_dir, n_batches)
                    if not batches:
                        warn(f"no batches in {cell_dir}; skipping")
                        continue

                    n_loaded = len(batches)
                    n_half = max(1, n_loaded // 2)

                    hist_full = np.stack(batches, axis=0).sum(axis=0)         # (n_β, 899)
                    hist_half = np.stack(batches[:n_half], axis=0).sum(axis=0)

                    pmf_full = _normalize_2d(hist_full)
                    pmf_half = _normalize_2d(hist_half)

                    ll_full += _ll_2d_safe(pmf_full, steps, weights)
                    ll_half += _ll_2d_safe(pmf_half, steps, weights)
                    any_data = True

                if any_data:
                    llr_full = ll_full - baseline_ll[si]
                    llr_half = ll_half - baseline_ll[si]
                    fitness_based_llr[si, ci, hi] = llr_full
                    convergence[si, ci, hi] = np.abs(llr_full - llr_half)

    # --- M_only ---
    if has_m_only:
        for si, st in enumerate(scale_types):
            emp = empirical[st]
            if not emp:
                continue
            ll_m = 0.0
            any_data = False
            for n, (steps, weights) in emp.items():
                cell_dir = m_only_cache / f"M_only__{st}__n{n}"
                batches = _load_cell_batches(cell_dir, n_batches)
                if not batches:
                    continue
                hist = np.stack(batches, axis=0).sum(axis=0)   # (899,)
                tot = float(hist.sum())
                if tot <= 0:
                    continue
                pmf = hist / tot
                contrib = _ll_1d_safe(pmf, steps, weights)
                if not np.isfinite(contrib):
                    warn(f"M_only LL non-finite for ({st}, n_ints={n}); skipping")
                    continue
                ll_m += contrib
                any_data = True
            if any_data:
                m_only_llr[si] = ll_m - baseline_ll[si]

    # --- IS_only ---
    if has_is_only:
        for si, st in enumerate(scale_types):
            emp = empirical[st]
            if not emp:
                continue
            ll_is = 0.0
            any_data = False
            for n, (steps, weights) in emp.items():
                cell_dir = is_only_cache / f"IS_only__{st}__n{n}"
                batches = _load_cell_batches(cell_dir, n_batches)
                if not batches:
                    continue
                hist = np.stack(batches, axis=0).sum(axis=0)   # (899,)
                tot = float(hist.sum())
                if tot <= 0:
                    continue
                pmf = hist / tot
                contrib = _ll_1d_safe(pmf, steps, weights)
                if not np.isfinite(contrib):
                    warn(f"IS_only LL non-finite for ({st}, n_ints={n}); skipping")
                    continue
                ll_is += contrib
                any_data = True
            if any_data:
                is_only_llr[si] = ll_is - baseline_ll[si]

    # --- Melody_PMF: canonical Melody PMF evaluated directly vs empirical ---
    try:
        canon = (load_yaml() or {}).get("melody", {}).get("canonical") or {}
        for k in ("sigma", "L", "I0"):
            if canon.get(k) is None:
                raise RuntimeError(
                    f"Melody_PMF column requires melody.canonical.{k} in "
                    "models.yaml; run `pipeline.py melody-fit` first."
                )
        pmf_melody = canonical_pmf(
            DEFAULT_X, float(canon["sigma"]),
            float(canon["L"]), float(canon["I0"]),
        )  # (899,) sum-normalised on [1, 899] cents

        for si, st in enumerate(scale_types):
            ll = 0.0
            any_data = False
            for n, (steps, weights) in empirical[st].items():
                contrib = _ll_1d_safe(pmf_melody, steps, weights)
                if not np.isfinite(contrib):
                    warn(f"Melody_PMF LL non-finite for ({st}, n_ints={n}); skipping")
                    continue
                ll += contrib
                any_data = True
            if any_data:
                melody_pmf_llr[si] = ll - baseline_ll_raw[si]  # subtract pre-normalisation
    except RuntimeError as e:
        warn(f"Melody_PMF computation failed: {e}; skipping this column")

    # Apply normalisation: divide all LLR arrays by the per-ScaleType
    # denominator so every downstream caller sees the same units.
    _NORM_CHOICES = ("per_step", "raw", "weighted_mean")
    if normalisation not in _NORM_CHOICES:
        raise ValueError(f"normalisation must be one of {_NORM_CHOICES}; got {normalisation!r}")

    if normalisation != "raw":
        for si in range(n_st):
            denom = float(n_steps_per_st[si]) if normalisation == "per_step" else float(weight_sum_per_st[si])
            if denom > 0:
                fitness_based_llr[si] /= denom
                m_only_llr[si] /= denom
                is_only_llr[si] /= denom
                melody_pmf_llr[si] /= denom
                baseline_ll[si] /= denom
                convergence[si] /= denom

    return {
        "fitness_based": fitness_based_llr,
        "M_only": m_only_llr,
        "IS_only": is_only_llr,
        "Melody_PMF": melody_pmf_llr,
        "baseline_LL": baseline_ll,
        "best_beta_index": best_beta_idx,
        "convergence": convergence,
        "normalisation": normalisation,
        "N_steps": n_steps_per_st,
        "weight_sum": weight_sum_per_st,
        "index": {
            "scale_types": scale_types,
            "fitness_names": fitness_names,
            "hyp_families": fitness_hyp_families,
            "beta_grid": beta_grid,
        },
    }

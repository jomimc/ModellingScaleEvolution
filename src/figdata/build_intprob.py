"""figdata builder: weighted-bootstrap interval-probability histograms.

Port of `ModellingScaleEvolution/Src/interval_stats.boot_int_prob_lognorm_all`
plus `get_significant_intervals[_st]`.  Drives fig4 panel A (and the SI
panels that re-use the same significance tables).

Per `(ScaleType, mode)` the builder writes one array under
`Cache/figdata/int_prob_lognorm__{st}[__{mode}].npy` with shape

    (n_ysamp, n_nsamp, nrep, 3, n_bins)

axes:

  * 0 — Y aggregation:  `YSAMP_LABELS = ('Scale', 'AllInts')`.
    * Scale   — cumulative intervals from the tonic (`np.cumsum(ints)`),
                excluding the last cumulative value when shuffling so that
                the otherwise-pinned octave doesn't bias the histogram.
    * AllInts — every pairwise interval inside the scale, expanded by the
                ScaleType-specific algorithm (`first` for Vocal/Instrumental,
                `circular` for Theory).
  * 1 — region subsample size grid (`NSAMP_GRID = arange(5, 55, 5)`).
        For per-region calls (single-region df, `nrep=1`) this axis has
        length 1 (subsampling is meaningless within a single region).
  * 2 — bootstrap rep.
  * 3 — `(count, N, prob_less_than)`.  `prob_less_than` is the binomial
        CDF of the empirical bin count under the ML-lognormal fit
        (`P(observed ≤ count | binom(N, lognorm_cdf_bin))`).
  * 4 — bin index over `BINS_EDGES = arange(10, 1810, 20)` (89 bins,
        centred at 20, 40, …, 1780 cents).

Modes:

  * `''`        — no perturbation; region-stratified subsample of empirical Ints.
  * `'shuffle'` — shuffle step intervals within each scale (preserves
                  step distribution, scrambles tonic-relative structure).
  * `'resample'`— replace each scale's intervals with iid draws from the
                  pooled empirical step distribution.

Per-region arrays (`int_prob_lognorm__{st}__{reg}[__{mode}]`) use `nrep=1`
and `nsamp=[0]`; they're a separate opt-in build (`build_int_prob_lognorm_all(
regions=True)`).  Not needed for fig4 panel A.

Significance helper:
  `get_significant_intervals_st(i1, i2, mode)` reads the two relevant
  caches and reports `(prob, is_less)` per ScaleType — a direct port of
  `interval_stats.get_significant_intervals_st`.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import binom, lognorm, mstats, false_discovery_control

from cache import load_or_compute
from scales import load_all_scales
from log import info, stage


# --- Public constants -------------------------------------------------------

SCALE_TYPES: Tuple[str, ...] = ("Vocal", "Instrumental", "Theory")
MODES: Tuple[str, ...] = ("", "shuffle", "resample")
YSAMP_LABELS: Tuple[str, ...] = ("Scale", "AllInts")
NSAMP_GRID: np.ndarray = np.arange(5, 55, 5)            # 10 values
BINS_EDGES: np.ndarray = np.arange(10, 1810, 20)         # 90 edges → 89 bins
DEFAULT_NREP: int = 1000

# Per-ScaleType pairwise-interval expansion algorithm.
_AI_ALG = {"Vocal": "first", "Instrumental": "first", "Theory": "circular"}


# --- Helpers (port of legacy scales_utils / fitness_functions) ----------------

def _get_all_ints(ints: np.ndarray, alg: str) -> np.ndarray:
    """Expand a 1-D step-interval vector into the pairwise interval set."""
    ints = np.asarray(ints)
    if alg == "circular":
        # Excludes the octave by trimming the last cumsum entry per rotation.
        return np.concatenate(
            [np.cumsum(np.roll(ints, i)[:-1]) for i in range(ints.size)]
        )
    if alg == "first":
        return np.concatenate(
            [np.cumsum(ints[i:]) for i in range(len(ints))]
        )
    raise ValueError(f"unknown alg {alg!r}")


def _sample_df_index(df: pd.DataFrame, xsamp: str, s: int,
                     rng: np.random.Generator) -> np.ndarray:
    out: list = []
    for c in df[xsamp].unique():
        idx = df.loc[df[xsamp] == c].index.to_numpy()
        size = min(s, len(idx))
        if size == 0:
            continue
        out.extend(rng.choice(idx, replace=False, size=size).tolist())
    return np.array(out)


def _shuffled_scales(df: pd.DataFrame, xsamp: str, s: int,
                     rng: np.random.Generator) -> list:
    """Within-scale shuffle of step intervals, region-stratified subsample."""
    out: list = []
    if xsamp:
        for c in df[xsamp].unique():
            int_list = df.loc[df[xsamp] == c, "Ints"].to_numpy()
            size = min(s, len(int_list))
            if size == 0:
                continue
            picked = rng.choice(int_list, replace=False, size=size)
            for ints in picked:
                arr = np.array(ints).copy()
                rng.shuffle(arr)
                out.append(arr)
    else:
        for ints in df["Ints"]:
            arr = np.array(ints).copy()
            rng.shuffle(arr)
            out.append(arr)
    return out


def _resampled_scales(df: pd.DataFrame, xsamp: str, s: int,
                      rng: np.random.Generator) -> pd.DataFrame:
    """Replace each scale's step intervals with iid draws from the pooled
    empirical step distribution.  Region-stratified subsample if `xsamp`."""
    if xsamp:
        idx = _sample_df_index(df, xsamp, s, rng)
        sub = df.loc[idx]
    else:
        sub = df
    pool = np.array([x for y in sub["Ints"] for x in y])
    n_notes = sub["Ints"].apply(len).to_numpy()
    new_ints = [
        rng.choice(pool, replace=True, size=n).tolist() for n in n_notes
    ]
    out = sub.copy()
    out["Ints"] = new_ints
    return out


# --- Histogram + lognormal diagnostic --------------------------------------

# Maximum-likelihood lognormal seed from legacy code.
_LOGNORM_LOC_SEED = -45.9
_LOGNORM_SCALE_SEED = 605.4


def _hist_and_lognorm(Y: np.ndarray) -> np.ndarray:
    """Return `(count, N_broadcast, prob_less_than)` with shape `(3, n_bins)`.

    `prob_less_than[b]` is the binomial CDF P(observed ≤ count[b])  under
    the ML-lognormal fit of `Y` — the legacy non-randomness diagnostic.
    """
    n_bins = BINS_EDGES.size - 1
    try:
        params = lognorm.fit(Y, loc=_LOGNORM_LOC_SEED, scale=_LOGNORM_SCALE_SEED)
        bin_prob = np.diff(lognorm.cdf(BINS_EDGES, *params))
        count = np.histogram(Y, bins=BINS_EDGES)[0]
        N = count.sum()
        prob_less = binom.cdf(count, N, bin_prob)
        return np.array([count.astype(float),
                         np.full(n_bins, float(N)),
                         prob_less], dtype=np.float32)
    except Exception as exc:
        info(
            f"could not fit a log-normal to this interval bootstrap "
            f"sample — filling the row with NaN.  ({exc!r})"
        )
        nan_row = np.full(n_bins, np.nan, dtype=np.float32)
        return np.stack([nan_row, nan_row, nan_row])


# --- Driver -----------------------------------------------------------------

def _build_one_array(
    df: pd.DataFrame,
    *,
    mode: str,
    xsamp: str,
    nrep: int,
    seed: int,
    ai_alg: str,
) -> np.ndarray:
    """Compute one int_prob_lognorm array (output shape documented above)."""
    if xsamp:
        nsamp = NSAMP_GRID
    else:
        nsamp = np.array([0])

    n_bins = BINS_EDGES.size - 1
    shape = (len(YSAMP_LABELS), nsamp.size, nrep, 3, n_bins)
    out = np.full(shape, np.nan, dtype=np.float32)

    rng = np.random.default_rng(seed)

    for yi, ysamp in enumerate(YSAMP_LABELS):
        for ni, s in enumerate(nsamp):
            for rep in range(nrep):
                scales = _scales_for_rep(df, mode, xsamp, int(s), rng)
                if not scales:
                    continue
                Y = _scales_to_Y(scales, ysamp, mode, ai_alg)
                if Y.size == 0:
                    continue
                out[yi, ni, rep] = _hist_and_lognorm(Y)

    return out


def _scales_for_rep(df: pd.DataFrame, mode: str, xsamp: str, s: int,
                    rng: np.random.Generator) -> list:
    """Return a list of step-interval arrays for one bootstrap replicate."""
    if mode == "shuffle":
        return _shuffled_scales(df, xsamp, s, rng)
    if mode == "resample":
        alt = _resampled_scales(df, xsamp, s, rng)
        return [np.asarray(ints) for ints in alt["Ints"]]
    # mode == ''
    if xsamp:
        idx = _sample_df_index(df, xsamp, s, rng)
        return [np.asarray(ints) for ints in df.loc[idx, "Ints"]]
    return [np.asarray(ints) for ints in df["Ints"]]


def _scales_to_Y(scales: list, ysamp: str, mode: str, ai_alg: str) -> np.ndarray:
    """Flatten per-scale step intervals into the requested Y aggregation."""
    if ysamp == "Scale":
        # For `shuffle`, drop the last cumsum value per scale: it equals
        # the scale range and is invariant under within-scale shuffling,
        # so leaving it in would bias the high-interval bins.
        if mode == "shuffle":
            return np.concatenate([np.cumsum(ints)[:-1] for ints in scales]) \
                if scales else np.zeros(0)
        return np.concatenate([np.cumsum(ints) for ints in scales])
    # ysamp == 'AllInts'
    return np.concatenate([_get_all_ints(ints, ai_alg) for ints in scales])


def _cache_key(st: str, mode: str, region: Optional[str]) -> str:
    parts = ["int_prob_lognorm", st]
    if region:
        parts.append(region)
    if mode:
        parts.append(mode)
    return "__".join(parts)


def build_int_prob_lognorm(
    *,
    st: str,
    mode: str = "",
    region: Optional[str] = None,
    nrep: int = DEFAULT_NREP,
    seed: int = 0,
    redo: bool = False,
) -> np.ndarray:
    """Build (or load) one int_prob_lognorm array.

    Parameters
    ----------
    st : ScaleType label (`'Vocal' | 'Instrumental' | 'Theory'`).
    mode : `''` (unperturbed), `'shuffle'`, or `'resample'`.
    region : optional region code; per-region builds use `nrep=1` and a
        single-element `nsamp` axis.
    nrep : number of bootstrap replicates (1000 in the paper).
    seed : RNG seed; tied to the cache key indirectly via `nrep`.
    redo : if True, rebuild and overwrite the cache.
    """
    if st not in SCALE_TYPES:
        raise ValueError(f"unknown ScaleType {st!r}")
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")

    key = _cache_key(st, mode, region)

    def _compute() -> np.ndarray:
        df = load_all_scales()
        sub = df.loc[df["ScaleType"] == st]
        if region is not None:
            sub = sub.loc[sub["Region"] == region]
        sub = sub.loc[sub["n_ints"] >= 1]
        if sub.empty:
            n_bins = BINS_EDGES.size - 1
            return np.full(
                (len(YSAMP_LABELS), 1 if region else NSAMP_GRID.size, 1, 3, n_bins),
                np.nan, dtype=np.float32,
            )
        xsamp = "Region" if region is None else ""
        use_nrep = 1 if region is not None else nrep
        return _build_one_array(
            sub, mode=mode, xsamp=xsamp,
            nrep=use_nrep, seed=seed, ai_alg=_AI_ALG[st],
        )

    return load_or_compute("figdata", key, _compute, redo=redo, ext="npy")


def build_int_prob_lognorm_all(
    *,
    regions: bool = False,
    nrep: int = DEFAULT_NREP,
    seed: int = 0,
    min_reg: int = 10,
    redo: bool = False,
) -> None:
    """Build the full grid that the legacy `boot_int_prob_lognorm_all` produced.

    Default builds just the 9 global arrays (3 ScaleTypes × 3 modes).
    Pass `regions=True` to also build per-region arrays (each ScaleType ×
    Region pair with at least `min_reg` scales × 3 modes).  Per-region
    builds are only needed for SI panels.
    """
    with stage("figdata.int_prob_lognorm"):
        for st in SCALE_TYPES:
            for mode in MODES:
                build_int_prob_lognorm(
                    st=st, mode=mode, nrep=nrep, seed=seed, redo=redo,
                )
        if not regions:
            return

        df = load_all_scales()
        for st in SCALE_TYPES:
            region_counts = df.loc[df["ScaleType"] == st, "Region"].value_counts()
            for reg, n in region_counts.items():
                if n < min_reg:
                    continue
                for mode in MODES:
                    build_int_prob_lognorm(
                        st=st, mode=mode, region=reg,
                        nrep=nrep, seed=seed, redo=redo,
                    )


# --- Significance helper ----------------------------------------------------

def _significance_one_st(st: str, region: Optional[str], i1: int, i2: int,
                         mode: str) -> Tuple[np.ndarray, np.ndarray]:
    """Per-bin (p-value, is_less) for one ScaleType.

    Direct port of `interval_stats.get_significant_intervals` — computes
    a binomial p-value for each bin against the empirical count of the
    null bin probabilities (averaged over the chosen `mode` bootstrap).
    """
    base = build_int_prob_lognorm(st=st, mode="", region=region)
    perturbed = build_int_prob_lognorm(st=st, mode=mode, region=region)

    count = base[i1, i2, :, 0]               # (nrep, n_bins)
    Narr = base[i1, i2, :, 1]
    count_t2 = perturbed[i1, i2, :, 0]
    Narr_t2 = perturbed[i1, i2, :, 1]

    with np.errstate(invalid="ignore", divide="ignore"):
        prob_t2 = np.mean(count_t2 / Narr_t2, axis=0)

    # `count` and `Narr` are stored as float32 in the figdata cache; scipy's
    # binom.cdf takes an overflow-prone Boost path on float inputs when N is
    # in the thousands.  Cast to int64 / float64 to force the integer path.
    nrep_base = count.shape[0]
    count_i = count.astype(np.int64)
    Narr_i = Narr.astype(np.int64)
    prob_t2_f = prob_t2.astype(np.float64)
    prob_less = np.array(
        [binom.cdf(count_i[i], Narr_i[i], prob_t2_f) for i in range(nrep_base)]
    )
    prob_obs = np.min([prob_less, 1 - prob_less], axis=0)
    is_less = prob_less.mean(axis=0) < 0.5
    return false_discovery_control(mstats.gmean(prob_obs, axis=0)), is_less


def get_significant_intervals_st(
    i1: int = 1, i2: int = 3, mode: str = "resample",   # NSAMP_GRID[3] == 20
    region: Optional[str] = None,
) -> np.ndarray:
    """Return `(prob, is_less)` per ScaleType, stacked along axis 0.

    Output shape: `(n_scale_types, 2, n_bins)`.  Reads the figdata caches
    built by `build_int_prob_lognorm` — no compute beyond the small
    binomial CDF / FDR step.
    """
    rows = [
        np.stack(_significance_one_st(st, region, i1, i2, mode))
        for st in SCALE_TYPES
    ]
    return np.stack(rows)


# --- Registry hook ----------------------------------------------------------

def build_global(redo: bool = False) -> None:
    """`figdata` builder hook: build only the 9 global (no-region) arrays."""
    build_int_prob_lognorm_all(regions=False, redo=redo)



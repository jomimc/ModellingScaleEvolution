"""figdata builders with no remaining consumers.  ARCHIVED — not live code.

MIGRATION (figs/figdata restructure, 2026-07-15):
    Each of these was registered in `figdata.BUILDERS` and ran on every
    `pipeline.py figdata` invocation, but nothing read the caches they wrote.
    Moved out (rather than deleted) because this project is not a git
    repository — there is no other copy.

    From `figdata/build_empirical.py`:
        build_step_pool            zero consumers, already dead before the
                                   restructure; its cache was read by no one
        build_step_stats           only consumer was figs/paper_figs.py (archived)
        build_null_step            only consumer was figs/paper_figs.py (archived)
        build_step_kde             only consumer was figs/paper_figs.py (archived)
        build_corpus_scale_degrees only consumer was si_figs.make_si_corpus_scale_degrees,
                                   which the paper does not cite (see
                                   old_modules/si_figs_uncited.py)
        _step_pool, _estimate_stat_limit, _find_data_file,
        N_INTS_GRID, SCALE_RANGE_GRID, KDE_GRID
                                   private helpers/constants used only by the above.
                                   NB `_gini` and `_fit_exp_coef` were NOT moved —
                                   build_gini and build_melodic_coef still use them.

    From `figdata/build_intprob.py`:
        build_regions              registered as the opt-in
                                   "int_prob_lognorm_region" builder; its only
                                   consumer was si_figs.make_si_interval_sig_region,
                                   which the paper does not cite.  Resurrecting
                                   that figure needs this builder back.
                                   The region *plumbing* it drove (`_significance_one_st`,
                                   the `region=` parameters) is still LIVE — the
                                   cited fig2 panel D calls
                                   `get_significant_intervals_st`.

    To restore one: paste it back into its original module and re-add its entry
    to `BUILDERS` in `figdata/__init__.py`.

    NOT IMPORTED BY ANYTHING.  Reference imports, mirroring the source modules:
        from cache import load_or_compute
        from config import PATH_DATA
        from scales import load_all_scales
        from log import info, stage
        import numpy as np, pandas as pd
        from scipy.stats import gaussian_kde
        # build_regions additionally: from figdata.build_intprob import build_int_prob_lognorm_all
"""


# --- from build_empirical.py -------------------------------------------

# Grids for build_step_stats / build_null_step (both below).
N_INTS_GRID: np.ndarray = np.arange(1, 10)                 # 1..9 step intervals
SCALE_RANGE_GRID: Tuple[int, ...] = (1200, 1700, 2400)


KDE_GRID = np.arange(0, 1201)                              # cents


def _step_pool(df: pd.DataFrame, st: str) -> np.ndarray:
    """All step intervals (cents) pooled across scales of one ScaleType."""
    sub = df.loc[(df["ScaleType"] == st) & (df["n_notes"] > 1), "Ints"]
    if len(sub) == 0:
        return np.zeros(0)
    return np.concatenate([np.asarray(x, dtype=float) for x in sub])


def _estimate_stat_limit(
    step: np.ndarray, n: int, n_rep: int, fn, scale_range: int,
    rng: np.random.Generator,
) -> float:
    """Port of `IC.estimate_stat_limit`: bootstrap from `step`, keep
    only draws whose sum is ≤ scale_range, then return the mean of
    `fn` over the kept draws."""
    if len(step) == 0 or n < 1:
        return float("nan")
    ints = rng.choice(step, replace=True, size=n * n_rep).reshape(n_rep, n)
    fn_res = fn(ints, axis=1)
    keep = ints.sum(axis=1) <= scale_range
    if not keep.any():
        return float("nan")
    return float(np.mean(fn_res[keep]))


def build_step_pool(redo: bool = False) -> Dict[str, np.ndarray]:
    def _compute():
        df = load_all_scales()
        return {st: _step_pool(df, st) for st in SCALE_TYPES}

    return load_or_compute(
        "figdata", "empirical_step_pool",
        _compute, redo=redo, ext="pkl",
    )


def build_step_stats(redo: bool = False) -> dict:
    """Empirical mean min/max step per (n_ints, ScaleType)."""
    def _compute():
        df = load_all_scales()
        mean_min = np.full((len(N_INTS_GRID), len(SCALE_TYPES)), np.nan)
        mean_max = np.full((len(N_INTS_GRID), len(SCALE_TYPES)), np.nan)
        count = np.zeros((len(N_INTS_GRID), len(SCALE_TYPES)), dtype=int)
        for j, st in enumerate(SCALE_TYPES):
            for i, n in enumerate(N_INTS_GRID):
                ints_list = df.loc[
                    (df["ScaleType"] == st) & (df["n_ints"] == n), "Ints"
                ]
                count[i, j] = len(ints_list)
                if count[i, j] == 0:
                    continue
                mean_min[i, j] = float(np.mean([np.min(x) for x in ints_list]))
                mean_max[i, j] = float(np.mean([np.max(x) for x in ints_list]))
        return {
            "n_ints": N_INTS_GRID,
            "scale_types": np.array(SCALE_TYPES),
            "mean_min_step": mean_min,
            "mean_max_step": mean_max,
            "count": count,
        }

    return load_or_compute(
        "figdata", "empirical_step_stats",
        _compute, redo=redo, ext="pkl",
    )


def build_null_step(
    redo: bool = False,
    n_rep: int = 10000,
    seed: int = 0,
) -> dict:
    """Bootstrap null model min/max step per (n_ints, ScaleType, scale_range)."""
    def _compute():
        rng = np.random.default_rng(seed)
        step_pool = build_step_pool()
        shape = (len(N_INTS_GRID), len(SCALE_TYPES), len(SCALE_RANGE_GRID))
        null_min = np.full(shape, np.nan)
        null_max = np.full(shape, np.nan)
        for j, st in enumerate(SCALE_TYPES):
            step = step_pool[st]
            if step.size == 0:
                continue
            for i, n in enumerate(N_INTS_GRID):
                for k, sr in enumerate(SCALE_RANGE_GRID):
                    null_min[i, j, k] = _estimate_stat_limit(
                        step, n, n_rep, np.min, sr, rng,
                    )
                    null_max[i, j, k] = _estimate_stat_limit(
                        step, n, n_rep, np.max, sr, rng,
                    )
        return {
            "n_ints": N_INTS_GRID,
            "scale_types": np.array(SCALE_TYPES),
            "scale_ranges": np.array(SCALE_RANGE_GRID),
            "n_rep": n_rep,
            "seed": seed,
            "min_step": null_min,
            "max_step": null_max,
        }

    return load_or_compute(
        "figdata", "empirical_null_step",
        _compute, redo=redo, ext="pkl",
    )


def build_step_kde(redo: bool = False) -> dict:
    """Unweighted gaussian KDE of step intervals per ScaleType."""
    def _compute():
        step_pool = build_step_pool()
        out = {"x": KDE_GRID.astype(int)}
        for st in SCALE_TYPES:
            step = step_pool[st]
            if step.size < 2:
                out[st] = np.zeros_like(KDE_GRID, dtype=float)
                continue
            out[st] = gaussian_kde(step)(KDE_GRID)
        return out

    return load_or_compute(
        "figdata", "empirical_step_kde",
        _compute, redo=redo, ext="pkl",
    )


def _find_data_file(name: str) -> Path:
    """Resolve a Data/ file, falling back to the read-only MinimalFigs copy.

    Mirrors `build_melodic_coef`'s fallback: some source files haven't been
    migrated from the legacy `MinimalFigs/Data/` into the shared `Data/`
    directory yet.
    """
    path = Path(PATH_DATA) / name
    if path.exists():
        return path
    legacy = Path(__file__).resolve().parents[2] / "MinimalFigs" / "Data" / name
    if legacy.exists():
        return legacy
    raise FileNotFoundError(
        f"{name} not found at {path} or {legacy}.  Drop the file into "
        f"Data/ or symlink the MinimalFigs copy."
    )


def build_corpus_scale_degrees(redo: bool = False) -> dict:
    """Scale-degree-count histogram for each of the 62 melodic corpora.

    Source: `folk_corpora_scale_degree_counts.npy` (62 corpora x 12
    scale-degree-count bins) + `folk_corpora_groups.npy` (62 region labels,
    one per corpus).  Port of legacy `melody_corpus_scale_degree`'s data
    load (`ModellingScaleEvolution/Src/si_figs.py`), pure passthrough — no
    recomputation, just cached alongside the other figdata builders.
    """
    def _compute():
        counts = np.load(_find_data_file("folk_corpora_scale_degree_counts.npy"))
        groups = np.load(_find_data_file("folk_corpora_groups.npy"), allow_pickle=True)
        return {
            "counts": counts.astype(np.int16),
            "groups": groups.astype(str),
        }

    return load_or_compute(
        "figdata", "empirical_corpus_scale_degrees",
        _compute, redo=redo, ext="pkl",
    )


# --- from build_intprob.py ---------------------------------------------

def build_regions(redo: bool = False) -> None:
    """`figdata` builder hook: opt-in per-region arrays (SI use only).

    Each (ScaleType, region) pair with >= 10 scales, x 3 modes.  Lighter
    per-array than the global build (`nrep=1`, single `nsamp`), but there
    are many (ScaleType, region) pairs, so run this explicitly rather than
    on every default `figdata` pass.  Feeds `figs.si_figs.make_si_interval_sig_region`.
    """
    build_int_prob_lognorm_all(regions=True, redo=redo)

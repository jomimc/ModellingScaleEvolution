"""Supplement figures that the paper no longer cites.  ARCHIVED — not live code.

MIGRATION (figs/figdata restructure, 2026-07-15):
    These were registered SI figures in ``src/figs/si_figs.py``.  Every
    ``\includegraphics`` in ``paper/main.tex`` / ``paper/supplement.tex`` was
    enumerated and none of them referenced these outputs, so per the plan
    (``docs/figs_restructure_plan_2026-07-15.md`` §2a: "only cited figures
    remain") they were moved out rather than deleted.

        function                          why it is here
        ────────                          ──────────────
        make_si_corpus_scale_degrees      not cited
        make_si_step_measurement          not cited
        make_si_interval_sig_region       not cited; needed the opt-in
                                          ``int_prob_lognorm_region`` cache
        make_si_melody_weighting          not cited (NS-A weighting robustness)
        make_si_sigma_produce             not cited.  NOTE: the supplement fills
                                          this slot with ``prod_var_csd.pdf``,
                                          which is produced outside ``src/``.
                                          Project memory also records the
                                          sigma-produce literature values as
                                          "for later" and an explicit decision to
                                          exclude McClaskey & Mauch — so if this
                                          figure ever comes back, re-read that
                                          history first.
        make_jsd_curves_degrees           not cited (the steps/intervals
                                          variants are; they stayed in si_figs)
        _octave_fifths_mean_comparison    dead: zero callers, already unreachable
        _WEIGHTING_SCHEMES                only used by make_si_melody_weighting

    To resurrect one: move it back into ``src/figs/si_figs.py``, re-add its
    entry to ``FIGURES``/``SI_FIGS`` in ``src/figs/__init__.py``, and check the
    imports below against that module's current header.

    NOT IMPORTED BY ANYTHING.  The imports below are listed for reference only;
    this file is not expected to run as-is.
"""
# Reference imports (these mirror si_figs.py at the time of archiving):
#   from pathlib import Path
#   import matplotlib.pyplot as plt, numpy as np, pandas as pd, seaborn as sns
#   from config import PATH_CACHE, PATH_PROJECT
#   from figs._common import COL_ST, REGION_FULL, finish, light_shade, interval_df
#   from scales import load_all_scales
#   from weights import regional_weights


def _octave_fifths_mean_comparison(
    m_only_source: str = "canonical",
    cost: str = "H_GFO",
    models: tuple = ("H_IS", "MH_simplex"),
) -> None:
    """Mean-level comparison of each H/I cost against Octave-Fifth (H_GFO).

    The companion `_octave_fifths_significance_test` runs a per-scale paired
    Wilcoxon test, so its sample size is the (few hundred, non-independent)
    scale count -- which mostly measures how much data we pooled rather than
    whether the models truly differ.  This function instead compares the
    *region-weighted mean* log-probability gain -- the very quantity the paper
    headlines -- for Octave-Fifth versus each alternative cost, per scale type.
    The question it answers is whether Octave-Fifth is *meaningfully* worse,
    not whether a difference is statistically detectable.  No resampling, no
    p-values: it prints each cost's mean gain, the difference from Octave-Fifth
    (Delta = alternative - Octave-Fifth), and the equivalent ratio e^Delta (the
    "x-better-than-chance" factor), so a small Delta = "not meaningfully worse".

    We run it for the composite models `models` (default Harmony `H_IS` and
    Full `MH_simplex`), NOT `H_only`: the paper's claim is that octaves+fifths
    carry the signal *in the models that matter*.  The `H_only` (cost-alone)
    grouping is the one case where the interference costs' semitone aversion
    flatters them, so it is the wrong test of the octave/fifth claim.
    """
    from figdata.build_si_delta import per_scale_delta_logp
    from scales import load_all_scales
    from weights import regional_weights

    df = load_all_scales()
    # Alternatives compared against the Octave-Fifth reference.
    other_costs = ("H_GP", "H_HP", "I_HK", "I_SE", "I_BE")
    paper_cost_names = {
        "H_GP": "Gill-Purves", "H_GFO": "Octave-Fifth",
        "H_HP": "Milne-Harrison-Pearce", "I_HK": "Hutchinson-Knopoff",
        "I_SE": "Sethares", "I_BE": "Berezovsky",
    }
    paper_model_names = {"H_IS": "Harmony", "MH_simplex": "Full"}

    def _wmean(v: np.ndarray, w: np.ndarray) -> float:
        """Region-weighted mean over in-scope, finite scales (matches the
        headline estimand: regional_weights already caps each region and zeroes
        out-of-scope scales)."""
        m = np.isfinite(v) & np.isfinite(w) & (w > 0)
        return float(np.sum(w[m] * v[m]) / np.sum(w[m])) if m.any() else float("nan")

    for model in models:
        print(f"\n=== Octave-Fifths (H_GFO) mean-level comparison "
              f"[{paper_model_names.get(model, model)} model] ===")
        print("(region-weighted mean delta log P; per scale type)")
        for st in ("Vocal", "Instrumental", "Theory"):
            w = regional_weights(df, st, nmax=20)
            m_gfo = _wmean(
                per_scale_delta_logp(model, st, cost=cost,
                                     m_only_source=m_only_source, nmax=20), w)
            print(f"\n[{st}]  Octave-Fifth mean = {m_gfo:8.3f}")
            print(f"  {'cost':<24s}{'mean':>9s}{'Δ vs O-F':>11s}{'ratio e^Δ':>12s}")
            for other in other_costs:
                m_other = _wmean(
                    per_scale_delta_logp(model, st, cost=other,
                                         m_only_source=m_only_source, nmax=20), w)
                delta = m_other - m_gfo   # >0 means the alternative beats Octave-Fifth
                print(f"  {paper_cost_names[other]:<24s}{m_other:>9.3f}"
                      f"{delta:>11.3f}{np.exp(delta):>12.3g}")


def make_si_corpus_scale_degrees(out_path: Path | None = None, redo: bool = False) -> Path:
    """SI (S24): scale-degree-count histogram, one panel per melodic corpus.

    Ports `melody_corpus_scale_degree` (legacy
    `ModellingScaleEvolution/Src/si_figs.py`), reading from
    `figdata.build_empirical.build_corpus_scale_degrees` instead of loading
    the raw `.npy` files directly.
    """
    import seaborn as sns
    from figdata.build_empirical import build_corpus_scale_degrees

    data = build_corpus_scale_degrees(redo=redo)
    counts, groups = data["counts"], data["groups"]
    n_corpus, n_bins = counts.shape
    X = np.arange(1, n_bins + 1)
    col = sns.color_palette("husl", n_colors=n_bins)

    ncols = 7
    nrows = int(np.ceil(n_corpus / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 1.7 * nrows))
    axes = np.asarray(axes).reshape(-1)
    fig.subplots_adjust(hspace=1.1, wspace=0.6)

    for i in range(n_corpus):
        ax = axes[i]
        ax.bar(X, counts[i], color=col)
        ax.set_xlabel("# scale degrees", fontsize=7)
        ax.set_ylabel("Count", fontsize=7)
        ax.set_title(str(groups[i]), fontsize=7)
        ax.tick_params(labelsize=6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for i in range(n_corpus, nrows * ncols):
        axes[i].set_visible(False)

    if out_path is None:
        out_path = Path(PATH_CACHE) / "figs" / "si_corpus_scale_degrees.pdf"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_si_step_measurement(out_path: Path | None = None, redo: bool = False) -> Path:
    """SI (S7): step-size distribution by measurement type.

    Recordings (acoustic transcription) vs instrument tunings — the claim
    being illustrated is that recordings have larger, noisier steps than
    tunings.  Theory scales have no measurement method (excluded).
    Stripplot, coloured by ScaleType, split by Method.
    """
    import pandas as pd
    import seaborn as sns
    from figs._common import COL_ST
    from scales import load_all_scales

    df = load_all_scales()
    rows = []
    for ints, st, method in zip(df["Ints"], df["ScaleType"], df["Method"]):
        if method not in ("Recording", "Instrument"):
            continue
        for x in ints:
            rows.append((x / 100.0, st, method))
    dfi = pd.DataFrame(rows, columns=["Int", "ScaleType", "Method"])

    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.stripplot(x="Method", y="Int", hue="ScaleType", data=dfi,
                 order=("Recording", "Instrument"), dodge=True, jitter=0.25,
                 size=2.5, alpha=0.5, ax=ax, palette=COL_ST)
    ax.set_ylim(0, 6)
    ax.set_xlabel("")
    ax.set_ylabel(r"Step Interval, $I_S$ (semitones)")
    ax.legend(title="", frameon=False, fontsize=8, loc="upper right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    if out_path is None:
        out_path = Path(PATH_CACHE) / "figs" / "si_step_measurement.pdf"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_si_interval_sig_region(
    out_path: Path | None = None, redo: bool = False, min_reg: int = 10,
) -> Path:
    """SI (S14): interval enrichment/depletion vs the lognormal null, by region.

    One panel per ScaleType; every region with >= ``min_reg`` scales gets
    its own bootstrap curve, averaged into "fraction frequent" (left axis)
    and "fraction significant" (right axis, FDR-corrected p<0.05).

    Needs the opt-in per-region `figdata.build_intprob` cache — see the
    module note above.  ``redo`` is forwarded nowhere (the underlying
    per-region cache uses its own ``redo`` via the builder CLI, not this
    figure call); accepted for registry uniformity.
    """
    from figdata.build_intprob import BINS_EDGES, SCALE_TYPES as _IP_ST, _significance_one_st
    from scales import load_all_scales

    i1, i2, mode = 1, 3, "resample"   # AllInts aggregation; NSAMP_GRID[3]==20; resample null
    X = (BINS_EDGES[:-1] + BINS_EDGES[1:]) / 2.0 / 100.0   # bin centers, cents -> semitones

    df = load_all_scales()

    fig, axes = plt.subplots(len(_IP_ST), 1, figsize=(14, 8))
    fig.subplots_adjust(hspace=0.5)
    axes2 = [ax.twinx() for ax in axes]

    for i, st in enumerate(_IP_ST):
        region_counts = df.loc[df["ScaleType"] == st, "Region"].value_counts()
        regions = [r for r, n in region_counts.items() if n >= min_reg]

        y1_rows, y2_rows = [], []
        for reg in regions:
            prob, is_less = _significance_one_st(st, reg, i1, i2, mode)
            y1_rows.append(1.0 - is_less.astype(float))
            y2_rows.append((prob < 0.05).astype(float))

        Y1 = np.mean(y1_rows, axis=0) if y1_rows else np.full(X.shape, np.nan)
        Y2 = np.mean(y2_rows, axis=0) if y2_rows else np.full(X.shape, np.nan)

        idx = (X < 12.0) if st == "Theory" else np.arange(X.size, dtype=int)
        axes[i].plot(X[idx], Y1[idx], "-o", color="C0", fillstyle="none", ms=4,
                    label="Fraction frequent")
        axes2[i].plot(X[idx], Y2[idx], "-o", color="C1", fillstyle="none", ms=4,
                     label="Fraction significant")
        axes[i].set_title(
            f"{st}  (n={len(regions)} regions, >= {min_reg} scales each)",
            loc="left", fontsize=10,
        )
        axes[i].set_ylabel("Fraction frequent")
        axes2[i].set_ylabel("Fraction significant", rotation=270, labelpad=14)
        axes[i].legend(frameon=False, bbox_to_anchor=(0.4, 1.25), fontsize=8)
        axes2[i].legend(frameon=False, bbox_to_anchor=(0.75, 1.25), fontsize=8)

        ylim = axes[i].get_ylim()
        for x in range(1, 18):
            axes[i].plot([x, x], ylim, ":k", alpha=0.3, lw=0.7)
        axes[i].set_ylim(ylim)
        axes[i].set_xlim(0, 17.5)
        axes[i].spines["top"].set_visible(False)

    axes[-1].set_xlabel("Scale Degree (semitones)")

    if out_path is None:
        out_path = Path(PATH_CACHE) / "figs" / "si_interval_sig_region.pdf"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


_WEIGHTING_SCHEMES = (
    ("scale",        "equal (per scale)"),
    ("region",       "region cap only"),
    ("region_scale", "region + scale-size (canonical)"),
)


def make_si_melody_weighting(
    out_path: Path | None = None, redo: bool = False,
    subset: str = "Vocal", B: int = 1000, seed: int = 0,
) -> Path:
    """SI (NS-A): fitted (σ, L, I0) under three interval-weighting schemes.

    Three panels (one per parameter); x = weighting scheme, y = point
    estimate with a 95% cluster-bootstrap CI.  `redo` is accepted for
    registry uniformity but ignored — `bootstrap_l1` has no cache, so every
    call recomputes.
    """
    from melody_inference import PARAM_NAMES, bootstrap_l1
    from scales import load_all_scales

    df = load_all_scales()
    results = {}
    for strategy, _label in _WEIGHTING_SCHEMES:
        results[strategy] = bootstrap_l1(df, subset=subset, strategy=strategy, B=B, seed=seed)

    fig, axes = plt.subplots(1, len(PARAM_NAMES), figsize=(4.2 * len(PARAM_NAMES), 4))
    x = np.arange(len(_WEIGHTING_SCHEMES))
    for ax, name in zip(axes, PARAM_NAMES):
        pts = np.array([results[s]["point_estimate"][name] for s, _ in _WEIGHTING_SCHEMES])
        lo = np.array([results[s]["ci_lower"][name] for s, _ in _WEIGHTING_SCHEMES])
        hi = np.array([results[s]["ci_upper"][name] for s, _ in _WEIGHTING_SCHEMES])
        yerr = np.vstack([pts - lo, hi - pts])
        ax.errorbar(x, pts, yerr=yerr, fmt="o", ms=7, color="#e8843c", capsize=4,
                   ecolor="0.3", elinewidth=1.2)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in _WEIGHTING_SCHEMES], fontsize=8,
                          rotation=20, ha="right")
        ax.set_ylabel(_BASIN_XLABEL.get(name, name))
        ax.set_title(name, fontsize=10)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    if out_path is None:
        out_path = Path(PATH_CACHE) / "figs" / "si_melody_weighting.pdf"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_si_sigma_produce(out_path: Path | None = None, redo: bool = False) -> Path:
    """SI (S5, PARTIAL): σ_produce — singing interval-size support points.

    Dot plot of the already-synthesised per-study σ values
    (`new_fig4._SINGING`), split skilled (professional) / poor (pitch-poor),
    with the summary band.  Does NOT rebuild the legacy histogram+GMM panel
    — the raw Choral Singing Dataset annotations aren't in this repo (see
    module note above); hand back if that panel is specifically wanted.
    """
    from figs.new_fig4 import _COL_POP, _SINGING

    fig, ax = plt.subplots(figsize=(7, 3.2))
    y = {"skilled": 1.0, "poor": 0.0}
    for pop, spec in _SINGING.items():
        color = _COL_POP[pop]
        lo, hi = spec["band"]
        ax.plot([lo, hi], [y[pop], y[pop]], "-", color=color, lw=6, alpha=0.25,
               solid_capstyle="round")
        pts = spec["points"]
        if pts:
            ax.plot(pts, [y[pop]] * len(pts), "o", color=color, ms=8,
                   mfc="white", mew=1.8, zorder=3)
        else:
            ax.text(hi + 5, y[pop], "(range only — no per-study points)",
                   color=color, fontsize=8, va="center")
        ax.text(lo - 5, y[pop], spec["label"], color=color, fontsize=9,
               ha="right", va="center", fontweight="bold")

    ax.set_yticks([])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel(r"$\sigma_{produce}$ (cents)")
    ax.spines["left"].set_visible(False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(
        "Singing interval-size σ: per-study support (histogram+GMM panel "
        "needs the raw Choral Singing Dataset — not in this repo)",
        fontsize=9, loc="left",
    )

    if out_path is None:
        out_path = Path(PATH_CACHE) / "figs" / "si_sigma_produce.pdf"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_jsd_curves_degrees(save: bool = False, **kw):
    return make_jsd_fit_curves("degrees", save=save, **kw)

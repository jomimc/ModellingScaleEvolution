"""Paper-figure modules — restructured.

Registry of all paper figures organized by module:
- fig2.py: Paper Fig 2 (corpus structure: map + step/interval/range panels)
- fig3.py: Paper Fig 3 (Melody model fit and parameter support)
- fig4.py: Paper Fig 4 (LLR model comparison results)
- si_figs.py: All supplement figures cited in paper
- si_tables.py: All supplement tables cited in paper

Figure entries are driven by `pipeline.py figs --main` (main papers figures),
`pipeline.py figs --si` (supplement figures), and `pipeline.py figs --tables`
(supplement tables). To add a new figure, add a make_* function to the
appropriate module and register it in FIGURES, SI_FIGS, or TABLES below.
"""
from __future__ import annotations

from typing import Callable, Dict, Tuple

# Import from restructured modules.
from . import fig2, fig3, fig4, si_figs, si_tables  # noqa: F401



# =============================================================================
# Main-paper figures: Fig 1 (hand-drawn), Fig 2-4 (code-generated)
# =============================================================================

MAIN_FIGS: Tuple[str, ...] = ("fig2", "fig3", "fig4")

FIGURES: Dict[str, Callable] = {
    # Paper Fig 2 — corpus structure (world map + step/interval/range panels).
    "fig2": fig2.make_fig2,
    "fig2_map": fig2.make_fig2_map,  # panel A: world map standalone
    "fig2_steps": fig2.make_fig2_steps,  # panel C: step-size boxen
    "fig2_intervals": fig2.make_fig2_intervals,  # panel D: interval histograms
    "fig2_range": fig2.make_fig2_range,  # panel E: scale-range boxen
    # Paper Fig 3 — Melody model fit and parameter support (A-D panels).
    "fig3": fig3.make_fig3,
    "fig3_hero": fig3.make_fig3_hero,  # panel A: empirical + fit
    "fig3_sigma": fig3.make_fig3_sigma,  # panel D: transmission chain
    "fig3_length": fig3.make_fig3_length,  # panel C: melodic-horizon length
    "fig3_i0": fig3.make_fig3_i0,  # panel B: I₀ reconciliation
    # Paper Fig 4 — LLR results (simplex + heatmaps + helpers).
    "fig4": fig4.make_fig4,
    "fig4_simplex": fig4.make_fig4_simplex,  # top band: simplex schematic
    "fig4_llr": fig4.make_fig4_llr,  # middle band: LLR heatmaps
    "fig4_helpers": fig4.make_fig4_helpers,  # bottom band: distribution overlays

    # --- SI figures.  Keys match the .pdf names cited in supplement.tex. ---
    # Data descriptives
    "si_harmonic_counts": si_figs.make_si_harmonic_counts,
    "si_canonical_steps": si_figs.make_si_canonical_steps,
    "si_step_by_n": si_figs.make_si_step_by_n,
    "si_step_inst_method": si_figs.make_si_step_inst_method,
    "si_scale_size_region": si_figs.make_si_scale_size_region,
    "si_scale_size_type": si_figs.make_si_scale_size_type,
    "si_gini": si_figs.make_si_gini,
    # Model results
    "si_melody_basin": si_figs.make_melody_basin,
    "si_harmony_overtone_comparison": si_figs.make_harmony_overtone_comparison,
    "si_hi_scoring_examples": si_figs.make_si_hi_scoring_examples,
    "si_model_grid": si_figs.make_si_model_grid,
    "si_delta_region": si_figs.make_si_delta_region,
    "si_delta_vs_nints": si_figs.make_si_delta_vs_nints,
    # Parameter robustness
    "si_param_sens_hp": si_figs.make_si_param_sens_hp,
    "si_param_sens_w": si_figs.make_si_param_sens_w,
    # Perception
    "si_sigma_perceive": si_figs.make_si_sigma_perceive,
    # Best-fit distribution overlays (JSD)
    "jsd_fit_curves_steps": si_figs.make_jsd_curves_steps,
    "jsd_fit_curves_intervals": si_figs.make_jsd_curves_intervals,
}


# =============================================================================
# SI figures (all 17 cited in supplement.tex per §2a)
# =============================================================================

SI_FIGS: Tuple[str, ...] = (
    # Data descriptives
    "si_harmonic_counts",  # harmonic-interval counts (S4)
    "si_canonical_steps",  # canonical step-size alternatives (S2)
    # Model results
    "si_melody_basin",  # Melody-fit objective basin (S5 part)
    "si_harmony_overtone_comparison",  # overtone-beyond-octave-fifth (S11)
    "si_hi_scoring_examples",  # H/I fitness scoring examples (S10)
    "si_model_grid",  # H/I fitness δlogP grid (S9-10)
    # Regional/type breakdowns
    "si_delta_region",  # scale-interval δlogP by region (S14)
    "si_delta_vs_nints",  # scale-interval δlogP vs n_ints (S15)
    "si_scale_size_region",  # scale-count by region (S22)
    "si_scale_size_type",  # scale-count by type (S23)
    "si_step_by_n",  # step-size distribution vs n_ints (S8)
    "si_step_inst_method",  # instrumental step-size by method (S3)
    # Parameter robustness
    "si_gini",  # Gini coefficient (S29)
    "si_param_sens_hp",  # Harrison-Pearce parameter sensitivity (S16)
    "si_param_sens_w",  # fitness-weight parameter sensitivity (S28)
    # Perception/production
    "si_sigma_perceive",  # σ_perceive estimates (S6)
    # Distribution overlays from JSD analysis
    "jsd_fit_curves_steps",  # best-fit step-size curves
    "jsd_fit_curves_intervals",  # best-fit scale-interval curves
)


# =============================================================================
# SI tables (all 4 cited in supplement.tex per §2a)
# =============================================================================

TABLES: Dict[str, Callable] = {
    "table_s1_best_params": si_tables.make_table_s1_best_params,
    "table_legacy_baseline": si_tables.make_table_legacy_baseline,
    "table_scale_counts": si_tables.make_table_scale_counts,
    "table_random_fitness": si_tables.make_table_random_fitness,
}

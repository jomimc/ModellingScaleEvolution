#!/usr/bin/env bash
# =============================================================================
# run_pipeline.sh — reproduce the whole analysis, start to finish.
# =============================================================================
#
# WHAT THIS DOES
#   Runs every stage of the "Evolution of Musical Scales" analysis in order,
#   turning the raw scale data in ./Data into the figures and tables in the
#   paper.  Each stage is a subcommand of the single Python program
#   ./src/pipeline.py; this script just calls them one after another with the
#   right options.  You can also run any single stage by hand — see below.
#
# HOW TO RUN
#   From the repository root:
#       bash run_pipeline.sh
#   Results are written under ./Cache (created automatically).
#
# CACHING (important for a first read)
#   Every stage saves its results to disk and, on a second run, reuses them
#   instead of recomputing.  So re-running this script is cheap: it only fills
#   in whatever is missing.  To force a stage to recompute from scratch, add
#   --redo to that stage (e.g. `python pipeline.py normalize --redo`).  --redo
#   only affects the stage you pass it to; it does not re-run earlier stages.
#
#   Some stages are very expensive (the normalisation and population stages
#   were originally run for weeks on a laptop).  If you have the
#   shared cache checkpoints, those stages become no-ops — do NOT pass --redo
#   to them unless you intend to spend that compute again.
#
# RUNNING A SINGLE STAGE
#   Every line below is a self-contained command.  To re-run just one stage
#   (say, after editing a figure), copy that line, e.g.:
#       cd src && python pipeline.py figs --main
#
# =============================================================================

set -euo pipefail

# All pipeline stages live inside src/.  We move there first; the code finds
# ./Data and ./Cache on its own (relative to the repository root, not to the
# current directory), so this works no matter where you launch the script.
cd "$(dirname "$0")/src"


# -----------------------------------------------------------------------------
# Configuration: which harmonicity/interference models and hypotheses to run.
# -----------------------------------------------------------------------------

# The six harmonicity/interference models compared in the paper.  Each one scores
# a single interval; averaged over a scale and weighted by the selection strength
# beta, it becomes the harmonicity/interference component of a model's fitness.
# (These are that component, NOT the fitness itself.)  Edit this list, or pass
# --fitness on a single stage, to run a subset.
COSTS="H_GP,H_GFO,H_HP,I_HK,I_SE,I_BE"

# Hypotheses whose normalisation uses a harmonicity/interference model.
# (M_only is handled separately below because it uses no such model.)
# MH_simplex is included here because it feeds the step-density stage.
HYPS_COST_BASED="MH_default,MH_octave,\
H_only_Vocal,H_only_Instrumental,H_only_Theory,\
H_IS_Vocal,H_IS_Instrumental,H_IS_Theory,\
MH_simplex_Vocal,MH_simplex_Instrumental,MH_simplex_Theory"

# The Melody-only hypothesis: no harmonicity/interference model, pure melodic model.
HYPS_M_ONLY="M_only_Vocal,M_only_Instrumental,M_only_Theory"

# The four "integrand kinds" used by the step-density stage (not the same
# thing as the hypothesis names above; M_only again uses no H/I model).
STEP_DENSITY_HYPS="H_only,H_IS,MH_simplex,M_only"


# -----------------------------------------------------------------------------
# Stage 1 — prepare: load the raw scale datasets and cache them in one place.
# Everything downstream reads these cached scales, so this must run first.
# -----------------------------------------------------------------------------
echo "===== prepare ====="
python pipeline.py prepare

# The two stages below are only needed if you change the empirical melody data
# or want to re-derive the melodic model.  The current fit is already recorded
# in models.yaml (under `melody.canonical`), so they are commented out.
#
# # melody-explore: look at the empirical note-to-note step-size distributions.
# echo "===== melody-explore ====="
# python pipeline.py melody-explore
#
# # melody-fit: refit the melodic model and print its parameters (sigma, L, I0).
# #             Paste the printed numbers into models.yaml before continuing.
# echo "===== melody-fit ====="
# python pipeline.py melody-fit


# -----------------------------------------------------------------------------
# Stage 2 — precompute: for each harmonicity/interference model, tabulate its
# per-scale score so the later stages don't have to recompute it millions of
# times.
# -----------------------------------------------------------------------------
echo "===== precompute ====="
python pipeline.py precompute --fitness "$COSTS"


# -----------------------------------------------------------------------------
# Stage 3 — normalize: the heavy step.  Computes the normalising constant
# (log Z') that turns a model's likelihood, exp(beta * fitness), into a proper
# probability over scales, for every combination of harmonicity/interference
# model, hypothesis, and scale size.  (Here "fitness" is the per-scale score and
# beta is its selection strength; see NAMES.md.)  This is the expensive
# computation the cluster was used for.
# By default it uses the fast C++ backend (built automatically if missing);
# add `--backend python` for a slower pure-Python sanity check.
# -----------------------------------------------------------------------------
echo "===== normalize (with an H/I model: MH / H_only / H_IS / MH_simplex) ====="
python pipeline.py normalize --fitness "$COSTS" --hypothesis "$HYPS_COST_BASED"

echo "===== normalize (M_only) ====="
# M_only uses no harmonicity/interference model, so it takes no --fitness argument.
python pipeline.py normalize --hypothesis "$HYPS_M_ONLY"


# -----------------------------------------------------------------------------
# Stage 4 — compare: the three headline model comparisons.  Each measures how
# much more probable the real scales are under one model than another
# (the "log-probability gain over chance" reported in the paper).
# -----------------------------------------------------------------------------
echo "===== compare ====="
python pipeline.py compare --comparison m_vs_mh
python pipeline.py compare --comparison m_vs_h
python pipeline.py compare --comparison m_vs_his


# -----------------------------------------------------------------------------
# Stage 5 — summary: for each model, pick the best-fitting parameters and
# write them to Cache/summary/best_params.yaml.  The next stage reads that
# file to know which parameter row to use for each model.
# -----------------------------------------------------------------------------
echo "===== summary (best-fit params + summary table) ====="
python pipeline.py summary --write-best-params


# -----------------------------------------------------------------------------
# Stage 6 — step-density: the same models, but scored on the size of the steps
# between adjacent scale notes rather than the whole scale.  Uses the best-fit
# parameters from stage 5.  Cells with no best-fit entry are skipped with a
# warning (they arise when the matching normalisation was not computed).
# -----------------------------------------------------------------------------
echo "===== step-density ====="
python pipeline.py step-density \
    --fitness "$COSTS" \
    --hypothesis "$STEP_DENSITY_HYPS"


# -----------------------------------------------------------------------------
# Stage 7 — populations: simulate populations of scales evolving under each
# model, used by Figures 3 and 4.  Like normalize, this is expensive and is a
# no-op if you already have the shared cache — do not pass --redo.
# -----------------------------------------------------------------------------
echo "===== populations (for fig3 / fig4) ====="
python pipeline.py populations
# genpop-jsd-fit (below) fits each model's selection strength by matching the
# simulated and real step-size distributions.  It is NOT needed for the default
# figures — none of them read its output — so it stays commented out.  Enable it
# only if you switch a figure to use the JSD-fitted selection strength.
# python pipeline.py genpop-jsd-fit


# -----------------------------------------------------------------------------
# Stage 8 — nulls: build the "random-fitness" reference distributions used to
# test whether a model's gain over chance is statistically significant.
# -----------------------------------------------------------------------------
echo "===== nulls (random-fitness parametric bootstrap) ====="
python pipeline.py nulls


# -----------------------------------------------------------------------------
# Stage 9 — figdata: distil the cached results above into the small summary
# tables each figure actually plots from.
# -----------------------------------------------------------------------------
echo "===== figdata ====="
python pipeline.py figdata


# -----------------------------------------------------------------------------
# Stage 10 — figs: render the final PDFs and the supplement's .tex tables.
# -----------------------------------------------------------------------------
echo "===== figs (main text) ====="
python pipeline.py figs --main

echo "===== figs (supplement) ====="
python pipeline.py figs --si

echo "===== tables (supplement) ====="
python pipeline.py figs --tables

echo "===== done ====="

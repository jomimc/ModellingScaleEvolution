#!/usr/bin/env bash
# Revision-minimum pipeline.
#
# Distinct from run_pipeline.sh, which documents the aspirational end-to-end
# pipeline.  This script runs only what is required for the paper-revision
# response:
#
#   * cost functions:   H_GFO, H_GP, H_HP  (no interference; no C_NI)
#   * hypotheses:
#       non-octave: MH_default, H_only_Vocal, H_only_Instrumental
#                   -> n_ints = 2..25 (legacy default)
#       octave:     MH_octave, H_only_Theory
#                   -> n_ints = 4..9  (empirical range for Theory scales:
#                                      4x3, 5x54, 6x22, 7x328, 8x20, 9x7)
#
# Stages:
#   0  prepare empirical scales       pipeline.py prepare
#   1  derived empirical statistics   pipeline.py figdata
#   2  precompute cost tables         pipeline.py precompute
#   3  normalize (logZ)               pipeline.py normalize (split octave / non-octave)
#   4  model comparison               pipeline.py model_comparison
#   5  genpop populations             pipeline.py genpop_jsd + genpop_save
#                                     (over the explicit $GENPOP_CELLS list)
#
# Notes:
#   * Stage 4 runs model_comparison twice: once with `--reference mh`
#     (Melody+Harmony baseline: MH_default for V/I, MH_octave for T)
#     and once with `--reference h_only` (Harmony-only: H_only_Vocal /
#     H_only_Instrumental / H_only_Theory).  Output files are keyed
#     `<cost>__<reference>.pkl` under `_cache/model_comparison/`.
#   * Z-source per (cost, hypothesis) is selected by the `default`
#     z-policy: cpp for I_BE and any H_only_* hypothesis, legacy for
#     everything else.  Override with `--z-policy always-new` (cpp
#     wherever available) or `always-old` (legacy wherever available)
#     by setting the Z_POLICY env var.
#   * Genpop (sampling under the Boltzmann distribution for fig3a/fig4b/S9-S13/
#     S18-S21) is stage 5.  Edit the $GENPOP_CELLS list below to pick which
#     (cost, params, hypothesis) cells to sample.
#   * Figure rendering (figs --main / --si) is intentionally omitted; figure
#     scripts are not yet ported (workstreams #3, #4).
#
# Usage:
#   bash run_revision.sh                # run every stage
#   bash run_revision.sh 0 2 3          # run only the listed stages
#   bash run_revision.sh --from 3       # run stages 3..5
#   bash run_revision.sh --to 2         # run stages 0..2
#   bash run_revision.sh 3 --redo       # bust the per-stage cache key
#   REDO=all bash run_revision.sh       # forward --redo all to every stage

set -euo pipefail
cd "$(dirname "$0")"

# Shared C++ normalize helper (defines cpp_normalize / cpp_normalize_build).
source ./cpp_normalize.sh

# ----- knobs --------------------------------------------------------------
COSTS="${COSTS:-H_GFO,H_GP,H_HP}"
HYP_NON_OCTAVE="${HYP_NON_OCTAVE:-MH_default,H_only_Vocal,H_only_Instrumental}"
HYP_OCTAVE="${HYP_OCTAVE:-MH_octave,H_only_Theory}"
NINTS_NON_OCTAVE="${NINTS_NON_OCTAVE:-2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25}"
NINTS_OCTAVE="${NINTS_OCTAVE:-4,5,6,7,8,9}"
JOBS="${JOBS:-4}"
REDO="${REDO:-}"
# Z source policy for stage 4 (default / always-new / always-old).
Z_POLICY="${Z_POLICY:-default}"

ALL_HYP="${HYP_NON_OCTAVE},${HYP_OCTAVE}"

# Stage 5 (genpop) cells: one "cost:params:hypothesis" per population
# file we want to generate.  Each entry runs `genpop_jsd` (sweep MH
# chains over the β grid, cache JSD vs. matching ScaleTypes) then
# `genpop_save` (auto-β: argmin from the JSD cache per matching ST).
# Edit this list to control which cells are sampled for the revision.
# Leave the array empty to skip stage 5.
GENPOP_CELLS=(
    # "H_HP:n_partials=3,rho=1:MH_default"
    # "H_HP:n_partials=3,rho=1:MH_octave"
)
NINTS_GENPOP="${NINTS_GENPOP:-7}"

# ----- arg parsing --------------------------------------------------------
RUN_STAGES=()
FROM_STAGE=""
TO_STAGE=""
REDO_FLAG=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --from) FROM_STAGE="$2"; shift 2 ;;
        --to)   TO_STAGE="$2";   shift 2 ;;
        --redo) REDO_FLAG=true;  shift ;;
        -h|--help) sed -n '2,40p' "$0"; exit 0 ;;
        [0-5]) RUN_STAGES+=("$1"); shift ;;
        *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done

if [[ ${#RUN_STAGES[@]} -eq 0 ]]; then
    RUN_STAGES=(0 1 2 3 4 5)
fi
if [[ -n "$FROM_STAGE" || -n "$TO_STAGE" ]]; then
    lo="${FROM_STAGE:-0}"
    hi="${TO_STAGE:-5}"
    filtered=()
    for s in "${RUN_STAGES[@]}"; do
        [[ "$s" -ge "$lo" && "$s" -le "$hi" ]] && filtered+=("$s")
    done
    RUN_STAGES=("${filtered[@]}")
fi

want_stage() {
    local target="$1"
    for s in "${RUN_STAGES[@]}"; do
        [[ "$s" == "$target" ]] && return 0
    done
    return 1
}

build_redo() {
    local key="$1"
    if [[ -n "$REDO" ]]; then
        REDO_ARGS=(--redo "$REDO")
    elif [[ "$REDO_FLAG" == true ]]; then
        REDO_ARGS=(--redo "$key")
    else
        REDO_ARGS=()
    fi
}

# ----- setup --------------------------------------------------------------
mkdir -p logs
TS="$(date +%Y%m%d_%H%M%S)"
LOG="logs/${TS}_run_revision.log"

banner() {
    echo
    echo "==================================================================="
    echo "$@   ($(date '+%Y-%m-%d %H:%M:%S'))"
    echo "==================================================================="
}

exec > >(tee -a "$LOG") 2>&1

echo "run_revision.sh start  stages=[${RUN_STAGES[*]}]"
echo "  costs:             ${COSTS}"
echo "  hyp (non-octave):  ${HYP_NON_OCTAVE}   n_ints=${NINTS_NON_OCTAVE}"
echo "  hyp (octave):      ${HYP_OCTAVE}   n_ints=${NINTS_OCTAVE}"
echo "  z-policy:          ${Z_POLICY}"
echo "  log:               ${LOG}"

# --------------------------------------------------------------------------
# Stage 0 -- prepare empirical scales
# --------------------------------------------------------------------------
if want_stage 0; then
    banner "Stage 0: prepare empirical scales"
    build_redo empirical
    python pipeline.py prepare "${REDO_ARGS[@]}"
fi

# --------------------------------------------------------------------------
# Stage 1 -- derived empirical statistics (figure data)
# --------------------------------------------------------------------------
# Cost-/hypothesis-agnostic; produces step KDEs, interval arrays, region
# bootstraps, Gini, etc., feeding the empirical side of every main and SI
# figure.  See run_pipeline.sh for the full list of builders.
if want_stage 1; then
    banner "Stage 1: derived empirical statistics"
    build_redo figdata
    python pipeline.py figdata "${REDO_ARGS[@]}"
fi

# --------------------------------------------------------------------------
# Stage 2 -- precompute cost tables
# --------------------------------------------------------------------------
# Builds the (cost x hypothesis) interval-tables consumed by every later
# stage.  Cheap relative to normalization; we precompute the full
# 3 x 5 product in one invocation.
if want_stage 2; then
    banner "Stage 2: precompute cost tables  (${COSTS} x ${ALL_HYP})"
    build_redo precompute
    python pipeline.py precompute \
        --cost "$COSTS" \
        --hypothesis "$ALL_HYP" \
        --jobs "$JOBS" \
        "${REDO_ARGS[@]}"
fi

# --------------------------------------------------------------------------
# Stage 3 -- normalization (log Z') -- THE expensive stage
# --------------------------------------------------------------------------
# Uses the C++ normalizer (cpp/build/zprime) via the cpp_normalize helper.
# Split octave / non-octave; each gets its own n_ints range so we don't
# spend MC budget on n_ints that have no empirical support.
#
# Per models.yaml: nrep=1000, n_scales=1000, n_batches=200, n_active_beta=68.
# Z cache is append-only -- re-running just fills missing batches.  The
# slow Python MC (`pipeline.py normalize`) is the sanity-test path, run
# from `run_overnight.sh` Phase A; it is NOT the production normalizer.
if want_stage 3; then
    H1="${H1:-H_only_Vocal,H_only_Instrumental}"
    banner "Stage 3a: normalize (non-octave)  (${COSTS} x ${H1}, n_ints=${NINTS_NON_OCTAVE})"
    cpp_normalize "$COSTS" "$H1" "$NINTS_NON_OCTAVE"

    H2="${H2:-H_only_Theory}"
    banner "Stage 3b: normalize (octave)  (${COSTS} x ${H2}, n_ints=${NINTS_OCTAVE})"
    cpp_normalize "$COSTS" "$H2" "$NINTS_OCTAVE"


    H3="${H3:-MH_default}"
    C3="${C3:-I_BE}"
    banner "Stage 3c: normalize (non-octave)  (${C3} x ${H3}, n_ints=${NINTS_NON_OCTAVE})"
    cpp_normalize "$C3" "$H3" "$NINTS_NON_OCTAVE"
    
    H4="${H3:-MH_octave}"
    banner "Stage 3b: normalize (octave)  (${C3} x ${H4}, n_ints=${NINTS_OCTAVE})"
    cpp_normalize "$C3" "$H4" "$NINTS_OCTAVE"
fi

# --------------------------------------------------------------------------
# Stage 4 -- model comparison (LLR + best (beta, params) per ScaleType)
# --------------------------------------------------------------------------
# Runs model_comparison twice, once per reference measure, for the same
# cost set.  Output files (one per (cost, reference)):
#   _cache/model_comparison/<cost>__mh.pkl
#   _cache/model_comparison/<cost>__h_only.pkl
# Z source is resolved per (cost, hypothesis) by --z-policy ${Z_POLICY}.
if want_stage 4; then
    build_redo model_comparison
    banner "Stage 4a: model comparison  (reference=mh, --only ${COSTS}, --z-policy ${Z_POLICY})"
    python pipeline.py model_comparison \
        --only "$COSTS" \
        --reference mh \
        --z-policy "$Z_POLICY" \
        --jobs "$JOBS" \
        "${REDO_ARGS[@]}"

    banner "Stage 4b: model comparison  (reference=h_only, --only ${COSTS}, --z-policy ${Z_POLICY})"
    python pipeline.py model_comparison \
        --only "$COSTS" \
        --reference h_only \
        --z-policy "$Z_POLICY" \
        --jobs "$JOBS" \
        "${REDO_ARGS[@]}"
fi

# --------------------------------------------------------------------------
# Stage 5 -- genpop populations (genpop_jsd + genpop_save)
# --------------------------------------------------------------------------
# For each cell in $GENPOP_CELLS:
#   (a) `genpop_jsd`  -- MH chains over the full β grid, cache JSD vs.
#                        each matching empirical ScaleType.
#   (b) `genpop_save` -- auto-β: read (a) and save the argmin-β
#                        population per matching ScaleType to
#                        `_cache/genpop_save/`.
# Populate $GENPOP_CELLS above with the (cost, params, hypothesis) tuples
# you need for the revision figures.
if want_stage 5; then
    if [[ ${#GENPOP_CELLS[@]} -eq 0 ]]; then
        banner "Stage 5: genpop  (skipped -- \$GENPOP_CELLS is empty)"
    else
        banner "Stage 5: genpop  (${#GENPOP_CELLS[@]} cells, n_ints=${NINTS_GENPOP})"
        build_redo genpop_jsd;  JSD_REDO=("${REDO_ARGS[@]}")
        build_redo genpop_save; SAVE_REDO=("${REDO_ARGS[@]}")
        for cell in "${GENPOP_CELLS[@]}"; do
            IFS=":" read -r G_COST G_PARAMS G_HYP <<< "$cell"
            echo
            echo "  -- ${G_COST} × ${G_HYP}  params=${G_PARAMS}  n_ints=${NINTS_GENPOP}"
            python pipeline.py genpop_jsd \
                --only "$G_COST" --params "$G_PARAMS" \
                --n-ints "$NINTS_GENPOP" \
                --jobs "$JOBS" "${JSD_REDO[@]}"
            python pipeline.py genpop_save \
                --cost "$G_COST" --hypothesis "$G_HYP" --params "$G_PARAMS" \
                --n-ints "$NINTS_GENPOP" \
                --jobs "$JOBS" "${SAVE_REDO[@]}"
        done
    fi
fi

banner "Done.  Log: $LOG"

# C++ normalize machinery, shared by run_pipeline.sh / run_revision.sh.
#
# Source from another bash script (must be running with CWD = src/):
#
#     source "$(dirname "$0")/cpp_normalize.sh"
#     cpp_normalize "<costs>" "<hyps>" "<n_ints>" ["<n_batches>"]
#
#   <costs>      comma-separated cost names (e.g. "H_GFO,H_GP,H_HP")
#   <hyps>       comma-separated hypothesis names
#   <n_ints>     comma-separated n_ints subset (or empty -> yaml default)
#   <n_batches>  optional target batch count (or empty -> yaml default)
#
# Builds cpp/build/zprime if missing.  Runs `tools/export_for_cpp.py` to
# refresh the per-cell input manifests, then invokes zprime once per
# (cost, hyp, n_ints) cell directory under _cache/Z_cpp/.  The cache is
# append-only -- cells already at the target batch count are no-ops.
#
# OMP_NUM_THREADS controls per-cell parallelism (default 8).  JOBS does
# not apply here -- zprime is the C++ binary and parallelizes via OMP.
#
# Mirrors phases B/C of run_overnight.sh.  When that script grows a
# similar need, source this helper from it too.

cpp_normalize_build() {
    if [ ! -x ./cpp/build/zprime ]; then
        echo "[cpp_normalize] zprime binary not present; building..."
        cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
        cmake --build cpp/build -j
    fi
}

cpp_normalize() {
    local costs="$1"
    local hyps="$2"
    local n_ints="${3:-}"
    local n_batches="${4:-}"

    cpp_normalize_build
    local ZPRIME
    ZPRIME="$(pwd)/cpp/build/zprime"

    # ----- export inputs --------------------------------------------------
    local export_args=(--cost "$costs" --hypothesis "$hyps" --redo)
    [ -n "$n_ints" ]    && export_args+=(--n-ints "$n_ints")
    [ -n "$n_batches" ] && export_args+=(--n-batches "$n_batches")

    echo "[cpp_normalize] export  cost=${costs}  hyp=${hyps}  n_ints=${n_ints:-yaml-default}  n_batches=${n_batches:-yaml-default}"
    python tools/export_for_cpp.py "${export_args[@]}"

    # ----- run zprime per cell -------------------------------------------
    local threads="${OMP_NUM_THREADS:-${THREADS:-8}}"
    local -a cost_arr hyp_arr ni_arr
    IFS=',' read -ra cost_arr <<<"$costs"
    IFS=',' read -ra hyp_arr  <<<"$hyps"
    if [ -n "$n_ints" ]; then
        IFS=',' read -ra ni_arr <<<"$n_ints"
    else
        ni_arr=("*")    # match any n_ints
    fi

    # Cells with no empirical support (e.g. H_only_Vocal at n_ints=11)
    # are skipped by export_for_cpp.py.  Either the cell directory does
    # not exist, or it is debris from a prior export that crashed before
    # writing manifest.txt (mkdir runs before _R_bootstrap_pool, which
    # is where empty-pool ValueErrors are raised).  A directory without
    # a manifest.txt is not a valid cpp cell -- silently pass over it.
    # Only error if NOTHING matched across the whole invocation.
    local cost hyp ni d pat matched_any=0
    for cost in "${cost_arr[@]}"; do
        for hyp in "${hyp_arr[@]}"; do
            for ni in "${ni_arr[@]}"; do
                if [ "$ni" = "*" ]; then
                    pat="_cache/Z_cpp/${cost}__${hyp}__n*__*/"
                else
                    pat="_cache/Z_cpp/${cost}__${hyp}__n${ni}__*/"
                fi
                for d in $pat; do
                    [ -d "$d" ] || continue
                    [ -f "${d}manifest.txt" ] || continue
                    matched_any=1
                    echo "[cpp_normalize] zprime  $d"
                    OMP_NUM_THREADS="$threads" "$ZPRIME" "$d"
                done
            done
        done
    done

    if [ "$matched_any" = 0 ]; then
        echo "[cpp_normalize] error: no cells were processed" >&2
        return 1
    fi
}

# `genpop` — C++ port of `genpop_jsd`

Second standalone binary that lives alongside `zprime`.  Replicates *all*
of `src/genpop.py::sweep_jsd`: both the MH chain (MH_default / MH_octave,
ported verbatim from `ScaleGenerator`) and the SIR path (H_only_* via
`uniform_simplex_constrained` + cost-weighted resampling), KDE-and-JSD
post-processing, and the optional save-populations side-channel.

Built from the same source tree as `zprime`; shares all the existing
headers (`cost.hpp`, `sampler.hpp`, `npy.hpp`, `manifest.hpp`'s parser
helpers).  Adds five new files: `kde.hpp`, `jsd.hpp`, `sir.hpp`,
`mh_chain.hpp`, `genpop_manifest.hpp`, `genpop_main.cpp`.

## Build

```bash
cd src/cpp
cmake -B build
cmake --build build -j
# binaries land at: src/cpp/build/{zprime,genpop}
```

## End-to-end workflow

```bash
# 1) Prepare per-cell inputs (Python side).
python src/tools/export_for_cpp_genpop.py \
    --cost H_HP \
    --hypothesis MH_default,MH_octave,H_only_Vocal,H_only_Instrumental,H_only_Theory \
    --n-ints 7

# Writes:
#   Cache/genpop_jsd_cpp/{cost}__{params_str}__{hyp}__n{N}/manifest.txt
#   Cache/genpop_jsd_cpp/_inputs/score__{cost}__{params_str}.npy
#   Cache/genpop_jsd_cpp/_inputs/beta_grid_genpop.npy
#   Cache/genpop_jsd_cpp/_inputs/step_kde.npy                       (MH cells)
#   Cache/genpop_jsd_cpp/_inputs/R_pool__{st}__n{N}__c{c}.npy       (SIR Vocal/Instr cells)
#   Cache/genpop_jsd_cpp/_inputs/empirical_scale_degree_kde__{st}__n{N}.npy

# 2) Run genpop on each cell.
for dir in Cache/genpop_jsd_cpp/*/; do
    ./src/cpp/build/genpop "$dir"
done

# 3) Cells write into themselves:
#   <run-dir>/genpop_jsd.npy           shape (n_st_matching, n_beta, 2) float32
#   <run-dir>/genpop_save__b{idx}.npy  shape (nrep, n_scales, n_ints) float32
#                                      (only when save_populations=1)
```

## Manifest schema (genpop mode)

Same `key=value` text format as zprime, with a different set of keys.
Parser is in `genpop_manifest.hpp`.

| Key | Type | Required | Notes |
|---|---|---|---|
| `mode` | str | yes | Must be `genpop` (zprime manifests use `zprime` or omit). |
| `cost_name` | str | yes | E.g. `H_HP`. |
| `params_str` | str | yes | Filesystem-safe encoding of the params dict (`n_partials=5_rho=1`). |
| `hypothesis` | str | yes | `MH_default` / `MH_octave` / `H_only_Vocal` / `H_only_Instrumental` / `H_only_Theory`. |
| `chain_kind` | str | yes | `mh` or `sir`. |
| `n_ints` | int | yes | Steps per scale. |
| `nrep` | int | yes | Reps per (β, cell). |
| `n_scales` | int | yes | Scales accepted per rep. |
| `sir_oversample` | int | yes for SIR | `n_pool = sir_oversample · n_scales`. |
| `bias_ints` | 0/1 | yes for MH | Off → uniform proposals on [0, uniform_max_int). |
| `save_populations` | 0/1 | yes | If 1, also write per-β population files. |
| `imax` | int | yes | Score-row length; matches Python's `_IMAX=1250`. |
| `n_beta` | int | yes | 61 for `logspace(-4, 2, 61)`. |
| `interval_alg` | str | yes | `first` (non-octave) or `circular` (octave). |
| `cost_sign` | float | yes | −1 (`CF1` post-cost negation). |
| `octave` | 0/1 | yes | Drives MH `change_note`'s modular branch and SIR `pE_step_octave`-style rescaling when relevant. |
| `octave_cents` | int | when `octave=1` | 1200. |
| `R_source` | str | when `chain_kind=sir` | `fixed_1200` or `empirical`. |
| `matching_scale_types` | csv | yes | E.g. `Vocal,Instrumental` for MH_default, `Theory` for H_only_Theory. |
| `score_row_path` | path | yes | (imax,) float32 — sliced from Python's `build_table(model)[pidx]`. |
| `beta_grid_genpop_path` | path | yes | (n_beta,) float64. |
| `step_kde_path` | path | when MH and `bias_ints=1` | (n, 2) float64 — same format as zprime's step KDE. |
| `R_pool_path` | path | when `R_source=empirical` | (n, 2) float64 — same format as zprime's R pool. |
| `empirical_kde_path__{ScaleType}` | path | yes | (2, n_grid) float64 — `[X, Y]` for that ScaleType's empirical scale-degree KDE at this `n_ints`. One entry per `matching_scale_types` element. |

## How the chain code maps to Python

### MH path (`mh_chain.hpp`)

Verbatim port of `genpop.py::ScaleGenerator` (which itself is a verbatim
port of legacy `ModellingScaleEvolution/Src/generate_scales.py`).
Replicated quirks worth flagging because they're load-bearing:

- The modify branch (`P1c`) uses `i1 = ints_set[-1]` (last *accepted*),
  not a sample from history.  Tagged in Python at `genpop.py:213` as a
  deliberate legacy choice (avoids history-dependent bias toward early
  scales).
- Cost-row indexing clamps via `lookup_table`: intervals `>= imax`
  contribute NaN, then `nanmean` skips them.  Same semantics in C++
  via `compute_costs`.
- `get_int_prob` is a product of step-KDE probabilities at each
  proposed step.  Python uses `np.prod` and is one corner of bad scale
  away from underflow; the C++ port carries the log explicitly
  (`Σ log(prob[round(I_i)])`) and computes the acceptance ratio in
  log-space.  Behaviour is identical except where Python would silently
  underflow to zero and reject all proposals.
- Octave `change_note` modular wrap: explicit `((x % m) + m) % m` —
  C++'s integer/float `%` is round-toward-zero for negatives, which
  doesn't match Python's `(% m)` semantics.  Confirmed by JM.
- The legacy "low acceptance early stop" guard checks `attempt/accept <
  low_acc_rate` rather than the reciprocal — it never fires in
  practice.  Ported as-is so the chain runs identically to Python.

### SIR path (`sir.hpp`)

Per-rep flow:

1. Draw `n_pool = sir_oversample · n_scales` from
   `uniform_simplex_constrained` (Python sampler reused verbatim from
   `sampler.hpp`).
2. Compute per-pool-scale cost via `cost::compute_costs` (one row,
   already vectorised and SIMD-friendly).
3. For each β in `beta_grid_genpop` (sequential within the rep):
   - `log_w = -β · cost`, subtract max, exp, normalise.
   - `ess = 1 / Σ w_i²` (reported in the cell log).
   - Inverse-CDF multinomial resample `n_scales` indices.
   - KDE + JSD against each matching ScaleType (see below).

**The pool is shared across β within one rep.**  Each rep still draws
its own independent pool, so the rep dimension is genuinely
independent.  Per-β JSDs *within* a rep are correlated through the
shared pool — this saves ≈ `n_beta` (= 61) raw draws + cost
evaluations per cell vs the Python implementation that re-draws per
(β, rep).  Confirmed by JM as acceptable (the use case is plotting
JSD-vs-β curves; cross-β independence isn't required, and more reps
are the right knob if uncertainty needs to drop).

### KDE + JSD (`kde.hpp`, `jsd.hpp`)

Replicates `scipy.stats.gaussian_kde(data, bw_method=0.05)(X_eval)` and
`scipy.spatial.distance.jensenshannon` exactly enough for JSD to agree
to ~4 sig figs (the JSD figures are aggregated over reps anyway).

KDE bandwidth: for scalar `bw_method=0.05`, scipy uses
`covariance_factor = 0.05` and bandwidth `h = 0.05 · σ_data` where
`σ_data = sqrt(np.var(data))` (population variance, `ddof=0`).
Evaluation:
`KDE(x) = (1 / (n · h · √(2π))) · Σ_i exp(-(x - xi)² / (2 h²))`.

JSD: `sqrt(0.5 · KL(P, M) + 0.5 · KL(Q, M))` with `M = 0.5·(P + Q)` and
KL using natural log (scipy's default `base=e`).  `xlogy` handles
zero-probability bins.

## Parallelism layout

- **MH**: `#pragma omp parallel for schedule(dynamic, 1)` over the flat
  `(n_beta × nrep)` job list.  Dynamic schedule because chain time
  varies (β=0 chains and early-stop branches finish faster).  Critical
  section only on JSD writeback.
- **SIR**: `#pragma omp parallel for` over reps at the outer loop;
  within a rep the β loop is sequential per thread (it shares the
  pool).  With `nrep=10` and 8 cores, expect mild underutilisation;
  the per-rep work is fast enough that this isn't worth nested
  parallelism.

## Outputs and downstream consumers

Files land inside the per-cell run dir (same convention as zprime).

- `genpop_jsd.npy` — shape `(n_st_matching, n_beta, 2)` float32; last
  axis is `(mean_over_reps, std_over_reps)` of JSD.  Matches the shape
  Python writes to `Cache/genpop_jsd/`.
- `genpop_save__b{β_index:02d}.npy` — shape `(nrep, n_scales, n_ints)`
  float32; only emitted when `save_populations=1`.  β-index keys the
  filename (not β-string) because the cpp doesn't need to round-trip
  the filename through the same `_beta_str` precision-picker Python
  uses; the importer (`tools/import_from_cpp_genpop.py`, follow-up)
  renames into `Cache/genpop_save_cpp/` with β-string labels matching
  the Python convention.

## Validation strategy

Mirror `tools/compare_python_cpp.py` (Z' side):

- KDE+JSD numerical drift on a fixed population (no chain) — Python vs
  cpp agree to ~6 dp.  This validates the post-chain math alone.
- SIR cells: pooled-over-reps JSD curves agree within `2 · SE`, where
  SE is computed from the rep dimension on each side independently.
- MH cells: same agreement criterion.  RNGs differ (Mersenne Twister
  in cpp, `np.random` in Python), so per-rep matching is by
  distribution, not bytes.  JM confirmed bit-matching is not required.

Validator: `tools/compare_python_cpp_genpop.py` (follow-up).

## Risks acknowledged at design time

| # | Risk | Resolution |
|---|------|------------|
| 1 | SIR pool-sharing across β changes the MC assumption | Accepted by JM (`run more reps if uncertainty needs to drop`). |
| 2 | RNG byte-mismatch between Python and cpp | Accepted; validator compares distributions. |
| 3 | Modular arithmetic for octave `change_note` | Explicit `((x % m) + m) % m`. |
| 4 | Integer precision on step sizes | Confirmed fine. |
| 5 | `paper_figs.py` fig4c loader is broken (pre-existing) | Fix as follow-up before exposing `--genpop-source cpp`. |

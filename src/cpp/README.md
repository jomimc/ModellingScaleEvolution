# C++ MC kernels: `zprime` and `step_density`

Two standalone binaries share the same CMake project and the same
manifest format.

**`zprime`** — estimates `log Z'(β, params)` for each (cost ×
hypothesis × n_ints) cell.  Run directory produced by
`src/tools/export_for_cpp.py`; cache at `Cache/Z_cpp/`.

**`step_density`** — IS-reweighted step-size histogram at the
canonical (β, params) per cell.  Run directory produced by
`src/tools/export_for_cpp_step_density.py`; cache at
`Cache/step_density_cpp/` (cost-based) or
`Cache/step_density_M_only_cpp/` (M_only / `integrand_kind=log_m`).

Both binaries use the same manifest format documented below; the
differences are noted per-section.

## Build

```bash
cd src/cpp
cmake -B build
cmake --build build -j
# binaries land at: src/cpp/build/{zprime,genpop,step_density}
```

Requires a C++20 compiler (g++ ≥ 11 or clang ≥ 14) and CMake ≥ 3.16.
OpenMP is auto-detected; all binaries build without it (single-threaded).

## End-to-end workflow

### `zprime` (Z' estimation)

```bash
# 1) Prepare inputs (Python side).
python src/tools/export_for_cpp.py \
    --cost H_GFO,H_GP,H_HP,I_BE \
    --hypothesis MH_default,MH_octave,H_only_Theory,H_only_Vocal,H_only_Instrumental,H_IS_Theory

# This writes one directory per (cost × hypothesis × n_ints) cell:
#   Cache/Z_cpp/H_GFO__MH_default__n4/manifest.txt
#   Cache/Z_cpp/H_GFO__MH_default__n4/cost_table.npy  (shared)
#   Cache/Z_cpp/H_GFO__MH_default__n4/beta_grid.npy   (shared)
#   ...

# 2) Run zprime on each cell.
for dir in Cache/Z_cpp/*/; do
    ./src/cpp/build/zprime "$dir"
done
```

Simpler: both steps are handled by `pipeline.py normalize --backend cpp`.

### `step_density` (IS-reweighted step histogram)

`step_density` runs after `summary --write-best-params` has produced
`Cache/summary/best_params.yaml`.  Inputs are exported by
`tools/export_for_cpp_step_density.py`.

```bash
# Export inputs (reads best_params.yaml; one dir per cell).
python src/tools/export_for_cpp_step_density.py \
    --cost H_GFO,H_GP,H_HP \
    --hypothesis H_only,H_IS,MH_simplex,M_only \
    --scale-type Vocal,Instrumental,Theory

# Run on every cost-based cell.
for dir in Cache/step_density_cpp/*/; do
    ./src/cpp/build/step_density "$dir"
done

# Run on every M_only cell.
for dir in Cache/step_density_M_only_cpp/*/; do
    ./src/cpp/build/step_density "$dir"
done
```

Again, both steps are handled by `pipeline.py step_density`.

### Common CLI flags (both binaries)

To run a single cell:
```bash
./src/cpp/build/zprime       Cache/Z_cpp/H_GFO__MH_default__n4/
./src/cpp/build/step_density Cache/step_density_cpp/H_GFO__w=12__H_IS_Instrumental__n5/
```

Threading via `OMP_NUM_THREADS`:
```bash
OMP_NUM_THREADS=8 ./src/cpp/build/zprime <run-dir>
```

Recompute all batches (overwrites existing):
```bash
./src/cpp/build/zprime <run-dir> --redo
```

Bump the target batch count (append-only):
```bash
./src/cpp/build/zprime <run-dir> --n-batches 300
```
If the dir already has ≥ 300 batches, the binary exits with a no-op
message.  New batches are indexed starting at `max_existing_idx + 1`,
so gaps from crashed runs are harmless — total file count is what matters.

## Manifest format

`manifest.txt` is a simple key=value file.  Comments start with `#`.
All values are strings; the C++ side parses them according to expected
types.  Required keys (both binaries unless noted):

| key              | type   | meaning |
|------------------|--------|---------|
| `model_name`     | string | composed run name |
| `n_ints`         | int    | scale size for this cell |
| `nrep`           | int    | MC reps per batch |
| `n_scales`       | int    | scales per rep |
| `n_batches`      | int    | total batches to produce |
| `imax`           | int    | cost-table interval extent (cents) |
| `param_shape`    | csv-int| shape of the cost-fn param grid (`1` for step_density) |
| `n_params_flat`  | int    | product of `param_shape` |
| `n_beta`         | int    | length of `beta_grid` (`1` for step_density) |
| `aggregator`     | string | currently always `mean` |
| `interval_alg`   | string | `first` or `circular` (or `non_octave`) |
| `cost_sign`      | float  | usually `-1` (cost = -mean(score)) |
| `cache_dtype`    | string | dtype for batch outputs (default `float32`) |
| `sampler`        | string | `canonical_step`, `canonical_step_octave`, or `uniform_simplex_constrained` |
| `integrand_kind` | string | see table below |

Integrand kinds:

| `integrand_kind`          | binary        | log integrand per scale |
|---------------------------|---------------|-------------------------|
| `neg_beta_cost`           | both          | `−β · C(S)` (MH, H_only) |
| `neg_beta_cost_plus_is`   | both          | `−β · C(S) + Σ log L_IS(sᵢ)` (H_IS) |
| `neg_beta_cost_plus_m`    | both          | `−β · C(S) + Σ log P_M(sᵢ)` (MH_simplex) |
| `log_m`                   | step_density  | `Σ log P_M(sᵢ)` (M_only; no β, no cost) |

Sampler-specific keys:

| key                       | sampler                          | meaning |
|---------------------------|----------------------------------|---------|
| `canonical_sigma`         | `canonical_step{,_octave}`       | canonical Melody σ (cents) |
| `canonical_L`             | `canonical_step{,_octave}`       | canonical Melody L (exponent) |
| `canonical_I0`            | `canonical_step{,_octave}`       | canonical Melody I0 (cents) |
| `canonical_x_min`         | `canonical_step{,_octave}`       | PMF grid min (default 1) |
| `canonical_x_max`         | `canonical_step{,_octave}`       | PMF grid max, exclusive (default 900) |
| `sampler_octave_cents`    | `canonical_step_octave`          | row-sum target (typically 1200) |
| `sampler_R_source`        | `uniform_simplex_constrained`    | `fixed_1200` or `empirical` |
| `sampler_scale_type`      | `uniform_simplex_constrained`    | for `empirical` R-pool diagnostics |
| `sampler_nmax`            | `uniform_simplex_constrained`    | regional weight cap |

Integrand-specific keys:

| key               | integrand_kind                          | meaning |
|-------------------|-----------------------------------------|---------|
| `is_sigma`        | `neg_beta_cost_plus_is`                 | IS likelihood factor σ (cents) |
| `is_L`            | `neg_beta_cost_plus_is`                 | IS likelihood factor L (exponent) |
| `canonical_sigma` | `neg_beta_cost_plus_m`, `log_m`         | canonical Melody σ |
| `canonical_L`     | `neg_beta_cost_plus_m`, `log_m`         | canonical Melody L |
| `canonical_I0`    | `neg_beta_cost_plus_m`, `log_m`         | canonical Melody I0 |

Keys added by `step_density` cells only:

| key            | type | default | meaning |
|----------------|------|---------|---------|
| `step_bin_min` | int  | 1       | lower bound of histogram (inclusive, cents) |
| `step_bin_max` | int  | 899     | upper bound of histogram (inclusive, cents) |

Sidecar input files are pointed at by manifest keys (paths relative to
the manifest's directory):

| manifest key       | default filename | shape                    | dtype   | when |
|--------------------|------------------|--------------------------|---------|------|
| `cost_table_path`  | `cost_table.npy` | `(n_params_flat, imax)`  | float32 | cost-based kinds only |
| `beta_grid_path`   | `beta_grid.npy`  | `(n_beta,)`              | float64 | cost-based kinds only |
| `R_pool_path`      | `R_pool.npy`     | `(n_R, 2)`               | float64 | `uniform_simplex_constrained`, empirical |

`(n_R, 2)` is `[value, prob]` pairs.  For `integrand_kind=log_m`
(M_only step density) there is no cost table or beta grid — the
binary skips loading them.

The canonical Melody PMF has **no sidecar file** — it's built
in-process from the `canonical_{sigma, L, I0}` params at startup.

Both exporters store shared inputs in an `_inputs/` subdirectory next
to the cell dirs, referenced by relative path `../_inputs/<file>`:

```
Cache/Z_cpp/
    _inputs/
        cost__{cost_name}.npy              # shared per cost-fn (zprime)
        beta_grid.npy                      # shared (zprime)
        R_pool__{scale_type}__n{N}.npy     # shared per (type, N) (zprime)
    H_HP__MH_default__n4/
        manifest.txt   # cost_table_path=../_inputs/cost__H_HP.npy
        batch_*.npy

Cache/step_density_cpp/
    _inputs/
        cost__{cost_name}__p{idx}.npy      # 1-row slice at canonical params
        beta__{cost_name}__b{idx}.npy      # 1-element beta grid
        R_pool__{scale_type}__n{N}.npy     # shared per (type, N)
    {cost}__{params_str}__{hyp}__n{N}/
        manifest.txt
        batch_*.npy

Cache/step_density_M_only_cpp/
    _inputs/
        R_pool__{scale_type}__n{N}.npy     # M_only's own copy
    M_only__{ScaleType}__n{N}/
        manifest.txt
        batch_*.npy
```

M_only cells use a separate `_inputs/` under `step_density_M_only_cpp/`
because they live in a different directory tree from the cost-based cells.

## Output format

All binaries write append-only batch files named
`batch_b{b:05d}_r{nrep}_s{n_scales}.npy`, dtype `float32`.

| binary         | shape per batch                        | meaning |
|----------------|----------------------------------------|---------|
| `zprime`       | `(n_beta, n_params_flat)`              | log Z'(β, params); compatible with Python's `Cache/Z/` batches |
| `step_density` | `(n_beta, 899)` — cost-based           | IS-weighted step histogram per β |
| `step_density` | `(899,)` — M_only (`log_m`)            | uniform IS-weighted step histogram |

The `step_density` histogram contains raw (unnormalised) weighted
counts.  Normalise downstream as `hist / hist.sum()` to get a
density.  `n_beta=1` for step_density (single canonical β); the
`(1, 899)` shape is stored as `(n_beta, 899)` and pooled across
batches by summing before normalising.

## Caveats

- **RNG not bit-compatible with numpy's `np.random.default_rng`.**
  We use SplitMix64-derived seeds and `std::mt19937_64`.  Results are
  MC expectations, so this changes the noise realisation but not the
  limiting estimate.
- **MH cells in cpp sample from the canonical Melody PMF, NOT the
  legacy step-interval KDE.**  Python's MH MC path still uses the
  KDE (`pE_step`/`pE_step_octave`).  cpp and python therefore produce
  different Z' values for MH cells — by design; this is the canonical
  PMF migration.
- **Only interval-table cost-fns.**  Scale-direct cost functions
  (`C_NI`, `C_CI`) are not supported; export those cells with Python.
- **`--redo` is destructive**: it removes existing batch files in the
  run directory before recomputing.  (`pipeline.py step_density --redo`
  re-exports the manifest and overwrites existing batches in place via
  the binary's `--redo` flag; no files are deleted from outside.)
- **`step_density` prerequisite**: `Cache/summary/best_params.yaml`
  must exist before `export_for_cpp_step_density.py` can run.
  Produce it with `pipeline.py summary --write-best-params`.

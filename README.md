# ModellingScaleEvolution

Code for the study [*"Evolutionary modelling reveals melodic and harmonic
constraints on global scale structure"* (McBride et al.)](https://arxiv.org/abs/2408.12633).

It fits and compares evolutionary models of how musical scales are shaped by
melodic and harmonic constraints, across a global corpus of vocal,
instrumental, and theoretical scales. The code is released for **replication**
and **extension**: the pipeline is modular, so you can substitute your own set
of scales, or your own theory of what makes a scale favourable, without
rewriting the rest.

## Reproducing the results

Everything runs through one command-line program, `src/pipeline.py`. There are
three reproduction **tiers**, cut at the two expensive C++ computations, so you
can start from whichever cache you are willing to download and recompute the
rest (see `docs/adr/0001-tiered-reproduction.md`).

| Tier | Start from | Reproduces | Compute needed |
|------|-----------|------------|----------------|
| **1** | pre-computed figure data (`tier1.zip`, ~0.2 GB) | every figure and table | none — minimal deps, runs in Colab |
| **2** | the two heavy cached outputs (`tier2.zip`, ~14 GB) | the model fits, then all figures/tables | none (reads the heavy cache) |
| **3** | the raw scales + processed data in `Data/` | the entire pipeline, from scratch | builds and runs the C++ backend |

The **notebooks** are the easiest entry point — they clone-and-run in place,
including on Google Colab:

* `notebooks/tier1_figures.ipynb` — download the figure data and re-render.
* `notebooks/tier2_fits.ipynb` — download the heavy cache and re-run the fits.
* `notebooks/tier3_smoke.ipynb` — build the C++ and run the whole pipeline at
  **reduced size**, purely to verify that it compiles and runs on your machine
  (Colab included). It does **not** reproduce the paper's numbers: a full Tier 3
  run is a weeks-long computation.

For a full, paper-scale Tier 3 run on a machine with the time and memory for it,
use the shell driver:

```bash
bash run_pipeline.sh
```

Every stage is a subcommand of `src/pipeline.py` and can also be run on its own
(`cd src && python pipeline.py <stage> ...`); add `--redo` to recompute a stage
instead of reusing its cache.

## Requirements

**Python** (all tiers). Python 3.10+ with the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

**C++ backend** (Tier 3 only). The two heavy stages call small C++ programs in
`src/cpp/`. They depend only on the **C++ standard library and OpenMP**. You need:

* a **C++20** compiler (GCC 10+, or a recent Clang),
* **CMake** 3.16+,
* **OpenMP** for the parallel loops (bundled with GCC; the code still builds and
  runs single-threaded if it is absent).


### Compiling the C++ backend

`src/pipeline.py` builds the binaries automatically the first time a heavy stage
needs them, so you normally do not compile by hand. To build them up front —
e.g. to check the toolchain before a long run, as the Tier 3 notebook does:

```bash
cmake -S src/cpp -B src/cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build src/cpp/build -j
```

This produces the `zprime`, `genpop`, `step_density`, `scale_degree_density`,
and `population` binaries under `src/cpp/build/`. The build uses `-march=native`,
so the binaries are tuned to the CPU that compiled them and are **not portable**
to a different machine — rebuild on each host.

## Directory structure

* `src/` — the analysis pipeline and figure code. `src/pipeline.py` is the
  single CLI, `src/cpp/` the C++ backend, `src/models.yaml` the one
  configuration file (models, hypotheses, data paths).
* `Data/` — the processed inputs the pipeline reads: scales, melodic corpora,
  and perception/production noise. See `Data/README.md`.
* `Cache/` — where results are cached and where downloaded tiers unpack.
  Git-ignored; populated from Zenodo (Tiers 1–2) or by running the pipeline.
* `notebooks/` — the tier reproduction notebooks above (see `notebooks/README.md`).
* `run_pipeline.sh` — runs every stage end-to-end (Tier 3).

## Data and cache hosting

* **Code + inputs (this repo).** A plain `git clone` gives you the code and the
  full `Data/` needed for Tier 3. The scales corpus is stored as **CSV**
  (`Data/scales/*.csv`) so it loads on any pandas version.
* **Cached results (Zenodo).** The per-tier archives `tier1.zip` / `tier2.zip`
  are hosted on Zenodo and fetched by the notebooks:
  [zenodo.org/records/21488601](https://zenodo.org/records/21488601).
* **Archived code.** An earlier archived version of this repository:
  [zenodo.org/records/15627131](https://zenodo.org/records/15627131).
* **Scale sources.** The scales were drawn from
  [DaMuSc](https://github.com/jomimc/DaMuSc) and
  [zenodo.org/records/10608046](https://zenodo.org/records/10608046).

## Extending

The pipeline is built so you can test a different theory of scale evolution
without touching the analysis code:

* **Your own scales.** Replace a per-type file under `Data/scales/` (they are
  plain CSV) and point `src/models.yaml` at it. Each type records whether it is
  octave-equivalent and which range distribution it uses.
* **Your own model.** Models and hypotheses are defined in `src/models.yaml` and
  `src/fitness_functions/`; a new harmonicity/interference model is added there
  and then selectable by name on any pipeline stage.

## Citation

If you use this code, please cite:

* McBride JM, Brown S, Phillips E, Savage PE and Tlusty T, *Evolutionary modelling reveals melodic and harmonic
  constraints on global scale structure*.
  Preprint: [arXiv:2408.12633](https://arxiv.org/abs/2408.12633).

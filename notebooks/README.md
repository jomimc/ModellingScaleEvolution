# Notebooks

Reproduction is organised into **three tiers**, each with its own notebook that
clones-and-runs the repo in place (including on Google Colab) and calls into the
single CLI, `src/pipeline.py`. See `docs/adr/0001-tiered-reproduction.md` and
`docs/adr/0003-clone-and-run-notebooks.md` for the rationale.

Each notebook starts from a different cache checkpoint, so heavier tiers need
more setup:

| Notebook | Starts from | Reproduces | C++ needed |
|----------|-------------|------------|------------|
| `tier1_figures.ipynb` | pre-computed figure data (`tier1.zip`) | the paper/supplement figures and tables | no (minimal deps) |
| `tier2_fits.ipynb` | the two heavy outputs (`tier2.zip`: normalising constants `Z`, and the evolved populations) | the model fits, then the figures | no |
| `tier3_smoke.ipynb` | the raw scales + processed data in `Data/` | **verifies** the pipeline builds and runs (reduced size) | yes (builds the C++ backend) |

Notes:

* **Tier 1** just re-renders from distilled figure data. One figure,
  `si_harmony_overtone_comparison`, needs Tier 2 data and is expected to be
  skipped here.
* **Tier 2** re-runs the fits and comparisons from the heavy cache; its slow
  step is the `nulls` significance bootstrap.
* **Tier 3 is a verification run, not a reproduction.** It builds the C++ and
  runs the whole pipeline at tiny sampling sizes into a throwaway cache, only to
  confirm that the code compiles and runs (useful if you are not on Linux). The
  numbers it produces are meaningless. For the paper's numbers, use Tier 2, or
  run the full pipeline at full size from the repository root:

  ```bash
  bash run_pipeline.sh
  ```

The Tier 1 and Tier 2 notebooks fetch their cache archives from Zenodo:
[zenodo.org/records/21488601](https://zenodo.org/records/21488601).

# Notebooks (placeholder — not yet written)

Reproduction is organised into **three tiers**, each with its own notebook that
clones-and-runs the repo in place (including on Google Colab) and calls into the
single CLI, `src/pipeline.py`. See `docs/adr/0001-tiered-reproduction.md` and
`docs/adr/0003-clone-and-run-notebooks.md` for the rationale.

The three notebooks are **still to be written**. Each will start from a
different cache checkpoint, so heavier tiers need more setup:

| Notebook | Starts from | Reproduces | C++ needed |
|----------|-------------|------------|------------|
| `tier1_figures.ipynb` | pre-computed figure data | the paper/supplement figures and tables | no (minimal deps: numpy / matplotlib / pandas) |
| `tier2_fits.ipynb` | the two heavy outputs (normalising constants `Z`, and the evolved populations) | the model fits, then the figures | no |
| `tier3_full.ipynb` | the raw scales + processed empirical data in `Data/` | the entire pipeline end-to-end | yes (builds the C++ backend) |

Until these exist, the full pipeline can be run directly with the shell driver
at the repository root:

```bash
bash run_pipeline.sh
```

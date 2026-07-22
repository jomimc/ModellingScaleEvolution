# Data

All processed input data for the analysis. The pipeline reads only from this
directory (paths are configured in `src/models.yaml`). Files are grouped by
role into three subdirectories: `scales/`, `melody/`, and `perception/`.

## `scales/` — the musical scales analysed

* `scales_master.pkl` — **all** scales used in this work, in one table. This is
  the authoritative source; the per-type files below are slices of it.
* `scales_vocal.pkl`, `scales_instrumental.pkl`, `scales_theory.pkl` — the three
  scale types (Vocal, Instrumental, Theory) as separate tables. These are the
  **plug-in point**: to run the analysis on your own scales, replace one of
  these (and point `models.yaml` at it) without touching the rest of the code.
  `models.yaml` records, per type, its file and whether it is octave-equivalent.
* `step_sizes_steven_kde.npy` — a kernel-density estimate of the step sizes
  between adjacent scale degrees. Used as the reference step-size distribution
  in the Melody+Harmony model.
* `sources/` — the raw scale datasets that were combined into the master table:
  * `dataset_damusc.pkl` — the Database of Musical Scales (DaMuSc).
  * `dataset_garland.pkl` — the Garland Encyclopedia of World Music collection.
  * `dataset_steven.pkl` — scales from Brown et al., *Nature Humanities and
    Social Science Communications* (2025).

## `melody/` — folk melodic corpora

Only corpora labelled `Folk` (column `ctype`) are studied in this work.

* `melodic_database_summary.csv` — summary of the melodic corpora (one row per
  corpus), including the `ctype` label used to select the folk corpora.
* `melodic_step_dist_per_corpus.npy` — distribution of melodic step sizes
  (note-to-note intervals) per corpus.
* `melodic_interval_dist_per_corpus.npy` — distribution of absolute melodic
  intervals (0 to 14 semitones) per corpus.
* `melodic_interval_scaling_coef_per_corpus.npy` — scaling coefficients for the
  melodic interval distributions.
* `melody_length.csv` — per-melody length (distinct pitch classes before a
  repeat).
* `folk_corpora_countries.txt` — country of origin of each melodic corpus.
* `folk_corpora_groups.txt` — regional grouping of each melodic corpus.
* `folk_corpora_scale_degree_counts.npy` — distribution of the number of scale
  degrees per corpus.

## `perception/` — production / perception noise (σ)

* `sigma_literature.yaml` — the transmission-noise σ values (singing production
  and interval-discrimination perception) drawn from the literature. This is the
  file the pipeline reads; edit it to re-source the numbers.
* `1a_mus.txt`, `1a_nonmus.txt`, `1b_mus.txt`, `1b_nonmus.txt` — interval-
  discrimination accuracy curves (musicians / non-musicians) from Zarate et al.,
  read directly by the pipeline.
* `zarate_data/`, `devaney_data/`, `mcdermott_data/`, `pfordresher_data/`,
  `scherbaum_data/`, `burns_ward_data.txt` — **raw provenance** for the σ values
  in `sigma_literature.yaml`: values extracted from the published figures
  (with g3data), kept for traceability. Not read by the pipeline.

## Reading the files

`.npy` files are NumPy arrays:

```python
import numpy as np
data = np.load(filename)
```

`.pkl` files are pandas DataFrames:

```python
import pandas as pd
df = pd.read_pickle(filename)
```

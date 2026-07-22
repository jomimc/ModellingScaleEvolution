"""Random-fitness parametric-bootstrap null for scale-evolution comparisons.

Produces null distributions for three β=0-nested model comparisons via
importance-resampled uniform scale pools:

    1. uniform  vs  H_only        (interval-spacing factor = 1)
    2. IS_only  vs  H_IS          (interval-spacing fitness)
    3. M_only   vs  MH_simplex    (melody + interval-spacing fitness)

Runs across all three scale types (Vocal, Instrumental, Theory).  For each
(comparison × scale_type), optimises the selection strength β and fitness
parameters over the null pseudo-scales exactly as for the real data, caches
the maximum regional-weighted mean LLR (``bar_ell*``) for B replicates,
then computes one-sided Monte-Carlo p-values and Benjamini-Hochberg FDR
correction across all cells.

Outputs
-------
``Cache/nulls/random_fitness/``
    One ``.npz`` per (comparison × scale_type):
    - ``null_barell``: (n_fitnesses, B) float32 — null replicates
    - ``obs_barell``: (n_fitnesses,) float64 — observed bar_ell*
    - ``dlogP_obs``: (n_fitnesses,) float64 — exact delta log P
    - ``fitness_order``: (n_fitnesses,) fitness names
    - ``B``: int64 replicate count

Usage
-----
Called via ``pipeline.py nulls``. ``compute`` runs the 2-hour simulation;
``random_fitness_report`` reads the cache and returns the per-cell table.
"""
from .random_fitness import compute, random_fitness_report

__all__ = ["compute", "random_fitness_report"]

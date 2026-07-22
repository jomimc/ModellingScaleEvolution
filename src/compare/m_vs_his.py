"""M vs H_IS: decomposed H_IS-vs-M_only log-likelihood comparison.

Per-scale LR is ``e_H_IS(S) − e_M_only(S)``.  Shares the same
skeleton as :mod:`compare.m_vs_h`; the IS likelihood factor stays
in the numerator.

The actual machinery lives in :mod:`compare._decomposed`; this
module is the public entry point for the H_IS numerator.
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional

from ._decomposed import compare_decomposed, run_decomposed


def compare_m_vs_his(
    fitness_name: str,
    *,
    m_only_source: str = "kde",
    z_policy: str = "default",
    redo: bool = False,
    jobs: int = 1,
    nmax: int = 20,
) -> Dict:
    """Run the M-vs-H_IS comparison for one fitness.  See :func:`compare._decomposed.compare_decomposed`."""
    return compare_decomposed(
        fitness_name,
        numerator="H_IS",
        m_only_source=m_only_source,
        z_policy=z_policy,
        redo=redo, jobs=jobs, nmax=nmax,
    )


def run_m_vs_his(
    *,
    only: Optional[Iterable[str]] = None,
    m_only_source: str = "kde",
    z_policy: str = "default",
    redo: bool = False,
    jobs: int = 1,
    nmax: int = 20,
) -> Dict[str, Dict]:
    """Run M-vs-H_IS for every enabled fitness (or the ``only`` subset)."""
    return run_decomposed(
        "H_IS",
        only=only,
        m_only_source=m_only_source,
        z_policy=z_policy,
        redo=redo, jobs=jobs, nmax=nmax,
    )

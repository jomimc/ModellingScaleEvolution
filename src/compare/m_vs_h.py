"""M vs H: decomposed H_only-vs-M_only log-likelihood comparison.

Per-scale LR is ``e_H_only(S) − e_M_only(S)``.  Both models share
the uniform-on-truncated-simplex reference, so the simplex volume
cancels exactly.

The actual machinery lives in :mod:`compare._decomposed`; this
module is the public entry point for the H_only numerator.
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional

from ._decomposed import compare_decomposed, run_decomposed


def compare_m_vs_h(
    fitness_name: str,
    *,
    m_only_source: str = "kde",
    z_policy: str = "default",
    redo: bool = False,
    jobs: int = 1,
    nmax: int = 20,
) -> Dict:
    """Run the M-vs-H comparison for one fitness.  See :func:`compare._decomposed.compare_decomposed`."""
    return compare_decomposed(
        fitness_name,
        numerator="H_only",
        m_only_source=m_only_source,
        z_policy=z_policy,
        redo=redo, jobs=jobs, nmax=nmax,
    )


def run_m_vs_h(
    *,
    only: Optional[Iterable[str]] = None,
    m_only_source: str = "kde",
    z_policy: str = "default",
    redo: bool = False,
    jobs: int = 1,
    nmax: int = 20,
) -> Dict[str, Dict]:
    """Run M-vs-H for every enabled fitness (or the ``only`` subset)."""
    return run_decomposed(
        "H_only",
        only=only,
        m_only_source=m_only_source,
        z_policy=z_policy,
        redo=redo, jobs=jobs, nmax=nmax,
    )

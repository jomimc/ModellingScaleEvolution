"""M vs MH_simplex: decomposed MH_simplex-vs-M_only log-likelihood comparison.

Per-scale LR is ``e_MH_simplex(S) − e_M_only(S)``. Both models share
the uniform-on-simplex reference, so the simplex volume cancels exactly.

The actual machinery lives in :mod:`compare._decomposed`; this
module is the public entry point for the MH_simplex numerator.
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional

from ._decomposed import compare_decomposed, run_decomposed


def compare_m_vs_mh_simplex(
    fitness_name: str,
    *,
    m_only_source: str = "canonical",
    z_policy: str = "default",
    redo: bool = False,
    jobs: int = 1,
    nmax: int = 20,
) -> Dict:
    """Run the M-vs-MH_simplex comparison for one fitness.  See :func:`compare._decomposed.compare_decomposed`."""
    return compare_decomposed(
        fitness_name,
        numerator="MH_simplex",
        m_only_source=m_only_source,
        z_policy=z_policy,
        redo=redo, jobs=jobs, nmax=nmax,
    )


def run_m_vs_mh_simplex(
    *,
    only: Optional[Iterable[str]] = None,
    m_only_source: str = "canonical",
    z_policy: str = "default",
    redo: bool = False,
    jobs: int = 1,
    nmax: int = 20,
) -> Dict[str, Dict]:
    """Run M-vs-MH_simplex for every enabled fitness (or the ``only`` subset)."""
    return run_decomposed(
        "MH_simplex",
        only=only,
        m_only_source=m_only_source,
        z_policy=z_policy,
        redo=redo, jobs=jobs, nmax=nmax,
    )

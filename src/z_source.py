"""Resolve `log Z(β, params, n_ints)` for downstream stages.

Three sources, keyed by the `source` argument to `load_log_z`:

* `'legacy'` — `legacy.legacy_log_z(model, n_ints)`, pre-computed on the
  HPC cluster and shipped in `MinimalFigs/Precompute/CostFn/
  AverageLikeNorm_Model/`.  Authoritative for paper figures except where
  the fitness has been re-derived (currently only `I_BE`, where the legacy
  artifact uses the buggy Berezovsky formula).  Not available for the
  H_only_* hypotheses (they're a new analysis with no legacy run).

* `'python'` — pooled mean from `Cache/Z/`, built by the slow Python MC
  sampler (`normalization.estimate_Z`).  For laptop sanity tests only;
  the sampler is too slow for production grids.

* `'cpp'` — pooled mean from `Cache/Z_cpp/`, built by the C++ kernel
  (`src/cpp/zprime`).  Same on-disk schema as the Python cache.  This
  is the production "new" source for I_BE and the H_only_* hypotheses.

The single-string `source` argument selects one source for one
`(model, n_ints)`.  Callers that need per-(fitness, hypothesis) routing
(notably `model_comparison`) call `resolve_z_source` to pick the source
from a higher-level *policy*, then call `load_log_z` with the result.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from fitness_functions import FitnessModel


VALID_SOURCES: Tuple[str, ...] = ("legacy", "python", "cpp")
VALID_POLICIES: Tuple[str, ...] = ("default", "always-new", "always-old")

# The "new" source for policy resolution.  `python` is testing-only and
# never selected by policy.
_NEW_SOURCE = "cpp"
_OLD_SOURCE = "legacy"

# Fitnesses whose legacy artifact is known to be wrong (or absent) and which
# must read from the new source under the `default` policy.
_DEFAULT_NEW_FITNESSES = frozenset({"I_BE"})


def resolve_z_source(
    *, fitness_name: str, hypothesis_name: str, policy: str = "default",
) -> str:
    """Pick the `load_log_z` source for one (fitness, hypothesis) pair.

    Rules:

    * H_only_* hypotheses have no legacy artifact — always return `'cpp'`
      regardless of policy.  (`--always-old` does NOT fall back to legacy
      for these; the legacy run does not exist.)
    * Otherwise, policy decides:
        - `'default'`: `'cpp'` for the fitnesses listed in
          ``_DEFAULT_NEW_FITNESSES`` (currently just ``I_BE``), `'legacy'`
          for everything else.
        - `'always-new'`: `'cpp'` everywhere.  Use for new/old sanity
          checks across fitnesses that have both artifacts.
        - `'always-old'`: `'legacy'` everywhere except H_only_* (which
          have no old artifact).  Use to see how a fix lands relative to
          the legacy baseline.
    """
    if policy not in VALID_POLICIES:
        raise ValueError(
            f"z policy must be one of {VALID_POLICIES}; got {policy!r}"
        )
    if hypothesis_name.startswith("H_only_"):
        return _NEW_SOURCE
    if hypothesis_name.startswith("H_IS_"):
        # H_IS is a new analysis with no legacy artifact.  As of the
        # Stage 2 cpp port the C++ binary handles the IS-augmented
        # integrand (via integrand_kind=beta_fitness_plus_is), so
        # Z lives in `Cache/Z_cpp/`.
        return _NEW_SOURCE
    if hypothesis_name.startswith("MH_simplex_"):
        # MH_simplex is a new analysis with no legacy artifact. 
        return _NEW_SOURCE
    if policy == "always-new":
        return _NEW_SOURCE
    if policy == "always-old":
        return _OLD_SOURCE
    # policy == "default"
    if fitness_name in _DEFAULT_NEW_FITNESSES:
        return _NEW_SOURCE
    return _OLD_SOURCE


def load_log_z(
    model: FitnessModel,
    n_ints: int,
    *,
    source: str = "legacy",
) -> np.ndarray:
    """Return `log Z'(β, *param_shape)` for one `(model, n_ints)`.

    Always reads from cache — never computes.  The expectation is that
    the chosen source has already been produced upstream (legacy: shipped
    with the repo; python: produced by `pipeline.py normalize`; cpp:
    produced by `src/cpp/zprime`).
    """
    if source not in VALID_SOURCES:
        raise ValueError(
            f"z_source must be one of {VALID_SOURCES}; got {source!r}"
        )

    if source == "legacy":
        from legacy import legacy_log_z
        return legacy_log_z(model, n_ints)

    if source in ("python", "cpp"):
        from legacy import read_current_log_z
        stage = "Z" if source == "python" else "Z_cpp"
        mean, _se, K, _N = read_current_log_z(model, n_ints, cache_stage=stage)
        if mean is None or K == 0:
            cache_dir = "Cache/Z" if source == "python" else "Cache/Z_cpp"
            producer = (
                "`pipeline.py normalize`"
                if source == "python"
                else "`src/cpp/zprime` (see src/run_overnight.sh)"
            )
            raise FileNotFoundError(
                f"z_source={source!r}: no batches in {cache_dir}/ for "
                f"({model.name}, n_ints={n_ints}).  Produce them with "
                f"{producer}, or switch source."
            )
        # Batches are written with the parameter axis flattened; consumers
        # (model_comparison etc.) expect (n_β, *param_shape).  Reshape if
        # the cached shape collapsed the trailing param axes.
        target = (mean.shape[0],) + tuple(model.param_shape)
        if mean.shape != target:
            if mean.size == mean.shape[0] * int(np.prod(model.param_shape)):
                mean = mean.reshape(target)
            else:
                raise ValueError(
                    f"Z cache shape {mean.shape} incompatible with expected "
                    f"{target} for ({model.name}, n_ints={n_ints})"
                )
        return mean

    # Unreachable given the VALID_SOURCES check above.
    raise AssertionError(source)


def load_log_z_with_se(
    model: FitnessModel,
    n_ints: int,
    *,
    source: str = "legacy",
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Return ``(log Z', SE)`` for one ``(model, n_ints)``.

    ``SE`` is ``None`` when the source carries no batch-pooled uncertainty
    (currently only ``'legacy'``).  Shape of both arrays is
    ``(n_beta, *param_shape)`` matching ``load_log_z``.
    """
    if source not in VALID_SOURCES:
        raise ValueError(
            f"z_source must be one of {VALID_SOURCES}; got {source!r}"
        )
    if source == "legacy":
        return load_log_z(model, n_ints, source=source), None

    from legacy import read_current_log_z
    stage = "Z" if source == "python" else "Z_cpp"
    mean, se, K, _N = read_current_log_z(model, n_ints, cache_stage=stage)
    if mean is None or K == 0:
        cache_dir = "Cache/Z" if source == "python" else "Cache/Z_cpp"
        producer = (
            "`pipeline.py normalize`"
            if source == "python"
            else "`src/cpp/zprime` (see src/run_overnight.sh)"
        )
        raise FileNotFoundError(
            f"z_source={source!r}: no batches in {cache_dir}/ for "
            f"({model.name}, n_ints={n_ints}).  Produce them with "
            f"{producer}, or switch source."
        )
    target = (mean.shape[0],) + tuple(model.param_shape)
    if mean.shape != target:
        if mean.size == mean.shape[0] * int(np.prod(model.param_shape)):
            mean = mean.reshape(target)
            if se is not None:
                se = se.reshape(target)
        else:
            raise ValueError(
                f"Z cache shape {mean.shape} incompatible with expected "
                f"{target} for ({model.name}, n_ints={n_ints})"
            )
    return mean, se


def load_log_z_half(
    model: FitnessModel,
    n_ints: int,
    *,
    source: str = "legacy",
) -> Optional[np.ndarray]:
    """Return first-half pooled ``log Z'`` (no SE) or ``None`` if unavailable.

    Mirrors ``load_log_z`` but pools only the first ⌊K/2⌋ batches.  Used
    by the compare half-vs-full QC diagnostic.  Returns ``None`` for the
    ``'legacy'`` source (no batches — a single pre-pooled npz) and when
    the cache holds fewer than 2 batches.
    """
    if source not in VALID_SOURCES:
        raise ValueError(
            f"z_source must be one of {VALID_SOURCES}; got {source!r}"
        )
    if source == "legacy":
        return None
    from legacy import read_current_log_z_half
    stage = "Z" if source == "python" else "Z_cpp"
    mean = read_current_log_z_half(model, n_ints, cache_stage=stage)
    if mean is None:
        return None
    target = (mean.shape[0],) + tuple(model.param_shape)
    if mean.shape != target:
        if mean.size == mean.shape[0] * int(np.prod(model.param_shape)):
            mean = mean.reshape(target)
        else:
            raise ValueError(
                f"Z cache shape {mean.shape} incompatible with expected "
                f"{target} for ({model.name}, n_ints={n_ints})"
            )
    return mean

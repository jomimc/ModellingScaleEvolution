"""Base data classes and registry for fitness-function models.

Two flavours of fitness function are supported:

1.  **Interval-table model.**  An `interval_kernel(imax, **params) -> array`
    that returns one score per integer-cent value on `[0, imax)`.  Scale
    fitness is then computed by looking up scores at every relevant interval
    in the scale (all pairwise scale intervals for harmony-style models,
    step intervals for melody-style) and aggregating (mean by default).
    All built-in models (Gill-Purves, Harrison-Pearce, the three
    interference models, complexity) are this kind.

2.  **Scale-direct model.**  A `scale_fn(scale_cents, **params) -> float`
    that takes a scale (1-D cents array) and returns a single fitness
    directly.  Used by the bring-your-own API in `optimize.py` when a
    user's theory does not fit the interval-table mold.

The `FitnessModel` dataclass wraps either flavour.  `MODEL_REGISTRY` maps
function names (the `fn:` keys in `models.yaml`) to factories that
return a `FitnessModel` for given params.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Any, Callable, Dict, Iterator, List, Optional


# Aggregator over per-interval scores.  "mean" matches harmonicity / interference;
# "sum" is occasionally useful if the user wants raw counts.
Aggregator = str  # one of: "mean", "sum"


@dataclass
class FitnessModel:
    """A named fitness function with its parameter grid and metadata.

    The ``octave`` toggle still controls ``interval_alg``:
      - ``octave=True``  → interval_alg ``circular``
      - ``octave=False`` → interval_alg ``first``

    By default it also picks the sampler (``pE_step_octave`` /
    ``pE_step``, i.e. the Melody+Harmony / Melody-only reference).
    Harmony-only models need a different sampler (cut-points on the
    truncated simplex), so the yaml entry can override via the optional
    ``sampler:`` and ``sampler_kwargs:`` fields:

        sampler: uniform_simplex_constrained
        sampler_kwargs:
            R_source: empirical
            scale_type: Vocal
            min_step: 0

    When both are absent the octave-derived default applies, preserving
    existing behaviour.
    """

    name: str
    fn: str  # registry key (see MODEL_REGISTRY)
    octave: bool = True
    params: Dict[str, List[Any]] = field(default_factory=dict)
    aggregator: Aggregator = "mean"
    enabled: bool = True
    description: str = ""

    # Optional explicit sampler override (yaml `sampler:`).  When None,
    # the octave-derived default is used (see `sampler` property).
    sampler_override: Optional[str] = None

    # kwargs forwarded to the registered sampler at MC time.
    sampler_kwargs: Dict[str, Any] = field(default_factory=dict)

    # Optional ScaleType filter for the aggregate output.  Set on
    # harmony-only entries whose Z' was computed against a single-type
    # reference (e.g. H_HARMONY_ONLY_Vocal): the LLR for ScaleTypes
    # other than this one would compare the wrong empirical sample
    # against the wrong reference, so `aggregate.model_log_lr` masks
    # them to NaN.  When None, all four ScaleTypes are reported.
    target_scale_type: Optional[str] = None

    # The parts of the bound name, set at build_model() time.  `name` is
    # always "{fitness_name}__{hypothesis_name}" for entries built via
    # `config.build_model`; these fields let downstream stages key caches
    # by fitness-only vs full when appropriate.
    fitness_name: Optional[str] = None
    hypothesis_name: Optional[str] = None

    # populated lazily from MODEL_REGISTRY
    interval_kernel: Optional[Callable] = None
    scale_fn: Optional[Callable] = None

    def __post_init__(self) -> None:
        entry = MODEL_REGISTRY.get(self.fn)
        if entry is None:
            raise KeyError(
                f"Fitness function '{self.fn}' is not registered. "
                f"Known: {sorted(MODEL_REGISTRY)}"
            )
        self.interval_kernel = entry.get("interval_kernel")
        self.scale_fn = entry.get("scale_fn")

    # --- Derived sampler / interval-algorithm pair ---------------------

    @property
    def sampler(self) -> str:
        """The registered sampler name for drawing scales under this model.

        If a sampler is explicitly set in the yaml (``sampler_override``),
        return that; otherwise derive from the ``octave`` flag:
        ``pE_step_octave`` for octave-equivalent (Theory) scales,
        ``pE_step`` for non-octave (Vocal/Instrumental) scales.
        """
        if self.sampler_override is not None:
            return self.sampler_override
        return "pE_step_octave" if self.octave else "pE_step"

    @property
    def interval_alg(self) -> str:
        """The pairwise-interval algorithm: 'circular' or 'first'.

        Returns 'circular' for octave-equivalent scales (all N*(N-1) cyclic
        pairwise intervals excluding the octave), or 'first' for non-octave
        scales (all N*(N+1)/2 intervals starting from the first note).
        """
        return "circular" if self.octave else "first"

    @property
    def param_names(self) -> List[str]:
        """List of parameter names for this fitness function (in dict order)."""
        return list(self.params.keys())

    @property
    def param_shape(self) -> List[int]:
        """Shape of the parameter grid: [n_values_for_param_1, ...].

        Each element is the number of discrete values for the corresponding
        parameter; the cartesian product of these shapes gives the total
        number of parameter combinations.
        """
        return [len(v) for v in self.params.values()]

    def param_combos(self) -> Iterator[Dict[str, Any]]:
        """Yield one dict per cartesian-product point on the grid."""
        if not self.params:
            yield {}
            return
        keys = list(self.params.keys())
        for values in product(*self.params.values()):
            yield dict(zip(keys, values))

    @property
    def n_combos(self) -> int:
        """Total number of parameter combinations on the cartesian grid.

        Equals the product of all param_shape elements; the number of
        distinct (params_flat_index) values.
        """
        n = 1
        for v in self.params.values():
            n *= len(v)
        return n

# ---------------------------------------------------------------------------
# Registry: function-name -> { "interval_kernel": ..., "scale_fn": ... }
# ---------------------------------------------------------------------------

MODEL_REGISTRY: Dict[str, Dict[str, Callable]] = {}


def register_kernel(name: str, *, kind: str = "interval"):
    """Decorator to register a fitness-function kernel under a name.

    `kind="interval"` -> kernel signature `(imax: int, **params) -> 1D array`
    `kind="scale"`    -> kernel signature `(scale_cents, **params) -> float`
    """
    if kind not in ("interval", "scale"):
        raise ValueError(f"Unknown kind: {kind!r}")

    def deco(fn: Callable) -> Callable:
        """Register the kernel function and return it unchanged."""
        entry = MODEL_REGISTRY.setdefault(name, {})
        if kind == "interval":
            entry["interval_kernel"] = fn
        else:
            entry["scale_fn"] = fn
        return fn

    return deco

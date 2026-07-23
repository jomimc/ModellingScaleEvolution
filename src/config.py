"""Project-wide configuration: paths, defaults, and YAML model loading.

This module is the single place where ``models.yaml`` is parsed and
where every other module learns about its filesystem paths, the
β grid, the MC sample sizes, and so on.  Three public
loaders, one composer:

  ``load_defaults(yaml_dict=None) -> Defaults``
      The ``defaults:`` block from yaml — β grid, nrep/n_scales/n_batches,
      cache dtype, etc.

  ``load_fitnesses(only=None) -> {name: FitnessFnSpec}``
      The ``fitness_functions:`` block — for each fitness function the python
      kernel name (``fn``), its parameter grid, an aggregator hint.

  ``load_hypotheses(only=None) -> {name: HypothesisSpec}``
      The ``hypotheses:`` block — sampler choice, octave flag, the
      ScaleType filter (if any).

  ``build_model(fitness_spec, hyp_spec) -> FitnessModel``
      Bind one fitness to one hypothesis to produce the runnable
      ``FitnessModel`` object used by every downstream stage.  The bound
      name ``{fitness}__{hyp}`` is the cache prefix throughout the
      pipeline.

  ``select_runs(fitness_names, hyp_names) -> [FitnessModel]``
      Convenience: cartesian product of two name lists, returned as
      built models.  Used by ``pipeline.py``'s ``_select``.

The ``compose = build_model`` alias at the bottom is kept for the
archived ``tools/validate_stage*.py`` scripts; new code uses the
``build_model`` name.

Yaml is the source of truth for which fitness × hypothesis combinations
exist.  To add a new fitness function: register its kernel under
``fitness_functions/`` and add a ``fitness_functions:`` entry to yaml.  To
add a new hypothesis: add a ``hypotheses:`` entry (and a sampler in
``scale_sampler.py`` if the existing samplers don't cover it).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

from fitness_functions import FitnessModel


# --- Paths ------------------------------------------------------------------
#
# These three roots are the pipeline's only filesystem/config anchors.  They
# are module-level so that a single `apply_path_overrides(...)` call (made once
# by `pipeline.py main()` from the `--config` / `--cache-dir` / `--data-dir`
# flags) redirects *every* downstream loader at once.  The mechanism has three
# halves, all required for the override to actually reach the code:
#   * the yaml loaders below take `path=None` and resolve it to the *live*
#     `DEFAULT_MODELS_YAML` at call time (never a def-time default),
#   * the cache/data roots are read live where used (`cache.stage_dir` and the
#     `scales`/`data` loaders do `import config; config.PATH_CACHE`, not
#     `from config import PATH_CACHE`), so a rebind here is seen immediately, and
#   * the roots are *seeded* from the `SCALEEVO_{CACHE_DIR,DATA_DIR,MODELS_YAML}`
#     environment variables at import time.  `apply_path_overrides` sets those
#     vars alongside the in-process rebind, so a child process (e.g. the C++
#     export scripts that `cpp_backend` shells out to) inherits the same roots
#     without every subprocess call having to forward the flags.  Without the
#     env-var seeding, a `--cache-dir` override would apply only to the parent
#     process, and the export subprocess would silently write to the default
#     `Cache/` — the class of bug this seeding closes.
# With the flags and env vars unset the values are exactly the historical
# defaults, so production behaviour — and the frozen `Cache/` — is unchanged.

PATH_PROJECT = Path(__file__).resolve().parent.parent
PATH_SRC = PATH_PROJECT / "src"

# Env-var seeds (see the note above): each falls back to the historical default
# when its variable is unset, so nothing changes for a plain `Cache/` run.
PATH_DATA = Path(os.environ.get("SCALEEVO_DATA_DIR") or (PATH_PROJECT / "Data"))
PATH_CACHE = Path(os.environ.get("SCALEEVO_CACHE_DIR") or (PATH_PROJECT / "Cache"))
DEFAULT_MODELS_YAML = Path(
    os.environ.get("SCALEEVO_MODELS_YAML") or (PATH_SRC / "models.yaml")
)


def apply_path_overrides(
    *,
    models: Optional[str] = None,
    cache_dir: Optional[str] = None,
    data_dir: Optional[str] = None,
) -> None:
    """Rebind the config/cache/data roots from CLI flags.

    Called once by ``pipeline.py main()`` before any stage runs.  Any
    argument left ``None`` keeps its current value.  This is how the
    ``--config`` / ``--cache-dir`` / ``--data-dir`` flags reach every
    loader without threading a path argument through each internal call
    site (see the note above ``PATH_PROJECT``).  Intended for reproducers
    and for the synthetic custom-scale-type toy, which point the pipeline
    at a temporary workspace; production leaves all three unset.

    Besides the in-process rebind, each override is exported to the matching
    ``SCALEEVO_*`` environment variable so that any child process inherits
    the same roots.  This is what makes the C++ export subprocesses (spawned
    by ``cpp_backend``) honour ``--cache-dir`` — without it they would import
    ``config`` fresh with the default ``Cache/`` and write to the wrong place.
    """
    global DEFAULT_MODELS_YAML, PATH_CACHE, PATH_DATA
    if models is not None:
        DEFAULT_MODELS_YAML = Path(models)
        os.environ["SCALEEVO_MODELS_YAML"] = str(DEFAULT_MODELS_YAML)
    if cache_dir is not None:
        PATH_CACHE = Path(cache_dir)
        os.environ["SCALEEVO_CACHE_DIR"] = str(PATH_CACHE)
    if data_dir is not None:
        PATH_DATA = Path(data_dir)
        os.environ["SCALEEVO_DATA_DIR"] = str(PATH_DATA)
    # The scales-config cache keys on the yaml path string, so a new path is a
    # fresh entry; clear anyway in case the same path's contents changed.
    _scales_config_cached.cache_clear()

IMAX = 1250  # cents grid for interval-table kernels (slightly above one octave)

# Canonical axis-0 order for the null-distribution .npy files in
# Cache/nulls/.  Defined here (not in nulls/) so downstream code can
# read the arrays without importing the nulls package.
LLR_FITNESS_ORDER: tuple[str, ...] = (
    "H_GFO", "H_GP", "H_HP", "I_BE", "I_HK", "I_SE",
)


# --- Defaults loaded from YAML's `defaults:` block --------------------------

@dataclass
class Defaults:
    """Run-wide defaults read from ``models.yaml``'s ``defaults:`` block.

    These are the knobs whose values most affect MC noise and runtime:

    * ``n_ints``: scale sizes to estimate Z' for.  Filtering happens
      downstream per (hypothesis, ScaleType).
    * ``beta_min`` / ``beta_max`` / ``beta_n`` / ``beta_scale``: β grid.
      Use ``beta_grid()`` to materialise it.
    * ``beta_n_active``: optional truncation; preserves the legacy
      log-spaced step so it stays bit-identical to ``BETA_ARR[:n_active]``.
    * ``nrep`` / ``n_scales`` / ``n_batches``: MC sizing.  Total samples
      per (β, params, n_ints, hypothesis) cell are
      ``nrep × n_scales × n_batches``.
    * ``cache_dtype``: dtype for batch outputs (float32 by default —
      Z' has enough MC noise that float32 is plenty).
    """
    n_ints: List[int] = field(default_factory=lambda: list(range(4, 13)))
    beta_min: float = 1e-2
    beta_max: float = 1e4
    beta_n: int = 101
    # When set, truncate the β grid to its first `beta_n_active` values
    # *without* changing the legacy step (log10 increments of 0.06 on
    # the 1e-2..1e4 grid).  This keeps the grid bit-identical to the
    # legacy `BETA_ARR[:n_active]` while reducing compute.
    beta_n_active: Optional[int] = None
    beta_scale: str = "log"
    cache_dtype: str = "float32"
    nrep: int = 1000
    n_scales: int = 1000
    n_batches: int = 200
    aggregator: str = "mean"

    def beta_grid(self) -> np.ndarray:
        """Build the inverse-temperature (β) grid for the Monte Carlo sweep.

        Returns a 1-D array of β values, either log-spaced or linearly spaced
        depending on ``beta_scale`` (default "log"). If ``beta_n_active`` is
        set, the grid is truncated to its first ``beta_n_active`` entries,
        preserving the legacy step width.
        """
        if self.beta_scale == "log":
            grid = np.logspace(
                np.log10(self.beta_min), np.log10(self.beta_max), self.beta_n
            )
        else:
            grid = np.linspace(self.beta_min, self.beta_max, self.beta_n)
        if self.beta_n_active is not None:
            grid = grid[: self.beta_n_active]
        return grid


# --- YAML loader ------------------------------------------------------------

def _expand_range(spec: Any) -> List[Any]:
    """Allow `[a, b, ..., c]` shorthand?  For now: lists pass through."""
    if isinstance(spec, list):
        return spec
    if isinstance(spec, dict) and {"min", "max", "n"} <= spec.keys():
        scale = spec.get("scale", "linear")
        if scale == "log":
            return list(np.logspace(np.log10(spec["min"]), np.log10(spec["max"]), spec["n"]))
        return list(np.linspace(spec["min"], spec["max"], spec["n"]))
    raise ValueError(f"Unsupported parameter spec: {spec!r}")


def load_yaml(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load the models.yaml configuration file.

    Reads and parses the YAML file at ``path`` (or ``DEFAULT_MODELS_YAML``
    if ``path`` is None). The config defines the fitness functions, hypotheses,
    scales, melodic parameters, and Monte Carlo defaults for the pipeline.

    Path=None resolves to the *live* DEFAULT_MODELS_YAML (which
    ``apply_path_overrides`` may have rebound), not a def-time default.
    """
    with open(path if path is not None else DEFAULT_MODELS_YAML) as fh:
        return yaml.safe_load(fh)


def load_defaults(yaml_dict: Optional[Dict[str, Any]] = None) -> Defaults:
    """Parse the ``defaults:`` block from models.yaml into a Defaults object.

    Returns run-wide configuration: the β grid, Monte Carlo sample sizes
    (nrep, n_scales, n_batches), cache dtype, and the n_ints values to
    estimate Z for. If ``yaml_dict`` is None, it is loaded from
    DEFAULT_MODELS_YAML.
    """
    yaml_dict = yaml_dict or load_yaml()
    d = yaml_dict.get("defaults", {})
    betas = d.get("betas", {})
    n_active = betas.get("n_active")
    return Defaults(
        n_ints=d.get("n_ints", list(range(4, 13))),
        beta_min=float(betas.get("min", 1e-2)),
        beta_max=float(betas.get("max", 1e4)),
        beta_n=int(betas.get("n", 101)),
        beta_n_active=None if n_active is None else int(n_active),
        beta_scale=betas.get("scale", "log"),
        cache_dtype=d.get("cache_dtype", "float32"),
        nrep=d.get("nrep", 1000),
        n_scales=d.get("n_scales", 1000),
        n_batches=d.get("n_batches", 200),
        aggregator=d.get("aggregator", "mean"),
    )


# --- Fitness-function specs -------------------------------------------------

@dataclass
class FitnessFnSpec:
    """One entry from the yaml `fitness_functions:` block."""
    name: str
    fn: str
    params: Dict[str, List[Any]] = field(default_factory=dict)
    aggregator: str = "mean"
    description: str = ""
    enabled: bool = True


def load_fitnesses(
    path: Optional[Path] = None,
    only: Optional[List[str]] = None,
    include_disabled: bool = False,
) -> Dict[str, FitnessFnSpec]:
    """Read the `fitness_functions:` block from yaml."""
    yaml_dict = load_yaml(path)
    out: Dict[str, FitnessFnSpec] = {}
    for name, spec in yaml_dict.get("fitness_functions", {}).items():
        if only is not None and name not in only:
            continue
        enabled = spec.get("enabled", True)
        if not enabled and not include_disabled:
            continue
        params = {k: _expand_range(v) for k, v in spec.get("params", {}).items()}
        out[name] = FitnessFnSpec(
            name=name,
            fn=spec["fn"],
            params=params,
            aggregator=spec.get("aggregator", "mean"),
            description=spec.get("description", ""),
            enabled=enabled,
        )
    return out


# --- Hypothesis specs -------------------------------------------------------

@dataclass
class HypothesisSpec:
    """One entry from the yaml `hypotheses:` block.

    A hypothesis defines the reference measure P_I(S) under which the
    log-likelihood ratio is evaluated.  When ``sampler`` is None the
    octave-derived default applies (``pE_step_octave`` for octave-true
    hypotheses, ``pE_step`` for octave-false).
    """
    name: str
    octave: bool = False
    sampler: Optional[str] = None
    sampler_kwargs: Dict[str, Any] = field(default_factory=dict)
    target_scale_type: Optional[str] = None
    description: str = ""
    enabled: bool = True


def load_hypotheses(
    path: Optional[Path] = None,
    only: Optional[List[str]] = None,
    include_disabled: bool = False,
) -> Dict[str, HypothesisSpec]:
    """Read the `hypotheses:` block from yaml."""
    yaml_dict = load_yaml(path)
    out: Dict[str, HypothesisSpec] = {}
    for name, spec in yaml_dict.get("hypotheses", {}).items():
        if only is not None and name not in only:
            continue
        enabled = spec.get("enabled", True)
        if not enabled and not include_disabled:
            continue
        if "interval_alg" in spec:
            raise ValueError(
                f"hypothesis {name!r}: 'interval_alg' is no longer accepted; "
                f"it is derived from 'octave:'"
            )
        sampler = spec.get("sampler")
        sampler_kwargs = dict(spec.get("sampler_kwargs", {}))
        if sampler_kwargs and sampler is None:
            raise ValueError(
                f"hypothesis {name!r}: 'sampler_kwargs' set but 'sampler' is not. "
                f"Specify 'sampler:' explicitly when overriding kwargs."
            )
        target_st = spec.get("target_scale_type")
        valid = valid_scale_types(path)
        if target_st is not None and target_st not in valid:
            raise ValueError(
                f"hypothesis {name!r}: target_scale_type={target_st!r} "
                f"must be one of {valid}."
            )
        out[name] = HypothesisSpec(
            name=name,
            octave=bool(spec.get("octave", False)),
            sampler=sampler,
            sampler_kwargs=sampler_kwargs,
            target_scale_type=target_st,
            description=spec.get("description", ""),
            enabled=enabled,
        )
    return out


# --- Scale input data (yaml `scales:` block) ---------------------------------

_VALID_R_SOURCES = ("empirical", "fixed_1200")


@dataclass
class ScaleTypeSpec:
    """One entry from the yaml `scales.types:` block.

    ``file`` is relative to ``PATH_DATA``. ``octave`` and ``r_source``
    describe how the compute layer should treat this ScaleType (task 04
    wires this dispatch in; task 03 only defines the schema).
    """
    name: str
    file: str          # relative to PATH_DATA
    octave: bool
    r_source: str       # 'empirical' | 'fixed_1200'


@dataclass
class ScalesConfig:
    """The yaml `scales:` block: the master corpus + per-type slices."""
    master: str                        # relative to PATH_DATA
    types: Dict[str, ScaleTypeSpec]


@lru_cache(maxsize=8)
def _scales_config_cached(path_str: str) -> ScalesConfig:
    """Parse + validate the `scales:` block once per yaml path.

    Memoised because the compute layer's type dispatch (``octave_for`` /
    ``r_source_for`` / ``scale_type_names``) reads it in inner loops, and
    re-parsing the yaml each time would be wasteful.  Keyed on the path
    string; ``apply_path_overrides`` clears the cache when a root is
    rebound.  A config defines *its own* set of ScaleType names — no
    fixed allowlist is imposed here, which is what lets a custom config
    introduce arbitrary types (the whole point of task 04).
    """
    yaml_dict = load_yaml(Path(path_str))
    spec = yaml_dict.get("scales", {})
    types: Dict[str, ScaleTypeSpec] = {}
    for name, t in spec.get("types", {}).items():
        r_source = t.get("R_source")
        if r_source not in _VALID_R_SOURCES:
            raise ValueError(
                f"scales.types.{name}: R_source={r_source!r} must be one of "
                f"{_VALID_R_SOURCES}."
            )
        types[name] = ScaleTypeSpec(
            name=name,
            file=t["file"],
            octave=bool(t.get("octave", False)),
            r_source=r_source,
        )
    return ScalesConfig(master=spec["master"], types=types)


def load_scales_config(path: Optional[Path] = None) -> ScalesConfig:
    """Read the `scales:` block from yaml (cached; honours path overrides)."""
    return _scales_config_cached(str(path if path is not None else DEFAULT_MODELS_YAML))


# --- Scale-type dispatch (the single source of truth for the compute layer) --

def _scale_type_spec(scale_type: str) -> ScaleTypeSpec:
    types = load_scales_config().types
    if scale_type not in types:
        raise ValueError(
            f"unknown scale_type {scale_type!r}; configured types are "
            f"{tuple(types)} (see the `scales:` block in models.yaml)."
        )
    return types[scale_type]


def scale_type_names() -> Tuple[str, ...]:
    """Configured ScaleType names, in yaml order (e.g. Vocal, Instrumental, Theory)."""
    return tuple(load_scales_config().types)


def valid_scale_types(path: Optional[Path] = None) -> Tuple[str, ...]:
    """Configured ScaleTypes plus the ``"All"`` pooled-aggregate pseudo-type."""
    return ("All",) + tuple(load_scales_config(path).types)


def octave_for(scale_type: str) -> bool:
    """Is this ScaleType octave-equivalent (reference range R fixed to 1200)?"""
    return _scale_type_spec(scale_type).octave


def r_source_for(scale_type: str) -> str:
    """How the samplers draw the reference range R for this ScaleType.

    ``"fixed_1200"`` (octave types) or ``"empirical"`` (bootstrap R|N from
    that type's own scales).
    """
    return _scale_type_spec(scale_type).r_source


def scale_types_with_octave(octave: bool) -> Tuple[str, ...]:
    """Configured ScaleTypes whose ``octave`` flag equals ``octave``, in yaml order.

    Replaces the hard-coded ``{False: ("Vocal", "Instrumental"), True:
    ("Theory",)}`` map used by the MH normalisation (one MH reference per
    octave-ness, spanning all types that share it).
    """
    return tuple(
        name for name, s in load_scales_config().types.items() if s.octave == octave
    )


# --- Build a runnable model from (fitness, hypothesis) -------------------------

def build_model(fitness: FitnessFnSpec, hyp: HypothesisSpec) -> FitnessModel:
    """Bind one fitness-function spec to one hypothesis spec, producing a
    runnable `FitnessModel`.

    The bound name is ``f"{fitness.name}__{hyp.name}"`` and is used as
    the cache-file prefix throughout the pipeline.
    """
    desc = ""
    if fitness.description and hyp.description:
        desc = f"{fitness.description}  ×  {hyp.description}"
    elif fitness.description or hyp.description:
        desc = fitness.description or hyp.description
    return FitnessModel(
        name=f"{fitness.name}__{hyp.name}",
        fn=fitness.fn,
        octave=hyp.octave,
        params=fitness.params,
        aggregator=fitness.aggregator,
        enabled=fitness.enabled and hyp.enabled,
        description=desc,
        sampler_override=hyp.sampler,
        sampler_kwargs=hyp.sampler_kwargs,
        target_scale_type=hyp.target_scale_type,
        fitness_name=fitness.name,
        hypothesis_name=hyp.name,
    )


# --- Backward-compat shim ---------------------------------------------------

def load_models(
    path: Optional[Path] = None,
    only: Optional[List[str]] = None,
    include_disabled: bool = False,
) -> List[FitnessModel]:
    """Compose every (fitness × hypothesis) pair into a list of `FitnessModel`s.

    ``only``: optional list of composed names (``{fitness}__{hyp}``) to keep.
    ``include_disabled``: include pairs where either side is disabled.
    """
    fitnesses = load_fitnesses(path, include_disabled=include_disabled)
    hyps = load_hypotheses(path, include_disabled=include_disabled)
    out: List[FitnessModel] = []
    for fitness in fitnesses.values():
        for hyp in hyps.values():
            composed = build_model(fitness, hyp)
            if only is not None and composed.name not in only:
                continue
            if not include_disabled and not composed.enabled:
                continue
            out.append(composed)
    return out


# Helper for pipeline.py: produce composed FitnessModels from explicit lists.

def select_runs(
    fitness_names: List[str],
    hypothesis_names: List[str],
    path: Optional[Path] = None,
    include_disabled: bool = True,
) -> List[FitnessModel]:
    """Compose FitnessModels for the explicit Cartesian product of the
    given fitness-function names × hypothesis names.

    Raises with a clear error if any name is unknown.
    """
    fitnesses = load_fitnesses(path, include_disabled=True)
    hyps = load_hypotheses(path, include_disabled=True)
    out: List[FitnessModel] = []
    for cn in fitness_names:
        if cn not in fitnesses:
            raise KeyError(
                f"Unknown fitness-function {cn!r}. "
                f"Known: {sorted(fitnesses)}.  "
                f"See `pipeline.py list-fitness`."
            )
        for hn in hypothesis_names:
            if hn not in hyps:
                raise KeyError(
                    f"Unknown hypothesis {hn!r}. "
                    f"Known: {sorted(hyps)}.  "
                    f"See `pipeline.py list-hypotheses`."
                )
            out.append(build_model(fitnesses[cn], hyps[hn]))
    return out


# Backward-compat alias for archived validation scripts. New code uses
# `build_model`; this keeps `tools/validate_stage*.py` runnable without
# touching them.
compose = build_model

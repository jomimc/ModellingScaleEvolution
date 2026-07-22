"""Loaders for legacy HPC artifacts under ``MinimalFigs/Precompute/CostFn/``.

The legacy ``AverageLikeNorm_Model/<model>_<txt>_<n>.npy`` arrays hold the
mean of ``exp(-β·fitness)`` over q-samples — i.e. **Z** in linear space, not
log Z.  Two structural layouts exist (see
``ModellingScaleEvolution/Src/evaluate_models.py::unpack_likelihood_arrays``):

  HI models (harmonicity / interference):
      shape = (n_β, 2 [ints_type], 2 [transform], *legacy_params)
      axis 1: 'I' (step intervals only) vs 'A' (all-pairwise)
      axis 2: 'CF1' = -fitness  vs  'CF2' = 1/(1+fitness)
      canonical slice: (A, CF1) = ``arr[:, 1, 0, ...]``

  Info models (C_NI, C_CI):
      shape = (n_β, 2 [ints_type], *legacy_params)
      no transform axis (info functions are already fitnesses)
      canonical slice: A = ``arr[:, 1, ...]``

Legacy parameter grids (from
``ModellingScaleEvolution/Src/cost_functions.py::get_model_params``) are
super-grids of the current YAML's param grids — each YAML value appears
in the legacy grid, so we just np.take by the matching indices.

The single exception is H_GP, whose legacy file has an extra ``N`` axis
of size 1 (legacy ``N_ARR=[1]``) before the W axis; we squeeze it.

Cells where the legacy stored ``+inf`` (high-β overflow into linear
Z > exp(709)) remain ``+inf`` here and are masked downstream by the
validator.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from config import PATH_PROJECT, load_defaults
from fitness_functions import FitnessModel


LEGACY_DIR = (
    PATH_PROJECT / "MinimalFigs" / "Precompute" / "CostFn" / "AverageLikeNorm_Model"
)

# interval_alg -> filename token
_TXT_MAP = {"circular": "octave", "first": "1250"}


# --- Legacy param grids ----------------------------------------------------
# Hardcoded copies of the arrays defined in
# ModellingScaleEvolution/Src/cost_functions.py.  These determined the
# index ordering of every cached .npy file; mutating them here would
# silently mismatch the cache.

_LEGACY_W      = list(range(2, 42, 2))                              # 20
_LEGACY_M      = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75,
                  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20]  # 22
_LEGACY_RA     = ["rel", "abs"]                                      # 2

_LEGACY_HP_N   = list(range(3, 41))                                  # 38
_LEGACY_HP_RHO = [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20] # 15

_LEGACY_I_N    = list(range(2, 21)) + [50, 100, 200]                 # 22
_LEGACY_I_RHO  = [0, 1, 2, 3, 5, 10, 20]                             # 7
_LEGACY_I_F0   = [50, 100, 200, 500, 1000]                           # 5

# Per-model legacy param grids, **in the same axis order as the YAML
# FitnessModel.params dict** (i.e. the order of trailing axes after we've
# stripped the structural prefix and any squeezed axes).
_LEGACY_PARAM_GRIDS = {
    "H_GP":   [_LEGACY_W],          # N axis (size 1) is squeezed below
    "H_GFO":  [_LEGACY_W],
    "H_GFIF": [_LEGACY_W],
    "H_GOCT": [_LEGACY_W],
    "H_HP":   [_LEGACY_HP_N, _LEGACY_HP_RHO],
    "I_HK":   [_LEGACY_I_N, _LEGACY_I_RHO, _LEGACY_I_F0],
    "I_SE":   [_LEGACY_I_N, _LEGACY_I_RHO, _LEGACY_I_F0],
    "I_BE":   [_LEGACY_I_N, _LEGACY_I_RHO, _LEGACY_I_F0],
    "C_NI":   [_LEGACY_W],
    "C_CI":   [_LEGACY_RA, _LEGACY_M],
}

# Info models drop the transform axis.
_INFO_MODELS = {"C_NI", "C_CI"}


# --- Helpers ---------------------------------------------------------------

def _match_indices(yaml_values, legacy_values) -> List[int]:
    """For each value in ``yaml_values``, return its index in ``legacy_values``.

    Uses ``np.isclose`` for floats and equality for everything else.
    Raises ``KeyError`` with a clear message if any YAML value is missing.
    """
    indices: List[int] = []
    for v in yaml_values:
        if isinstance(v, (int, float, np.floating, np.integer)):
            for i, lv in enumerate(legacy_values):
                if isinstance(lv, (int, float, np.floating, np.integer)) \
                        and np.isclose(float(v), float(lv), atol=1e-9, rtol=0):
                    indices.append(i)
                    break
            else:
                raise KeyError(
                    f"YAML value {v!r} not found in legacy grid "
                    f"{legacy_values!r}; add it or remove the YAML entry"
                )
        else:
            if v in legacy_values:
                indices.append(legacy_values.index(v))
            else:
                raise KeyError(
                    f"YAML value {v!r} not found in legacy grid {legacy_values!r}"
                )
    return indices


# --- Public API ------------------------------------------------------------

def legacy_log_z(model: FitnessModel, n_ints: int) -> np.ndarray:
    """Return ``log Z'(β, *yaml_param_shape)`` from the legacy cache.

    Slices the (A, CF1) cell (or (A,) for info models), squeezes H_GP's
    size-1 ``N`` axis, then takes the YAML-subset along each param axis.

    Cells where the legacy stored ``+inf`` (high-β overflow) remain
    ``+inf`` here.
    """
    if model.interval_alg not in _TXT_MAP:
        raise ValueError(
            f"interval_alg must be one of {sorted(_TXT_MAP)}; "
            f"got {model.interval_alg!r}"
        )
    # Legacy Z was computed against the pE_step / pE_step_octave reference
    # only.  Any hypothesis with a different sampler (e.g. the harmony-only
    # `uniform_simplex_constrained` ones) would silently mismatch.
    if model.sampler_override is not None:
        raise NotImplementedError(
            f"legacy Z is not available for {model.name!r}: "
            f"sampler={model.sampler!r} differs from the legacy "
            f"pE_step / pE_step_octave reference.  Use z_source='cpp' or "
            f"'python' once those caches are populated."
        )
    fitness = model.fitness_name or model.name
    txt = _TXT_MAP[model.interval_alg]
    path = LEGACY_DIR / f"{fitness}_{txt}_{n_ints}.npy"
    if not path.exists():
        raise FileNotFoundError(
            f"no legacy normalizer for ({model.name}, fitness={fitness}, "
            f"interval_alg={model.interval_alg}, n_ints={n_ints}) "
            f"— expected at {path}"
        )

    arr = np.load(path)
    defaults = load_defaults()
    if arr.shape[0] != defaults.beta_n:
        raise ValueError(
            f"legacy {path.name} has n_β = {arr.shape[0]} but YAML defaults "
            f"specify {defaults.beta_n}"
        )
    # Honour beta_n_active: downstream stages use defaults.beta_grid() which
    # is already truncated to n_active, so logZ must match.
    n_active = defaults.beta_n_active
    if n_active is not None:
        arr = arr[:n_active]

    # Strip structural axes (ints_type, transform).
    if fitness in _INFO_MODELS:
        if arr.shape[1] != 2:
            raise ValueError(
                f"legacy {path.name} has ints_type axis size {arr.shape[1]}; "
                f"expected 2 for info model"
            )
        sliced = arr[:, 1, ...]                                 # (n_β, *params)
    else:
        if arr.shape[1:3] != (2, 2):
            raise ValueError(
                f"legacy {path.name} has axes 1..2 = {arr.shape[1:3]}; "
                f"expected (2, 2) for HI model"
            )
        sliced = arr[:, 1, 0, ...]                              # (n_β, *params)

    # H_GP: squeeze the legacy N axis (size 1).
    if fitness == "H_GP":
        if sliced.ndim < 3 or sliced.shape[1] != 1:
            raise ValueError(
                f"H_GP legacy expected leading N axis of size 1, "
                f"got shape {sliced.shape}"
            )
        sliced = sliced[:, 0, ...]                              # (n_β, *params)

    sliced = sliced.astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_z = np.log(sliced)

    # Apply YAML→legacy index mapping per param axis.
    if fitness not in _LEGACY_PARAM_GRIDS:
        raise NotImplementedError(
            f"no legacy param-grid declared for fitness {fitness!r}; "
            f"add it to _LEGACY_PARAM_GRIDS in legacy.py"
        )
    legacy_grids = _LEGACY_PARAM_GRIDS[fitness]
    yaml_grids = list(model.params.values())
    yaml_names = list(model.params.keys())

    if len(legacy_grids) != len(yaml_grids):
        raise NotImplementedError(
            f"{model.name}: {len(legacy_grids)} legacy param axes vs "
            f"{len(yaml_grids)} YAML axes; declare alignment explicitly"
        )
    if log_z.ndim - 1 != len(legacy_grids):
        raise ValueError(
            f"{model.name}: log_z has {log_z.ndim - 1} param axes but "
            f"_LEGACY_PARAM_GRIDS declares {len(legacy_grids)}"
        )

    for axis, (yaml_vals, legacy_vals, name) in enumerate(
        zip(yaml_grids, legacy_grids, yaml_names)
    ):
        try:
            idx = _match_indices(yaml_vals, legacy_vals)
        except KeyError as e:
            raise KeyError(f"{model.name}.{name}: {e}") from None
        log_z = np.take(log_z, idx, axis=axis + 1)

    expected = tuple(model.param_shape)
    if tuple(log_z.shape[1:]) != expected:
        raise RuntimeError(
            f"{model.name}: post-mapping shape {log_z.shape[1:]} != "
            f"YAML param_shape {expected}"
        )

    return log_z


def read_current_log_z(
    model: FitnessModel, n_ints: int, *, sampler: Optional[str] = None,
    cache_stage: str = "Z",
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], int, int]:
    """Read pooled ``log Z'`` + SE from a Z cache (no computation).

    ``cache_stage`` selects the cache root: ``"Z"`` for the Python MC
    sampler (default), ``"Z_cpp"`` for the C++ kernel.  The on-disk
    layout is the same: one directory per (model, n_ints) holding
    ``batch_b*.npy`` files.

    Returns ``(mean, se, K, N_total)``.  ``(None, None, 0, 0)`` if no
    batches exist.
    """
    from cache import stage_dir
    from normalization.z_estimator import _list_batches, _pool_logZ

    base = stage_dir(cache_stage)
    d = base / f"{model.name}__n{n_ints}"
    batches = _list_batches(d)
    if not batches:
        return None, None, 0, 0

    arrs = []
    Ns = []
    for path, _b, r, s in batches:
        arrs.append(np.load(path))
        Ns.append(r * s)
    arr = np.stack(arrs, axis=0).astype(np.float64)
    N_b = np.asarray(Ns, dtype=np.int64)
    mean, se = _pool_logZ(arr, N_b)
    return mean, se, len(batches), int(N_b.sum())


def read_current_log_z_half(
    model: FitnessModel, n_ints: int, *, cache_stage: str = "Z",
) -> Optional[np.ndarray]:
    """Pool only the first ⌊K/2⌋ Z' batches; return pooled mean (no SE).

    Used by the compare half-vs-full QC diagnostic — a distribution-free
    sanity check on batch convergence that complements the pooled SE
    (which can underestimate uncertainty when the per-batch log Z'
    distribution is long-tailed). Returns ``None`` if fewer than 2
    batches exist (no half pool meaningful).

    Mirrors ``read_current_log_z`` but truncates the batch list before
    pooling. Same on-disk layout (``Z`` for the Python MC sampler,
    ``Z_cpp`` for the C++ kernel).
    """
    from cache import stage_dir
    from normalization.z_estimator import _list_batches, _pool_logZ

    base = stage_dir(cache_stage)
    d = base / f"{model.name}__n{n_ints}"
    batches = _list_batches(d)
    K = len(batches)
    if K < 2:
        return None
    K_half = max(1, K // 2)
    arrs = []
    Ns = []
    for path, _b, r, s in batches[:K_half]:
        arrs.append(np.load(path))
        Ns.append(r * s)
    arr = np.stack(arrs, axis=0).astype(np.float64)
    N_b = np.asarray(Ns, dtype=np.int64)
    mean, _se = _pool_logZ(arr, N_b)
    return mean

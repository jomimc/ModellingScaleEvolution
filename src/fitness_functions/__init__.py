"""Fitness-function package.

Importing this package side-effects the registration of every built-in
kernel into `MODEL_REGISTRY` (see `base.register_kernel`). External
code imports via `from fitness_functions import FitnessModel, MODEL_REGISTRY`
and looks up kernels by name through that registry.

To add a new fitness function: drop a file in this directory whose kernels
are decorated with `@register_kernel("name")`, add a side-effect import
for the new file below, and reference `fn: name` in `models.yaml`.
"""
from .base import FitnessModel, MODEL_REGISTRY, register_kernel
from .intervals import get_all_ints, lookup_table

# Side-effect imports: each submodule decorates its kernels with
# `@register_kernel`, populating MODEL_REGISTRY.
from . import complexity  # noqa: F401
from . import harmonicity  # noqa: F401
from . import interference  # noqa: F401

__all__ = [
    "FitnessModel",
    "MODEL_REGISTRY",
    "register_kernel",
    "get_all_ints",
    "lookup_table",
]

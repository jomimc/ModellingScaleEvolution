"""Shared loaders for canonical Melody parameters from models.yaml.

Two public functions:

- ``load_canonical_is_params()`` — ``{"sigma": float, "L": float}``
  (unchanged: same as the original loader in ``z_h_is.py``, kept there
  for backward compatibility but now calls through to here).
- ``load_canonical_m_params()`` — ``{"sigma": float, "L": float, "I0": float}``
  (full canonical Melody PMF parameters; needed by MH_simplex and any
  consumer that wants to construct P_M = IS·MC sum-normalised PMF).

Both raise ``RuntimeError`` with a clear "run melody-fit" message if the
``melody.canonical`` block in models.yaml is absent or incomplete.
"""
from __future__ import annotations

from typing import Dict


def _load_canonical_block(required_keys: list[str]) -> dict:
    """Read ``melody.canonical`` and verify the listed keys are present.

    Centralises the yaml-read + missing-key check so both loaders share
    one implementation.
    """
    from config import load_yaml
    y = load_yaml()
    canonical = (y or {}).get("melody", {}).get("canonical") or {}
    missing = [k for k in required_keys if canonical.get(k) is None]
    if missing:
        raise RuntimeError(
            f"melody.canonical is missing required field(s) {missing} in "
            f"models.yaml.  Run `pipeline.py melody-fit` and paste the "
            f"printed values into the `melody.canonical` block."
        )
    return canonical


def load_canonical_is_params() -> Dict[str, float]:
    """Read ``melody.canonical.{sigma, L}`` from ``models.yaml``.

    Returns
    -------
    dict with keys ``"sigma"`` and ``"L"``.

    Raises
    ------
    RuntimeError
        If the block or either key is absent.
    """
    canonical = _load_canonical_block(["sigma", "L"])
    return {"sigma": float(canonical["sigma"]), "L": float(canonical["L"])}


def load_canonical_m_params() -> Dict[str, float]:
    """Read ``melody.canonical.{sigma, L, I0}`` from ``models.yaml``.

    Returns
    -------
    dict with keys ``"sigma"``, ``"L"``, and ``"I0"``.

    Raises
    ------
    RuntimeError
        If the block or any required key is absent.
    """
    canonical = _load_canonical_block(["sigma", "L", "I0"])
    return {
        "sigma": float(canonical["sigma"]),
        "L":     float(canonical["L"]),
        "I0":    float(canonical["I0"]),
    }

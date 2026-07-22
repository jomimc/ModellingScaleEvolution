"""Loaders for empirical scale data and the step-interval prior P_E(I_S).

The three source datasets (DaMuSc, Steven, Garland) live as pre-merged
pickles in `Data/` (one per source, columns already aligned with
`prepare_datasets.process_damusc`).  This module concatenates them,
adds the derived columns the analysis needs, and caches the result.

Ported behaviour from `ModellingScaleEvolution/Src/scales_io.py::load_all_data`
and the small helpers in `scales_utils.py` it depends on.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from cache import load_or_compute
from config import PATH_DATA
from log import info, stage


SOURCE_PICKLES = ("damusc", "steven", "garland")


# --- Small helpers (inlined from scales_utils) ------------------------------

def _identify_scale_type(instrument) -> str | None:
    if isinstance(instrument, str):
        if instrument == "":
            return "Theory"
        if instrument == "Voice":
            return "Vocal"
        return "Instrumental"
    return None


def _scale_range(scale) -> float:
    return float(np.max(scale) - np.min(scale))


def _int_min(ints) -> float:
    return float(min(ints)) if len(ints) else float("nan")


def _int_max(ints) -> float:
    return float(max(ints)) if len(ints) else float("nan")


# Region-rename map ported from scales_utils.rename_regions; only normalises
# region codes used downstream by regional weighting.
_REGION_KEY = {
    "Europe": "Eu", "Western": "Eu",
    "South America": "SA", "Latin America": "SA", "SA": "SA",
    "North America": "NA", "NA": "NA",
    "Africa": "Af",
    "Southeast Asia": "SEA", "South East Asia": "SEA",
    "South Asia": "SAs",
    "Central Asia": "CA", "CA": "CA",
    "East Asia": "EA", "EA": "EA",
    "Oceania": "IP", "IP": "IP", "Au": "Oc",
    "Middle East": "ME",
    "Circumpolar": "Ci", "Ci": "Ci",
}


def _rename_regions(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Region"] = df["Region"].map(lambda r: _REGION_KEY.get(r, r))
    df["Region"] = df["Region"].apply(lambda r: {"IP": "Oc", "Au": "Oc"}.get(r, r))
    if "Country" in df.columns:
        df.loc[df["Country"] == "Khmu", "Region"] = "SEA"
        df.loc[df["Country"] == "Indonesia", "Region"] = "SEA"
    return df


# --- Upstream-data errata --------------------------------------------------
#
# Corrections to known errors in the source pickles.  We can't push these
# fixes back into `prepare_datasets.py` per CLAUDE.md (that code is frozen),
# so they live here, applied once at build time inside `_build_all_scales`.
#
# Each entry pins the original (buggy) Ints array verbatim, so the fix is
# idempotent: if the source data is ever corrected upstream, the match will
# silently fail and the patch becomes a no-op.

_INTS_ERRATA: dict = {
    # "Horns" (Dem. Rep. Congo, Aerophone).  The source dataset stored
    # *tonic intervals* (cumulative scale degrees from the tonic) in the
    # "Ints" column instead of step intervals.  Stored Ints sum to 5150
    # cents (4+ octaves), which surfaced as the Instrumental N=5 outlier
    # in `preflight_R_by_N.py`.  Treating the stored values as tonic
    # intervals and re-differencing gives plausible step sizes
    # (max ~ 293 cents) and a 1510-cent scale range.
    "M0025": {
        "bad_ints": [599, 813, 1011, 1217, 1510],
        "fixed_ints": [599, 214, 198, 206, 293],
        "fixed_scale": [0, 599, 813, 1011, 1217, 1510],
        "note": "tonic intervals mistakenly stored as step intervals",
    },
}


def _apply_ints_errata(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the corrections in `_INTS_ERRATA` to matching rows.

    Idempotent: matches on the verbatim buggy Ints array, so re-running
    after a fix has been applied is a no-op.  If the source data ever
    gets corrected upstream, the patch will likewise silently skip.
    """
    if "ScaleID" not in df.columns:
        return df
    for scale_id, fix in _INTS_ERRATA.items():
        mask = df["ScaleID"] == scale_id
        if not mask.any():
            continue
        for idx in df.index[mask]:
            current = list(df.at[idx, "Ints"])
            if current != fix["bad_ints"]:
                continue
            df.at[idx, "Ints"] = list(fix["fixed_ints"])
            df.at[idx, "Scale"] = list(fix["fixed_scale"])
            info(
                f"applied errata to scale {scale_id}: step intervals "
                f"rewritten ({fix['note']})"
            )
    return df


# --- Public loaders ---------------------------------------------------------

def _build_all_scales() -> pd.DataFrame:
    """Concatenate the three source pickles, apply errata, add derived columns."""
    frames = []
    for name in SOURCE_PICKLES:
        path = PATH_DATA / f"dataset_{name}.pkl"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing source pickle: {path}.  Run `pipeline.py prepare`"
                f" with all three source pickles available under {PATH_DATA}."
            )
        info(f"reading empirical scales from {path.name}")
        frames.append(pd.read_pickle(path))

    df = pd.concat(frames, ignore_index=True)
    df = _apply_ints_errata(df)
    df["ScaleType"] = df["Instrument"].apply(_identify_scale_type)
    df["n_notes"] = df["Scale"].apply(len)
    df["n_ints"] = df["n_notes"] - 1
    df["scale_range"] = df["Scale"].apply(_scale_range)
    df["int_min"] = df["Ints"].apply(_int_min)
    df["int_max"] = df["Ints"].apply(_int_max)
    df["int_mean"] = df["Ints"].apply(np.mean)
    df["int_std"] = df["Ints"].apply(np.std)
    df = _rename_regions(df)
    df = df.loc[df["n_ints"] > 0].reset_index(drop=True)
    return df


def load_all_scales(redo: bool = False) -> pd.DataFrame:
    """Return the merged empirical-scales DataFrame, caching to `_cache/empirical/`."""
#   with stage("io.load_all_scales"):
    return load_or_compute(
        "empirical", "all_scales",
        _build_all_scales,
        redo=redo, ext="pkl",
    )


_STEP_KDE_CACHE: Tuple[np.ndarray, np.ndarray] | None = None


def load_step_kde() -> Tuple[np.ndarray, np.ndarray]:
    """Return `(int_grid, p)` for the empirical step-interval distribution P_E(I_S).

    Cached on first call so repeated invocations don't re-read from disk —
    the sampler hits this on every rep of every Z' estimate.  Falls back to
    the Steven KDE shipped in `Data/step_sizes_steven_kde.npy` if the
    canonical merged KDE is not present.
    """
    global _STEP_KDE_CACHE
    if _STEP_KDE_CACHE is not None:
        return _STEP_KDE_CACHE
    candidates = [
        PATH_DATA / "step_sizes_kde.npy",
        PATH_DATA / "step_sizes_steven_kde.npy",
    ]
    for path in candidates:
        if path.exists():
            data = np.load(path)
            if data.ndim == 2 and data.shape[1] == 2:
                int_set, prob = data.T
            elif data.ndim == 1:
                int_set = np.arange(len(data))
                prob = data
            else:
                raise ValueError(f"unexpected shape for {path}: {data.shape}")
            prob = prob / prob.sum()
            _STEP_KDE_CACHE = (int_set.astype(int), prob.astype(float))
            return _STEP_KDE_CACHE
    raise FileNotFoundError(
        f"No step-interval KDE found.  Tried: {[str(p) for p in candidates]}"
    )

"""Load and merge the three empirical scale datasets.

The three source datasets — DaMuSc, Steven, Garland — live as pre-merged
pickles in ``Data/scales/sources/`` (one per source, columns already
aligned with ``prepare_datasets.process_damusc``). This module
concatenates them, applies upstream errata, adds the derived columns the
analysis needs, and caches the merged result to
``Cache/empirical/all_scales.pkl``. The same output is also checked in
as ``Data/scales/scales_master.csv`` (see ``_load_master_or_build``) so
reproducers without the source pickles can still load it. The checked-in
corpus is CSV, not pickle, so it loads on any pandas version.

Also hosts the legacy step-interval KDE loader (``load_step_kde``) used
by the Melody+Harmony reference measure. The canonical Melody-model
likelihood that will eventually replace it lives in stage 2
(``canonical_melody/``); both paths coexist during the rewrite so we
can validate new-vs-old.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from cache import load_or_compute
import config  # read config.PATH_DATA live (honours `apply_path_overrides`)
from log import info


SOURCE_PICKLES = ("damusc", "steven", "garland")

# The checked-in scales corpus (master + per-type slices under `Data/scales/`)
# is stored as CSV, not pickle.  Text is version-independent (no pandas-pickle
# fragility across environments — the bug that broke a from-scratch run on a
# newer pandas), diffable in git, and hand-authorable for an extender bringing
# their own corpus.  Only these two columns hold arrays (ragged integer lists:
# step intervals and cumulative scale degrees, in cents); they are JSON-encoded
# one list per cell and parsed back to numpy arrays on read.  Every other
# column is a plain scalar and rides in CSV natively.
_ARRAY_COLS = ("Ints", "Scale")


def _read_scales_csv(path: Path) -> pd.DataFrame:
    """Read a `Data/scales/` CSV, decoding the JSON array columns to np arrays.

    ``keep_default_na=False, na_values=[""]`` is deliberate: the ``Region``
    code ``"NA"`` (North America) is a real value that pandas would otherwise
    silently read as missing.  Here only a genuinely empty cell counts as
    missing; every other string is taken literally.
    """
    df = pd.read_csv(path, keep_default_na=False, na_values=[""],
                     float_precision="round_trip")
    for col in _ARRAY_COLS:
        if col in df.columns:
            df[col] = df[col].map(lambda s: np.asarray(json.loads(s)))
    return df


def write_scales_csv(df: pd.DataFrame, path: Path) -> None:
    """Write a scales DataFrame to CSV, JSON-encoding the array columns.

    Inverse of `_read_scales_csv`.  Used by `pipeline.py prepare` to (re)write
    the checked-in `Data/scales/` corpus.  ``float_format="%.17g"`` writes the
    full float64 precision so the summary columns round-trip exactly.
    """
    out = df.copy()
    for col in _ARRAY_COLS:
        if col in out.columns:
            out[col] = out[col].map(lambda a: json.dumps(np.asarray(a).tolist()))
    out.to_csv(path, index=False, float_format="%.17g")


# ---------------------------------------------------------------------------
# Small helpers (inlined from the legacy scales_utils module)
# ---------------------------------------------------------------------------

def _identify_scale_type(instrument) -> str | None:
    """Map the source-data ``Instrument`` field to one of three ScaleTypes.

    The source datasets store ``Instrument=""`` for theoretical scales and
    ``Instrument="Voice"`` for vocal recordings; everything else is
    grouped as ``Instrumental``.
    """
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


# Region-rename map ported from the legacy ``scales_utils.rename_regions``.
# Only normalises the region codes that downstream regional weighting cares
# about; anything not in the table passes through untouched.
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
    # Second pass merges Indo-Pacific and Australia into a single "Oc" bucket
    # so the per-region weighting has a coherent Oceania group.
    df["Region"] = df["Region"].apply(lambda r: {"IP": "Oc", "Au": "Oc"}.get(r, r))
    if "Country" in df.columns:
        df.loc[df["Country"] == "Khmu", "Region"] = "SEA"
        df.loc[df["Country"] == "Indonesia", "Region"] = "SEA"
    return df


# Country-name clean-up ported from the legacy ``scales_utils.rename_countries``.
# The raw ``Country`` field mixes real countries with ethnonyms / demonyms /
# alternate spellings (e.g. 'Dutch', 'Kan-hi', 'American Indians'), which
# inflates any per-country count (154 raw values → ~96 real countries).  This
# folds those onto canonical (Natural Earth) country names in a new
# ``country_clean`` column; ``Country`` itself is left untouched (the map's
# ``add_latlong`` and other code still key on the raw labels).
_COUNTRY_KEY: dict = {}
_COUNTRY_KEY.update({x: 'Japan' for x in ['Aomori', 'Ryukyu Okinawa', 'Ryukyu Yaeyama', 'Shizuoka', 'Tokushima', 'Japanese', 'Saga']})
_COUNTRY_KEY.update({x: 'South Korea' for x in ['Korea', 'Gangwon', 'South Jeolla']})
_COUNTRY_KEY['Nivkh'] = 'Russia'
_COUNTRY_KEY['Singapore'] = 'Malaysia'
_COUNTRY_KEY['Khmu'] = 'Laos'
_COUNTRY_KEY['Inca'] = 'Peru'
_COUNTRY_KEY['Northern Brazil'] = 'Brazil'
_COUNTRY_KEY['Saramaka'] = 'Suriname'
_COUNTRY_KEY['Dominica'] = 'Dominican Rep.'
_COUNTRY_KEY.update({x: 'United States of America' for x in ['USA', 'American Indians', 'Great Lake Indians', 'Kiowa-Apache', 'Navajo', 'Piegan', "Tohono O'Odham "]})
_COUNTRY_KEY.update({x: 'Canada' for x in ['Kwakiutl', 'Metis', 'Siksika']})
_COUNTRY_KEY.update({f"{x} Greenland Inuit": 'Greenland' for x in ['North', 'Eastern', 'South', 'West']})
_COUNTRY_KEY.update({x: 'Russia' for x in ['Jukaghir', 'Khanty', 'Koryak', 'Mansi', 'Nenec', 'Nganasan', 'Orok', 'Selkup', 'Yakut', 'Even', 'Evenk']})
_COUNTRY_KEY['Saami'] = 'Finland'
_COUNTRY_KEY['Badakhshani/Pamiri'] = 'Tajikistan'
_COUNTRY_KEY['Bukharan'] = 'Uzbekistan'
_COUNTRY_KEY['Kara-kalpak'] = 'Uzbekistan'
_COUNTRY_KEY['Khorezmian'] = 'Uzbekistan'
_COUNTRY_KEY['Central African Republic'] = 'Central African Rep.'
_COUNTRY_KEY['Kalahari'] = 'Botswana'
_COUNTRY_KEY.update({x: 'Australia' for x in ['Kokopera', 'Kunwinjku', 'North Australia', 'Nyangumarda', 'Warlpiri', 'Western Australia', 'Yindjibarndi', 'Yolngu']})
_COUNTRY_KEY['Dutch'] = 'Netherlands'
_COUNTRY_KEY['UK'] = 'United Kingdom'
_COUNTRY_KEY['Bosnia-Herzegovina'] = 'Bosnia and Herz.'
_COUNTRY_KEY.update({x: 'Taiwan' for x in ['Atayal', 'Boukan-hi', 'Kan-hi', 'Kan-kei', 'Kanakanavu', 'Kavalan', 'Tieu-hi', 'Truku; Formosa Aboriginal Song and Dance Troupe']})
_COUNTRY_KEY['Ayan'] = 'Russia'
_COUNTRY_KEY['Bahrain'] = 'Qatar'
_COUNTRY_KEY['Kurdistan'] = 'Iraq'
_COUNTRY_KEY['Sinai Peninsula'] = 'Egypt'


def _clean_country(df: pd.DataFrame) -> pd.DataFrame:
    """Add a ``country_clean`` column folding raw ``Country`` onto canonical
    (Natural Earth) names; labels not in the table pass through unchanged."""
    df = df.copy()
    df["country_clean"] = df["Country"].apply(lambda x: _COUNTRY_KEY.get(x, x))
    return df


# ---------------------------------------------------------------------------
# Upstream-data errata
# ---------------------------------------------------------------------------
#
# Corrections to known errors in the source pickles. We can't push these
# fixes back into the dataset-preparation code (frozen per CLAUDE.md), so
# they live here and are applied once inside ``_build_all_scales``.
#
# Each entry pins the original (buggy) Ints array verbatim, so the fix is
# idempotent: if the source data is ever corrected upstream, the match
# will silently fail and the patch becomes a no-op.

_INTS_ERRATA: dict = {
    # "Horns" (Dem. Rep. Congo, Aerophone). The source dataset stored
    # *tonic intervals* (cumulative scale degrees from the tonic) in the
    # "Ints" column instead of step intervals. Stored Ints sum to 5150
    # cents (4+ octaves), which surfaced as the Instrumental N=5 outlier
    # in preflight_R_by_N.py. Treating the stored values as tonic
    # intervals and re-differencing gives plausible step sizes
    # (max ~ 293 cents) and a 1510-cent scale range.
    "M0025": {
        "bad_ints": [599, 813, 1011, 1217, 1510],
        "fixed_ints": [599, 214, 198, 206, 293],
        "fixed_scale": [0, 599, 813, 1011, 1217, 1510],
        "note": "tonic intervals mistakenly stored as step intervals",
    },
    # M0277: the highest source-listed note (4254 cents) is the first
    # partial harmonic of the intended root, not the root itself; it
    # should be one octave lower (3054 cents). The corresponding last
    # step shrinks from 1400 to 200. Surfaced as a -inf log p_M
    # evidence in stage 5 validation — 1400 cents lies outside the
    # cached step-KDE support.
    "M0277": {
        "bad_ints": [
            379, 134, 227, 136, 232, 250, 138, 198, 122, 121, 175,
            144, 160, 129, 309, 1400,
        ],
        "fixed_ints": [
            379, 134, 227, 136, 232, 250, 138, 198, 122, 121, 175,
            144, 160, 129, 309, 200,
        ],
        "fixed_scale": [
            0, 379, 513, 740, 876, 1108, 1358, 1496, 1694, 1816, 1937,
            2112, 2256, 2416, 2545, 2854, 3054,
        ],
        "note": "highest listed note is the first partial harmonic of the root; reduce by one octave",
    },
}


def _apply_ints_errata(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the corrections in ``_INTS_ERRATA`` to matching rows.

    Idempotent: matches on the verbatim buggy Ints array, so re-running
    after a fix is a no-op. If the source data is ever corrected
    upstream, the patch will likewise silently skip.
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


# ---------------------------------------------------------------------------
# Public loaders
# ---------------------------------------------------------------------------

def _build_all_scales() -> pd.DataFrame:
    """Concatenate the three source pickles, apply errata, add derived columns."""
    sources_dir = config.PATH_DATA / "scales" / "sources"
    frames = []
    for name in SOURCE_PICKLES:
        path = sources_dir / f"dataset_{name}.pkl"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing source pickle: {path}. Run `pipeline.py prepare`"
                f" with all three source pickles available under {sources_dir}."
            )
        info(f"reading empirical scales from {path.name}")
        frames.append(pd.read_pickle(path))

    df = pd.concat(frames, ignore_index=True)
    df = _apply_ints_errata(df)
    df["ScaleType"] = df["Instrument"].apply(_identify_scale_type)
    df.loc[df.Collection!='DaMuSc', 'Method'] = 'Recording'
    df["n_notes"] = df["Scale"].apply(len)
    df["n_ints"] = df["n_notes"] - 1
    df["scale_range"] = df["Scale"].apply(_scale_range)
    df["int_min"] = df["Ints"].apply(_int_min)
    df["int_max"] = df["Ints"].apply(_int_max)
    df["int_mean"] = df["Ints"].apply(np.mean)
    df["int_std"] = df["Ints"].apply(np.std)
    df = _rename_regions(df)
    # Drop degenerate one-note scales: they have no intervals, so every
    # downstream fitness computation would divide-by-zero or return NaN.
    df = df.loc[df["n_ints"] > 0].reset_index(drop=True)
    return df


def _load_master_or_build() -> pd.DataFrame:
    """Load the checked-in master scales file if present, else build from
    the three source pickles.

    The master (``Data/scales/scales_master.csv``, named in ``models.yaml``'s
    ``scales.master``) is a twin of this function's output — both are exactly
    ``_build_all_scales()`` — so a reproducer who only has the master (no
    source pickles) still gets an identical frame. Reproducers with the
    source pickles rebuild from them.
    """
    from config import load_scales_config

    master_path = config.PATH_DATA / load_scales_config().master
    if master_path.exists():
        info(f"reading empirical scales from {master_path.relative_to(config.PATH_DATA)}")
        return _read_scales_csv(master_path)
    return _build_all_scales()


def load_all_scales(redo: bool = False) -> pd.DataFrame:
    """Return the merged empirical-scales DataFrame.

    Caches to ``Cache/empirical/all_scales.pkl``. Cache filename is
    a hard contract — do not change.

    Read precedence when the cache is missing or ``redo=True``: the
    checked-in master ``Data/scales/scales_master.csv`` if present,
    else rebuild from the three source pickles under
    ``Data/scales/sources/``. Both routes yield an identical frame.

    Parameters
    ----------
    redo : bool, default False
        If True, recompute the cache (via the precedence above) even if
        a cached copy exists.

    Returns
    -------
    pandas.DataFrame
        One row per empirical scale. Columns include ``ScaleID``,
        ``ScaleType`` (one of Vocal / Instrumental / Theory), ``Region``,
        ``Ints`` (step intervals in cents), ``Scale`` (cumulative scale
        degrees), ``n_ints``, ``scale_range``, and per-scale interval
        summary statistics.
    """
    df = load_or_compute(
        "empirical", "all_scales",
        _load_master_or_build,
        redo=redo, ext="pkl",
    )
    # Country clean-up is applied post-cache (cheap, deterministic) so it is
    # always present without rebuilding the hard-contract `all_scales.pkl`.
    return _clean_country(df)


def load_scale_type(scale_type: str, redo: bool = False) -> pd.DataFrame:
    """Return the per-type slice for one ScaleType (Vocal/Instrumental/Theory).

    Reads the file named in ``models.yaml``'s ``scales.types.<scale_type>``
    (via ``config.load_scales_config``). Same schema as
    ``load_all_scales()`` — this is the per-type file each row of the
    master is partitioned into, the plug-and-play swap unit for
    extenders who want to substitute their own corpus for one type
    without touching the rest of the pipeline. Not used by any existing
    internal code, which filters the master by ``ScaleType`` instead.

    Parameters
    ----------
    scale_type : str
        One of the ScaleTypes registered in ``models.yaml``'s
        ``scales.types:`` block (today: Vocal, Instrumental, Theory).
    redo : bool, default False
        Unused for the file read itself (per-type files are static
        checked-in slices); accepted for interface symmetry with
        ``load_all_scales``.
    """
    from config import load_scales_config

    cfg = load_scales_config()
    if scale_type not in cfg.types:
        raise KeyError(
            f"Unknown scale type {scale_type!r}. Known: {sorted(cfg.types)}."
        )
    path = config.PATH_DATA / cfg.types[scale_type].file
    if not path.exists():
        raise FileNotFoundError(
            f"Per-type scales file missing: {path}. Run `pipeline.py prepare`"
            f" to (re)generate it from the master."
        )
    return _read_scales_csv(path)


_STEP_KDE_CACHE: Tuple[np.ndarray, np.ndarray] | None = None


def load_step_kde() -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(int_grid, p)`` for the empirical step-interval distribution.

    This is the *legacy* P_E(I_S) — a pre-computed KDE of empirical step
    sizes — used by the Melody+Harmony reference measure. The canonical
    Melody-model replacement lives in stage 2.

    Cached in a module-level global on first call so repeated invocations
    don't re-read from disk — the sampler hits this on every rep of every
    Z' estimate. Falls back to the Steven-only KDE shipped in
    ``Data/scales/step_sizes_steven_kde.npy`` if the canonical merged KDE
    is not present. These live under ``Data/scales/`` (not ``melody/``)
    because they are step intervals between adjacent *scale* degrees, not
    melodic intervals.
    """
    global _STEP_KDE_CACHE
    if _STEP_KDE_CACHE is not None:
        return _STEP_KDE_CACHE
    candidates = [
        config.PATH_DATA / "scales" / "step_sizes_kde.npy",
        config.PATH_DATA / "scales" / "step_sizes_steven_kde.npy",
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
        f"No step-interval KDE found. Tried: {[str(p) for p in candidates]}"
    )

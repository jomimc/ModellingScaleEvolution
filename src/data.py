"""Auxiliary empirical datasets — everything under ``Data/`` that is not
the scale corpus itself (that lives in ``scales.py``).

One loader per dataset, each reading only from ``Data/melody/`` or
``Data/perception/`` (no fallback into the read-only reference dirs —
see ``docs/tasks/03_data_consolidation.md``, the data-locality fix).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import PATH_DATA, load_yaml


_MELODY_DIR = PATH_DATA / "melody"
_PERCEPTION_DIR = PATH_DATA / "perception"

# Zarate et al. interval-discrimination conditions (S6). Must match
# `figs/si_figs.py`'s `_ZARATE_CONDITIONS`, which additionally maps each
# condition to a musician population for plotting.
_ZARATE_CONDITIONS = ("1a_mus", "1a_nonmus", "1b_mus", "1b_nonmus")


def load_folk_melodic() -> Tuple[np.ndarray, np.ndarray]:
    """Return (P_k_per_corpus, P_I_per_corpus) for folk corpora only.

    Both arrays are row-normalised to sum=1 per corpus. Shapes:
      P_k_per_corpus : (n_folk, 15) — melodic step distribution.
                       Column index j corresponds to k = j + 1 scale
                       degrees spanned (P_k[0] = k=1, single step).
      P_I_per_corpus : (n_folk, 15) — melodic interval distribution
                       (semitones, 0..14).
    """
    dbm = pd.read_csv(_MELODY_DIR / "melodic_database_summary.csv")
    folk_mask = (dbm["ctype"] == "Folk").to_numpy()
    n_folk = int(folk_mask.sum())
    print(f"[melody-check] n_folk = {n_folk}")
    assert n_folk == 62, f"expected 62 folk corpora, got {n_folk}"

    P_k_raw = np.load(_MELODY_DIR / "melodic_step_dist_per_corpus.npy")[folk_mask]
    P_I_raw = np.load(_MELODY_DIR / "melodic_interval_dist_per_corpus.npy")[folk_mask]

    # Row-normalise so each corpus contributes a proper PMF.
    # P_I_raw has NaN entries at large semitone bins for corpora with
    # insufficient melodic range data — use nansum so those rows normalise
    # correctly (NaN cells stay NaN, non-NaN cells sum to 1).
    P_k = P_k_raw / P_k_raw.sum(axis=1, keepdims=True)
    P_I = P_I_raw / np.nansum(P_I_raw, axis=1, keepdims=True)
    return P_k, P_I


def load_folk_corpus_names(expected_n: Optional[int] = None) -> Optional[List[str]]:
    """Return the folk corpus short names (``db_name``), folk order.

    Re-derives the same ``ctype == 'Folk'`` mask as
    ``load_folk_melodic`` so the names line up row-for-row with the
    per-corpus arrays. Returns ``None`` if the column can't be found.
    """
    dbm = pd.read_csv(_MELODY_DIR / "melodic_database_summary.csv")
    folk = dbm.loc[dbm["ctype"] == "Folk"]
    if "db_name" not in folk.columns:
        return None
    names = folk["db_name"].astype(str).tolist()
    if expected_n is not None and len(names) != expected_n:
        return None
    return names


def load_melody_length() -> pd.DataFrame:
    """Return the per-melody chroma-nonrepeat length table (fig3 panel C)."""
    return pd.read_csv(_MELODY_DIR / "melody_length.csv")


def load_sigma_literature() -> Tuple[Dict, Dict]:
    """Return ``(production, perception)`` transmission-noise σ literature values.

    Each is a dict keyed by population — ``"skilled"`` / ``"poor"`` — mapping to
    ``{"band": [lo, hi], "points": [...], "label": str}``, all in cents. These
    are the singing (production) and interval-discrimination (perception) σ
    ranges drawn as the top three rows of fig3 panel D.

    The numbers, their per-study sourcing, and the exclusion rationale live in
    ``Data/perception/sigma_literature.yaml`` — edit there to re-source them.
    """
    d = load_yaml(_PERCEPTION_DIR / "sigma_literature.yaml")
    return d["production"], d["perception"]


def load_perception_curves() -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Return ``{condition: (dI, acc_pct)}`` for the Zarate S6 accuracy curves.

    ``acc_pct`` is the raw percent-correct as stored in the source file
    (the ``/100`` conversion to a proportion stays in ``si_figs``, next
    to the σ fit that consumes it).
    """
    missing = [
        c for c in _ZARATE_CONDITIONS if not (_PERCEPTION_DIR / f"{c}.txt").exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"Zarate accuracy-curve data missing for {missing} under "
            f"{_PERCEPTION_DIR}; cannot rebuild S6 without it."
        )
    out = {}
    for cond in _ZARATE_CONDITIONS:
        dI, acc_pct = np.loadtxt(_PERCEPTION_DIR / f"{cond}.txt").T
        out[cond] = (dI, acc_pct)
    return out

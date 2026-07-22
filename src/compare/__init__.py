"""Named log-likelihood-ratio comparisons.

Three comparisons, two structurally different:

- **m_vs_mh — direct ratio (MH vs M_only).** The reference measure
  of MH already absorbs the M_only step density (both sample from
  the same ``pE_step`` / ``pE_step_octave`` reference), so the
  per-scale LR reduces to
  ``log p_MH(S) − log p_M_only(S) = −β·C(S) − log Z_MH``.
  The ``M_only`` term is identically zero in this framing (its Z is
  1 by convention when β = 0 on the fitness-tilted MH measure), so the
  LR per scale **is** the MH per-scale evidence.
  Implemented in ``m_vs_mh.py``.

- **m_vs_h — decomposed (H_only vs M_only).** Reference measure is
  the uniform-on-truncated-simplex shared by numerator and
  denominator, so the simplex volume cancels exactly. Per-scale LR
  is ``log p_H_only(S) − log p_M_only(S)`` taken from the cached
  ``per_scale_evidence/`` arrays. Implemented in ``m_vs_h.py``;
  shared decomposed machinery in ``_decomposed.py``.

- **m_vs_his — decomposed (H_IS vs M_only).** Same shape as
  ``m_vs_h``, with H_IS evidence in place of H_only. Implemented in
  ``m_vs_his.py``.

Internals
---------
- ``_aggregate.py``: regional-weighted aggregation per ScaleType.
  Picks best (β, params), computes ΔBIC and the legacy p-value.
- ``_decomposed.py``: shared machinery for the two decomposed
  comparisons.  Builds the per-scale LR from per_scale_evidence,
  delegates to ``_aggregate``, then augments each ScaleType's
  ``best`` block with the separate numerator and denominator means.
- ``_summary.py``: ``print_summary(result)`` — the human-readable
  per-ScaleType metric block.  Called from each ``compare_*``
  wrapper unconditionally (including on cache hits).

Each ``compare_*`` always re-runs its aggregation step rather than
returning a cached pickle untouched.  per_scale_evidence and Z' stay
cached, so the re-aggregation is cheap; the value is that newly-added
result fields and metric prints are always fresh.
"""

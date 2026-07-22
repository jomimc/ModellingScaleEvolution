"""One-shot cache migration for the cost×hypothesis refactor.

Renames cache files that were written under the previous schema, where
each yaml entry bundled cost + sampler into a single "model" name, to
the composed-name format used by the new pipeline.

Mapping rules (applied to every file/dir under ``_cache/``):

    H_HARMONY_ONLY_Theory          -> H_HP_subset__H_only_Theory
    H_HARMONY_ONLY_Vocal           -> H_HP_subset__H_only_Vocal
    H_HARMONY_ONLY_Instrumental    -> H_HP_subset__H_only_Instrumental

    <legacy_name>__pE_step__       -> <legacy_name>__MH_default__
    <legacy_name>__pE_step_octave__-> <legacy_name>__MH_octave__

And the redundant ``__pE_step{,_octave}__`` segment is *dropped* from
Z-cache dir names (the new normalization code no longer puts the sampler
in the path):

    H_GFO__pE_step__n4__abc        ->  H_GFO__MH_default__n4__abc
    H_HP__pE_step_octave__n7__def  ->  H_HP__MH_octave__n7__def

Usage::

    python tools/migrate_cache.py [--dry-run] [--cache-dir <path>]

Idempotent: re-running the script is a no-op once everything is migrated.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Iterable, Optional, Tuple


# Order matters: longer / more-specific patterns first.
_HARMONY_ONLY_PREFIXES = [
    ("H_HARMONY_ONLY_Theory", "H_HP_subset__H_only_Theory"),
    ("H_HARMONY_ONLY_Vocal", "H_HP_subset__H_only_Vocal"),
    ("H_HARMONY_ONLY_Instrumental", "H_HP_subset__H_only_Instrumental"),
]

# Sampler-to-hypothesis mapping for legacy entries (no override).  Tested
# in order; longer suffix must come first because pE_step_octave starts
# with pE_step.
_SAMPLER_TO_HYP = [
    ("pE_step_octave", "MH_octave"),
    ("pE_step", "MH_default"),
]

# Additional sampler names that should be dropped (these were always paired
# with an explicit hypothesis override, so no implied mapping needed).
_DROP_SAMPLERS = [
    "uniform_simplex_constrained",
]

# Hypothesis tokens we recognise.  Used to tell "name already migrated" from
# "name still legacy".
_HYP_TOKENS = (
    "MH_default", "MH_octave",
    "H_only_Theory", "H_only_Vocal", "H_only_Instrumental",
)


def _has_hypothesis_token(s: str) -> bool:
    return any(f"__{h}__" in s or s.endswith(f"__{h}") or f"__{h}." in s
               for h in _HYP_TOKENS)


def _drop_sampler(s: str, sampler: str) -> Tuple[str, bool]:
    """Drop ``__{sampler}__`` (or ``__{sampler}.``) from ``s``.
    Returns ``(new, changed)``.
    """
    sep = f"__{sampler}__"
    if sep in s:
        return s.replace(sep, "__"), True
    tail = f"__{sampler}."
    if tail in s:
        return s.replace(tail, "."), True
    return s, False


def _replace_sampler(s: str, sampler: str, hyp: str) -> Tuple[str, bool]:
    """Replace ``__{sampler}__`` with ``__{hyp}__`` (or ``.`` -> ``.``)."""
    sep = f"__{sampler}__"
    if sep in s:
        return s.replace(sep, f"__{hyp}__"), True
    tail = f"__{sampler}."
    if tail in s:
        return s.replace(tail, f"__{hyp}."), True
    return s, False


_LEGACY_COST_NAMES = (
    "H_GP", "H_GFO", "H_HP", "H_HP_subset",
    "I_HK", "I_SE", "I_BE",
    "C_NI", "C_CI",
)


def _insert_default_hyp(old: str) -> Optional[str]:
    """For sampler-less legacy names like ``H_GFO__<hash>.npy``,
    ``H_GFO.json``, or ``H_GFO__n4__<hash>``, insert ``__MH_default``
    after the cost-fn token.

    Returns the new name, or None if the input doesn't look like a
    sampler-less legacy filename.

    Assumption: legacy yaml had ``defaults.octave: false``, so every
    legacy entry maps to MH_default (non-octave).  Theory-with-octave
    caches were never produced by the new `src/` pipeline (that
    octave-mixing only happened in `ModellingScaleEvolution/Src/`).
    """
    # Skip if a hypothesis token is already present.
    if _has_hypothesis_token(old):
        return None
    # Skip if a known sampler is still in there — that's the other
    # branch's job.
    if any(f"__{s}__" in old or f"__{s}." in old
           for s, _ in _SAMPLER_TO_HYP + [(s, "") for s in _DROP_SAMPLERS]):
        return None
    # The name must start with a known legacy cost-fn name.
    for cost in _LEGACY_COST_NAMES:
        # `H_GFO.json` exactly, or `H_GFO__...` something.
        if old == f"{cost}.json":
            return f"{cost}__MH_default.json"
        if old.startswith(cost + "__"):
            rest = old[len(cost):]   # starts with `__`
            return f"{cost}__MH_default{rest}"
    return None


def _new_name(old: str) -> Optional[str]:
    """Compute the migrated name for a single cache filename / dirname.

    Returns ``None`` if the input doesn't match any migration rule
    (i.e. it's already in the new format, or it's something foreign).
    """
    new = old
    matched = False

    # Step 1: legacy `H_HARMONY_ONLY_*` -> composed name.
    for old_prefix, new_prefix in _HARMONY_ONLY_PREFIXES:
        if new.startswith(old_prefix):
            new = new_prefix + new[len(old_prefix):]
            matched = True
            break

    # Step 2: drop the unconditional-drop samplers (these are always paired
    # with a hypothesis token in the new schema, so dropping is correct
    # regardless of whether step 1 added one).
    for sampler in _DROP_SAMPLERS:
        new2, changed = _drop_sampler(new, sampler)
        if changed:
            new = new2
            matched = True

    # Step 3: legacy default-sampler segments: replace with the implied
    # hypothesis token, or drop if a token is already present (re-runs).
    for sampler, hyp in _SAMPLER_TO_HYP:
        if _has_hypothesis_token(new):
            new2, changed = _drop_sampler(new, sampler)
        else:
            new2, changed = _replace_sampler(new, sampler, hyp)
        if changed:
            new = new2
            matched = True
            break

    # Step 4: sampler-less legacy names (precompute/score/best filenames
    # that never had a sampler segment).  Insert __MH_default after the
    # cost-fn token.
    if not matched:
        new2 = _insert_default_hyp(new)
        if new2 is not None:
            new = new2
            matched = True

    return new if matched else None


def _walk_cache(root: Path) -> Iterable[Path]:
    """Yield every file and directory under ``root``, deepest first."""
    for p in sorted(root.rglob("*"), key=lambda x: -len(str(x))):
        yield p


def _migrate_one(p: Path) -> Optional[Tuple[Path, Path]]:
    new_name = _new_name(p.name)
    if new_name is None or new_name == p.name:
        return None
    new_path = p.with_name(new_name)
    return p, new_path


def main(cache_dir: Path, dry_run: bool) -> int:
    if not cache_dir.is_dir():
        print(f"error: cache dir does not exist: {cache_dir}", file=sys.stderr)
        return 1

    renames: list[Tuple[Path, Path]] = []
    conflicts: list[Tuple[Path, Path]] = []

    for p in _walk_cache(cache_dir):
        plan = _migrate_one(p)
        if plan is None:
            continue
        src, dst = plan
        if dst.exists():
            conflicts.append((src, dst))
            continue
        renames.append((src, dst))

    if not renames and not conflicts:
        print("Nothing to migrate.  Cache already in the new format.")
        return 0

    print(f"Will rename {len(renames)} entries:")
    for src, dst in renames:
        rel_src = src.relative_to(cache_dir)
        rel_dst = dst.relative_to(cache_dir)
        print(f"  {rel_src}\n   -> {rel_dst}")

    if conflicts:
        print(f"\nConflicts (destination already exists, skipping): {len(conflicts)}")
        for src, dst in conflicts:
            print(f"  {src.relative_to(cache_dir)}  vs  {dst.relative_to(cache_dir)}")

    if dry_run:
        print("\n--dry-run: no changes made.")
        return 0

    for src, dst in renames:
        src.rename(dst)
    print(f"\nMigrated {len(renames)} entries.")
    if conflicts:
        print(f"Skipped {len(conflicts)} (see conflicts above).")
    return 0 if not conflicts else 2


def _parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    default_cache = here.parent / "_cache"
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--cache-dir", type=Path, default=default_cache,
        help=f"cache root (default: {default_cache})",
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help="print the rename plan without modifying anything",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    sys.exit(main(args.cache_dir, args.dry_run))

"""Export `Cache/` tiers to zip archives for Zenodo (Task 06).

Reads the disjoint Tier-1 / Tier-2 dir lists from `cache_tiers.py` and zips
each tier's directories into `tier1.zip` / `tier2.zip`. The tiered cache
directories are only ever **read** here — nothing under them is deleted or
rewritten. The one thing this tool *writes* into `Cache/` is the two zip
archives themselves (`Cache/tier1.zip`, `Cache/tier2.zip`), the Zenodo upload
artifacts; those sit alongside the cache dirs and are git-ignored, and building
them never touches the existing cache data (see `never_clear_cache_unprompted`
/ hard constraints in `docs/readiness_master_plan.md`).

Default is a dry run: walk the tiered dirs and report sizes (this is what
unblocks the deferred "Tier 1: repo vs Zenodo" call in ADR-0002 — you need
the real Tier-1 zip size to decide). Pass `--write` to actually build the
zip(s).

Usage
-----
    python src/tools/export_cache_tiers.py                     # dry run, both tiers
    python src/tools/export_cache_tiers.py --tier 1            # dry run, tier 1 only
    python src/tools/export_cache_tiers.py --write             # build both zips into Cache/
    python src/tools/export_cache_tiers.py --write --tier 2 --out-dir /path/to/dist

`--out-dir` defaults to `Cache/`, so a plain `--write` produces
`Cache/tier1.zip` and `Cache/tier2.zip` ready to upload to Zenodo. Pass an
explicit `--out-dir` to write the multi-gigabyte archives elsewhere.
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import cache_tiers

_GB = 1024 ** 3


def _dir_size(path: Path) -> int:
    """Total bytes under `path`, recursing through subdirs."""
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _report(tier_name: str, dirs: list[Path]) -> int:
    """Print per-dir sizes for one tier and return the tier's total bytes."""
    print(f"\n{tier_name}:")
    total = 0
    for d in dirs:
        size = _dir_size(d)
        total += size
        print(f"  {d.name:<28} {size / _GB:8.3f} GB")
    print(f"  {'TOTAL':<28} {total / _GB:8.3f} GB")
    return total


def _build_zip(tier_name: str, dirs: list[Path], out_path: Path) -> None:
    """Zip `dirs` (each a `Cache/<name>` dir) into `out_path`.

    Uses `ZIP_STORED` (no compression): the payload is almost entirely
    float32/int16 `.npy`/`.npz` arrays (some already internally compressed
    via `savez_compressed`), so DEFLATE would spend a lot of time for little
    space saved. Archive layout mirrors `Cache/`, e.g. `compare/foo.pkl`, so
    unzipping into a fresh `Cache/` reproduces the tier's directories as-is.
    """
    print(f"\nwriting {out_path} ...")
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for d in dirs:
            files = [f for f in d.rglob("*") if f.is_file()]
            for i, f in enumerate(files, 1):
                arcname = f.relative_to(cache_tiers.PATH_CACHE)
                zf.write(f, arcname)
                if i % 200 == 0 or i == len(files):
                    print(f"  {d.name}: {i}/{len(files)} files")
    size = out_path.stat().st_size
    print(f"done: {out_path} ({size / _GB:.3f} GB)")


def main() -> int:
    """Report Cache/ tier sizes (dry-run default) or build tier1.zip and tier2.zip."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tier", choices=["1", "2", "all"], default="all",
                         help="which tier(s) to report/export (default: all)")
    parser.add_argument("--write", action="store_true",
                         help="actually build the zip(s); default is a dry-run size report only")
    parser.add_argument("--out-dir", type=Path, default=None,
                         help="dir to write tier1.zip/tier2.zip into (default: Cache/)")
    args = parser.parse_args()

    tiers = []
    if args.tier in ("1", "all"):
        tiers.append(("Tier 1 (regenerated figure-data)", cache_tiers.TIER1_DIRS, "tier1.zip"))
    if args.tier in ("2", "all"):
        tiers.append(("Tier 2 (frozen heavy)", cache_tiers.TIER2_DIRS, "tier2.zip"))

    # Default write target is Cache/ itself (Zenodo upload artifacts live next
    # to the dirs they archive).  Only the tier dirs are read; the zip is new.
    out_dir = args.out_dir
    if out_dir is None:
        out_dir = cache_tiers.PATH_CACHE
    if args.write:
        out_dir.mkdir(parents=True, exist_ok=True)

    grand_total = 0
    for tier_name, dir_names, zip_name in tiers:
        dirs = cache_tiers.resolve(dir_names)
        missing = [n for n in dir_names if not (cache_tiers.PATH_CACHE / n).is_dir()]
        if missing:
            print(f"\n{tier_name}: missing on disk (skipped): {missing}")
        grand_total += _report(tier_name, dirs)
        if args.write:
            _build_zip(tier_name, dirs, out_dir / zip_name)

    print(f"\nGRAND TOTAL: {grand_total / _GB:.3f} GB")
    if args.write:
        print(f"zips written to: {out_dir}")
    else:
        print("(dry run — pass --write to build the zip(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())

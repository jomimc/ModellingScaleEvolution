"""Figure 2 — corpus structure (world map + step-sizes + intervals + range).

Composite data-section figure assembled in Inkscape:
  Panel A — Equal Earth world map of scale provenance (geographic distribution)
  Panel B — hand-drawn (not generated here)
  Panel C — step-sizes by ScaleType and Region
  Panel D — scale-interval significance (5-way color-coded)
  Panel E — scale range vs number of intervals

The map is drawn on an **Equal Earth** projection (cartopy ``ccrs.EqualEarth``)
with country borders and centroids from Natural Earth (via cartopy).  Scale
locations come from ``load_all_scales()`` and are filled via hard-coded
sub-national coordinates, country centroid fallback, and per-ScaleType offset.

Public entry points:
  make_fig2_map(...)          — panel A standalone (world map)
  make_fig2_steps(...)        — panels C/D standalone (step-size boxen)
  make_fig2_intervals(...)    — panel D standalone (interval histograms)
  make_fig2_range(...)        — panel E standalone (scale range)
  make_fig2(...)              — composite data-section figure

The harmonic-interval SI figure that used to live here (`make_si_harmonic_counts`)
now sits in `si_figs.py` with the other supplement figures.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from figdata.build_harmonic import build_range_expected
from figdata.build_intprob import (
    build_int_prob_lognorm,
    get_significant_intervals_st,
)
from scales import load_all_scales
from log import info, stage

from figs._common import (
    finish, SCALE_TYPES, COL_ST, REGION_FULL, light_shade, clean_spines,
    weighted_boxen_sample, weighted_quantile,
)


# ===========================================================================
# Panel A — World map (lazy geo imports)
# ===========================================================================

def add_latlong(df):
    """Hard-coded coordinates for sub-national / island corpora."""
    data = [('Malta', 35.917973, 14.409943),
            ('French Guiana', 4, -53),
            ('Singapore', 1, 104),
            ('Nivkh', 53, 140),
            ('Ryukyu Okinawa', 26, 128),
            ('Ryukyu Yaeyama', 24, 124),
            ('American Indians', 40, -110),
            ('Great Lake Indians', 48, -125),
            ('Kiowa-Apache', 35, -98),
            ('Navajo', 36, -109),
            ('Piegan', 48, -113),
            ('Kwakiutl', 51, -127),
            ('Metis', 54, -117),
            ('Siksika', 51, -114),
            ("Tohono O'Odham", 31, -112),
            ('North Greenland Inuit', 79, -68),
            ('South Greenland Inuit', 68, -50),
            ('West Greenland Inuit', 71, -51),
            ('Eastern Greenland Inuit', 66, -37),
            ('Jukaghir', 71, 127),
            ('Khanty', 61, 69),
            ('Koryak', 61, 167),
            ('Mansi', 61, 69),
            ('Nenec', 66, 77),
            ('Nganasan', 71, 93),
            ('Orok', 51, 143),
            ('Selkup', 56, 85),
            ('Yakut', 67, 124),
            ('Even', 60, 151),
            ('Evenk', 54, 108),
            ('Saami', 69, 27),
            ('Kokopera', -11, 143),
            ('Kunwinjku', -12, 133),
            ('North Australia', -19, 133),
            ('Nyangumarda', -21, 122),
            ('Warlpiri', -19, 133),
            ('Western Australia', -28, 122),
            ('Yindjibarndi', -21, 117),
            ('Yolngu', -13, 135),
            ('Tonga', -21, 175),
            ('Marshall Islands', 7, 171),
            ('Bahrain', 26, 51),
            ('Kurdistan', 36, 44),
            ('Sinai Peninsula', 30, 34)]
    for c, x, y in data:
        df.loc[df.Country == c, ['latitude', 'longitude']] = [x, y]
    return df


@lru_cache(maxsize=1)
def _country_records() -> list:
    """List of ``(NAME, geometry)`` for the Natural Earth 110 m countries."""
    from cartopy.io import shapereader
    path = shapereader.natural_earth(
        resolution="110m", category="cultural", name="admin_0_countries",
    )
    return [(r.attributes["NAME"], r.geometry)
            for r in shapereader.Reader(path).records()]


def _country_centroids() -> dict:
    """``{country_name: (longitude, latitude)}`` from polygon centroids."""
    return {name: (geom.centroid.x, geom.centroid.y)
            for name, geom in _country_records()}


def _sample_in_polygon(geom, n: int, rng) -> tuple:
    """``n`` uniform-random (lon, lat) points inside ``geom`` (rejection)."""
    import shapely
    minx, miny, maxx, maxy = geom.bounds
    xs: list = []
    ys: list = []
    while len(xs) < n:
        k = (n - len(xs)) * 3 + 16             # over-draw to cut iterations
        px = rng.uniform(minx, maxx, k)
        py = rng.uniform(miny, maxy, k)
        inside = shapely.contains_xy(geom, px, py)
        xs.extend(px[inside].tolist())
        ys.extend(py[inside].tolist())
    return np.array(xs[:n]), np.array(ys[:n])


def _jitter_within_polygons(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Replace each scale's coords with a random point inside its country.

    Approach #2: instead of Gaussian jitter (which can spill into the ocean),
    scatter a country's scales uniformly *inside its actual border*.  The
    number of dots filling a country then reads as its count.  Scales whose
    ``country_clean`` has no Natural Earth polygon (small territories absent
    from the 110 m set) keep their base coordinate.
    """
    df = df.copy()
    geoms = dict(_country_records())
    rng = np.random.default_rng(seed)
    lon = df.longitude.to_numpy(dtype=float).copy()
    lat = df.latitude.to_numpy(dtype=float).copy()
    pos = {label: np.where(df["country_clean"].to_numpy() == label)[0]
           for label in df["country_clean"].unique()}
    for label, idx in pos.items():
        geom = geoms.get(label)
        if geom is None or len(idx) == 0:
            continue
        xs, ys = _sample_in_polygon(geom, len(idx), rng)
        lon[idx] = xs
        lat[idx] = ys
    df["longitude"] = lon
    df["latitude"] = lat
    return df


def _build_scale_coords(
    df: pd.DataFrame, jitter: float = 0.0, seed: int = 0,
) -> pd.DataFrame:
    """Fill per-scale ``latitude`` / ``longitude`` (port of fig1_world prep).

    Order mirrors the legacy: hard-coded coords → country-centroid fallback
    (keyed on the canonical ``country_clean`` column) → a few region-level
    fixes for the ``'Many'`` corpora → a fixed per-ScaleType offset.

    ``jitter`` (degrees, Gaussian SD) scatters each scale around its country
    location so multiple scales per country are visible as a cloud instead
    of stacking on one point — the more scales, the denser the cloud.  The
    jitter RNG is seeded (cosmetic only, keeps the figure reproducible).
    """
    df = add_latlong(df.copy())          # country_clean comes from load_all_scales

    cent = _country_centroids()
    lat_key = {k: xy[1] for k, xy in cent.items()}
    lon_key = {k: xy[0] for k, xy in cent.items()}
    df.loc[df.latitude.isnull(), 'latitude'] = (
        df.loc[df.latitude.isnull(), 'country_clean'].map(lat_key))
    df.loc[df.longitude.isnull(), 'longitude'] = (
        df.loc[df.longitude.isnull(), 'country_clean'].map(lon_key))

    # Region-level placement for the pan-regional 'Many' corpora.
    for reg, lon, lat in (("ME", 45, 24), ("Eu", 10, 47), ("Af", -4, 17)):
        m = (df.Country == 'Many') & (df.Region == reg)
        df.loc[m, 'longitude'] = lon
        df.loc[m, 'latitude'] = lat

    # Small per-ScaleType offset (legacy off = 1 degree).
    off = 1
    for st, dlat, dlon in (("Instrumental", -off, -off),
                           ("Vocal", off, off),
                           ("Theory", off, -off * 1.5)):
        m = df.ScaleType == st
        df.loc[m, 'latitude'] = df.loc[m, 'latitude'] + dlat
        df.loc[m, 'longitude'] = df.loc[m, 'longitude'] + dlon

    if jitter > 0:
        rng = np.random.default_rng(seed)    # seeded: cosmetic, reproducible
        df.longitude = df.longitude + rng.normal(0, jitter, size=len(df))
        df.latitude = df.latitude + rng.normal(0, jitter, size=len(df))

    missing = int((df.latitude.isnull() | df.longitude.isnull()).sum())
    if missing:
        info(f"fig2_map: {missing} scale(s) without coordinates were dropped")
    return df


def _world_map_panel(
    ax, df: pd.DataFrame, *, style: str = "polygon", marker_size: float = 6.0,
    size_scale: float = 4.0, size_pow: float = 1.0,
) -> None:
    """Draw the Equal Earth basemap + scale markers on a cartopy GeoAxes.

    ``ax`` must be created with ``projection=ccrs.EqualEarth()``.  Only the
    **localized** ScaleTypes (Vocal / Instrumental) are plotted as markers —
    Theory scales are broad notated traditions (half are 'Many', spanning
    whole regions) for which no honest point exists, so they are summarised
    in an in-map inset instead (see ``_theory_inset``).

    Marker styles convey per-country count:
      * ``style`` in ``{"polygon", "jitter"}`` — one open circle per scale;
        cloud density ≈ count.
      * ``style == "count"`` — one circle per (location, ScaleType), area
        ``size_scale * count**size_pow``; tune ``size_scale`` / ``size_pow``.

    Kept standalone so it can drop into a combined data figure later.
    """
    import cartopy.crs as ccrs
    map_types = ("Vocal", "Instrumental")          # Theory → inset, not markers

    ax.set_global()
    geoms = [g for _, g in _country_records()]
    ax.add_geometries(
        geoms, ccrs.PlateCarree(),
        facecolor="white", edgecolor=(0.7, 0.7, 0.7), linewidth=0.5,
    )

    if style == "count":
        # One marker per unique (location, ScaleType); area ∝ count**size_pow.
        tmp = df.loc[df.ScaleType.isin(map_types)].assign(
            _lon=df.longitude.round(3), _lat=df.latitude.round(3))
        grp = (tmp.groupby(["ScaleType", "_lon", "_lat"])
                  .size().reset_index(name="n"))
        for st in map_types:
            sub = grp.loc[grp.ScaleType == st]
            ax.scatter(
                sub["_lon"].to_numpy(), sub["_lat"].to_numpy(),
                transform=ccrs.PlateCarree(),
                s=size_scale * sub["n"].to_numpy() ** size_pow,
                marker="o", facecolors="none", edgecolors=[COL_ST[st]],
                linewidths=0.7, alpha=0.8, zorder=3,
            )
        _add_size_legend(ax, int(grp["n"].max()), size_scale, size_pow)
    else:
        # One open circle per scale; low alpha so clouds read as density.
        for st in map_types:
            sub = df.loc[df.ScaleType == st]
            ax.scatter(
                sub.longitude.to_numpy(), sub.latitude.to_numpy(),
                transform=ccrs.PlateCarree(),
                s=marker_size, marker="o", facecolors="none",
                edgecolors=[COL_ST[st]], linewidths=0.6, alpha=0.6, zorder=3,
            )

    n_by_type = df["ScaleType"].value_counts()
    type_handles = [
        Line2D([], [], ls="", marker="o", mec=COL_ST[st], mfc="none", ms=7)
        for st in map_types
    ]
    type_labels = [f"{st} (N = {int(n_by_type.get(st, 0))})" for st in map_types]
    type_leg = ax.legend(type_handles, type_labels, frameon=False, fontsize=9,
                         ncol=1, loc="lower left", bbox_to_anchor=(0.075, 0.335),
                         handletextpad=0.2)
    ax.add_artist(type_leg)

    _theory_inset(ax, df)
    ax.spines["geo"].set_visible(False)     # drop the projection outline


def _theory_inset(
    ax, df: pd.DataFrame, *, x0: float = 0.100, y0: float = 0.34,
    indent: float = 0.012, num_gap: float = 0.018, row_h: float = 0.034,
    header_gap: float = 0.044, header_fs: float = 9.0, body_fs: float = 7.5,
    right_x: float | None = None,
) -> None:
    """Compact in-map list of Theory-scale counts by region.

    Theory has no honest point representation, so it is not plotted on the
    map; this block (placed in the empty South-Pacific corner) reports the
    per-region counts instead.  Drawn as separate text objects so the header
    is slightly larger, the region names are indented under it, and the
    counts are right-aligned to a single column.

    The number column ``right_x`` is auto-placed just past the widest region
    name (``num_gap`` beyond it); pass an explicit ``right_x`` to override.
    All positions are axes-fraction knobs for fine-tuning.
    """
    theory = df.loc[df.ScaleType == "Theory"]
    if theory.empty:
        return
    counts = theory["Region"].value_counts()       # descending

    ax.text(x0, y0, f"Theory scales (N = {len(theory)})",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=header_fs, zorder=5)

    # Region names (left, indented) + counts (right-aligned, temp x).
    name_texts, num_texts = [], []
    for i, (r, n) in enumerate(counts.items()):
        y = y0 - header_gap - i * row_h
        name_texts.append(ax.text(
            x0 + indent, y, REGION_FULL.get(r, r), transform=ax.transAxes,
            ha="left", va="top", fontsize=body_fs, zorder=5))
        num_texts.append(ax.text(
            0.0, y, f"{int(n)}", transform=ax.transAxes,
            ha="right", va="top", fontsize=body_fs, zorder=5))

    # Right-align the number column past the widest name + widest number so no
    # row collides (right-aligned numbers grow leftward).  Measured from the
    # rendered text; explicit ``right_x`` overrides, fallback if measuring fails.
    if right_x is None:
        try:
            fig = ax.figure
            fig.canvas.draw()
            rend = fig.canvas.get_renderer()
            inv = ax.transAxes.inverted()

            def _ax_right(t):
                return inv.transform((t.get_window_extent(rend).x1, 0))[0]

            def _ax_width(t):
                e = t.get_window_extent(rend)
                return (inv.transform((e.x1, 0))[0]
                        - inv.transform((e.x0, 0))[0])

            widest_name = max(_ax_right(t) for t in name_texts)
            max_num_w = max(_ax_width(t) for t in num_texts)
            right_x = widest_name + num_gap + max_num_w
        except Exception:
            right_x = x0 + indent + 0.22

    for t in num_texts:
        t.set_x(right_x)


def _add_size_legend(ax, n_max: int, size_scale: float, size_pow: float) -> None:
    """Reference-size legend for the ``count`` style (so sizes are readable)."""
    refs = sorted({1, max(2, n_max // 2), max(3, n_max)})
    handles = [
        Line2D([], [], ls="", marker="o", mfc="none", mec="0.3",
               ms=float(np.sqrt(size_scale * c ** size_pow)))
        for c in refs
    ]
    leg = ax.legend(handles, [str(c) for c in refs], title="scales / country",
                    frameon=False, loc="lower right", labelspacing=1.2,
                    bbox_to_anchor=(1.0, 0.0), handletextpad=1.0)
    ax.add_artist(leg)


def make_fig2_map(
    out_path: Path | None = None, redo: bool = False, save: bool = False,
    style: str = "polygon", jitter: float = 2.0, seed: int = 0,
    size_scale: float = 4.0, size_pow: float = 1.0,
):
    """Render the Equal Earth scale-provenance map (panel A).

    ``style`` controls how per-country count is shown:
      * ``"polygon"`` (default, #2) — scatter each scale at a random point
        *inside its country border* (no ocean spill); cloud density ≈ count.
      * ``"count"`` (#3) — one circle per (location, ScaleType), area
        ``size_scale * count**size_pow``; tune ``size_scale`` / ``size_pow``
        to taste (start with ``size_pow=1`` for area∝count, ``0.5`` for
        radius∝count).
      * ``"jitter"`` — Gaussian jitter of SD ``jitter`` degrees (can spill
        offshore; kept for comparison).

    ``save=False`` (default) returns the live Figure for ipython;
    ``pipeline.py figs`` forces ``save=True``.
    """
    import cartopy.crs as ccrs
    with stage("figs.fig2_map"):
        df = load_all_scales()
        gauss = jitter if style == "jitter" else 0.0
        df = _build_scale_coords(df, jitter=gauss, seed=seed)
        if style == "polygon":
            df = _jitter_within_polygons(df, seed=seed)

        fig = plt.figure(figsize=(11, 5.5))
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.EqualEarth())
        _world_map_panel(ax, df, style=style, size_scale=size_scale,
                         size_pow=size_pow)
    return finish(fig, out_path, save, "fig2_map.pdf")


# ===========================================================================
# Panels C/D/E — Step-sizes, intervals, and range
# ===========================================================================

_FIG4A_BW = 20
_FIG4A_XMAX = 1780
_FIG4A_AI = 1          # YSAMP_LABELS[1] == 'AllInts'
_FIG4A_I2 = 3          # NSAMP_GRID[3] == 20
_FIG4A_MODE = "resample"
_FIG4A_YLIM = {"Vocal": 0.055, "Instrumental": 0.048, "Theory": 0.16}
_FIG4A_XMAX_TICK = {"Vocal": 18, "Instrumental": 18, "Theory": 13}

# Depleted colors: dark grey (p<0.005) and light grey (p<0.05).
_DEPL_DARK = "#555555"
_DEPL_LIGHT = "#aaaaaa"


def _draw_central95_bands(ax, df, by: str, groups) -> Tuple[float, float, float, float]:
    """Shade the spread of the central-95% bounds across ``groups``.

    For each category (ScaleType or Region) take the canonical-weighted
    2.5th and 97.5th step-size percentiles, then draw two grey bands: one
    spanning the *range of lower bounds* and one the *range of upper bounds*
    across categories.  Band thickness is the message — the lower band is
    thin (the 2.5th percentile is consistent everywhere), the upper band is
    thick (the 97.5th percentile varies).  Weighting matches the boxen
    (`canonical_melody` 'region_scale').  Returns (lo_min, lo_max, hi_min,
    hi_max) in semitones.
    """
    from canonical_melody import _flat_ints_and_weights

    los, his = [], []
    for g in groups:
        sub = df.loc[df[by] == g]
        if len(sub) == 0:
            continue
        ints, w = _flat_ints_and_weights(sub, "region_scale", nmax=20)
        y = ints / 100.0                          # cents → semitones
        los.append(float(weighted_quantile(y, w, 0.025)))
        his.append(float(weighted_quantile(y, w, 0.975)))
    lo_min, lo_max = min(los), max(los)
    hi_min, hi_max = min(his), max(his)
    for a, b in ((lo_min, lo_max), (hi_min, hi_max)):
        ax.axhspan(a, b, color="0.5", alpha=0.2, lw=0, zorder=0)
    info(
        f"central-95% step-size bounds by {by}: "
        f"2.5th pctile {lo_min:.2f}–{lo_max:.2f} sem "
        f"({lo_min*100:.0f}–{lo_max*100:.0f} ct); "
        f"97.5th pctile {hi_min:.2f}–{hi_max:.2f} sem"
    )
    return lo_min, lo_max, hi_min, hi_max


def _panel_steps_by_type(ax, df) -> None:
    """Step intervals by ScaleType, weighted exactly as the canonical Melody
    fit (`canonical_melody` 'region_scale' = regional cap × 1/n_ints)."""
    from canonical_melody import _flat_ints_and_weights

    rows = []
    for st in SCALE_TYPES:
        sub = df.loc[df["ScaleType"] == st]
        ints, w = _flat_ints_and_weights(sub, "region_scale", nmax=20)
        ints_w = weighted_boxen_sample(ints / 100.0, w)   # cents → semitones
        rows.append(pd.DataFrame({"Int": ints_w, "ScaleType": st}))
    dfi = pd.concat(rows, ignore_index=True)
    sns.boxenplot(
        x="ScaleType", y="Int", data=dfi, ax=ax,
        showfliers=False, palette=COL_ST, order=list(COL_ST.keys()),
    )
    # Grey bands = spread of the central-95% bounds across ScaleTypes.
    _, _, _, hi_max = _draw_central95_bands(ax, df, "ScaleType", SCALE_TYPES)
    ax.set_ylim(0, max(ax.get_ylim()[1], hi_max + 0.3))
    ax.set_ylabel(r"Step Interval, $I_S$ (semitones)")
    ax.set_xlabel("")


def _panel_steps_by_region(ax, df) -> None:
    """Step intervals by Region, weighted as the canonical Melody fit.

    Within a single region the regional cap is a constant factor, so
    'region_scale' reduces to scale-size weighting (1/n_ints) — each scale
    contributes equally regardless of how many steps it has.  A raw-N flag
    is drawn for Central Asia only (the one region thin enough to warrant
    it; the reviewer noted boxen plots hide how much data backs each box).
    """
    from canonical_melody import _flat_ints_and_weights

    label = {r: full.replace(" ", "\n") for r, full in REGION_FULL.items()}
    rows = []
    raw_n: dict = {}
    for reg in REGION_FULL:
        sub = df.loc[df["Region"] == reg]
        if len(sub) == 0:
            continue
        ints, w = _flat_ints_and_weights(sub, "region_scale", nmax=20)
        raw_n[reg] = int(ints.size)               # raw # of step intervals (stripplot count)
        ints_w = weighted_boxen_sample(ints / 100.0, w)
        rows.append(pd.DataFrame({"Int": ints_w, "RegionLabel": label[reg]}))

    # Print the raw step-interval N for every region (only CA is flagged on
    # the plot; this lets you see what the rest are, all above N=60).
    n_summary = ", ".join(
        f"{reg}={raw_n[reg]}"
        for reg in sorted(raw_n, key=raw_n.get, reverse=True)
    )
    info(f"panel B step-interval N by region: {n_summary}")

    dfi = pd.concat(rows, ignore_index=True)
    dfi.loc[dfi.RegionLabel=='Circumpolar', 'RegionLabel'] = 'Circum-\npolar'
    order = (
        dfi.groupby("RegionLabel")["Int"]
        .mean()
        .sort_values()
        .index.tolist()
    )
    sns.boxenplot(
        x="RegionLabel", y="Int", data=dfi, ax=ax,
        showfliers=False, order=order, palette="husl",
    )
    # Grey bands = spread of the central-95% bounds across regions (lower band
    # thin → 2.5th pctile consistent; upper band thick → 97.5th pctile varies).
    present = [r for r in REGION_FULL if (df["Region"] == r).any()]
    _, _, _, hi_max = _draw_central95_bands(ax, df, "Region", present)
    ax.set_ylim(0, max(5.0, hi_max + 0.3))
    ax.set_ylabel(r"Step Interval, $I_S$ (semitones)")
    ax.set_xlabel("")

    # Raw-N flag for Central Asia only (placed just under the top of the axis).
    ca_label = label["CA"]
    if "CA" in raw_n and ca_label in order:
        xi = order.index(ca_label)
        ax.text(xi, 2.5, f"N={raw_n['CA']}",
                ha="center", va="top", fontsize=8, color="0.3")


def make_fig2_steps(
    out_path: Path | None = None, redo: bool = False, save: bool = False,
):
    """Render panels C/D: step intervals by ScaleType (C) and by Region (D).

    ``save=False`` (default) returns the live Figure for ipython;
    ``pipeline.py figs`` forces ``save=True`` to write the PDF.
    """
    with stage("figs.fig2_steps"):
        df = load_all_scales()

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        _panel_steps_by_type(axes[0], df)
        _panel_steps_by_region(axes[1], df)

        for ax, letter in zip(axes, "CD"):
            clean_spines(ax)
            ax.text(-0.10, 1.07, letter, transform=ax.transAxes, fontsize=12)

        fig.tight_layout()
    return finish(fig, out_path, save, "fig2_steps.pdf")


def _bar_colors(
    prob: np.ndarray, is_less: np.ndarray, col_st,
) -> List:
    """Per-bin bar colors for the 5-way significance scheme.

    | Category            | Condition                        | Color              |
    |---------------------|----------------------------------|--------------------|
    | Sig. depleted p<0.005 | is_less & prob<0.005           | dark grey          |
    | Sig. depleted p<0.05  | is_less & 0.005<=prob<0.05     | light grey         |
    | Non-sig               | prob>=0.05                     | white              |
    | Sig. enriched p<0.05  | ~is_less & 0.005<=prob<0.05   | light shade of col |
    | Sig. enriched p<0.005 | ~is_less & prob<0.005         | col_st (full)      |
    """
    colors = []
    for p, il in zip(prob, is_less.astype(bool)):
        if p >= 0.05:
            colors.append("white")
        elif il and p < 0.005:
            colors.append(_DEPL_DARK)
        elif il:
            colors.append(_DEPL_LIGHT)
        elif p < 0.005:
            colors.append(col_st)
        else:
            colors.append(light_shade(col_st))
    return colors


def _intervals_legend(ax, col_st) -> None:
    """5-swatch significance legend on the Theory panel."""
    handles = [
        Patch(facecolor=_DEPL_DARK,          edgecolor="k", label="Depleted  p < 0.005"),
        Patch(facecolor=_DEPL_LIGHT,          edgecolor="k", label="Depleted  p < 0.05"),
        Patch(facecolor="white",              edgecolor="k", label="Non-significant"),
        Patch(facecolor=light_shade(col_st), edgecolor="k", label="Enriched  p < 0.05"),
        Patch(facecolor=col_st,               edgecolor="k", label="Enriched  p < 0.005"),
    ]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.15, 1.0),
              frameon=False, fontsize=7, ncol=1)


def _newfig3_intervals_panels(axes: Iterable, df) -> None:
    """Restyled fig4A: 5-way color-coded bars, no Melody overlay."""
    bw = _FIG4A_BW
    bins = np.arange(10, _FIG4A_XMAX + bw, bw)
    X = (bins[:-1] + bw // 2) / 100.0  # bin centers in semitones

    sig = get_significant_intervals_st(i1=_FIG4A_AI, i2=_FIG4A_I2, mode=_FIG4A_MODE)
    prob_all   = sig[:, 0]                    # (n_st, n_bins)
    is_less_all = sig[:, 1].astype(bool)

    for i, (ax, st) in enumerate(zip(axes, SCALE_TYPES)):
        ylim      = _FIG4A_YLIM[st]
        xmax_tick = _FIG4A_XMAX_TICK[st]

        # Integer-semitone gridlines.
        for x in range(1, xmax_tick):
            ax.plot([x, x], [0, ylim], ":k", alpha=0.3, zorder=0)

        count = build_int_prob_lognorm(st=st, mode="")[_FIG4A_AI, _FIG4A_I2, :, 0]
        hist  = count.mean(axis=0)
        hist  = hist / hist.sum()

        if st == "Theory":
            mask = X < 12          # per-plan: Theory X < 12 mask
        else:
            mask = np.ones(X.size, bool)

        colors = _bar_colors(prob_all[i][mask], is_less_all[i][mask], COL_ST[st])
        ax.bar(X[mask], hist[mask], bw / 100.0, color=colors, ec="k", lw=0.8, zorder=3)

        ax.set_xlim(0, 17.3)
        ax.set_title(st, loc="left", fontsize=12)
        ax.set_xlabel(r"Scale Interval, $I_A$ (semitones)")
        ax.set_ylabel("Density")
        ax.set_ylim(0, ylim)
        ax.set_xticks(range(0, xmax_tick, 2))
        ax.set_yticks([])
        clean_spines(ax)

    # Single legend on the Theory panel (last axis).
    _intervals_legend(list(axes)[-1], COL_ST["Theory"])


def make_fig2_intervals(
    out_path: Path | None = None, redo: bool = False, save: bool = False,
):
    """Render panel D: 5-way color-coded interval significance (no Melody).

    ``save=False`` (default) returns the live Figure for ipython;
    ``pipeline.py figs`` forces ``save=True`` to write the PDF.
    """
    with stage("figs.fig2_intervals"):
        df = load_all_scales()
        for st in SCALE_TYPES:
            for mode in ("", _FIG4A_MODE):
                build_int_prob_lognorm(st=st, mode=mode, redo=redo)

        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        _newfig3_intervals_panels(axes, df)

        for ax, letter in zip(axes, "ABC"):
            ax.text(-0.10, 1.07, letter, transform=ax.transAxes, fontsize=12)

        fig.tight_layout()
    return finish(fig, out_path, save, "fig2_intervals.pdf")


# ===========================================================================
# Panel E — Scale range vs N_ints
# ===========================================================================

_RANGE_N_MAX = 14   # x-axis cutoff: most scales lie in n_ints ∈ [2, 14]

# Manual dodge / jitter for the strip cloud (seaborn's stripplot dodge
# spreads the two ScaleTypes too far apart on the categorical axis).
_RANGE_DODGE = 0.16     # ± offset of each ScaleType from the n_ints tick
_RANGE_JITTER = 0.06    # half-width of the cosmetic point jitter


def _newfig3_range_panel(ax, df: pd.DataFrame, range_expected: dict) -> None:
    """Scale range vs N_ints (Vocal + Instrumental; Theory omitted — it is
    octave-pinned, so the contrast is the point).

    Strip cloud of per-scale range in **octaves** with a black median tick
    per (N_ints, ScaleType) cell, plus the iid-sum expected-range line.  Not
    region-weighted (agreed: the range-vs-N_ints trend is robust to region
    balance, and some N_ints cells have too few points for a boxen).
    """
    sts = ("Vocal", "Instrumental")
    sub = df.loc[(df["n_ints"] <= _RANGE_N_MAX) & df["ScaleType"].isin(sts)].copy()
    sub["scale_range_oct"] = sub["scale_range"] / 1200.0    # cents → octaves

    order = [n for n in range(2, _RANGE_N_MAX + 1) if (sub["n_ints"] == n).any()]
    x_tick_map = {n: i for i, n in enumerate(order)}

    # Deterministic seed for the cosmetic point jitter ONLY — this is not an
    # MC/statistics RNG, so a fixed seed just keeps the figure reproducible.
    jrng = np.random.default_rng(0)
    dodge = {st: (j - 0.5) * 2 * _RANGE_DODGE for j, st in enumerate(sts)}

    for st in sts:
        dx = dodge[st]
        st_sub = sub.loc[sub["ScaleType"] == st]
        for n in order:
            vals = st_sub.loc[st_sub["n_ints"] == n, "scale_range_oct"].to_numpy()
            if vals.size == 0:
                continue
            xc = x_tick_map[n] + dx
            xs = xc + jrng.uniform(-_RANGE_JITTER, _RANGE_JITTER, vals.size)
            ax.scatter(xs, vals, s=6, color=COL_ST[st], alpha=0.45,
                       edgecolor="none", zorder=2)
            # Median tick — the summary statistic the dense cells obscure.
            med = float(np.median(vals))
            ax.plot([xc - _RANGE_DODGE * 0.8, xc + _RANGE_DODGE * 0.8],
                    [med, med], color="k", lw=1.4, zorder=6,
                    solid_capstyle="butt")

    # iid-sum expected-range line (octaves), Vocal + Instrumental.
    for st in sts:
        if st not in range_expected:
            continue
        exp_d = range_expected[st]
        xs, ys = [], []
        for n, e in zip(exp_d["n_ints"], exp_d["expected"]):
            if int(n) in x_tick_map:
                xs.append(x_tick_map[int(n)])
                ys.append(float(e) / 1200.0)
        if xs:
            ax.plot(xs, ys, "--", color=COL_ST[st], lw=1.5, zorder=5)

    # Octave y-axis: 0.5-octave ticks + horizontal grid lines.
    ymax = float(np.ceil(sub["scale_range_oct"].max() * 2) / 2)
    ax.set_yticks(np.arange(0, ymax + 0.5, 0.5))
    ax.set_ylim(0, ymax)
    ax.grid(axis="y", ls=":", color="0.7", alpha=0.8, zorder=0)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([str(n) for n in order])
    ax.set_xlabel(r"Number of step intervals, $N_I$")
    ax.set_ylabel("Scale range (octaves)")
    clean_spines(ax)

    handles = (
        [Line2D([], [], marker="o", ls="", color=COL_ST[st], alpha=0.7,
                markersize=5, label=st) for st in sts]
        + [Line2D([], [], color="k", lw=1.4, label="Median"),
           Line2D([], [], ls="--", color="0.4", label="iid null")]
    )
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper left",
              bbox_to_anchor=(0.0, 1.0))


def make_fig2_range(
    out_path: Path | None = None, redo: bool = False, save: bool = False,
):
    """Render panel E: scale range vs n_ints with iid-sum expected line.

    ``save=False`` (default) returns the live Figure for ipython;
    ``pipeline.py figs`` forces ``save=True`` to write the PDF.
    """
    with stage("figs.fig2_range"):
        df = load_all_scales()
        range_expected = build_range_expected(redo=redo)

        fig, ax = plt.subplots(1, 1, figsize=(10, 4))
        _newfig3_range_panel(ax, df, range_expected)

        ax.text(-0.07, 1.07, "E", transform=ax.transAxes, fontsize=12)
        fig.tight_layout()
    return finish(fig, out_path, save, "fig2_range.pdf")


# ===========================================================================
# Composite — Figure 2 (data-section figure)
# ===========================================================================

def make_fig2(
    out_path: Path | None = None, redo: bool = False, save: bool = False,
):
    """Composite data-section fig: step-sizes (C), scale-interval histograms
    (D), and scale range vs n_ints (E).

    Panel letters start at C because paper Fig 2 is assembled by hand in
    Inkscape: panel A is the world map (rendered separately by
    `make_fig2_map`) and panel B is drawn by hand.  This composite covers
    only the panels the code owns, and its lettering deliberately matches the
    published figure — see `paper/figures/artist_studio/README.md`.

    ``save=False`` (default) returns the live Figure for ipython;
    ``pipeline.py figs`` forces ``save=True`` to write the PDF.
    """
    with stage("figs.fig2"):
        df = load_all_scales()

        # Pre-build the interval-significance figdata caches.
        for st in SCALE_TYPES:
            for mode in ("", _FIG4A_MODE):
                build_int_prob_lognorm(st=st, mode=mode, redo=redo)
        range_expected = build_range_expected(redo=redo)

        fig = plt.figure(figsize=(14, 11))
        gs  = GridSpec(3, 12, figure=fig, hspace=0.70, wspace=1.0)

        # Row 0 — step-size boxen.
        ax_a = fig.add_subplot(gs[0, :4])
        ax_b = fig.add_subplot(gs[0, 4:])

        # Row 1 — interval significance.
        ax_c = [fig.add_subplot(gs[1, i:j]) for i, j in [(0,4), (4,8), (8,12)]]

        # Row 2 — scale range.
        ax_f = fig.add_subplot(gs[2, :])

        _panel_steps_by_type(ax_a, df)
        _panel_steps_by_region(ax_b, df)
        _newfig3_intervals_panels(ax_c, df)
        _newfig3_range_panel(ax_f, df, range_expected)

        all_axes = [ax_a, ax_c[0], ax_f]
        ttls = ["C:  Step-sizes", "D:  Scale Intervals", "E:  Scale Range"]
        for ax in [ax_b] + ax_c[1:]:
            clean_spines(ax)
        for ax, letter in zip(all_axes, ttls):
            clean_spines(ax)
            ax.text(-0.10, 1.20, letter, transform=ax.transAxes, fontsize=12,
                    fontweight='bold')
    return finish(fig, out_path, save, "fig2.pdf")



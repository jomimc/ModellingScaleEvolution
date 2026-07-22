# ARCHIVED 2026-07-15 — figs/figdata restructure.  NOT LIVE CODE.
# Nothing imports this module; it is kept for provenance only.
# Plan: docs/figs_restructure_plan_2026-07-15.md
#
# MIGRATION:
#     Moved. This is panel A of paper **Figure 2**; it now lives in `figs/fig2.py`
#         as `make_fig2_map` (cartopy/shapely imports made lazy so the other panels
#         do not pay for the geo stack). Content otherwise verbatim.

"""Equal Earth world map of scale provenance.

Port of the legacy ``MinimalFigs/Src/paper_figs.py::fig1_world``, with two
deliberate changes:

  * the map is drawn on an **Equal Earth** projection (cartopy
    ``ccrs.EqualEarth``) instead of the old plate-carrée geopandas plot;
  * country borders and per-country centroids come from cartopy's Natural
    Earth shapereader — geopandas 1.0 removed the bundled
    ``naturalearth_lowres`` dataset the legacy code relied on.

Scale locations come from ``load_all_scales()`` (its ``latitude`` /
``longitude`` columns are mostly null) and are filled exactly as the legacy
did: ``rename_countries`` maps corpus country labels onto Natural Earth
country names, ``add_latlong`` hard-codes a set of sub-national / island
coordinates, and any still-missing location falls back to its country
polygon's centroid.  Each ScaleType is nudged by a small fixed lat/long
offset so overlapping points stay visible.

First render downloads the Natural Earth 110 m country file via cartopy
(cached afterwards) — needs internet once.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shapely
from cartopy.io import shapereader
from matplotlib.lines import Line2D

from figs.new_fig3 import _finish          # shared save/ipython switch
from scales import load_all_scales
from log import info, stage


_SCALE_TYPES = ("Vocal", "Instrumental", "Theory")

# Colours match the rest of the paper figures (colorblind palette [2, 3, 4]).
_COL_ST = {
    st: c for st, c in zip(
        _SCALE_TYPES, np.array(sns.color_palette("colorblind"))[[2, 3, 4]],
    )
}

# Region code → full name (matches figs.new_fig3._REGION_FULL).
_REGION_FULL = {
    "NA": "North America", "SA": "South America", "Eu": "Europe",
    "Af": "Africa", "ME": "Middle East", "CA": "Central Asia",
    "EA": "East Asia", "SAs": "South Asia", "SEA": "Southeast Asia",
    "Ci": "Circumpolar", "Oc": "Oceania",
}


# ---------------------------------------------------------------------------
# Coordinate fix-ups.  (Country-name cleaning now lives canonically in
# ``scales._clean_country`` → the ``country_clean`` column; this module only
# keeps the map-specific hard-coded lat/long for sub-national corpora.)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Natural Earth country geometries (cartopy shapereader, downloaded + cached)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _country_records() -> list:
    """List of ``(NAME, geometry)`` for the Natural Earth 110 m countries."""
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


# ---------------------------------------------------------------------------
# Scale coordinates
# ---------------------------------------------------------------------------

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
        info(f"world_map: {missing} scale(s) without coordinates were dropped")
    return df


# ---------------------------------------------------------------------------
# Panel + entry point
# ---------------------------------------------------------------------------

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
                marker="o", facecolors="none", edgecolors=[_COL_ST[st]],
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
                edgecolors=[_COL_ST[st]], linewidths=0.6, alpha=0.6, zorder=3,
            )

    n_by_type = df["ScaleType"].value_counts()
    type_handles = [
        Line2D([], [], ls="", marker="o", mec=_COL_ST[st], mfc="none", ms=7)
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
            x0 + indent, y, _REGION_FULL.get(r, r), transform=ax.transAxes,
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


def make_world_map(
    out_path: Path | None = None, redo: bool = False, save: bool = False,
    style: str = "polygon", jitter: float = 2.0, seed: int = 0,
    size_scale: float = 4.0, size_pow: float = 1.0,
):
    """Render the Equal Earth scale-provenance map.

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
    with stage("figs.world_map"):
        df = load_all_scales()
        gauss = jitter if style == "jitter" else 0.0
        df = _build_scale_coords(df, jitter=gauss, seed=seed)
        if style == "polygon":
            df = _jitter_within_polygons(df, seed=seed)

        fig = plt.figure(figsize=(11, 5.5))
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.EqualEarth())
        _world_map_panel(ax, df, style=style, size_scale=size_scale,
                         size_pow=size_pow)
    return _finish(fig, out_path, save, "world_map.pdf")

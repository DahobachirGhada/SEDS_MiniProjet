"""Interactive world medal map built with GeoPandas (Member 2).

Plotly figures only, no Gradio code.

- Country shapes: Natural Earth 1:50m admin-0 countries (public domain), simplified
  once with GeoPandas into processed_data/world_countries.geojson (about 1 MB).
  To rebuild it:  python -m src.analytics.worldmap path/to/ne_50m_admin_0_countries.geojson
- The map is a zoomable, pannable tile map (go.Choroplethmap, MapLibre, free
  carto-darkmatter tiles, no API key). Countries are joined to their medal and
  athlete counts with a GeoDataFrame merge; GeoPandas also gives each region's
  bounds, used to zoom the map on a continent or on the selected countries.
"""
from __future__ import annotations

import math
import sys
from functools import lru_cache
from pathlib import Path

import geopandas as gpd
import pandas as pd
import plotly.graph_objects as go

from src.data import MEDAL_ORDER, PROCESSED_DIR, apply_filters

WORLD_FILE = PROCESSED_DIR / "world_countries.geojson"
METRICS = ["Total medals", "Gold", "Silver", "Bronze", "Medals per 100 athletes"]
FOCUS = ["Auto", "World", "Africa", "Americas", "Asia", "Europe", "Oceania"]
MAP_HEIGHT = 560
# Draw countries above the water and under roads and place labels of the
# carto-darkmatter style. Naming the layer also stops Plotly from looking it up
# while the style is still loading, which threw errors on quick updates.
BELOW_LAYER = "aeroway-runway"
_ASSUMED_WIDTH = 1000  # px, only used to pick a zoom level that fits a region

# IOC codes that src/data.py leaves without their ISO-3 code (it maps them to
# themselves), and ISO codes that differ from Natural Earth's ADM0_A3 key.
NOC_FIX = {"FIJ": "FJI", "GBS": "GNB", "ZIM": "ZWE"}
ISO_ALIAS = {"XKX": "KOS", "PSE": "PSX", "SSD": "SDS"}
# Teams with no country shape (shown in a note under the map title instead).
NO_SHAPE = {"AIN": "Individual Neutral Athletes", "EOR": "Refugee Olympic Team"}


# --------------------------------------------------------------------------
# country shapes
# --------------------------------------------------------------------------
def build_world_file(source: str | Path, out: Path = WORLD_FILE, tolerance: float = 0.02) -> Path:
    """One-off: simplify Natural Earth countries into the small file the app reads."""
    world = gpd.read_file(source)[["ADM0_A3", "NAME", "geometry"]]
    world = world.rename(columns={"ADM0_A3": "iso3", "NAME": "name"})
    world["geometry"] = world.geometry.simplify(tolerance, preserve_topology=True)
    world.to_file(out, driver="GeoJSON", COORDINATE_PRECISION=3)
    return out


@lru_cache(maxsize=1)
def world() -> gpd.GeoDataFrame:
    """Country shapes (iso3, name, geometry), read once."""
    return gpd.read_file(WORLD_FILE)


@lru_cache(maxsize=1)
def _features() -> dict[str, dict]:
    """GeoJSON feature per ISO-3 code (id = code), built once from the GeoDataFrame."""
    fc = world().set_index("iso3")[["geometry"]].__geo_interface__
    return {f["id"]: f for f in fc["features"]}


def world_geojson(codes) -> dict:
    """Only the shapes a trace draws, so each update sends a small figure."""
    features = _features()
    return {"type": "FeatureCollection", "features": [features[c] for c in codes if c in features]}


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def country_stats(d: dict, nocs=None, sports=None, medal_types=None) -> pd.DataFrame:
    """One row per participating country: athletes, Gold/Silver/Bronze/Total, per 100 athletes."""
    athletes = apply_filters(d["athletes"], nocs, sports)
    medals = apply_filters(d["medals"], nocs, sports, medal_types)
    stats = (athletes.groupby("noc")
             .agg(athletes=("noc", "size"), country=("country_long", "first"),
                  continent=("continent", "first"), iso3=("iso3", "first")))
    counts = (medals.groupby(["noc", "medal_type"], observed=False).size()
              .unstack(fill_value=0).reindex(columns=MEDAL_ORDER, fill_value=0))
    stats = stats.join(counts, how="outer").fillna({m: 0 for m in MEDAL_ORDER} | {"athletes": 0})
    for medal in MEDAL_ORDER:
        stats[medal] = stats[medal].astype(int)
    stats["Total medals"] = stats[MEDAL_ORDER].sum(axis=1)
    stats["athletes"] = stats["athletes"].astype(int)
    stats["Medals per 100 athletes"] = (100 * stats["Total medals"]
                                        / stats["athletes"].where(stats["athletes"] > 0)).round(1)
    stats["rank"] = stats["Total medals"].rank(method="min", ascending=False).astype(int)
    stats["iso3"] = [NOC_FIX.get(noc) or ISO_ALIAS.get(iso, iso)
                     for noc, iso in zip(stats.index, stats["iso3"])]
    return stats.reset_index().rename(columns={"index": "noc"})


# --------------------------------------------------------------------------
# view: centre and zoom that fit a set of countries
# --------------------------------------------------------------------------
def _view(shapes: gpd.GeoDataFrame) -> tuple[dict, float]:
    """Centre and zoom that fit these shapes, using their representative points.

    Representative points (not full outlines) keep far-flung territories from
    stretching the view; longitudes are unwrapped when a region crosses 180°.
    """
    if shapes.empty:
        return {"lat": 25, "lon": 10}, 0.9
    pts = shapes.geometry.representative_point()
    lon, lat = pts.x.to_numpy(), pts.y.to_numpy()
    if lon.max() - lon.min() > 180:  # e.g. Oceania, across the date line
        lon = (lon + 360) % 360
    pad = 8
    lon_span = max(lon.max() - lon.min() + 2 * pad, 20)
    lat_min, lat_max = max(lat.min() - pad, -80), min(lat.max() + pad, 80)
    merc = lambda y: math.log(math.tan(math.pi / 4 + math.radians(y) / 2))  # noqa: E731
    lat_span = max(merc(lat_max) - merc(lat_min), 0.2)
    zoom_x = math.log2(_ASSUMED_WIDTH * 360 / (512 * lon_span))
    zoom_y = math.log2(MAP_HEIGHT * 2 * math.pi / (512 * lat_span))
    centre_lat = math.degrees(math.atan(math.sinh((merc(lat_min) + merc(lat_max)) / 2)))
    centre_lon = (lon.min() + lon.max()) / 2
    centre_lon = centre_lon - 360 if centre_lon > 180 else centre_lon
    return {"lat": centre_lat, "lon": centre_lon}, max(min(zoom_x, zoom_y, 5.5), 0.6)


# --------------------------------------------------------------------------
# figure
# --------------------------------------------------------------------------
_NONE = "__none__"  # a location with no shape: keeps an empty layer alive, draws nothing


def _placeholder(rows: gpd.GeoDataFrame) -> pd.DataFrame:
    """An empty layer gets one placeholder row.

    Plotly hides a layer with no locations and then forgets its `below` setting,
    which makes its tile map look up the style's layers mid-update and throw.
    """
    if not rows.empty:
        return rows
    return pd.DataFrame([{"iso3": _NONE, "country": "", "noc": "", "Gold": 0, "Silver": 0,
                          "Bronze": 0, "Total medals": 0, "rank": 0, "athletes": 0,
                          "Medals per 100 athletes": 0}])


def medal_map(d: dict, nocs=None, sports=None, medal_types=None,
              metric: str = "Total medals", focus: str = "Auto") -> go.Figure:
    """Zoomable medal map: colour = chosen metric, grey = took part but no medal.

    Hover shows Gold/Silver/Bronze, total and rank, athletes and medals per 100
    athletes. Selected countries are outlined in gold.
    """
    metric = metric if metric in METRICS else "Total medals"
    stats = country_stats(d, nocs, sports, medal_types)
    shapes = world().merge(stats, on="iso3", how="inner")  # GeoDataFrame join
    medalled = shapes[shapes["Total medals"] > 0]
    others = shapes[(shapes["Total medals"] == 0) & (shapes["athletes"] > 0)]

    custom = ["country", "noc", "Gold", "Silver", "Bronze", "Total medals", "rank",
              "athletes", "Medals per 100 athletes"]
    hover = ("<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
             "Gold %{customdata[2]} · Silver %{customdata[3]} · Bronze %{customdata[4]}<br>"
             "Total %{customdata[5]} medals, rank %{customdata[6]}<br>"
             "%{customdata[7]} athletes · %{customdata[8]} medals per 100 athletes<extra></extra>")
    chosen = shapes[shapes["noc"].isin(nocs)] if nocs else shapes.iloc[0:0]
    top = medalled[metric].max() if not medalled.empty else 1
    has_medals = not medalled.empty
    others, medalled, chosen = _placeholder(others), _placeholder(medalled), _placeholder(chosen)
    # Always the same three layers (empty when unused): Plotly's tile map breaks
    # when an update adds or removes layers.
    fig = go.Figure([
        go.Choroplethmap(
            geojson=world_geojson(others["iso3"]), locations=others["iso3"], z=[0] * len(others),
            colorscale=[[0, "#3A3F4B"], [1, "#3A3F4B"]], showscale=False,
            marker={"opacity": 0.75, "line": {"width": 0.4, "color": "#1F2430"}},
            customdata=others[custom].to_numpy(), hovertemplate=hover, name="No medal",
            below=BELOW_LAYER),
        go.Choroplethmap(
            geojson=world_geojson(medalled["iso3"]), locations=medalled["iso3"], z=medalled[metric],
            colorscale="Viridis", zauto=False, zmin=0, zmax=top if top > 0 else 1,
            marker={"opacity": 0.9, "line": {"width": 0.4, "color": "#1F2430"}},
            showscale=has_medals,
            colorbar={"title": {"text": metric.replace(" per ", "<br>per "), "side": "top"},
                      "thickness": 12, "len": 0.6, "x": 0.99, "xanchor": "right", "y": 0.5,
                      "bgcolor": "rgba(17,24,39,0.6)"},
            customdata=medalled[custom].to_numpy(), hovertemplate=hover, name=metric,
            below=BELOW_LAYER),
        go.Choroplethmap(
            geojson=world_geojson(chosen["iso3"]), locations=chosen["iso3"], z=[0] * len(chosen),
            colorscale=[[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,0)"]], showscale=False,
            marker={"line": {"width": 2.5, "color": "#D9A514"}}, hoverinfo="skip", name="Selected",
            below=BELOW_LAYER),
    ])

    # Zoom: continent picked, or the selected countries, or the whole world.
    if focus in ("Auto", "World"):
        target = shapes[shapes["noc"].isin(nocs)] if (focus == "Auto" and nocs) else shapes.iloc[0:0]
    else:
        target = shapes[shapes["continent"] == focus]
    centre, zoom = _view(target)

    missing = stats[stats["noc"].isin(NO_SHAPE) & (stats["Total medals"] > 0)]
    note = ", ".join(f"{NO_SHAPE[r.noc]} {r['Total medals']} medal{'s' if r['Total medals'] > 1 else ''}"
                     for _, r in missing.iterrows())
    title = f"Medals by country: {metric.lower()}"
    if note:
        title += f"<br><span style='font-size:12px;color:#9CA3AF'>No country shape: {note}</span>"
    fig.update_layout(
        title=title, height=MAP_HEIGHT, margin={"l": 0, "r": 0, "t": 60 if note else 45, "b": 0},
        map={"style": "carto-darkmatter", "center": centre, "zoom": zoom},
        showlegend=False, uirevision=f"{focus}|{tuple(nocs or ())}")
    return fig


if __name__ == "__main__":
    print("Wrote", build_world_file(sys.argv[1]))

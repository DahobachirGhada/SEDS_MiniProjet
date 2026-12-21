"""Tab 4: Competition Arena and schedule (Member 2).

Plotly figures only, no Gradio code.

- gantt(): one bar per sport per day (first session start -> last session end),
  because the 3,887 individual sessions are too many bars to read.
- venue_map(): px.scatter_map (MapLibre, no API key) on the free carto-darkmatter
  style, zoomed on
  Paris, markers sized by number of sessions held at the venue.

Filters: Sport, Medal type, day range and a 'medal events only' toggle. There is
no country filter (schedules have no country). When medal types are selected,
or the toggle is on, only medal sessions are kept.
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data import apply_filters

PARIS_CENTER = {"lat": 48.8600, "lon": 2.3300}
PARIS_ZOOM = 10.3
MAP_COLOR = "#D9A514"

# Schedule venue name -> venue name in venues.csv (only where they differ).
VENUE_ALIASES = {
    "La Concorde 1": "La Concorde", "La Concorde 2": "La Concorde",
    "La Concorde 3": "La Concorde", "La Concorde 4": "La Concorde",
    "South Paris Arena 1": "South Paris Arena", "South Paris Arena 4": "South Paris Arena",
    "South Paris Arena 6": "South Paris Arena",
    "La Chapelle Arena": "Porte de La Chapelle Arena",
    "National Velodrome": "Saint-Quentin-en-Yvelines Velodrome",
    "BMX Stadium": "Saint-Quentin-en-Yvelines BMX Stadium",
    "Chateauroux Shooting Ctr": "Chateauroux Shooting Centre",
    "Nautical St - White water": "Vaires-sur-Marne Nautical Stadium",
    "Nautical St - Flat water": "Vaires-sur-Marne Nautical Stadium",
    "Roland-Garros Stadium": "Stade Roland-Garros",
    "Champ-de-Mars Arena": "Champ de Mars Arena",
    "Le Golf National": "Golf National",
    "Le Bourget Climbing Venue": "Le Bourget Sport Climbing Venue",
}


def _empty(title: str = "No data for these filters") -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        title=title, xaxis={"visible": False}, yaxis={"visible": False},
        annotations=[{"text": "No data for these filters", "x": 0.5, "y": 0.5,
                      "xref": "paper", "yref": "paper", "showarrow": False}],
    )
    return fig


def competition_days(d: dict) -> list[str]:
    """All competition days as ISO strings, for the date pickers."""
    s = d["schedules"]["start_date"]
    return sorted(pd.to_datetime(s).dt.strftime("%Y-%m-%d").unique().tolist())


def filtered_sessions(d: dict, sports=None, medal_types=None,
                      start_day: str | None = None, end_day: str | None = None,
                      medal_only: bool = False) -> pd.DataFrame:
    s = apply_filters(d["schedules"], None, sports).copy()
    if "status" in s:
        s = s[s["status"].astype(str).str.upper() != "CANCELLED"]
    if (medal_types or medal_only) and "event_medal" in s:
        s = s[pd.to_numeric(s["event_medal"], errors="coerce").fillna(0) > 0]
    day = s["start_date"].dt.strftime("%Y-%m-%d")
    if start_day:
        s = s[day >= start_day]
        day = day.loc[s.index]
    if end_day:
        s = s[day <= end_day]
    return s


def _medals_per_sport_day(d: dict, sports=None, medal_types=None) -> pd.Series:
    """Medals awarded per (sport, day), from the medals table."""
    m = apply_filters(d["medals"], None, sports, medal_types)
    if m.empty or "medal_date" not in m:
        return pd.Series(dtype=int)
    day = pd.to_datetime(m["medal_date"], errors="coerce").dt.date
    return m.assign(day=day).dropna(subset=["day"]).groupby(["sport", "day"]).size()


def gantt(d: dict, sports=None, medal_types=None,
          start_day: str | None = None, end_day: str | None = None,
          medal_only: bool = False) -> go.Figure:
    """Timeline: one bar per sport per day, sports sorted by first competition day.

    Bars are coloured by whether the day has a medal event (with a legend);
    the hover shows sessions, events, medal events and medals awarded.
    """
    s = filtered_sessions(d, sports, medal_types, start_day, end_day, medal_only)
    if s.empty:
        return _empty("Competition timeline")

    s = s.assign(day=s["start_date"].dt.date,
                 medal=pd.to_numeric(s.get("event_medal", 0), errors="coerce").fillna(0) > 0)
    blocks = (s.groupby(["sport", "day"])
              .agg(start=("start_date", "min"), end=("end_date", "max"),
                   sessions=("event", "size"), events=("event", "nunique"),
                   medal_sessions=("medal", "sum"),
                   venues=("venue", lambda v: ", ".join(sorted(v.dropna().astype(str).unique()))))
              .reset_index())
    awarded = _medals_per_sport_day(d, sports, medal_types)
    keys = list(zip(blocks["sport"], blocks["day"]))
    blocks["medals"] = [int(awarded.get(k, 0)) for k in keys]
    blocks["kind"] = blocks["medal_sessions"].gt(0).map(
        {True: "Day with medal events", False: "No medal event"})
    order = (blocks.groupby("sport")["start"].min().sort_values().index.tolist())
    fig = px.timeline(blocks, x_start="start", x_end="end", y="sport", color="kind",
                      category_orders={"sport": order,
                                       "kind": ["Day with medal events", "No medal event"]},
                      color_discrete_map={"Day with medal events": MAP_COLOR,
                                          "No medal event": "#56B4E9"},
                      custom_data=["day", "sessions", "events", "medal_sessions",
                                   "medals", "venues"])
    fig.update_traces(hovertemplate=(
        "<b>%{y}</b>, %{customdata[0]}<br>Sessions: %{customdata[1]}"
        "<br>Events: %{customdata[2]}<br>Medal sessions: %{customdata[3]}"
        "<br>Medals awarded: %{customdata[4]}<br>Venue(s): %{customdata[5]}<extra></extra>"))
    fig.update_yaxes(title="")  # first category (earliest sport) at the top
    fig.update_layout(title="Competition timeline (sports sorted by first day, Paris time)",
                      # Legend on its own line under the title (left-aligned), so the two
                      # never overlap in a narrow window.
                      legend={"title": "", "orientation": "h", "y": 1.0, "yanchor": "bottom",
                              "x": 0, "xanchor": "left"},
                      margin={"t": 90},
                      height=max(420, 22 * len(order) + 160), xaxis_title="")
    return fig


def venue_map(d: dict, sports=None, medal_types=None,
              start_day: str | None = None, end_day: str | None = None,
              medal_only: bool = False) -> go.Figure:
    """Paris venues sized by number of sessions under the filters."""
    s = filtered_sessions(d, sports, medal_types, start_day, end_day, medal_only)
    v = d["venues"]
    if s.empty or v.empty:
        return _empty("Venues")

    venue = s["venue"].astype(str).map(lambda n: VENUE_ALIASES.get(n, n))
    counts = venue.value_counts().rename("sessions")
    sports_at = (s.assign(_v=venue).groupby("_v")["sport"]
                 .agg(lambda x: ", ".join(sorted(x.astype(str).unique()))).rename("sports_here"))
    m = (v[["venue", "lat", "lon"]].merge(counts, left_on="venue", right_index=True)
         .merge(sports_at, left_on="venue", right_index=True)
         .dropna(subset=["lat", "lon"]))
    if m.empty:
        return _empty("Venues")

    fig = px.scatter_map(m, lat="lat", lon="lon", size="sessions", size_max=38,
                            hover_name="venue",
                            hover_data={"sessions": True, "sports_here": True,
                                        "lat": False, "lon": False},
                            labels={"sessions": "Sessions", "sports_here": "Sports"},
                            color_discrete_sequence=[MAP_COLOR],
                            center=PARIS_CENTER, zoom=PARIS_ZOOM, height=560)
    fig.update_traces(marker={"opacity": 0.8})
    fig.update_layout(map_style="carto-darkmatter", title="Venues (zoom out for venues outside Paris)",
                      margin={"l": 0, "r": 0, "t": 50, "b": 0})
    return fig

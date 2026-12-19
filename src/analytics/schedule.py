"""Tab 4: Competition Arena and schedule (Member 2).

Plotly figures only, no Gradio code.

- gantt(): one bar per sport per day (first session start -> last session end),
  because the 3,887 individual sessions are too many bars to read.
- venue_map(): px.scatter_mapbox on the free open-street-map style, zoomed on
  Paris, markers sized by number of sessions held at the venue.

Filters: NOC does not apply (schedules have no country). When medal types are
selected, only medal sessions are kept.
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
                      start_day: str | None = None, end_day: str | None = None) -> pd.DataFrame:
    s = apply_filters(d["schedules"], None, sports).copy()
    if "status" in s:
        s = s[s["status"].astype(str).str.upper() != "CANCELLED"]
    if medal_types and "event_medal" in s:
        s = s[pd.to_numeric(s["event_medal"], errors="coerce").fillna(0) > 0]
    day = s["start_date"].dt.strftime("%Y-%m-%d")
    if start_day:
        s = s[day >= start_day]
        day = day.loc[s.index]
    if end_day:
        s = s[day <= end_day]
    return s


def gantt(d: dict, nocs=None, sports=None, medal_types=None,
          start_day: str | None = None, end_day: str | None = None) -> go.Figure:
    """Timeline: one bar per sport per day, coloured by sport."""
    s = filtered_sessions(d, sports, medal_types, start_day, end_day)
    if s.empty:
        return _empty("Competition timeline")

    s = s.assign(day=s["start_date"].dt.date,
                 medal=pd.to_numeric(s.get("event_medal", 0), errors="coerce").fillna(0) > 0)
    blocks = (s.groupby(["sport", "day"])
              .agg(start=("start_date", "min"), end=("end_date", "max"),
                   sessions=("event", "size"), medal_sessions=("medal", "sum"),
                   venues=("venue", lambda v: ", ".join(sorted(v.dropna().astype(str).unique()))))
              .reset_index())
    order = blocks.groupby("sport")["start"].min().sort_values().index.tolist()
    fig = px.timeline(blocks, x_start="start", x_end="end", y="sport", color="sport",
                      category_orders={"sport": order},
                      hover_data={"sport": False, "sessions": True,
                                  "medal_sessions": True, "venues": True},
                      labels={"sport": "", "sessions": "Sessions",
                              "medal_sessions": "Medal sessions", "venues": "Venue(s)"})
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title="Competition timeline (one bar per sport per day, Paris time)",
                      showlegend=False, height=max(420, 22 * len(order) + 160),
                      xaxis_title="")
    return fig


def venue_map(d: dict, nocs=None, sports=None, medal_types=None,
              start_day: str | None = None, end_day: str | None = None) -> go.Figure:
    """Paris venues sized by number of sessions under the filters."""
    s = filtered_sessions(d, sports, medal_types, start_day, end_day)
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

    fig = px.scatter_mapbox(m, lat="lat", lon="lon", size="sessions", size_max=38,
                            hover_name="venue",
                            hover_data={"sessions": True, "sports_here": True,
                                        "lat": False, "lon": False},
                            labels={"sessions": "Sessions", "sports_here": "Sports"},
                            color_discrete_sequence=[MAP_COLOR],
                            center=PARIS_CENTER, zoom=PARIS_ZOOM, height=560)
    fig.update_traces(marker={"opacity": 0.8})
    fig.update_layout(mapbox_style="open-street-map", title="Venues (zoom out for venues outside Paris)",
                      margin={"l": 0, "r": 0, "t": 50, "b": 0})
    return fig

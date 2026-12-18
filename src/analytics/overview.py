"""Overview figures and KPIs for the Gradio app.

All filters are applied with data.apply_filters. Medals are counted from the
medals table (one row per medal), never from medallists.
"""
from __future__ import annotations

import plotly.graph_objects as go

from src.data import MEDAL_ORDER, apply_filters

_MEDAL_COLORS = ["#D9A514", "#A7A9AC", "#A76532"]


def _empty(title: str = "No data for these filters") -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        title=title,
        xaxis={"visible": False},
        yaxis={"visible": False},
        annotations=[{
            "text": "No data for these filters",
            "x": 0.5, "y": 0.5, "xref": "paper", "yref": "paper",
            "showarrow": False,
        }],
    )
    return fig


def kpis(d: dict, nocs=None, sports=None, medal_types=None) -> dict:
    """Headline counts under the active filters."""
    athletes = apply_filters(d["athletes"], nocs, sports, medal_types)
    medals = apply_filters(d["medals"], nocs, sports, medal_types)

    if medals.empty or not {"sport", "event"} <= set(medals.columns):
        events = 0
    else:
        events = int(len(medals[["sport", "event"]].drop_duplicates()))

    return {
        "athletes": int(len(athletes)),
        "countries": int(athletes["noc"].nunique()) if "noc" in athletes else 0,
        "sports": int(athletes["sport"].nunique()) if "sport" in athletes else 0,
        "medals": int(len(medals)),
        "events": events,
    }


def medal_donut(d: dict, nocs=None, sports=None, medal_types=None) -> go.Figure:
    """Gold/Silver/Bronze share of the filtered medal records."""
    medals = apply_filters(d["medals"], nocs, sports, medal_types)
    counts = medals["medal_type"].value_counts().reindex(MEDAL_ORDER, fill_value=0)
    if int(counts.sum()) == 0:
        return _empty()

    fig = go.Figure(data=[go.Pie(
        labels=list(counts.index),
        values=counts.tolist(),
        hole=0.6,
        marker={"colors": _MEDAL_COLORS},
        hovertemplate="%{label}: %{value} medals (%{percent})<extra></extra>",
    )])
    fig.update_layout(title="Medals by type", showlegend=True)
    return fig


def top10_countries(d: dict, nocs=None, sports=None, medal_types=None) -> go.Figure:
    """Top 10 countries by total filtered medal records."""
    medals = apply_filters(d["medals"], nocs, sports, medal_types)
    if medals.empty:
        return _empty()

    counts = (medals.groupby(["noc", "medal_type"], observed=False)
              .size()
              .unstack(fill_value=0)
              .reindex(columns=MEDAL_ORDER, fill_value=0))
    top10 = counts.assign(total=counts.sum(axis=1)).nlargest(10, "total")
    if top10.empty or int(top10["total"].sum()) == 0:
        return _empty()

    fig = go.Figure(data=[go.Bar(
        x=top10.index.tolist(),
        y=top10["total"].tolist(),
        marker={"color": "#4C78A8"},
        hovertemplate="%{x}: %{y} medals<extra></extra>",
    )])
    fig.update_layout(
        title="Top 10 countries by total medals",
        xaxis_title="NOC",
        yaxis_title="Medals",
        xaxis_tickangle=-45,
    )
    return fig

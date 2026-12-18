"""Geographic figures for the Gradio app.

Medals are counted from the medals table (one row per medal). All filters go
through data.apply_filters; no Gradio code lives in this module.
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


def medal_choropleth(d: dict, nocs=None, sports=None, medal_types=None) -> go.Figure:
    """World map of filtered medals by country, using ISO-3 codes."""
    medals = apply_filters(d["medals"], nocs, sports, medal_types)
    if medals.empty or "iso3" not in medals:
        return _empty()

    by_country = (medals.dropna(subset=["iso3"])
                  .groupby("iso3", as_index=False)
                  .agg(medals=("noc", "size"),
                       noc=("noc", "first"),
                       country=("country_long", "first")))
    if by_country.empty:
        return _empty()

    fig = go.Figure(data=[go.Choropleth(
        locations=by_country["iso3"],
        z=by_country["medals"],
        locationmode="ISO-3",
        text=by_country["country"],
        customdata=by_country["noc"],
        hovertemplate=("%{text} (%{customdata}): %{z} medals<extra></extra>"),
        colorscale="Blues",
        colorbar_title="Medals",
    )])
    fig.update_layout(
        title="Medals by country",
        geo={"showframe": False, "showcoastlines": True,
             "projection_type": "equirectangular"},
    )
    return fig


def medal_sunburst(d: dict, nocs=None, sports=None, medal_types=None) -> go.Figure:
    """Continent -> NOC -> sport hierarchy of filtered medal counts."""
    medals = apply_filters(d["medals"], nocs, sports, medal_types)
    if medals.empty:
        return _empty()

    tree = (medals.groupby(["continent", "noc", "sport"], observed=True)
            .size().reset_index(name="medals"))
    if tree.empty:
        return _empty()

    total = int(tree["medals"].sum())
    ids = ["all"]
    labels = ["All medals"]
    parents = [""]
    values = [total]
    hover = [f"All medals: {total} medals"]

    cont = tree.groupby("continent", as_index=False)["medals"].sum()
    for _, row in cont.iterrows():
        ids.append("c|" + str(row["continent"]))
        labels.append(str(row["continent"]))
        parents.append("all")
        values.append(int(row["medals"]))
        hover.append(f"{row['continent']}: {int(row['medals'])} medals")

    nocs_df = tree.groupby(["continent", "noc"], as_index=False)["medals"].sum()
    for _, row in nocs_df.iterrows():
        ids.append("n|" + str(row["continent"]) + "|" + str(row["noc"]))
        labels.append(str(row["noc"]))
        parents.append("c|" + str(row["continent"]))
        values.append(int(row["medals"]))
        hover.append(f"{row['noc']}: {int(row['medals'])} medals")

    for _, row in tree.iterrows():
        ids.append("s|" + str(row["continent"]) + "|" + str(row["noc"])
                   + "|" + str(row["sport"]))
        labels.append(str(row["sport"]))
        parents.append("n|" + str(row["continent"]) + "|" + str(row["noc"]))
        values.append(int(row["medals"]))
        hover.append(f"{row['sport']}: {int(row['medals'])} medals")

    fig = go.Figure(data=[go.Sunburst(
        ids=ids, labels=labels, parents=parents, values=values,
        text=hover,
        hovertemplate="%{text}<extra></extra>",
        branchvalues="total",
    )])
    fig.update_layout(title="Medals by continent, country and sport")
    return fig


def compare_countries(d: dict, nocs=None, sports=None, medal_types=None) -> go.Figure:
    """Grouped Gold/Silver/Bronze bars for the selected NOCs (or top 10)."""
    medals = apply_filters(d["medals"], nocs, sports, medal_types)
    if medals.empty:
        return _empty()

    counts = (medals.groupby(["noc", "medal_type"], observed=False)
              .size()
              .unstack(fill_value=0)
              .reindex(columns=MEDAL_ORDER, fill_value=0))
    if nocs:
        selected = [noc for noc in nocs if noc in counts.index]
        counts = counts.reindex(selected)
    else:
        counts = counts.assign(total=counts.sum(axis=1)).nlargest(10, "total")
    if counts.empty or int(counts.to_numpy().sum()) == 0:
        return _empty()

    selected_title = "selected countries" if nocs else "top 10 countries by total medals"
    fig = go.Figure(data=[
        go.Bar(name=medal, x=counts.index.tolist(), y=counts[medal].tolist(),
               marker={"color": color},
               hovertemplate="%{x}: %{y} " + medal + " medals<extra></extra>")
        for medal, color in zip(MEDAL_ORDER, _MEDAL_COLORS)
    ])
    fig.update_layout(
        title=f"Medals by type ({selected_title})",
        barmode="group",
        xaxis_title="NOC",
        yaxis_title="Medals",
        xaxis_tickangle=-45,
    )
    return fig

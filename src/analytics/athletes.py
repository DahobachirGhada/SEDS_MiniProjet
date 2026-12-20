"""Tab 3: Athlete performance and profile cards (Member 2).

Plotly figures and HTML only, no Gradio code. Every function takes the
dict returned by load_data() plus the global filters.

Medal filter on athlete tables: the athletes table has no medal column, so
when medal types are selected we keep only athletes who won one of those
medals (looked up in `medallists`). An empty medal filter keeps everyone.
"""
from __future__ import annotations

import html
import re

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data import apply_filters

# Okabe-Ito colours (colorblind-safe): reddish purple and blue.
GENDER_COLORS = {"Female": "#CC79A7", "Male": "#0072B2", "Unknown": "#9AA0A6"}
TOP_N = 15

try:  # optional: ISO-3 -> ISO-2 for the flag image
    import pycountry
except ImportError:  # pragma: no cover
    pycountry = None


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _empty(title: str = "No data for these filters") -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        title=title, xaxis={"visible": False}, yaxis={"visible": False},
        annotations=[{"text": "No data for these filters", "x": 0.5, "y": 0.5,
                      "xref": "paper", "yref": "paper", "showarrow": False}],
    )
    return fig


def _code(s: pd.Series) -> pd.Series:
    return s.astype("string").str.replace(r"\.0$", "", regex=True)


def filtered_athletes(d: dict, nocs=None, sports=None, medal_types=None) -> pd.DataFrame:
    """Athletes under the global filters (see module docstring for medals)."""
    a = apply_filters(d["athletes"], nocs, sports)
    if medal_types:
        med = apply_filters(d["medallists"], nocs, None, medal_types)
        col = next((c for c in ("code_athlete", "code", "athlete_code") if c in med), None)
        if col is not None:
            a = a[_code(a["code"]).isin(set(_code(med[col]).dropna()))]
    return a


# --------------------------------------------------------------------------
# athlete search + profile card
# --------------------------------------------------------------------------
def athlete_choices(d: dict, nocs=None, sports=None, medal_types=None) -> list[tuple[str, str]]:
    """(label, athlete code) pairs for the search dropdown, sorted by name."""
    a = filtered_athletes(d, nocs, sports, medal_types).sort_values("name")
    labels = a["name"].astype(str) + "  (" + a["noc"].astype(str) + ", " + a["sport"].astype(str) + ")"
    return list(zip(labels, _code(a["code"]).astype(str)))


def _initials(name: str) -> str:
    parts = [p for p in str(name).split() if p]
    if not parts:
        return "?"
    return (parts[0][0] + (parts[-1][0] if len(parts) > 1 else "")).upper()


def _iso2(iso3: str) -> str | None:
    if pycountry is None or not isinstance(iso3, str):
        return None
    c = pycountry.countries.get(alpha_3=iso3)
    return c.alpha_2.lower() if c else None


def _fmt(value, unit: str = "") -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)) or value is pd.NA:
        return "n/a"
    if isinstance(value, float):
        value = f"{value:.0f}" if value.is_integer() else f"{value:.1f}"
    return f"{value}{unit}"


def _text(value) -> str:
    """Escape a free-text field; the raw data uses <br> as line breaks."""
    if value is None or value is pd.NA or (isinstance(value, float) and pd.isna(value)):
        return "n/a"
    parts = re.split(r"<\s*/?\s*(?:br|p)\s*/?\s*>", str(value), flags=re.I)
    parts = [re.sub(r"<[^>]+>", "", p).strip() for p in parts]
    return "<br>".join(html.escape(p) for p in parts if p) or "n/a"


def profile_card(d: dict, code: str | None) -> str:
    """HTML profile card for one athlete (initials avatar, flag, key facts)."""
    if not code:
        return "<div class='athlete-card empty'>Pick an athlete to see the profile card.</div>"
    a = d["athletes"]
    row = a[_code(a["code"]) == str(code)]
    if row.empty:
        return "<div class='athlete-card empty'>Athlete not found.</div>"
    r = row.iloc[0]

    medals = d["medallists"]
    col = next((c for c in ("code_athlete", "code") if c in medals), None)
    won = medals[_code(medals[col]) == str(code)] if col else medals.iloc[0:0]
    medal_line = ", ".join(f"{m} ({e})" for m, e in zip(won["medal_type"], won["event"])) or "None"

    iso2 = _iso2(r.get("iso3"))
    noc = html.escape(str(r.get("noc", "")))
    flag = (f"<img class='flag' src='https://flagcdn.com/w40/{iso2}.png' alt='{noc}'>"
            if iso2 else "")
    av_color = GENDER_COLORS.get(r.get("gender"), "#9AA0A6")
    country = html.escape(str(r.get("country_long") or r.get("country") or ""))

    rows = [
        ("Country", f"{flag}<span>{country} ({noc})</span>"),
        ("Sport(s)", _text(r.get("disciplines"))),
        ("Gender", _text(r.get("gender"))),
        ("Age", _fmt(r.get("age"), " years")),
        ("Height", _fmt(r.get("height"), " cm")),
        ("Weight", _fmt(r.get("weight"), " kg")),
        ("Coach", _text(r.get("coach"))),
        ("Medals", html.escape(medal_line)),
    ]
    body = "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in rows)
    nickname = r.get("nickname")
    nick = (f"<div class='nick'>\u201c{html.escape(str(nickname))}\u201d</div>"
            if isinstance(nickname, str) and nickname.strip() else "")
    return (
        "<div class='athlete-card'>"
        f"<div class='avatar' style='background:{av_color}'>{html.escape(_initials(r.get('name')))}</div>"
        f"<div class='info'><div class='name'>{html.escape(str(r.get('name')))}</div>{nick}"
        f"<table>{body}</table></div></div>"
    )


def top_athletes(d: dict, nocs=None, sports=None, medal_types=None, n: int = 25) -> pd.DataFrame:
    """Athletes ranked by medals won (gold first, then silver, bronze), under the filters.

    Counted from `medallists` (one row per athlete per medal, so a team medal counts
    once for each team member). The `code` column is the athlete code.
    """
    med = apply_filters(d["medallists"], nocs, sports, medal_types)
    col = next((c for c in ("code_athlete", "code") if c in med), None)
    columns = ["Athlete", "Country", "Sport", "Gold", "Silver", "Bronze", "Total", "code"]
    if med.empty or col is None:
        return pd.DataFrame(columns=columns)
    med = med.assign(code=_code(med[col])).dropna(subset=["code"])
    counts = (med.groupby(["code", "medal_type"], observed=False).size()
              .unstack(fill_value=0).reindex(columns=["Gold", "Silver", "Bronze"], fill_value=0))
    counts["Total"] = counts.sum(axis=1)
    counts = counts[counts["Total"] > 0]
    info = (med.groupby("code")
            .agg(Athlete=("name", "first"), Country=("noc", "first"),
                 Sport=("sport", lambda x: ", ".join(sorted(x.astype(str).unique())))))
    table = info.join(counts, how="inner").reset_index()
    table = table.sort_values(["Gold", "Silver", "Bronze", "Athlete"],
                              ascending=[False, False, False, True]).head(n)
    return table[columns].reset_index(drop=True)


# --------------------------------------------------------------------------
# charts
# --------------------------------------------------------------------------
def age_distribution(d: dict, nocs=None, sports=None, medal_types=None, by: str = "Sport") -> go.Figure:
    """Box plot of age, by sport (coloured by gender) or by gender."""
    a = filtered_athletes(d, nocs, sports, medal_types).dropna(subset=["age"])
    a = a[a["gender"].isin(["Female", "Male"])]
    if a.empty:
        return _empty("Age distribution")

    if by == "Gender":
        fig = px.box(a, x="gender", y="age", color="gender", points="outliers",
                     color_discrete_map=GENDER_COLORS, hover_data=["name", "noc", "sport"],
                     labels={"age": "Age (years)", "gender": ""})
        fig.update_layout(title="Age distribution by gender", showlegend=False)
        return fig

    order = a.groupby("sport")["age"].median().sort_values().index.tolist()
    fig = px.box(a, y="sport", x="age", color="gender", orientation="h", points=False,
                 color_discrete_map=GENDER_COLORS, category_orders={"sport": order},
                 labels={"age": "Age (years)", "sport": "", "gender": "Gender"})
    fig.update_layout(title="Age distribution by sport (sorted by median age)",
                      height=max(420, 22 * len(order) + 140), boxmode="group")
    return fig


def gender_distribution(d: dict, nocs=None, sports=None, medal_types=None, by: str = "Sport") -> go.Figure:
    """Stacked bars of athletes per gender for the top 15 sports or countries."""
    a = filtered_athletes(d, nocs, sports, medal_types)
    a = a[a["gender"].isin(["Female", "Male"])]
    if a.empty:
        return _empty("Gender distribution")

    key = "sport" if by == "Sport" else "noc"
    counts = a.groupby([key, "gender"]).size().unstack(fill_value=0)
    counts = counts.assign(total=counts.sum(axis=1)).nlargest(TOP_N, "total")
    long = (counts.drop(columns="total").reset_index()
            .melt(id_vars=key, var_name="gender", value_name="athletes"))
    long["share"] = long["athletes"] / long[key].map(counts["total"])
    fig = px.bar(long, y=key, x="athletes", color="gender", orientation="h",
                 color_discrete_map=GENDER_COLORS, custom_data=["share"],
                 category_orders={key: counts.index.tolist()},
                 labels={key: "", "athletes": "Athletes", "gender": "Gender"})
    fig.update_traces(hovertemplate="%{y}: %{x} athletes (%{customdata[0]:.0%})<extra></extra>")
    label = "sports" if key == "sport" else "countries"
    fig.update_layout(title=f"Gender split, top {len(counts)} {label} by athletes",
                      barmode="stack", height=max(380, 26 * len(counts) + 140))
    return fig

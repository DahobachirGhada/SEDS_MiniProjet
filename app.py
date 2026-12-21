"""Paris 2024 Olympics dashboard: Gradio app (Member 2).

Run from the project root:  python app.py

Sections (picked from the left sidebar): Overview, Global and Continental
(figures by Member 1), Athletes, Competition Arena (Member 2), AI Predictor
(model and prediction UI by Member 3, embedded here, plus a "Sport DNA" chart by
Member 2). Each dashboard section has its own filter panel; the AI Predictor has
only its own inputs.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

import gradio as gr
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import xgboost as xgb

from src import data as data_mod
from src.analytics import athletes as ath
from src.analytics import geo, overview
from src.analytics import schedule as sched
from src.analytics import worldmap
from src.model.predict import DISPLAY_NAMES, MODEL_PATH, load_model, reference
from src.model.ui import build_ai_tab

# --------------------------------------------------------------------------
# Shared look: one dark Plotly template for every figure
# --------------------------------------------------------------------------
MEDAL_COLORS = {"Gold": "#D9A514", "Silver": "#A7A9AC", "Bronze": "#A76532"}
# Okabe-Ito, a colorblind-safe palette, for everything that is not a medal.
OKABE_ITO = ["#56B4E9", "#E69F00", "#009E73", "#CC79A7", "#0072B2",
             "#D55E00", "#F0E442", "#999999"]
TEXT = "#E5E7EB"
GRID = "rgba(229, 231, 235, 0.12)"
pio.templates["paris"] = go.layout.Template(layout=go.Layout(
    font={"family": "Inter, Segoe UI, sans-serif", "size": 13, "color": TEXT},
    title={"font": {"size": 17}, "x": 0.01},
    colorway=OKABE_ITO,
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis={"gridcolor": GRID, "zerolinecolor": GRID},
    yaxis={"gridcolor": GRID, "zerolinecolor": GRID},
    geo={"bgcolor": "rgba(0,0,0,0)", "landcolor": "#2B303B", "lakecolor": "#1F2430",
         "showocean": True, "oceancolor": "#1F2430", "coastlinecolor": "#5B6270",
         "countrycolor": "#5B6270", "subunitcolor": "#5B6270"},
    margin={"l": 40, "r": 20, "t": 60, "b": 40},
    hoverlabel={"font": {"size": 12}},
))
pio.templates.default = "plotly_dark+paris"


# --------------------------------------------------------------------------
# Data: Member 1's load_data(), with a fallback to processed_data/*.csv
# --------------------------------------------------------------------------
def _from_processed() -> dict[str, pd.DataFrame]:
    """Rebuild load_data()'s output from the cleaned CSVs in processed_data/."""
    folder = data_mod.PROCESSED_DIR
    d = {name: pd.read_csv(folder / f"{name}.csv", low_memory=False)
         for name in ("athletes", "medals", "medallists", "events", "schedules", "venues", "nocs")}
    for name in ("medals", "medallists"):
        df = d[name]
        df["medal_type"] = pd.Categorical(df["medal_type"], categories=data_mod.MEDAL_ORDER, ordered=True)
        if "medal_date" in df:
            df["medal_date"] = pd.to_datetime(df["medal_date"], errors="coerce")
    a = d["athletes"]
    a["birth_date"] = pd.to_datetime(a["birth_date"], errors="coerce")
    a["disciplines_list"] = a["disciplines_list"].apply(data_mod._to_list)
    s = d["schedules"]
    s["start_date"] = pd.to_datetime(s["start_date"], errors="coerce")
    s["end_date"] = pd.to_datetime(s["end_date"], errors="coerce")
    s["day"] = s["start_date"].dt.date
    if "sports" in d["venues"]:
        d["venues"]["sport_list"] = d["venues"]["sports"].apply(data_mod._to_list)
    return d


@lru_cache(maxsize=1)
def get_data() -> dict[str, pd.DataFrame]:
    try:
        return data_mod.load_data()
    except FileNotFoundError:
        print("Raw Kaggle CSVs not found in data/, using processed_data/ instead.")
        return _from_processed()


D = get_data()
OPTIONS = data_mod.filter_options(D)
DAYS = sched.competition_days(D)

# Precomputed once at startup: medal counts per country, sport and continent.
# The rankings below filter this small table instead of the full medals table.
MEDAL_COUNTS = (D["medals"]
                .groupby(["noc", "sport", "continent", "medal_type"], observed=True)
                .size().rename("medals").reset_index())


# --------------------------------------------------------------------------
# Model: loaded once at startup (load_model() is cached by Member 3)
# --------------------------------------------------------------------------
def _load_model_at_startup() -> str | None:
    """Load the model once. Return an error message instead of crashing the dashboard."""
    try:
        load_model()
    except FileNotFoundError:
        msg = (f"AI Predictor unavailable: model file not found at {MODEL_PATH}. "
               "Pull models/medal_model.joblib from the repo, or re-run section 14 of "
               "ml_work_full.ipynb to create it.")
    except Exception as error:  # e.g. scikit-learn / xgboost version mismatch
        msg = (f"AI Predictor unavailable: could not load {MODEL_PATH.name} "
               f"({type(error).__name__}: {error}). Install the versions in requirements.txt.")
    else:
        return None
    print(msg)
    return msg


MODEL_ERROR = _load_model_at_startup()
SPORTS_ML = sorted(reference()["sport"].dropna().unique())


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _key(values) -> tuple:
    """Gradio gives lists; lru_cache needs hashable tuples."""
    return tuple(values) if values else ()


def _csv(df: pd.DataFrame, name: str) -> str:
    """Write a table to a temporary CSV for a download button, return its path."""
    text = df.to_csv(index=False)
    folder = Path(tempfile.gettempdir()) / "paris2024_downloads"
    folder.mkdir(exist_ok=True)
    path = folder / f"{name}_{hashlib.md5(text.encode()).hexdigest()[:10]}.csv"
    if not path.exists():
        path.write_text(text, encoding="utf-8")
    return str(path)


def _medal_table(nocs: tuple, sports: tuple, medals: tuple) -> pd.DataFrame:
    """Gold / Silver / Bronze / Total per country under the filters (precomputed counts)."""
    m = MEDAL_COUNTS
    if nocs:
        m = m[m["noc"].isin(nocs)]
    if sports:
        m = m[m["sport"].isin(sports)]
    if medals:
        m = m[m["medal_type"].isin(medals)]
    table = (m.pivot_table(index="noc", columns="medal_type", values="medals",
                           aggfunc="sum", fill_value=0, observed=False)
             .reindex(columns=data_mod.MEDAL_ORDER, fill_value=0))
    table.columns = list(table.columns)
    table["Total"] = table.sum(axis=1)
    return table[table["Total"] > 0]


def _rank(table: pd.DataFrame, rank_by: str) -> pd.DataFrame:
    if rank_by == "Gold first":  # the official Olympic ranking
        return table.sort_values(["Gold", "Silver", "Bronze"], ascending=False)
    return table.sort_values(["Total", "Gold"], ascending=False)


def _empty(title: str) -> go.Figure:
    return go.Figure().update_layout(
        title=title, xaxis={"visible": False}, yaxis={"visible": False},
        annotations=[{"text": "No data for these filters", "x": 0.5, "y": 0.5,
                      "xref": "paper", "yref": "paper", "showarrow": False}])


# --------------------------------------------------------------------------
# Overview
# --------------------------------------------------------------------------
def _kpi_html(nocs, sports, medals) -> str:
    k = overview.kpis(D, list(nocs), list(sports), list(medals))
    tiles = [("Athletes", k["athletes"]), ("Countries", k["countries"]),
             ("Sports", k["sports"]), ("Medals", k["medals"]), ("Medal events", k["events"])]
    return "<div class='kpis'>" + "".join(
        f"<div class='kpi'><div class='v'>{v:,}</div><div class='l'>{l}</div></div>" for l, v in tiles
    ) + "</div>"


def top10_fig(table: pd.DataFrame, rank_by: str) -> go.Figure:
    top = _rank(table, rank_by).head(10)
    if top.empty:
        return _empty("Top 10 countries")
    fig = go.Figure([
        go.Bar(name=medal, x=top.index, y=top[medal], marker_color=MEDAL_COLORS[medal],
               hovertemplate="%{x}: %{y} " + medal + "<extra></extra>")
        for medal in data_mod.MEDAL_ORDER])
    order = "gold first (official ranking)" if rank_by == "Gold first" else "total medals"
    fig.update_layout(title=f"Top 10 countries, ranked by {order}", barmode="stack",
                      xaxis_title="NOC", yaxis_title="Medals", xaxis_tickangle=-45,
                      legend={"orientation": "h", "y": 1.02, "yanchor": "bottom",
                              "x": 1, "xanchor": "right", "traceorder": "normal"})
    return fig


@lru_cache(maxsize=256)
def _overview(nocs: tuple, sports: tuple, medals: tuple, rank_by: str):
    table = _rank(_medal_table(nocs, sports, medals), rank_by)
    download = table.reset_index().rename(columns={"noc": "NOC"})
    download.insert(0, "Rank", range(1, len(download) + 1))
    return (_kpi_html(nocs, sports, medals),
            overview.medal_donut(D, list(nocs), list(sports), list(medals)),
            top10_fig(table, rank_by),
            _csv(download, "medal_table"))


def update_overview(nocs, sports, medals, rank_by):
    return _overview(_key(nocs), _key(sports), _key(medals), rank_by)


# --------------------------------------------------------------------------
# Global and Continental
# --------------------------------------------------------------------------
def medal_treemap(nocs, sports, medals, top_n: int) -> go.Figure:
    """Continent > country > sport treemap for the top N countries by total medals.

    Uses Member 1's sunburst hierarchy (same counts), drawn as a treemap, which
    stays readable with many slices.
    """
    table = _medal_table(nocs, sports, medals)
    if table.empty:
        return _empty("Medals by continent, country and sport")
    top = _rank(table, "Total medals").head(int(top_n)).index.tolist()
    sun = geo.medal_sunburst(D, top, list(sports), list(medals))
    if not sun.data:
        return sun
    t = sun.data[0]
    fig = go.Figure(go.Treemap(ids=t.ids, labels=t.labels, parents=t.parents, values=t.values,
                               text=t.text, hovertemplate="%{text}<extra></extra>",
                               branchvalues="total", textinfo="label+value", maxdepth=3))
    fig.update_layout(title=f"Medals by continent, country and sport (top {len(top)} countries)",
                      height=520, margin={"l": 10, "r": 10, "t": 50, "b": 10},
                      treemapcolorway=OKABE_ITO)
    return fig


@lru_cache(maxsize=256)
def _global(nocs: tuple, sports: tuple, medals: tuple, top_n: int, metric: str, focus: str):
    return (worldmap.medal_map(D, list(nocs), list(sports), list(medals), metric, focus),
            medal_treemap(nocs, sports, medals, top_n),
            geo.compare_countries(D, list(nocs), list(sports), list(medals)))


def update_global(nocs, sports, medals, top_n, metric, focus):
    """The Gold/Silver/Bronze comparison chart only appears when 2+ countries are picked:
    without a selection it repeated Overview's top-10 chart and the map's hover."""
    world, tree, compare = _global(_key(nocs), _key(sports), _key(medals), int(top_n), metric, focus)
    comparing = len(nocs or []) >= 2
    return (world, tree, gr.update(value=compare if comparing else None, visible=comparing),
            gr.update(visible=not comparing))


# --------------------------------------------------------------------------
# Athletes
# --------------------------------------------------------------------------
@lru_cache(maxsize=256)
def _choices(nocs: tuple, sports: tuple, medals: tuple):
    return ath.athlete_choices(D, list(nocs), list(sports), list(medals))


@lru_cache(maxsize=256)
def _age(nocs: tuple, sports: tuple, medals: tuple, by: str):
    return ath.age_distribution(D, list(nocs), list(sports), list(medals), by)


@lru_cache(maxsize=256)
def _gender(nocs: tuple, sports: tuple, medals: tuple, by: str):
    return ath.gender_distribution(D, list(nocs), list(sports), list(medals), by)


@lru_cache(maxsize=256)
def _top_athletes(nocs: tuple, sports: tuple, medals: tuple):
    table = ath.top_athletes(D, list(nocs), list(sports), list(medals))
    shown = table.drop(columns="code")
    rows = list(zip(table["Athlete"], table["Country"], table["code"]))
    return shown, rows, _csv(shown, "top_athletes")


def update_athletes(nocs, sports, medals, age_by, gender_by, current):
    key = (_key(nocs), _key(sports), _key(medals))
    choices = _choices(*key)
    value = current if current in {c for _, c in choices} else None
    shown, codes, path = _top_athletes(*key)
    return (gr.update(choices=choices, value=value,
                      label=f"Search an athlete ({len(choices):,} match the filters)"),
            ath.profile_card(D, value),
            _age(*key, age_by),
            _gender(*key, gender_by),
            shown, codes, path)


def pick_from_table(rows, nocs, sports, medals, evt: gr.SelectData):
    """Clicking a row of the top-athletes table opens that athlete's profile card.

    Matches on the clicked row's values (athlete, country), not its position,
    so it still works after the table's search box filters the rows.
    """
    clicked = list(evt.row_value or [])[:2]
    code = next((c for name, noc, c in rows if [name, noc] == clicked), None)
    if code is None:
        return gr.update(), gr.update()
    in_search = code in {c for _, c in _choices(_key(nocs), _key(sports), _key(medals))}
    return (gr.update(value=code) if in_search else gr.update()), ath.profile_card(D, code)


# --------------------------------------------------------------------------
# Competition Arena (no country filter: schedules have no country)
# --------------------------------------------------------------------------
def _day_range(start, end):
    if start and end and start > end:
        start, end = end, start
    return start, end


@lru_cache(maxsize=256)
def _arena(sports: tuple, medals: tuple, start, end, medal_only: bool):
    start, end = _day_range(start, end)
    return (sched.gantt(D, list(sports), list(medals), start, end, medal_only),
            sched.venue_map(D, list(sports), list(medals), start, end, medal_only))


def update_arena(sports, medals, start, end, medal_only):
    return _arena(_key(sports), _key(medals), start, end, bool(medal_only))


# --------------------------------------------------------------------------
# AI Predictor: "Sport DNA" (mean |SHAP| of the real model, per sport)
# --------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _sport_dna_table() -> pd.DataFrame:
    """Mean absolute SHAP value of each feature, per sport, over the Paris 2024 athletes.

    Same SHAP values and feature grouping as Member 3's explain(), computed for all
    athletes in one batch instead of one row at a time.
    """
    saved = load_model()
    prepare, booster = saved["model"][0], saved["model"][-1].get_booster()
    df = reference()
    contribs = booster.predict(xgb.DMatrix(prepare.transform(df[saved["features"]])),
                               pred_contribs=True)[:, :-1]  # last column = base value
    names = []
    for column in prepare.get_feature_names_out():
        column = column.split("__", 1)[1]
        if column not in DISPLAY_NAMES:  # one-hot column, such as "sport_Judo"
            column = column.split("_", 1)[0]
        names.append(DISPLAY_NAMES[column])
    per_athlete = pd.DataFrame(contribs).T.groupby(names).sum().T.abs()
    return per_athlete.groupby(df["sport"].to_numpy()).mean()


def dna_fig(sport: str | None) -> go.Figure:
    table = _sport_dna_table()
    if not sport or sport not in table.index:
        return go.Figure().update_layout(title="Sport DNA: choose a sport")
    row = table.loc[sport].sort_values()  # Plotly draws from the bottom up
    fig = go.Figure(go.Bar(x=row.to_numpy(), y=row.index, orientation="h",
                           marker_color=MEDAL_COLORS["Gold"],
                           hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_layout(title=f"{sport} DNA: what the model relies on most",
                      xaxis_title="Average |SHAP value| over this sport's athletes",
                      yaxis={"automargin": True}, height=360)
    return fig


# --------------------------------------------------------------------------
# Layout: sidebar navigation, one section shown at a time
# --------------------------------------------------------------------------
def _svg(body: str) -> str:
    svg = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' "
           "stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>"
           f"{body}</svg>")
    return f'url("data:image/svg+xml,{quote(svg)}")'


ICONS = {  # Lucide icons (ISC licence), drawn with a CSS mask in the text colour
    "toggle": "<rect width='18' height='18' x='3' y='3' rx='2'/><path d='M9 3v18'/>",
    "overview": ("<rect width='7' height='7' x='3' y='3' rx='1'/><rect width='7' height='7' x='14' y='3' rx='1'/>"
                 "<rect width='7' height='7' x='14' y='14' rx='1'/><rect width='7' height='7' x='3' y='14' rx='1'/>"),
    "global": ("<circle cx='12' cy='12' r='10'/><path d='M12 2a14.5 14.5 0 0 0 0 20 14.5 14.5 0 0 0 0-20'/>"
               "<path d='M2 12h20'/>"),
    "athletes": ("<path d='M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2'/><circle cx='9' cy='7' r='4'/>"
                 "<path d='M22 21v-2a4 4 0 0 0-3-3.87'/><path d='M16 3.13a4 4 0 0 1 0 7.75'/>"),
    "arena": ("<path d='M8 2v4'/><path d='M16 2v4'/><rect width='18' height='18' x='3' y='4' rx='2'/>"
              "<path d='M3 10h18'/>"),
    "ai": ("<path d='M9.937 15.5A2 2 0 0 0 8.5 14.063l-6.135-1.582a.5.5 0 0 1 0-.962L8.5 9.936A2 2 0 0 0 "
           "9.937 8.5l1.582-6.135a.5.5 0 0 1 .963 0L14.063 8.5A2 2 0 0 0 15.5 9.937l6.135 1.581a.5.5 0 0 1 0 "
           ".964L15.5 14.063a2 2 0 0 0-1.437 1.437l-1.582 6.135a.5.5 0 0 1-.963 0z'/>"
           "<path d='M20 3v4'/><path d='M22 5h-4'/>"),
}
SECTIONS = {"overview": "Overview", "global": "Global and Continental", "athletes": "Athletes",
            "arena": "Competition Arena", "ai": "AI Predictor"}

_COLLAPSED = """
  #sidebar {flex:0 0 64px !important; width:64px !important; min-width:64px !important; max-width:64px}
  #sidebar .nav-btn {font-size:0 !important; justify-content:center; padding:10px 0; gap:0}
  #sidebar .brand {display:none}
"""
CSS = """
#shell {flex-wrap:nowrap; align-items:flex-start; gap:20px}
#sidebar {position:sticky; top:12px; align-self:flex-start; flex:0 0 240px !important; width:240px;
  min-width:240px !important; max-width:240px; gap:4px; padding:12px 10px; border-radius:14px;
  background:var(--block-background-fill); border:1px solid var(--border-color-primary);
  transition:flex-basis .2s, width .2s, min-width .2s, max-width .2s; overflow:hidden}
#sidebar .brand {font-weight:700; font-size:15px; padding:2px 12px 8px; white-space:nowrap;
  color:var(--body-text-color)}
#sidebar .nav-btn {justify-content:flex-start; gap:10px; font-size:14.5px; text-align:left; white-space:nowrap;
  overflow:hidden; border:none; border-left:3px solid transparent; border-radius:8px; box-shadow:none;
  background:transparent; color:var(--body-text-color-subdued); font-weight:500; padding:10px 12px;
  min-height:42px}
#sidebar .nav-btn:hover {background:var(--background-fill-secondary); color:var(--body-text-color)}
#sidebar .nav-btn.primary {background:var(--color-accent-soft); color:var(--color-accent);
  border-left-color:var(--color-accent); font-weight:600}
#sidebar .nav-btn::before {content:""; flex:0 0 20px; width:20px; height:20px;
  background-color:currentColor; -webkit-mask:var(--icon) no-repeat center / contain;
  mask:var(--icon) no-repeat center / contain}
#nav-toggle {margin-bottom:6px}
""" + "".join(f"#nav-{k} {{--icon:{_svg(v)}}}\n" for k, v in ICONS.items()) \
    + _COLLAPSED.replace("#sidebar", "#sidebar.collapsed") \
    + "@media (max-width: 900px) {" + _COLLAPSED + "}\n" + """
#main {min-width:0}
/* ---- compact layout: titles, gaps ---- */
#main .page {gap:8px}
#main .app-title h1 {font-size:20px; margin:2px 0 4px}
#main .section-title h2 {font-size:17px; margin:0}
#main .section-title, #main .app-title {padding:0}
/* ---- one collapsible card per section holding a single-line filter bar ---- */
.filter-acc {padding:6px 10px !important; border-radius:12px !important;
  background:var(--block-background-fill) !important; border:1px solid var(--border-color-primary) !important}
.filter-acc > button {padding:2px 0 !important; font-size:12.5px !important;
  color:var(--body-text-color-subdued) !important}
.filter-bar {gap:8px !important; align-items:flex-end; flex-wrap:wrap !important; padding:0; margin-top:4px}
.filter-bar > .block, .filter-bar > fieldset, .filter-bar .form {background:transparent !important;
  border:none !important; box-shadow:none !important; padding:0 !important; overflow:visible !important}
.filter-bar .form {gap:8px !important}
.filter-bar [data-testid="block-info"] {font-size:12px !important; margin-bottom:3px !important;
  padding:1px 6px !important; line-height:1.3; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;
  max-width:100%}
/* dropdowns about 34px high */
.filter-bar .wrap-inner {padding:1px 10px !important; min-height:34px; align-items:center}
.filter-bar .secondary-wrap input {margin:0 !important; min-height:0 !important; height:30px; font-size:13px}
.filter-bar .wrap-inner .token {padding:1px 6px; font-size:12.5px}
/* checkbox / radio groups on one line, as wide as their buttons; buttons about 34px high */
.filter-bar .form {flex-wrap:wrap !important; align-items:flex-end}
.filter-bar fieldset.block, .filter-bar .flag-box {flex:0 0 auto !important; min-width:0 !important;
  width:auto !important; overflow:visible !important}
.filter-bar fieldset .wrap {flex-wrap:nowrap !important; gap:4px !important}
.filter-bar fieldset .wrap label {padding:5px 9px !important; min-height:34px; font-size:13px;
  white-space:nowrap}
.filter-bar .flag-box {align-self:flex-end}
.filter-bar .flag-box label {min-height:34px; padding:5px 9px !important; font-size:13px; white-space:nowrap}
.filter-bar .reset-btn {align-self:flex-end; margin-left:auto; max-width:80px; height:34px; min-height:34px; padding:0 10px;
  font-size:13px; background:var(--button-secondary-background-fill) !important;
  border:1px solid var(--border-color-primary) !important}
/* ---- plots: Competition Arena timeline scrolls inside its card ---- */
.page .dl-btn {min-width:230px; white-space:nowrap}
.scroll-card {max-height:calc(100vh - 220px); overflow-y:auto; overflow-x:hidden;
  border-radius:12px}
.scroll-card > .block {height:auto !important; max-height:none !important; overflow:visible !important}
.loading-banner {padding:12px 16px; border-radius:10px; border:1px solid var(--color-accent);
  background:var(--color-accent-soft); color:var(--body-text-color)}
.kpis {display:flex; gap:12px; flex-wrap:wrap}
.kpi {flex:1; min-width:120px; background:var(--block-background-fill); border:1px solid var(--border-color-primary);
  border-top:3px solid #D9A514; border-radius:12px; padding:14px 16px}
.kpi .v {font-size:28px; font-weight:700; color:var(--body-text-color)}
.kpi .l {font-size:13px; color:var(--body-text-color-subdued)}
.athlete-card {display:flex; gap:20px; align-items:flex-start; padding:18px; border-radius:14px;
  border:1px solid var(--border-color-primary); background:var(--block-background-fill)}
.athlete-card.empty {color:var(--body-text-color-subdued)}
.athlete-card .avatar {width:96px; height:96px; border-radius:50%; color:#fff; font-size:34px; font-weight:700;
  display:flex; align-items:center; justify-content:center; flex-shrink:0}
.athlete-card .name {font-size:22px; font-weight:700; color:var(--body-text-color)}
.athlete-card .nick {color:var(--body-text-color-subdued); font-style:italic; margin-bottom:6px}
.athlete-card table {border-collapse:collapse; margin-top:8px; border:none !important}
.athlete-card tr {border:none !important; background:none !important}
.athlete-card th {text-align:left; color:var(--body-text-color-subdued); font-weight:500; padding:3px 14px 3px 0;
  vertical-align:top; white-space:nowrap; background:none; border:none !important}
.athlete-card td {padding:3px 0; color:var(--body-text-color); background:none; border:none !important}
.athlete-card .flag {height:16px; margin-right:6px; vertical-align:middle; border:1px solid var(--border-color-primary)}
.footer {margin-top:18px; padding-top:12px; border-top:1px solid var(--border-color-primary);
  color:var(--body-text-color-subdued); font-size:13px}
"""
# The app is designed for dark mode: switch it on for every visitor. Gradio 6 dropdowns
# have no placeholder option, so the "empty = all" hint is set here (sections mount and
# unmount when the sidebar switches them, hence the observer).
FORCE_DARK = """() => {
  document.body.classList.add('dark');
  const hints = {_country: 'All countries', _sport: 'All sports'};
  const apply = () => {
    for (const [end, text] of Object.entries(hints))
      document.querySelectorAll(`[id$="${end}"] input:not([placeholder])`)
        .forEach(i => i.setAttribute('placeholder', text));
  };
  apply();
  new MutationObserver(apply).observe(document.body, {childList: true, subtree: true});
}"""
TOGGLE_JS = "() => { document.getElementById('sidebar').classList.toggle('collapsed'); }"
FILTER_HELP = "None selected = all countries / all sports / all medal types"


def build_filters(prefix: str, include_country: bool = True, include_sport: bool = True,
                  include_medal: bool = True, help_text: str = FILTER_HELP, extra=None,
                  extra_row: bool = False) -> dict:
    """One section's own filter bar: a single line in a collapsible "Filters" card.

    Unique components with prefixed ids, so sections never share a filter. `extra`
    is an optional function that adds more controls to the same line (before
    Reset), or to a second compact line when extra_row=True; whatever it returns
    is stored under f["extra"].
    """
    f = {}
    with gr.Accordion(f"Filters · {help_text}", open=True, elem_classes="filter-acc",
                      elem_id=f"{prefix}_filters"):
        with gr.Row(equal_height=False, elem_classes="filter-bar"):
            if include_country:
                f["country"] = gr.Dropdown(OPTIONS["nocs"], multiselect=True, label="Country (NOC)",
                                           scale=3, min_width=180, elem_id=f"{prefix}_country")
            if include_sport:
                f["sport"] = gr.Dropdown(OPTIONS["sports"], multiselect=True, label="Sport",
                                         scale=3, min_width=180, elem_id=f"{prefix}_sport")
            if include_medal:
                f["medal"] = gr.CheckboxGroup(OPTIONS["medal_types"], label="Medal type",
                                              scale=2, min_width=230, elem_id=f"{prefix}_medal")
            f["extra"] = extra() if extra and not extra_row else None
            f["reset"] = gr.Button("Reset", size="sm", scale=0, min_width=70,
                                   elem_id=f"{prefix}_reset", elem_classes="reset-btn")
        if extra and extra_row:
            with gr.Row(equal_height=False, elem_classes="filter-bar"):
                f["extra"] = extra()
    f["inputs"] = [f[k] for k in ("country", "sport", "medal") if k in f]
    return f


with gr.Blocks(title="Paris 2024 Olympics Dashboard", fill_width=True) as demo:
    with gr.Row(elem_id="shell"):
        # ---- sidebar ---------------------------------------------------
        with gr.Column(elem_id="sidebar", scale=0, min_width=64):
            toggle = gr.Button("Collapse menu", elem_id="nav-toggle", elem_classes="nav-btn")
            gr.HTML("<div class='brand'>Paris 2024</div>")
            nav = {key: gr.Button(label, elem_id=f"nav-{key}", elem_classes="nav-btn",
                                  variant="primary" if key == "overview" else "secondary")
                   for key, label in SECTIONS.items()}

        # ---- main area -------------------------------------------------
        with gr.Column(elem_id="main", scale=1):
            loading = gr.HTML("<div class='loading-banner'>⏳ Loading the dashboard data... "
                              "On the free hosting plan the very first visit can take up to a minute "
                              "while the server wakes up.</div>")
            gr.Markdown("# Paris 2024 Olympics Dashboard", elem_classes="app-title")
            pages = {}

            with gr.Column(visible=True, elem_classes="page") as pages["overview"]:
                gr.Markdown("## Overview", elem_classes="section-title")
                ov = build_filters("ov", extra=lambda: gr.Radio(
                    ["Total medals", "Gold first"], value="Total medals", label="Rank by (gold first = official)",
                    scale=2, min_width=230, elem_id="ov_rank"))
                ov_rank = ov["extra"]
                kpi_html = gr.HTML()
                with gr.Row():
                    ov_donut = gr.Plot(show_label=False)
                    ov_top10 = gr.Plot(show_label=False)
                with gr.Row():
                    ov_csv = gr.DownloadButton("Download medal table (CSV)", size="sm", scale=0, elem_classes="dl-btn")

            with gr.Column(visible=False, elem_classes="page") as pages["global"]:
                gr.Markdown("## Global and Continental", elem_classes="section-title")
                def _map_controls():
                    return (gr.Dropdown(worldmap.METRICS, value="Total medals", label="Colour countries by",
                                        scale=2, min_width=170, elem_id="gc_metric"),
                            gr.Dropdown(worldmap.FOCUS, value="Auto", label="Zoom to (Auto = selection)",
                                        scale=2, min_width=140, elem_id="gc_focus"))
                gc = build_filters("gc", extra=_map_controls)
                gc_metric, gc_focus = gc["extra"]
                geo_map = gr.Plot(show_label=False)
                gr.Markdown("*Scroll to zoom, drag to pan, hover a country for its medals. "
                            "Grey = took part, no medal. Gold outline = countries selected in the filter.*")
                gc_top_n = gr.Slider(5, 50, value=15, step=1, label="Countries in the treemap",
                                     info="Top countries by total medals")
                with gr.Row():
                    geo_tree = gr.Plot(show_label=False)
                    geo_cmp = gr.Plot(show_label=False, visible=False)
                gc_hint = gr.Markdown("*Pick two or more countries in the filter to compare their "
                                      "Gold, Silver and Bronze side by side.*")

            with gr.Column(visible=False, elem_classes="page") as pages["athletes"]:
                gr.Markdown("## Athletes", elem_classes="section-title")
                def _athlete_controls():
                    return (gr.Dropdown(choices=[], label="Search an athlete", filterable=True,
                                        scale=4, min_width=260, elem_id="at_search"),
                            gr.Radio(["Sport", "Country"], value="Sport", label="Gender split by",
                                     scale=2, min_width=170, elem_id="at_gender_by"))
                at = build_filters("at", extra=_athlete_controls, extra_row=True,
                                   help_text="None selected = all; no medal type = all athletes, "
                                             "medallists or not")
                ath_pick, gender_by = at["extra"]
                with gr.Row():
                    with gr.Column(scale=2):
                        ath_card = gr.HTML(ath.profile_card(D, None))
                    with gr.Column(scale=3):
                        ath_gender = gr.Plot(show_label=False)
                gr.Markdown("### Top athletes by medals\nClick a row to open the athlete's profile card. "
                            "A team medal counts once for each team member.")
                ath_top = gr.Dataframe(interactive=False, max_height=420, show_search="search")
                ath_codes = gr.State([])
                with gr.Row():
                    ath_csv = gr.DownloadButton("Download top athletes (CSV)", size="sm", scale=0, elem_classes="dl-btn")
                age_by = gr.Radio(["Sport", "Gender"], value="Sport", label="Age distribution by")
                ath_age = gr.Plot(show_label=False)

            with gr.Column(visible=False, elem_classes="page") as pages["arena"]:
                gr.Markdown("## Competition Arena", elem_classes="section-title")
                def _day_controls():
                    return (gr.Dropdown(DAYS, value=DAYS[0], label="From day", scale=1, min_width=150,
                                        elem_id="ar_from"),
                            gr.Dropdown(DAYS, value=DAYS[-1], label="To day", scale=1, min_width=150,
                                        elem_id="ar_to"),
                            gr.Checkbox(False, label="Medal events only", scale=0, min_width=170,
                                        elem_id="ar_medal_only", elem_classes="flag-box"))
                ar = build_filters("ar", include_country=False, extra=_day_controls,
                                   help_text="None selected = all sports / all medal types")
                ar_from, ar_to, ar_medal_only = ar["extra"]
                with gr.Column(elem_classes="scroll-card"):  # many sports: scroll inside the card
                    arena_gantt = gr.Plot(show_label=False)
                arena_map = gr.Plot(show_label=False)

            with gr.Column(visible=False, elem_classes="page") as pages["ai"]:
                gr.Markdown("## AI Predictor", elem_classes="section-title")
                if MODEL_ERROR:
                    gr.Markdown(f"### ⚠️ {MODEL_ERROR}")
                else:
                    build_ai_tab()  # Member 3's tab: inputs, prediction, SHAP chart, feedback
                    # Collapsed like the "More options" inputs; drawn only when opened.
                    with gr.Accordion("Sport DNA: what the model relies on per sport",
                                      open=False) as dna_box:
                        gr.Markdown("Which features the model relies on most for a sport, "
                                    "averaged over that sport's Paris 2024 athletes.")
                        dna_sport = gr.Dropdown(SPORTS_ML, value="Boxing", label="Sport")
                        dna_plot = gr.Plot(show_label=False)
                    dna_sport.change(dna_fig, dna_sport, dna_plot)
                    dna_box.expand(dna_fig, dna_sport, dna_plot)

            gr.HTML(
                "<div class='footer'><b>About / Data source.</b> Data: "
                "<a href='https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games' "
                "target='_blank'>Paris 2024 Olympic Summer Games</a> by Petro Ivanyuk (Kaggle, "
                "CC BY-NC-SA 4.0). AI Predictor: an XGBoost model trained on Paris 2024 athletes "
                "(age, height, sport, gender, continent, delegation size) that estimates the chance "
                "of winning a medal, explained with SHAP values. "
                "Each chart's toolbar has a camera icon to download it as PNG.</div>")

    # ---- navigation ------------------------------------------------------
    def _show(selected: str):
        return ([gr.update(visible=key == selected) for key in SECTIONS]
                + [gr.update(variant="primary" if key == selected else "secondary") for key in SECTIONS])

    page_list, nav_list = list(pages.values()), list(nav.values())
    for key, button in nav.items():
        button.click(lambda k=key: _show(k), None, page_list + nav_list)
    toggle.click(None, None, None, js=TOGGLE_JS)

    # ---- each section listens only to its own filters --------------------
    ov_in, ov_out = ov["inputs"] + [ov_rank], [kpi_html, ov_donut, ov_top10, ov_csv]
    gc_in = gc["inputs"] + [gc_top_n, gc_metric, gc_focus]
    gc_out = [geo_map, geo_tree, geo_cmp, gc_hint]
    at_in = at["inputs"] + [age_by, gender_by, ath_pick]
    at_out = [ath_pick, ath_card, ath_age, ath_gender, ath_top, ath_codes, ath_csv]
    ar_in, ar_out = ar["inputs"] + [ar_from, ar_to, ar_medal_only], [arena_gantt, arena_map]

    gr.on([c.input for c in ov_in], update_overview, ov_in, ov_out)
    gr.on([c.input for c in gc["inputs"] + [gc_metric, gc_focus]] + [gc_top_n.release],
          update_global, gc_in, gc_out)
    gr.on([c.input for c in at["inputs"]], update_athletes, at_in, at_out)
    gr.on([c.input for c in ar_in], update_arena, ar_in, ar_out)

    ath_pick.change(lambda c: ath.profile_card(D, c), ath_pick, ath_card)
    age_by.input(lambda n, s, m, by: _age(_key(n), _key(s), _key(m), by), at["inputs"] + [age_by], ath_age)
    gender_by.input(lambda n, s, m, by: _gender(_key(n), _key(s), _key(m), by),
                    at["inputs"] + [gender_by], ath_gender)
    ath_top.select(pick_from_table, [ath_codes] + at["inputs"], [ath_pick, ath_card])

    # ---- Reset buttons: clear that section's filters, then refresh it -----
    ov["reset"].click(lambda: ([], [], []), None, ov["inputs"]).then(update_overview, ov_in, ov_out)
    gc["reset"].click(lambda: ([], [], [], "Auto"), None, gc["inputs"] + [gc_focus]).then(
        update_global, gc_in, gc_out)
    at["reset"].click(lambda: ([], [], []), None, at["inputs"]).then(update_athletes, at_in, at_out)
    ar["reset"].click(lambda: ([], [], DAYS[0], DAYS[-1], False), None,
                      ar["inputs"] + [ar_from, ar_to, ar_medal_only]).then(update_arena, ar_in, ar_out)

    # ---- first load: fill every section, then hide the loading banner ----
    def load_all(*values):
        i = iter(values)
        take = lambda n: [next(i) for _ in range(n)]  # noqa: E731
        return (*update_overview(*take(len(ov_in))), *update_global(*take(len(gc_in))),
                *update_athletes(*take(len(at_in))), *update_arena(*take(len(ar_in))),
                gr.update(visible=False))

    demo.load(load_all, ov_in + gc_in + at_in + ar_in, ov_out + gc_out + at_out + ar_out + [loading])


if __name__ == "__main__":
    # Hosts such as Render set PORT and need the app to listen on all interfaces.
    # Locally PORT is not set, so the app stays on http://127.0.0.1:7860.
    port = os.environ.get("PORT")
    demo.launch(server_name="0.0.0.0" if port else None,
                server_port=int(port) if port else None,
                theme=gr.themes.Soft(primary_hue="amber", secondary_hue="blue"), css=CSS,
                js=FORCE_DARK)

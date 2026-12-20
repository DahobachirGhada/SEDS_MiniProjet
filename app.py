"""Paris 2024 Olympics dashboard: Gradio app (Member 2).

Run from the project root:  python app.py

Tabs: Overview, Global and Continental (Member 1), Athletes, Competition Arena
(Member 2), AI Predictor (model and prediction UI by Member 3, embedded here,
plus a "Sport DNA" chart by Member 2).
The global filter bar (NOC, Sport, Medal type) refreshes every dashboard tab.
"""
from __future__ import annotations

import os
from functools import lru_cache

import gradio as gr
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import xgboost as xgb

from src import data as data_mod
from src.analytics import athletes as ath
from src.analytics import geo, overview
from src.analytics import schedule as sched
from src.model.predict import DISPLAY_NAMES, MODEL_PATH, load_model, reference
from src.model.ui import build_ai_tab

# --------------------------------------------------------------------------
# Shared look: one Plotly template for every tab
# --------------------------------------------------------------------------
MEDAL_COLORS = {"Gold": "#D9A514", "Silver": "#A7A9AC", "Bronze": "#A76532"}
pio.templates["paris"] = go.layout.Template(layout=go.Layout(
    font={"family": "Inter, Segoe UI, sans-serif", "size": 13, "color": "#1F2937"},
    title={"font": {"size": 17}, "x": 0.01},
    colorway=["#2F5D8A", "#D9A514", "#C8507A", "#2E8B57", "#A76532", "#6C5CE7",
              "#00A6A6", "#E07A1F", "#7A869A", "#B83B5E"],
    margin={"l": 40, "r": 20, "t": 60, "b": 40},
    hoverlabel={"font": {"size": 12}},
))
pio.templates.default = "plotly_white+paris"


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
# Tab update functions (each takes the global filters)
# --------------------------------------------------------------------------
def _kpi_html(nocs, sports, medals) -> str:
    k = overview.kpis(D, nocs, sports, medals)
    tiles = [("Athletes", k["athletes"]), ("Countries", k["countries"]),
             ("Sports", k["sports"]), ("Medals", k["medals"]), ("Medal events", k["events"])]
    return "<div class='kpis'>" + "".join(
        f"<div class='kpi'><div class='v'>{v:,}</div><div class='l'>{l}</div></div>" for l, v in tiles
    ) + "</div>"


def update_overview(nocs, sports, medals):
    return (_kpi_html(nocs, sports, medals),
            overview.medal_donut(D, nocs, sports, medals),
            overview.top10_countries(D, nocs, sports, medals))


def update_geo(nocs, sports, medals):
    return (geo.medal_choropleth(D, nocs, sports, medals),
            geo.medal_sunburst(D, nocs, sports, medals),
            geo.compare_countries(D, nocs, sports, medals))


def update_athletes(nocs, sports, medals, age_by, gender_by, current):
    choices = ath.athlete_choices(D, nocs, sports, medals)
    codes = {c for _, c in choices}
    value = current if current in codes else None
    return (gr.update(choices=choices, value=value,
                      label=f"Search an athlete ({len(choices):,} match the filters)"),
            ath.profile_card(D, value),
            ath.age_distribution(D, nocs, sports, medals, age_by),
            ath.gender_distribution(D, nocs, sports, medals, gender_by))


def _day_range(start, end):
    if start and end and start > end:
        start, end = end, start
    return start, end


def update_arena(nocs, sports, medals, start, end):
    start, end = _day_range(start, end)
    return (sched.gantt(D, nocs, sports, medals, start, end),
            sched.venue_map(D, nocs, sports, medals, start, end))


def update_all(nocs, sports, medals, age_by, gender_by, current, start, end):
    return (*update_overview(nocs, sports, medals),
            *update_geo(nocs, sports, medals),
            *update_athletes(nocs, sports, medals, age_by, gender_by, current),
            *update_arena(nocs, sports, medals, start, end))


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
# Layout
# --------------------------------------------------------------------------
CSS = """
.kpis {display:flex; gap:12px; flex-wrap:wrap}
.kpi {flex:1; min-width:120px; background:#FFF8E6; border:1px solid #F0D58A; border-radius:12px; padding:14px 16px}
.kpi .v {font-size:28px; font-weight:700; color:#1F2937}
.kpi .l {font-size:13px; color:#6B7280}
.athlete-card {display:flex; gap:20px; align-items:flex-start; padding:18px; border:1px solid #E5E7EB; border-radius:14px; background:#fff}
.athlete-card.empty {color:#6B7280}
.athlete-card .avatar {width:96px; height:96px; border-radius:50%; color:#fff; font-size:34px; font-weight:700;
  display:flex; align-items:center; justify-content:center; flex-shrink:0}
.athlete-card .name {font-size:22px; font-weight:700; color:#1F2937}
.athlete-card .nick {color:#6B7280; font-style:italic; margin-bottom:6px}
.athlete-card table {border-collapse:collapse; margin-top:8px}
.athlete-card th {text-align:left; color:#6B7280; font-weight:500; padding:3px 14px 3px 0; vertical-align:top; white-space:nowrap}
.athlete-card td {padding:3px 0; color:#1F2937}
.athlete-card .flag {height:16px; margin-right:6px; vertical-align:middle; border:1px solid #E5E7EB}
"""

with gr.Blocks(title="Paris 2024 Olympics Dashboard") as demo:
    gr.Markdown("# Paris 2024 Olympics Dashboard")
    with gr.Row(equal_height=True):
        f_noc = gr.Dropdown(OPTIONS["nocs"], multiselect=True, label="Country (NOC)",
                            info="Empty = all countries", scale=2)
        f_sport = gr.Dropdown(OPTIONS["sports"], multiselect=True, label="Sport",
                              info="Empty = all sports", scale=2)
        f_medal = gr.CheckboxGroup(OPTIONS["medal_types"], label="Medal type",
                                   info="Empty = no medal filter", scale=1)

    with gr.Tabs():
        with gr.Tab("Overview"):
            kpi_html = gr.HTML()
            with gr.Row():
                ov_donut = gr.Plot()
                ov_top10 = gr.Plot()

        with gr.Tab("Global and Continental"):
            geo_map = gr.Plot()
            with gr.Row():
                geo_sun = gr.Plot()
                geo_cmp = gr.Plot()

        with gr.Tab("Athletes"):
            with gr.Row():
                with gr.Column(scale=2):
                    ath_pick = gr.Dropdown(choices=[], label="Search an athlete", filterable=True)
                    ath_card = gr.HTML(ath.profile_card(D, None))
                with gr.Column(scale=3):
                    gender_by = gr.Radio(["Sport", "Country"], value="Sport", label="Gender split by")
                    ath_gender = gr.Plot()
            age_by = gr.Radio(["Sport", "Gender"], value="Sport", label="Age distribution by")
            ath_age = gr.Plot()

        with gr.Tab("Competition Arena"):
            with gr.Row():
                day_from = gr.Dropdown(DAYS, value=DAYS[0], label="From day")
                day_to = gr.Dropdown(DAYS, value=DAYS[-1], label="To day")
            arena_gantt = gr.Plot()
            arena_map = gr.Plot()

        with gr.Tab("AI Predictor"):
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

    # ---- wiring --------------------------------------------------------
    filters = [f_noc, f_sport, f_medal]
    all_in = filters + [age_by, gender_by, ath_pick, day_from, day_to]
    all_out = [kpi_html, ov_donut, ov_top10, geo_map, geo_sun, geo_cmp,
               ath_pick, ath_card, ath_age, ath_gender, arena_gantt, arena_map]
    for f in filters:
        f.change(update_all, all_in, all_out)
    demo.load(update_all, all_in, all_out)

    ath_pick.change(lambda c: ath.profile_card(D, c), ath_pick, ath_card)
    age_by.change(lambda n, s, m, by: ath.age_distribution(D, n, s, m, by), filters + [age_by], ath_age)
    gender_by.change(lambda n, s, m, by: ath.gender_distribution(D, n, s, m, by),
                     filters + [gender_by], ath_gender)
    for c in (day_from, day_to):
        c.change(update_arena, filters + [day_from, day_to], [arena_gantt, arena_map])


if __name__ == "__main__":
    # Hosts such as Render set PORT and need the app to listen on all interfaces.
    # Locally PORT is not set, so the app stays on http://127.0.0.1:7860.
    port = os.environ.get("PORT")
    demo.launch(server_name="0.0.0.0" if port else None,
                server_port=int(port) if port else None,
                theme=gr.themes.Soft(primary_hue="amber", secondary_hue="blue"), css=CSS)

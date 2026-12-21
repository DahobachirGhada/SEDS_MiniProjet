---
title: Paris 2024 Olympics Dashboard
sdk: gradio
sdk_version: 6.33.0
python_version: "3.11"
app_file: app.py
pinned: false
---

# Paris 2024 Olympics: Data Pipeline & Analytics Functions

**Owner:** Member 1 (data and analytics)
**Scope:** `src/data.py`, `src/features.py`, `src/analytics/overview.py`, `src/analytics/geo.py`, `tests/`

This part of the project turns the raw Kaggle files into clean, consistent tables and ready-made Plotly figures. The Gradio app (`app.py`) and the ML model build on top of it.

Dataset: [Paris 2024 Olympic Summer Games](https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games) by Petro Ivanyuk (Kaggle), licensed CC BY-NC-SA 4.0.

---

## What

| Module | What it provides |
|---|---|
| `src/data.py` | `load_data()` returns 7 cleaned DataFrames. Also `apply_filters()`, `filter_options()` and `validate()`. Running it as a script saves the tables to `processed_data/`. |
| `src/features.py` | `build_ml_table()` returns one row per athlete (target + features) for the "medal-winning DNA per sport" model. Also `sport_summary()` and `sports_with_height()`. |
| `src/analytics/overview.py` | Tab 1: `kpis`, `medal_donut`, `top10_countries` |
| `src/analytics/geo.py` | Tab 2: `medal_choropleth`, `medal_sunburst`, `compare_countries` |
| `tests/test_data.py` | Checks against the official medal table and structural checks |
| `Paris_2024_Olympics_Analysis.ipynb` | Runs the pipeline and explores the outputs (tables and charts) |

## Why

- **One shared data contract.** Every team member loads data through `load_data()` and gets the same DataFrame and column names, so no tab re-cleans the data in its own way.
- **Filters that work everywhere.** All tables use the same `noc`, `sport` and `medal_type` columns, so one `apply_filters()` serves every tab.
- **The raw data is messy:** stringified lists, zero heights and weights, mixed time zones, IOC vs ISO country codes, and missing venue coordinates would otherwise break charts or distort them silently.
- **Honest features for the model.** The feature table avoids leakage and misleading raw values (details below).

## Purpose

- Give the app clean, filterable data and figure functions that contain no Gradio code.
- Give the ML tab a reproducible feature table, so the model can be trained, tracked in W&B and explained with SHAP per sport.
- Catch data problems early: `validate()`, `sport_summary()` and the tests fail loudly when something breaks.

---

## Setup and run

```bash
pip install -r requirements.txt
python download_dataset.py     # downloads the Kaggle CSVs into data/  (data/ is gitignored)
python -m src.data             # cleans the tables, prints validate(), saves processed_data/*.csv
python -m src.features         # builds processed_data/features.csv and prints sport_summary()
pytest                         # runs the checks
```

Run everything from the project root. Set `OLYMPICS_DATA_DIR` if the raw CSVs live elsewhere.

## Project layout

```
data/                  raw Kaggle CSVs          (gitignored, created by download_dataset.py)
processed_data/        cleaned tables + features.csv
src/
  data.py
  features.py
  analytics/
    overview.py
    geo.py
tests/test_data.py
Paris_2024_Olympics_Analysis.ipynb
download_dataset.py
requirements.txt
```

---

## API

### Data contract (`src/data.py`)

```python
from src.data import load_data, apply_filters, filter_options

d = load_data()        # dict: athletes, medals, medallists, events, schedules, venues, nocs
```

Standard columns used across the tables:

| Column | Meaning |
|---|---|
| `noc` | IOC country code (renamed from `country_code`) |
| `sport` | Sport / discipline (renamed from `discipline`) |
| `medal_type` | Gold / Silver / Bronze (ordered category), in `medals` and `medallists` |
| `continent` | Derived from `noc` (AIN and EOR go to "Other") |
| `iso3` | ISO-3 country code, needed for `px.choropleth` (IOC and ISO codes differ) |

- `apply_filters(df, nocs=None, sports=None, medal_types=None)`: an empty or `None` filter means no filtering. Filters are ignored on tables that lack the column (for example the medal filter on `athletes`).
- `filter_options(d)`: choices for the global filter bar (`nocs`, `sports`, `medal_types`).
- Athlete cleaning: only rows with function "Athlete", duplicates removed, `age` on opening day (2024-07-26), height and weight outside plausible ranges set to NaN, and `sport` = first listed discipline.
- Schedules are converted to Paris local time. Venue coordinates come from the CSV, and only the gaps are filled from `VENUE_COORDS` (approximate map coordinates, not surveyed points).

### Analytics functions (`src/analytics/`)

All functions take `(d, nocs=None, sports=None, medal_types=None)`, use `apply_filters`, and return a number or a Plotly figure. An empty result returns a figure titled "No data for these filters".

| Function | Returns |
|---|---|
| `kpis(d, ...)` | dict: `athletes`, `countries`, `sports`, `medals`, `events` |
| `medal_donut(d, ...)` | Gold/Silver/Bronze donut |
| `top10_countries(d, ...)` | Top 10 countries by total medals |
| `medal_choropleth(d, ...)` | World map of medals per country |
| `medal_sunburst(d, ...)` | Continent -> country -> sport medal counts |
| `compare_countries(d, ...)` | Grouped Gold/Silver/Bronze bars (selected NOCs, or the top 10) |

**Counting rule:** medals are always counted from the `medals` table (one row per medal). Use `medallists` only for athlete-level analysis, because team events produce one row per athlete.

### ML feature table (`src/features.py`)

```python
from src.data import load_data
from src.features import build_ml_table, sport_summary, FEATURES, TARGET, GROUP, sports_with_height

df = build_ml_table(load_data())
```

- **Target:** `is_medallist` (the athlete won any medal, team events included).
- **Features:** `age`, `height`, `age_z`, `height_z`, `n_events`, `delegation_size`, `delegation_sport_size`, `height_missing`, `age_missing`, `sport`, `gender`, `continent`.
- **`*_z` features** are computed within sport and gender (NaN if the group has fewer than 8 athletes), so the model sees "taller than peers in this sport" instead of raw height.
- **`height_z` is only set for sports with at least 80% height coverage.** `sports_with_height(df)` lists them.
- **Grouping:** use `GROUP` (`noc`) in `GroupKFold`, because teammates share the same label.
- **Leakage rules:** no country medal totals as features (they include the athlete's own medal). Scaling and encoding belong in the training pipeline, fitted on the training folds only.

---

## Verified results (real data)

- 10,924 athletes, 206 NOCs, 45 sports, 329 events, 1,044 medal records (329 Gold, 330 Silver, 385 Bronze).
- Top 10 countries match the official table: USA 126, CHN 91, GBR 65, FRA 64, AUS 53, JPN 45, ITA 40, NED 34, GER 33, KOR 32.
- Medallist rate: 18.6%.
- All venues have coordinates after cleaning.

## Known data limitations

- **Weight is unusable** (recorded for about 2.9% of athletes), so weight and BMI are not features.
- **Height is recorded for about 45.7% of athletes** and is available only in some sports (roughly 98-100% in Athletics, Football, Handball, Rugby Sevens, Volleyball, Basketball and Water Polo; about 0% in Swimming, Rowing, Hockey, Shooting, Sailing, Wrestling and Fencing). Age is available for everyone, so the model's "DNA" relies on age everywhere and on height only in the covered sports.
- Medallist rates differ by sport mainly because of how many medals each event awards (team and combat sports are about 22-32%, Athletics about 10%), so interpret per-sport results with that in mind.
- The model shows what **distinguishes medallists from other participants**. It does not show what **causes** success.
- Venue coordinates added from `VENUE_COORDS` are approximate.

---

## App (Member 2): How to run

```bash
pip install -r requirements.txt
python app.py                  # opens http://127.0.0.1:7860
```

- The app first tries `load_data()` (raw Kaggle CSVs in `data/`). If they are missing it reads the cleaned tables in `processed_data/`, so no Kaggle download is needed to run the app.
- `app.py` holds only the Gradio layout and wiring. Figures live in `src/analytics/` (`overview.py`, `geo.py` by Member 1, `athletes.py`, `schedule.py` by Member 2).
- Layout: a left sidebar (collapsible to icons, collapsed automatically on narrow screens) shows one section at a time. The app is always shown in dark mode, with dark Plotly figures (Okabe-Ito colorblind-safe palette; gold/silver/bronze only for medals).
- Each section has its **own** filter panel with a Reset button; changing a filter in one section never changes another. An empty filter means "all".
  - Overview, Global and Continental, Athletes: Country (NOC), Sport, Medal type.
  - Athletes tab: a medal filter keeps only athletes who won one of the selected medals.
  - Competition Arena: Sport, Medal type, From/To day and a "Medal events only" toggle (no country filter: the schedule has no country). A medal filter keeps only medal sessions.
  - AI Predictor: no filter panel, only the predictor's own inputs.
- Global and Continental map (`src/analytics/worldmap.py`, GeoPandas): a zoomable, pannable tile map. Colour countries by total, gold, silver, bronze or medals per 100 athletes; zoom to a continent or to the selected countries; hover shows Gold/Silver/Bronze, rank and athletes; grey = took part without a medal. Country shapes are Natural Earth 1:50m (public domain), simplified once into `processed_data/world_countries.geojson` (`python -m src.analytics.worldmap <ne_50m_admin_0_countries.geojson>` rebuilds it). The Gold/Silver/Bronze comparison chart appears only when two or more countries are selected.
- Extras: "Rank by" toggle (total medals or gold first), treemap of the top N countries, timeline hover with events and medals awarded, a clickable "Top athletes by medals" table, CSV downloads (medal table, top athletes; charts download as PNG from their toolbar), cached filter combinations, a loading banner and an About / Data source footer.
- `plotly` is pinned below 7 to keep the Plotly 6 API the figures were written for. The venue map uses `px.scatter_map` (MapLibre, free carto-darkmatter tiles, no API key).

### AI Predictor (model by Member 3, `src/model/`)

The tab embeds Member 3's `build_ai_tab()` (`src/model/ui.py`) unchanged. `app.py` loads
`models/medal_model.joblib` once at startup; if it is missing, the dashboard still runs and the
AI tab shows an error message instead. Below the prediction, Member 2 adds a **Sport DNA** chart:
the mean absolute SHAP value of each feature over that sport's Paris 2024 athletes.

```python
from src.model.predict import predict
predict(input_dict) -> {"label": str, "confidence": float, "explanation": [{"feature": str, "contribution": float}]}
#   input_dict keys: age, gender ("Female"/"Male"), sport, country (NOC code), n_events, height (optional)
#   label: "Medal contender" if confidence >= 0.18 (the model's threshold), else "Outside chance"
#   explanation: exact XGBoost SHAP values, biggest first; contribution > 0 pushes toward a medal
#   raises ValueError for a missing input or an unknown sport / country
```

**W&B monitoring:** every prediction and feedback goes to `logs/predictions.jsonl`. They are also
sent to W&B only when `WANDB_MONITORING=1` is set (after `wandb login`) or `WANDB_API_KEY` is set.
Locally (PowerShell): `$env:WANDB_MONITORING = "1"; python app.py`.
Each Yes/No vote is logged to the W&B table `feedback` with the athlete's inputs, the prediction
(label, confidence) and the vote (`up`/`down`), plus the running `feedback_up`, `feedback_down` and
`positive_feedback_rate`. Predictions go to the `predictions` table. The W&B project is
`WANDB_PROJECT` (default `seds-mini-project`). If W&B is not set up or cannot be reached, the vote is
still saved locally and the app says so instead of failing.

## Deployment (Render, free plan)

Hugging Face Spaces was the first plan, but our account has no free CPU quota. The YAML block at the
top of this README is kept for a later Hugging Face Space.

1. Push the repo (including `processed_data/` and `models/medal_model.joblib`) to GitHub.
2. On render.com: **New > Web Service**, connect the GitHub repo, then set:
   - Runtime: Python 3. Build command: `pip install -r requirements.txt`. Start command: `python app.py`.
   - Instance type: Free.
   - Environment variable `PYTHON_VERSION` = `3.11.9`.
3. `app.py` listens on Render's `PORT` automatically (locally it stays on http://127.0.0.1:7860).
4. W&B monitoring: add the environment variables `WANDB_API_KEY` (the key, never committed),
   `WANDB_BASE_URL` = `https://api.forge.coreweave.com` (the team's W&B server) and, if needed,
   `WANDB_ENTITY` (the team name in the W&B project URL).
5. Render redeploys automatically after each push to `main`.

Limits of the free plan: 512 MB of memory (the app uses about 450-570 MB, so it can run out of
memory) and the service sleeps after 15 minutes without visitors (about 1 minute to wake up).

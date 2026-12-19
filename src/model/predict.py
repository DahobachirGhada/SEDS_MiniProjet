"""Medal prediction for one athlete.

predict(input_dict) -> {"label", "confidence", "explanation"}

Uses models/medal_model.joblib, created in section 14 of the ML notebook.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from src.data import PROCESSED_DIR
from src.features import MIN_GROUP, sports_with_height

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "medal_model.joblib"
REQUIRED = ("age", "gender", "sport", "country", "n_events")

# Model columns that describe the same thing are shown as one feature.
DISPLAY_NAMES = {
    "age": "Age", "age_z": "Age", "age_missing": "Age",
    "height": "Height", "height_z": "Height", "height_missing": "Height",
    "n_events": "Number of events",
    "delegation_size": "Country's team size",
    "delegation_sport_size": "Country's team size in this sport",
    "sport": "Sport", "gender": "Gender", "continent": "Continent",
}


@lru_cache(maxsize=1)
def load_model() -> dict:
    """The fitted pipeline, its decision threshold and its input columns."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def reference() -> pd.DataFrame:
    """Paris 2024 athletes, used for team sizes and averages per sport."""
    return pd.read_csv(PROCESSED_DIR / "features.csv")


@lru_cache(maxsize=1)
def height_sports() -> frozenset:
    """Sports where height was recorded for enough athletes to be used."""
    return frozenset(sports_with_height(reference()))


def _z_score(value: float, column: str, sport: str, gender: str) -> float:
    """Distance from the average athlete of the same sport and gender."""
    df = reference()
    peers = df.loc[(df["sport"] == sport) & (df["gender"] == gender), column].dropna()
    if len(peers) < MIN_GROUP or not peers.std() > 0:
        return np.nan
    return (value - peers.mean()) / peers.std()


def make_features(x: dict) -> pd.DataFrame:
    """Build the same columns as src/features.py from the user's inputs."""
    missing = [name for name in REQUIRED if x.get(name) in (None, "")]
    if missing:
        raise ValueError(f"Missing inputs: {', '.join(missing)}")

    df = reference()
    team = df[df["noc"] == x["country"]]
    if team.empty:
        raise ValueError(f"Unknown country: {x['country']}")
    if x["sport"] not in set(df["sport"]):
        raise ValueError(f"Unknown sport: {x['sport']}")

    age = float(x["age"])
    has_height = x["sport"] in height_sports() and x.get("height") not in (None, "")
    height = float(x["height"]) if has_height else np.nan
    row = {
        "age": age,
        "height": height,
        "age_z": _z_score(age, "age", x["sport"], x["gender"]),
        "height_z": _z_score(height, "height", x["sport"], x["gender"]) if has_height else np.nan,
        "n_events": int(x["n_events"]),
        "delegation_size": len(team),
        "delegation_sport_size": max(int((team["sport"] == x["sport"]).sum()), 1),
        "height_missing": int(not has_height),
        "age_missing": 0,
        "sport": x["sport"],
        "gender": x["gender"],
        "continent": team["continent"].iloc[0],
    }
    return pd.DataFrame([row])[load_model()["features"]]


def explain(features: pd.DataFrame) -> list[dict]:
    """SHAP value of each feature, biggest effect first."""
    prepare, model = load_model()["model"][0], load_model()["model"][-1]
    rows = xgb.DMatrix(prepare.transform(features))
    # pred_contribs gives XGBoost's exact SHAP values; the last one is the base value.
    values = model.get_booster().predict(rows, pred_contribs=True)[0][:-1]

    totals: dict[str, float] = {}
    for column, value in zip(prepare.get_feature_names_out(), values):
        column = column.split("__", 1)[1]
        if column not in DISPLAY_NAMES:  # one-hot column, such as "sport_Judo"
            column = column.split("_", 1)[0]
        name = DISPLAY_NAMES[column]
        totals[name] = totals.get(name, 0.0) + float(value)
    ranked = sorted(totals.items(), key=lambda item: abs(item[1]), reverse=True)
    return [{"feature": name, "contribution": round(value, 4)} for name, value in ranked]


def predict(input_dict: dict) -> dict:
    """
    Inputs: age, gender ("Female"/"Male"), sport, country (NOC code), n_events,
    and height in cm (optional, only used in height_sports()).

    Returns:
        label:       "Medal contender" or "Outside chance"
        confidence:  estimated chance of winning a medal, from 0 to 1
        explanation: [{"feature", "contribution"}], positive = towards a medal
    """
    features = make_features(input_dict)
    chance = float(load_model()["model"].predict_proba(features)[0, 1])
    return {
        "label": "Medal contender" if chance >= load_model()["threshold"] else "Outside chance",
        "confidence": round(chance, 4),
        "explanation": explain(features),
    }

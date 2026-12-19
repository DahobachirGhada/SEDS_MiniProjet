"""Checks of the prediction code. Run with: python -m pytest tests/test_model.py"""
import numpy as np
import pandas as pd
import pytest

from src.model.predict import load_model, make_features, predict, reference

ATHLETE = {"age": 25, "gender": "Female", "sport": "Boxing", "country": "ALG",
           "n_events": 1, "height": 170}


def test_output_format():
    result = predict(ATHLETE)
    assert set(result) == {"label", "confidence", "explanation"}
    assert 0 <= result["confidence"] <= 1
    expected = result["confidence"] >= load_model()["threshold"]
    assert (result["label"] == "Medal contender") == expected


def test_real_athletes_get_the_same_chance_as_in_the_notebook():
    model = load_model()
    usable = reference()[reference()["height_missing"].eq(1) | reference()["height_z"].notna()]
    sample = usable.sample(200, random_state=0)
    expected = model["model"].predict_proba(sample[model["features"]])[:, 1]
    for (_, row), chance in zip(sample.iterrows(), expected):
        features = make_features({**row.to_dict(), "country": row["noc"],
                                  "height": None if pd.isna(row["height"]) else row["height"]})
        assert np.isclose(model["model"].predict_proba(features)[0, 1], chance, atol=1e-5)


@pytest.mark.parametrize("change", [{"sport": None}, {"country": "XXX"}, {"sport": "Chess"}])
def test_wrong_inputs_are_refused(change):
    with pytest.raises(ValueError):
        predict({**ATHLETE, **change})

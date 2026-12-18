from collections import defaultdict

import pytest

from src.analytics.geo import medal_sunburst
from src.analytics.overview import kpis
from src.data import apply_filters, load_data
from src.features import FEATURES


@pytest.fixture(scope="module")
def d():
    return load_data()


def test_official_medal_totals(d):
    counts = d["medals"]["medal_type"].value_counts()
    assert int(counts.get("Gold", 0)) == 329
    assert int(counts.get("Silver", 0)) == 330
    assert int(counts.get("Bronze", 0)) == 385
    assert len(d["medals"]) == 1044


def test_top_10_medal_countries(d):
    top10 = d["medals"].groupby("noc").size().nlargest(10)
    assert top10.index.tolist() == [
        "USA", "CHN", "GBR", "FRA", "AUS",
        "JPN", "ITA", "NED", "GER", "KOR",
    ]
    assert top10.tolist() == [126, 91, 65, 64, 53, 45, 40, 34, 33, 32]


def test_events_kpi_counts_sport_event_pairs(d):
    assert kpis(d)["events"] == 329
    assert kpis(d, sports=["Volleyball"])["events"] == 2


def _assert_sunburst_totals(fig, expected):
    trace = fig.data[0]
    ids = list(trace.ids)
    parents = list(trace.parents)
    values = list(trace.values)

    children = defaultdict(int)
    for parent, value in zip(parents, values):
        if parent:
            children[parent] += value
    for node, value in zip(ids, values):
        assert value >= children[node], f"sunburst node {node} has less than its children"

    assert values[0] == expected
    assert sum(v for i, v in zip(ids, values) if i.startswith("c|")) == expected
    assert sum(v for i, v in zip(ids, values)
               if i not in set(parents)) == expected


def test_sunburst_totals_are_consistent(d):
    for nocs in (None, ["FRA"]):
        medals = apply_filters(d["medals"], nocs=nocs)
        _assert_sunburst_totals(medal_sunburst(d, nocs=nocs), len(medals))


def test_venues_have_coordinates(d):
    venues = d["venues"]
    assert venues["lat"].notna().all()
    assert venues["lon"].notna().all()


def test_features_exclude_weight_and_bmi():
    assert not any("weight" in feature.lower() or "bmi" in feature.lower()
                   for feature in FEATURES)

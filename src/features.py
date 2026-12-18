"""
src/features.py -- feature table for "medal-winning DNA per sport".

    from src.data import load_data
    from src.features import build_ml_table, FEATURES, TARGET, GROUP
    df = build_ml_table(load_data())

One row per athlete. Target = won a medal (any medal, incl. team events).
All features are known BEFORE the competition (no outcome leakage).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import PROCESSED_DIR, _to_list, load_data

TARGET = "is_medallist"
GROUP = "noc"            # use as groups in GroupKFold: teammates share a label
MIN_GROUP = 8            # min athletes in a sport x gender cell for z-scores
MIN_HEIGHT_COVERAGE = 0.8  # only use height_z in sports with >= 80% height coverage

NUMERIC = [
    "age", "height",
    "age_z", "height_z",                               # relative to sport x gender
    "n_events", "delegation_size", "delegation_sport_size",
    "height_missing", "age_missing",
]
CATEGORICAL = ["sport", "gender", "continent"]
FEATURES = NUMERIC + CATEGORICAL


def _group_z(df: pd.DataFrame, col: str) -> pd.Series:
    g = df.groupby(["sport", "gender"])[col]
    mean, std, n = g.transform("mean"), g.transform("std"), g.transform("count")
    z = (df[col] - mean) / std.replace(0, np.nan)
    return z.where(n >= MIN_GROUP)          # NaN when the cell is too small


def sports_with_height(df: pd.DataFrame) -> list[str]:
    """Sports whose height coverage reaches MIN_HEIGHT_COVERAGE."""
    coverage = df.groupby("sport")["height"].apply(lambda s: s.notna().mean())
    return coverage[coverage >= MIN_HEIGHT_COVERAGE].index.tolist()


def build_ml_table(d: dict[str, pd.DataFrame]) -> pd.DataFrame:
    a = d["athletes"].copy()
    med = d["medallists"]

    # --- target: athlete code appears among medallists ---------------------
    code_col = next(
        (column for column in ("code", "code_athlete", "athlete_code") if column in med),
        None,
    )
    if code_col is None:
        raise KeyError("medallists must contain an athlete code column")
    medal_codes = set(
        med[code_col].dropna().astype("string").str.replace(r"\.0$", "", regex=True)
    )
    athlete_codes = a["code"].astype("string").str.replace(r"\.0$", "", regex=True)
    a[TARGET] = athlete_codes.isin(medal_codes).astype(int)

    # --- basic physical features ------------------------------------------
    for c in ("age", "height"):
        a[f"{c}_missing"] = a[c].isna().astype(int)

    # --- "DNA": how the athlete compares with peers in the same sport/gender
    a["age_z"] = _group_z(a, "age")
    a["height_z"] = _group_z(a, "height")
    # Sparse height data would make this z-score meaningless outside these sports.
    a.loc[~a["sport"].isin(sports_with_height(a)), "height_z"] = np.nan

    # --- participation features (not outcomes) ------------------------------
    if "events" in a:
        a["n_events"] = a["events"].apply(lambda x: max(len(_to_list(x)), 1))
    else:
        a["n_events"] = 1
    a["delegation_size"] = a.groupby("noc")["code"].transform("count")
    a["delegation_sport_size"] = a.groupby(["noc", "sport"])["code"].transform("count")

    keep = ["code", "name", GROUP, TARGET] + FEATURES
    return a[[c for c in keep if c in a]].reset_index(drop=True)


def sport_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-sport sample size and base rate -> decide which sports get SHAP."""
    return (df.groupby("sport")
              .agg(n=("code", "count"), medallists=(TARGET, "sum"),
                   base_rate=(TARGET, "mean"),
                   height_coverage=("height_missing", lambda s: 1 - s.mean()))
              .sort_values("n", ascending=False))


if __name__ == "__main__":
    ml_table = build_ml_table(load_data())
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output = PROCESSED_DIR / "features.csv"
    ml_table.to_csv(output, index=False)
    print(f"Saved {output} ({len(ml_table)} athletes)")
    print(sport_summary(ml_table).to_string())

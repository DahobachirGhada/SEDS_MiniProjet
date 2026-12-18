"""
src/data.py  --  Member 1: data pipeline for the Paris 2024 project.

Contract (shared with the team)
    d = load_data()   -> dict of cleaned DataFrames:
        athletes, medals, medallists, events, schedules, venues, nocs
    apply_filters(df, nocs, sports, medal_types) -> filtered DataFrame

Standard column names used in EVERY table (so filters work everywhere):
    noc         IOC country code      (renamed from country_code)
    sport       discipline / sport    (renamed from discipline)
    medal_type  Gold / Silver / Bronze
    continent   derived from noc
Put the Kaggle CSVs in ./data (or set OLYMPICS_DATA_DIR).
"""
from __future__ import annotations

import ast
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(os.environ.get(
    "OLYMPICS_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
PROCESSED_DIR = Path(__file__).resolve().parent.parent / "processed_data"
GAMES_START = pd.Timestamp("2024-07-26")          # opening ceremony -> age reference
MEDAL_ORDER = ["Gold", "Silver", "Bronze"]

# --------------------------------------------------------------------------
# NOC -> continent (IOC codes). AIN / EOR and anything unknown -> "Other".
# --------------------------------------------------------------------------
_CONTINENTS = {
    "Africa": "ALG ANG BEN BOT BUR BDI CMR CPV CAF CHA COM CGO COD CIV DJI EGY GEQ ERI SWZ ETH GAB GAM GHA GUI GBS KEN LES LBR LBA MAD MAW MLI MTN MRI MAR MOZ NAM NIG NGR RWA STP SEN SEY SLE SOM RSA SSD SUD TAN TOG TUN UGA ZAM ZIM",
    "Asia": "AFG BRN BAN BHU BRU CAM CHN TPE HKG IND INA IRI IRQ ISR JPN JOR KAZ PRK KOR KUW KGZ LAO LBN MAC MAS MDV MGL MYA NEP OMA PAK PLE PHI QAT KSA SGP SRI SYR TJK THA TLS TKM UAE UZB VIE YEM",
    "Europe": "ALB AND ARM AUT AZE BLR BEL BIH BUL CRO CYP CZE DEN EST FIN FRA GEO GER GBR GRE HUN ISL IRL ITA KOS LAT LIE LTU LUX MLT MDA MON MNE NED MKD NOR POL POR ROU RUS SMR SRB SVK SLO ESP SWE SUI TUR UKR",
    "Americas": "ANT ARG ARU BAH BAR BIZ BER BOL BRA IVB CAN CAY CHI COL CRC CUB DMA DOM ECU ESA GRN GUA GUY HAI HON JAM MEX NCA PAN PAR PER PUR SKN LCA VIN SUR TTO URU USA ISV VEN",
    "Oceania": "ASA AUS COK FIJ GUM KIR MHL FSM NRU NZL PLW PNG SAM SOL TGA TUV VAN",
}
NOC_TO_CONTINENT = {c: k for k, v in _CONTINENTS.items() for c in v.split()}

# IOC code -> ISO-3 only where they differ (needed for px.choropleth)
IOC_TO_ISO3 = {
    "ALG": "DZA", "ANG": "AGO", "ANT": "ATG", "ARU": "ABW", "ASA": "ASM", "BAH": "BHS",
    "BAN": "BGD", "BAR": "BRB", "BER": "BMU", "BHU": "BTN", "BIZ": "BLZ", "BOT": "BWA",
    "BRN": "BHR", "BRU": "BRN", "BUL": "BGR", "BUR": "BFA", "CAM": "KHM", "CAY": "CYM",
    "CGO": "COG", "CHA": "TCD", "CHI": "CHL", "CRC": "CRI", "CRO": "HRV", "DEN": "DNK",
    "ESA": "SLV", "GAM": "GMB", "GEQ": "GNQ", "GER": "DEU", "GRE": "GRC", "GRN": "GRD",
    "GUA": "GTM", "GUI": "GIN", "HAI": "HTI", "HON": "HND", "INA": "IDN", "IRI": "IRN",
    "ISV": "VIR", "IVB": "VGB", "KSA": "SAU", "KUW": "KWT", "LAT": "LVA", "LBA": "LBY",
    "LES": "LSO", "MAD": "MDG", "MAS": "MYS", "MAW": "MWI", "MGL": "MNG", "MON": "MCO",
    "MRI": "MUS", "MTN": "MRT", "MYA": "MMR", "NCA": "NIC", "NED": "NLD", "NEP": "NPL",
    "NGR": "NGA", "NIG": "NER", "OMA": "OMN", "PAR": "PRY", "PHI": "PHL", "PLE": "PSE",
    "POR": "PRT", "PUR": "PRI", "RSA": "ZAF", "SAM": "WSM", "SEY": "SYC", "SKN": "KNA",
    "SLO": "SVN", "SOL": "SLB", "SRI": "LKA", "SUD": "SDN", "SUI": "CHE", "TAN": "TZA",
    "TGA": "TON", "TOG": "TGO", "TPE": "TWN", "UAE": "ARE", "URU": "URY", "VAN": "VUT",
    "VIE": "VNM", "VIN": "VCT", "ZAM": "ZMB", "KOS": "XKX",
}

# Approximate venue coordinates (lat, lon), matched by lowercase substring.
# Values below are approximate map coordinates, not surveyed venue entrances.
# The six added below were looked up from public venue/location listings.
VENUE_COORDS = {
    "stade de france": (48.9245, 2.3601),
    "eiffel tower": (48.8556, 2.2986),
    "champ de mars": (48.8530, 2.2980),
    "grand palais": (48.8661, 2.3125),
    "invalides": (48.8566, 2.3126),
    "bercy": (48.8386, 2.3786),
    "parc des princes": (48.8414, 2.2530),
    "roland": (48.8470, 2.2490),
    "concorde": (48.8656, 2.3212),
    "trocad": (48.8616, 2.2876),
    "alexandre iii": (48.8639, 2.3135),
    "la défense": (48.8955, 2.2290),
    "la defense": (48.8955, 2.2290),
    "aquatics": (48.9244, 2.3563),
    "olympic stadium": (48.9245, 2.3601),
    "pierre mauroy": (50.6119, 3.1305),
    "lille": (50.6119, 3.1305),
    "marseille": (43.2696, 5.3955),
    "vélodrome": (43.2696, 5.3955),
    "teahupo": (-17.8483, -149.2680),
    "saint-quentin": (48.7870, 2.0450),
    "vaires": (48.8650, 2.6320),
    "versailles": (48.8049, 2.1204),
    "le golf national": (48.7537, 2.0750),
    "golf national": (48.7537, 2.0750),
    "château": (46.8128, 1.7061),
    "chateauroux": (46.8128, 1.7061),
    "nice": (43.7050, 7.1926),
    "lyon": (45.7653, 4.9822),
    "bordeaux": (44.8975, -0.5617),
    "nantes": (47.2560, -1.5254),
    "la beaujoire": (47.2560, -1.5254),          # approximate
    "north paris arena": (48.9715, 2.5247),      # approximate
    "south paris arena": (48.8325, 2.2875),      # approximate
    "yves-du-manoir": (48.9294, 2.2481),         # approximate
    "elancourt": (48.7883, 1.9677),              # approximate
    "bourget": (48.9425, 2.4296),                # approximate
    "saint-étienne": (45.4609, 4.3903),
    "saint-etienne": (45.4609, 4.3903),
    "geoffroy": (47.7522, 3.5650),
    "auxerre": (47.7522, 3.5650),
    "porte de la chapelle": (48.8979, 2.3590),
    "arena paris nord": (48.9715, 2.5247),
    "pont d'iéna": (48.8610, 2.2930),
    "montmartre": (48.8867, 2.3431),
    "hôtel de ville": (48.8566, 2.3522),
    "hotel de ville": (48.8566, 2.3522),
    "bastille": (48.8532, 2.3692),
}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _read(name: str, required: bool = True) -> pd.DataFrame:
    path = DATA_DIR / f"{name}.csv"
    if not path.exists():
        if required:
            raise FileNotFoundError(f"{path} not found - put the Kaggle CSVs in {DATA_DIR}")
        return pd.DataFrame()
    df = pd.read_csv(path)
    df.columns = (df.columns.str.strip().str.lower()
                  .str.replace(r"[^a-z0-9]+", "_", regex=True).str.strip("_"))
    return df.drop_duplicates()


def _std_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Standard names so filters work on every table."""
    ren = {}
    if "country_code" in df and "noc" not in df:
        ren["country_code"] = "noc"
    if "discipline" in df and "sport" not in df:
        ren["discipline"] = "sport"
    return df.rename(columns=ren)


def _to_list(x) -> list:
    """'['Athletics', 'Swimming']' (string) -> python list."""
    if isinstance(x, list):
        return x
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return []
    try:
        v = ast.literal_eval(str(x))
        return list(v) if isinstance(v, (list, tuple)) else [str(v)]
    except (ValueError, SyntaxError):
        text = str(x).strip()
        if text.startswith("[") and text.endswith("]"):
            values = [item.strip().strip("'\"") for item in text[1:-1].split(",")]
            return [item for item in values if item]
        return [str(x)]


def _norm_medal(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.replace("Medal", "", case=False).str.strip().str.title()
    return pd.Categorical(s.where(s.isin(MEDAL_ORDER)), categories=MEDAL_ORDER, ordered=True)


def _add_geo(df: pd.DataFrame) -> pd.DataFrame:
    if "noc" in df:
        df["noc"] = df["noc"].astype(str).str.strip().str.upper()
        df["continent"] = df["noc"].map(NOC_TO_CONTINENT).fillna("Other")
        df["iso3"] = df["noc"].map(IOC_TO_ISO3).fillna(df["noc"])
    return df


def _paris_time(s: pd.Series) -> pd.Series:
    t = pd.to_datetime(s, errors="coerce", utc=True)
    return t.dt.tz_convert("Europe/Paris").dt.tz_localize(None)


# --------------------------------------------------------------------------
# Table cleaners
# --------------------------------------------------------------------------
def _clean_nocs() -> pd.DataFrame:
    df = _read("nocs")
    df = df.rename(columns={"code": "noc"})
    if "country_long" not in df:
        df["country_long"] = df.get("country")
    return _add_geo(df)


def _clean_athletes() -> pd.DataFrame:
    df = _std_cols(_read("athletes"))
    if "function" in df and (df["function"].astype(str).str.lower() == "athlete").any():
        df = df[df["function"].astype(str).str.lower() == "athlete"]
    df = df.drop_duplicates(subset="code")

    for c in ("name", "country", "coach"):
        if c in df:
            df[c] = df[c].astype("string").str.strip()
    df["gender"] = df["gender"].astype(str).str.title().where(
        lambda s: s.isin(["Male", "Female"]), "Unknown")

    # physical attributes: 0 / absurd values -> NaN
    df["height"] = pd.to_numeric(df["height"], errors="coerce")
    df["weight"] = pd.to_numeric(df["weight"], errors="coerce")
    df.loc[~df["height"].between(120, 240), "height"] = np.nan
    df.loc[~df["weight"].between(25, 200), "weight"] = np.nan

    # age on opening day
    df["birth_date"] = pd.to_datetime(df["birth_date"], errors="coerce")
    df["age"] = ((GAMES_START - df["birth_date"]).dt.days / 365.25).round(1)
    df.loc[~df["age"].between(10, 80), "age"] = np.nan

    # disciplines: list for logic, string for display, first one = primary sport
    df["disciplines_list"] = df["disciplines"].apply(_to_list)
    df["disciplines"] = df["disciplines_list"].apply(", ".join)
    df["sport"] = df["disciplines_list"].str[0].fillna("Unknown")
    return _add_geo(df).reset_index(drop=True)


def _clean_medal_table(name: str) -> pd.DataFrame:
    df = _std_cols(_read(name))
    df["medal_type"] = _norm_medal(df["medal_type"])
    df = df.dropna(subset=["medal_type"])
    if "medal_date" in df:
        df["medal_date"] = pd.to_datetime(df["medal_date"], errors="coerce")
    return _add_geo(df).reset_index(drop=True)


def _clean_events() -> pd.DataFrame:
    df = _read("events")
    df = df.rename(columns={"sport": "sport"})
    for c in ("event", "sport"):
        if c in df:
            df[c] = df[c].astype("string").str.strip()
    return df.drop_duplicates().reset_index(drop=True)


def _clean_schedules() -> pd.DataFrame:
    df = _std_cols(_read("schedules"))
    df["start_date"] = _paris_time(df["start_date"])
    df["end_date"] = _paris_time(df["end_date"])
    df = df.dropna(subset=["start_date"])
    bad = df["end_date"].isna() | (df["end_date"] <= df["start_date"])
    df.loc[bad, "end_date"] = df.loc[bad, "start_date"] + pd.Timedelta(hours=1)
    df["day"] = df["start_date"].dt.date
    df["label"] = df["sport"].astype(str) + " - " + df["event"].astype(str)
    return df.reset_index(drop=True)


def _clean_venues() -> pd.DataFrame:
    df = _read("venues")
    if "sport" in df:
        df["sport_list"] = df["sport"].apply(_to_list)
        df["sport"] = df["sport_list"].apply(", ".join)
    for column in ("lat", "lon"):
        if column not in df:
            df[column] = np.nan

    # Fill only missing values and keep any coordinates already in the CSV.
    name = df["venue"].astype(str).str.lower()
    guess = name.apply(lambda n: next(
        (v for k, v in VENUE_COORDS.items() if k in n), (np.nan, np.nan)))
    df["lat"] = df["lat"].fillna(pd.Series([g[0] for g in guess], index=df.index))
    df["lon"] = df["lon"].fillna(pd.Series([g[1] for g in guess], index=df.index))
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
@lru_cache(maxsize=1)
def load_data() -> dict[str, pd.DataFrame]:
    d = {
        "athletes": _clean_athletes(),
        "medals": _clean_medal_table("medals"),
        "medallists": _clean_medal_table("medallists"),
        "events": _clean_events(),
        "schedules": _clean_schedules(),
        "venues": _clean_venues(),
        "nocs": _clean_nocs(),
    }
    return d


def apply_filters(df: pd.DataFrame, nocs=None, sports=None, medal_types=None) -> pd.DataFrame:
    """Empty / None filter = no filtering. Ignores filters whose column is absent."""
    out = df
    if nocs and "noc" in out:
        out = out[out["noc"].isin(nocs)]
    if sports and "sport" in out:
        out = out[out["sport"].isin(sports)]
    if medal_types and "medal_type" in out:
        out = out[out["medal_type"].isin(medal_types)]
    return out


def filter_options(d: dict | None = None) -> dict[str, list]:
    """Choices for the global filter bar."""
    d = d or load_data()
    return {
        "nocs": sorted(d["athletes"]["noc"].dropna().unique()),
        "sports": sorted(d["athletes"]["sport"].dropna().unique()),
        "medal_types": MEDAL_ORDER,
    }


def validate(d: dict | None = None) -> None:
    """Run once after cleaning: python -m src.data"""
    d = d or load_data()
    for k, v in d.items():
        print(f"{k:11s} {v.shape}  nulls(top3): "
              f"{v.isna().sum().sort_values(ascending=False).head(3).to_dict()}")
    unk = d["athletes"].loc[d["athletes"]["continent"] == "Other", "noc"].unique()
    print("NOCs with continent 'Other':", list(unk))
    v = d["venues"]
    print("Venues without coordinates:", v.loc[v["lat"].isna(), "venue"].tolist())


if __name__ == "__main__":
    cleaned = load_data()
    validate(cleaned)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in cleaned.items():
        path = PROCESSED_DIR / f"{name}.csv"
        frame.to_csv(path, index=False)
        print(f"Saved {path}")

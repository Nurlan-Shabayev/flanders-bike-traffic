"""Paths, data sources and modelling constants in one place."""

import os
from pathlib import Path

# Project folder: the current working directory (run commands from the repo root),
# or BIKECAST_ROOT if set. Not derived from __file__, so it also works when installed.
ROOT = Path(os.environ.get("BIKECAST_ROOT", Path.cwd())).resolve()
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CACHE_DIR = DATA_DIR / "weather_cache"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"

HOURLY_TABLE = PROCESSED_DIR / "hourly.parquet"
SITES_TABLE = PROCESSED_DIR / "sites.parquet"

# Study period used in the original project (inclusive months)
FIRST_MONTH = "2019-08"
LAST_MONTH = "2026-04"

AWV_BASE_URL = "https://opendata.apps.mow.vlaanderen.be/fietstellingen/"
SOURCES = {
    "sites.csv": AWV_BASE_URL + "sites.csv",
    "schools.csv": (
        "https://data-onderwijs.vlaanderen.be/onderwijsaanbod/csv.ashx?s=01&n=1+2+5+4+3"
        "&hs=111+121+211+221+311+321+312+315+316+317+411+511+618"
    ),
    "stations.csv": "https://raw.githubusercontent.com/iRail/stations/master/stations.csv",
    "population_sectors.xlsx": (
        "https://statbel.fgov.be/sites/default/files/files/opendata/bevolking/sectoren/"
        "OPENDATA_SECTOREN_2025_NEW.xlsx"
    ),
    "sectors.geojson.zip": (
        "https://statbel.fgov.be/sites/default/files/files/opendata/Statistische%20sectoren/"
        "sh_statbel_statistical_sectors_31370_20250101.geojson.zip"
    ),
}

OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST = "https://api.open-meteo.com/v1/forecast"

# Weather variables observed at the timestamp vs. accumulated over the previous hour
WEATHER_STATE = [
    "temperature_2m",
    "apparent_temperature",
    "relative_humidity_2m",
    "wind_speed_10m",
    "is_day",
    "cloud_cover",
]
WEATHER_INTERVAL = ["sunshine_duration", "precipitation", "rain"]
WEATHER_VARS = WEATHER_STATE + WEATHER_INTERVAL

SITE_GEO_FEATURES = [
    "distance_to_nearest_school",
    "number_of_schools_within_250m",
    "number_of_schools_within_500m",
    "number_of_schools_within_1000m",
    "distance_to_nearest_station",
    "number_of_stations_within_1000m",
    "number_of_stations_within_2000m",
    "pop_density_km2",
]

# A gap longer than this starts a new block, so lags never jump over a sensor outage
MAX_GAP_HOURS = 2

# Share of unique timestamps used for training. The rest is the test period.
TRAIN_SHARE = 0.85
# Share of the training timestamps (the most recent part) used for validation while tuning
VALID_SHARE = 0.15

RANDOM_STATE = 42

"""Feature engineering shared by training and the app.

Training and serving call the same functions, so a feature can never be
computed one way in the notebook and another way in production.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bikecast import calendar_be, config

TIME_FEATURES = [
    "sin_hour", "cos_hour", "sin_weekday", "cos_weekday", "sin_month", "cos_month",
    "is_weekday", "public_holiday", "school_holiday",
    "early_morning", "morning_peak", "evening_peak", "weekend_recreation_peak", "night",
]
COUNT_LAGS = {"lag_1h": 1, "lag_24h": 24, "lag_168h": 168}
COUNT_WINDOWS = {"sma_3h": ("3h", 1), "sma_24h": ("24h", 6), "sma_168h": ("168h", 24)}
COUNT_HISTORY = [f"count_{k}" for k in [*COUNT_LAGS, *COUNT_WINDOWS]]
WEATHER_SMA = [f"{v}_sma_168h" for v in config.WEATHER_VARS]

# Three models for three questions
FEATURE_SETS = {
    # one hour ahead at a known station: recent counts are available
    "nowcast": TIME_FEATURES + config.WEATHER_VARS + WEATHER_SMA + COUNT_HISTORY + config.SITE_GEO_FEATURES + ["site_id"],
    # any future date at a known station: no recent counts, used by the app
    "planner": TIME_FEATURES + config.WEATHER_VARS + config.SITE_GEO_FEATURES + ["site_id"],
    # a location without a counter: only calendar, weather and surroundings
    "new_site": TIME_FEATURES + config.WEATHER_VARS + WEATHER_SMA + config.SITE_GEO_FEATURES,
}
CATEGORICAL = {"school_holiday": calendar_be.HOLIDAY_TYPES}
TARGET = "bicycle_count"


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calendar and cyclic features derived from the `timing` column."""
    out = df.copy()
    t = pd.to_datetime(out["timing"])
    hour, weekday, month = t.dt.hour, t.dt.dayofweek, t.dt.month

    out["sin_hour"], out["cos_hour"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    out["sin_weekday"], out["cos_weekday"] = np.sin(2 * np.pi * weekday / 7), np.cos(2 * np.pi * weekday / 7)
    out["sin_month"], out["cos_month"] = np.sin(2 * np.pi * (month - 1) / 12), np.cos(2 * np.pi * (month - 1) / 12)

    workday = (weekday < 5).astype("int8")
    out["is_weekday"] = workday
    out["public_holiday"] = calendar_be.is_public_holiday(t)
    out["school_holiday"] = calendar_be.school_holiday_type(t)

    out["early_morning"] = ((workday == 1) & (hour == 6)).astype("int8")
    out["morning_peak"] = ((workday == 1) & hour.isin([7, 8])).astype("int8")
    out["evening_peak"] = ((workday == 1) & hour.isin([16, 17])).astype("int8")
    out["weekend_recreation_peak"] = ((workday == 0) & hour.between(10, 16)).astype("int8")
    out["night"] = hour.isin([22, 23, 0, 1, 2, 3, 4, 5]).astype("int8")
    return out


def _lookup_lag(df: pd.DataFrame, col: str, hours: int) -> np.ndarray:
    """Value of `col` at exactly `hours` earlier for the same station (NaN if that hour is missing)."""
    series = df.set_index(["site_id", "timing"])[col]
    keys = pd.MultiIndex.from_arrays([df["site_id"], df["timing"] - pd.Timedelta(hours=hours)])
    return series.reindex(keys).to_numpy()


def _past_window_mean(df: pd.DataFrame, col: str, window: str, min_periods: int) -> np.ndarray:
    """Mean over the past window, excluding the current hour (closed='left')."""
    rolled = (
        df.set_index("timing")
        .groupby("site_id", sort=False)[col]
        .rolling(window, closed="left", min_periods=min_periods)
        .mean()
    )
    return rolled.to_numpy()


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Lagged counts and moving averages that only use information from before each hour.

    Lags look up the exact earlier timestamp, so a sensor outage gives a missing
    lag instead of silently pointing at the wrong hour.
    """
    out = df.sort_values(["site_id", "timing"]).reset_index(drop=True)
    for name, hours in COUNT_LAGS.items():
        out[f"count_{name}"] = _lookup_lag(out, TARGET, hours)
    for name, (window, min_p) in COUNT_WINDOWS.items():
        out[f"count_{name}"] = _past_window_mean(out, TARGET, window, min_p)
    for var in config.WEATHER_VARS:
        out[f"{var}_sma_168h"] = _past_window_mean(out, var, "168h", 24)
    return out


def prepare_training_frame(hourly: pd.DataFrame, sites: pd.DataFrame) -> pd.DataFrame:
    """Full feature table used for training and evaluation."""
    df = hourly.merge(sites[["site_id", *config.SITE_GEO_FEATURES]], on="site_id", how="inner")
    df = add_history_features(df)
    return add_time_features(df)


def build_serving_frame(sites: pd.DataFrame, timings, weather: pd.DataFrame) -> pd.DataFrame:
    """Rows to score in the app: every (site, timing) pair with its weather.

    `weather` needs a `timing` column and the weather variables. It may also
    have a `site_id` column for station-specific values.
    """
    grid = pd.MultiIndex.from_product(
        [sites["site_id"], pd.to_datetime(pd.Series(timings))], names=["site_id", "timing"]
    ).to_frame(index=False)
    on = ["site_id", "timing"] if "site_id" in weather.columns else ["timing"]
    grid = grid.merge(weather[[*on, *config.WEATHER_VARS]], on=on, how="left")
    grid = grid.merge(sites[["site_id", *config.SITE_GEO_FEATURES]], on="site_id", how="left")
    return add_time_features(grid)


def to_model_input(df: pd.DataFrame, feature_set: str, site_categories) -> pd.DataFrame:
    """Select the features of a model and give categoricals fixed categories."""
    cols = FEATURE_SETS[feature_set]
    X = df[cols].copy()
    for col, cats in CATEGORICAL.items():
        X[col] = pd.Categorical(X[col], categories=cats)
    if "site_id" in X:
        cats = list(site_categories)
        # stations the model never saw become missing, LightGBM treats them like an unknown category
        X["site_id"] = pd.Categorical(X["site_id"].where(X["site_id"].isin(cats)), categories=cats)
    return X

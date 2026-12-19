"""Small lookup tables for the app, so it never loads the multi-million-row history.

* artifacts/sites.csv          station locations and location features
* artifacts/climatology.parquet  typical count and weather per station, month, day type and hour

Usage:
    python -m bikecast.app_data
"""

from __future__ import annotations

import pandas as pd

from bikecast import config

KEYS = ["site_id", "month", "is_weekday", "hour"]


def build_climatology(hourly: pd.DataFrame) -> pd.DataFrame:
    df = hourly.copy()
    t = pd.to_datetime(df["timing"])
    df["month"], df["hour"], df["is_weekday"] = t.dt.month, t.dt.hour, (t.dt.dayofweek < 5).astype("int8")
    cols = [c for c in ["bicycle_count", *config.WEATHER_VARS] if c in df]
    clim = df.groupby(KEYS)[cols].mean().reset_index()
    return clim.rename(columns={"bicycle_count": "typical_count"})


def main() -> None:
    config.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    hourly = pd.read_parquet(config.HOURLY_TABLE)
    sites = pd.read_parquet(config.SITES_TABLE)
    build_climatology(hourly).to_parquet(config.ARTIFACT_DIR / "climatology.parquet", index=False)
    sites.to_csv(config.ARTIFACT_DIR / "sites.csv", index=False)
    print("Saved app lookup tables to", config.ARTIFACT_DIR)


if __name__ == "__main__":
    main()

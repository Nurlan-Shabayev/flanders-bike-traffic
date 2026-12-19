"""Hourly weather from Open-Meteo, cached per site so interrupted runs can resume.

The free archive API is rate limited. Requests are made in blocks of at most
30 days for the days that are still missing from the cache.
"""

from __future__ import annotations

import time

import pandas as pd
import requests

from bikecast import config

HOURLY_VARS = config.WEATHER_VARS


def _request(url: str, lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "hourly": ",".join(HOURLY_VARS),
        "timezone": "Europe/Brussels",
    }
    r = requests.get(url, params=params, timeout=60)
    if r.status_code == 429:
        raise RuntimeError("Open-Meteo rate limit reached. Wait about an hour and rerun, the cache is kept.")
    r.raise_for_status()
    hourly = r.json()["hourly"]
    df = pd.DataFrame(hourly)
    df["timing"] = pd.to_datetime(df.pop("time")).dt.floor("h")
    return df


def _missing_blocks(cached: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, max_days: int = 30):
    days = pd.date_range(start.normalize(), end.normalize(), freq="D")
    if not cached.empty:
        complete = cached.groupby(cached["timing"].dt.normalize())["timing"].nunique()
        complete = set(complete[complete >= 23].index)  # 23 allows the spring DST day
        days = [d for d in days if d not in complete]
    blocks, block = [], []
    for d in days:
        if block and ((d - block[-1]).days != 1 or len(block) >= max_days):
            blocks.append((block[0], block[-1]))
            block = []
        block.append(d)
    if block:
        blocks.append((block[0], block[-1]))
    return blocks


def site_history(site_id: int, lat: float, lon: float, start, end, pause: float = 5.0) -> pd.DataFrame:
    """Hourly weather for one site between start and end, using and updating the cache."""
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = config.CACHE_DIR / f"site_{site_id}.parquet"
    cached = pd.read_parquet(cache) if cache.exists() else pd.DataFrame(columns=["timing"])
    start, end = pd.Timestamp(start), pd.Timestamp(end)

    for b_start, b_end in _missing_blocks(cached, start, end):
        print(f"  site {site_id}: {b_start.date()} to {b_end.date()}")
        block = _request(config.OPEN_METEO_ARCHIVE, lat, lon, b_start.date().isoformat(), b_end.date().isoformat())
        cached = pd.concat([cached, block], ignore_index=True)
        cached = cached.drop_duplicates("timing").sort_values("timing").reset_index(drop=True)
        cached.to_parquet(cache, index=False)
        time.sleep(pause)

    out = cached[(cached["timing"] >= start) & (cached["timing"] <= end + pd.Timedelta(hours=23))].copy()
    out["site_id"] = site_id
    return out


def import_legacy_cache(folder) -> int:
    """Convert the course project's cache (uurlijkse_weerdata_site_<id>.csv) to this cache format."""
    from pathlib import Path

    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in Path(folder).glob("uurlijkse_weerdata_site_*.csv"):
        site_id = int(f.stem.rsplit("_", 1)[-1])
        df = pd.read_csv(f, parse_dates=["uur"]).rename(columns={"uur": "timing"})
        df = df[["timing", *[c for c in HOURLY_VARS if c in df]]].drop_duplicates("timing")
        df.sort_values("timing").to_parquet(config.CACHE_DIR / f"site_{site_id}.parquet", index=False)
        n += 1
    return n


def align_to_counts(weather: pd.DataFrame) -> pd.DataFrame:
    """Open-Meteo reports sums over the previous hour at the end of that hour.

    The 09:00 value of precipitation belongs to the 08:00-09:00 count interval,
    so interval variables are shifted back by one hour before merging.
    """
    state = weather[["site_id", "timing", *config.WEATHER_STATE]]
    interval = weather[["site_id", "timing", *config.WEATHER_INTERVAL]].copy()
    interval["timing"] = interval["timing"] - pd.Timedelta(hours=1)
    return state.merge(interval, on=["site_id", "timing"], how="left")


def forecast(lat: float, lon: float, day) -> pd.DataFrame | None:
    """Forecast for one day (up to 16 days ahead). Returns None if unavailable."""
    day = pd.Timestamp(day).date().isoformat()
    try:
        df = _request(config.OPEN_METEO_FORECAST, lat, lon, day, day)
    except (requests.RequestException, KeyError, RuntimeError):
        return None
    df["site_id"] = -1
    return align_to_counts(df)

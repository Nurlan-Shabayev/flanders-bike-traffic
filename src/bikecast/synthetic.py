"""Write small synthetic versions of the processed tables.

The schema matches data/processed/*.parquet, so the training pipeline, the
app and the tests can run in CI without downloading the real data.

    python -m bikecast.synthetic --sites 12 --days 240
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from bikecast import config


def make(n_sites: int, n_days: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    sites = pd.DataFrame({
        "site_id": np.arange(1, n_sites + 1),
        "lat": rng.uniform(50.8, 51.3, n_sites),
        "lon": rng.uniform(3.2, 5.3, n_sites),
        "name": [f"Station {i}" for i in range(1, n_sites + 1)],
        "municipality": rng.choice(["Antwerpen", "Gent", "Leuven", "Brugge"], n_sites),
        "distance_to_nearest_school": rng.uniform(50, 2000, n_sites),
        "number_of_schools_within_250m": rng.integers(0, 3, n_sites),
        "number_of_schools_within_500m": rng.integers(0, 6, n_sites),
        "number_of_schools_within_1000m": rng.integers(0, 15, n_sites),
        "distance_to_nearest_station": rng.uniform(200, 8000, n_sites),
        "number_of_stations_within_1000m": rng.integers(0, 2, n_sites),
        "number_of_stations_within_2000m": rng.integers(0, 3, n_sites),
        "pop_density_km2": rng.lognormal(7, 1, n_sites),
    })
    scale = rng.lognormal(2.5, 0.8, n_sites)

    timing = pd.date_range("2024-01-01", periods=n_days * 24, freq="h")
    h, wd, doy = timing.hour.to_numpy(), timing.dayofweek.to_numpy(), timing.dayofyear.to_numpy()
    temp = 11 + 8 * np.sin(2 * np.pi * (doy - 110) / 365) + 4 * np.sin(2 * np.pi * (h - 9) / 24)
    rows = []
    for i, s in sites.iterrows():
        rain = rng.gamma(0.3, 1.2, len(timing)) * (rng.random(len(timing)) < 0.15)
        commute = np.where(wd < 5, np.exp(-((h - 8) ** 2) / 2) + np.exp(-((h - 17) ** 2) / 3), 0)
        leisure = np.where(wd >= 5, np.exp(-((h - 14) ** 2) / 10), 0.2 * np.exp(-((h - 13) ** 2) / 12))
        mean = scale[i] * (0.05 + 2 * commute + leisure) * (1 + 0.03 * temp) * np.exp(-0.4 * rain)
        df = pd.DataFrame({
            "site_id": s["site_id"], "timing": timing,
            "bicycle_count": rng.poisson(np.clip(mean, 0, None)).astype(float),
            "temperature_2m": temp + rng.normal(0, 1.5, len(timing)),
            "relative_humidity_2m": rng.uniform(50, 100, len(timing)),
            "wind_speed_10m": rng.gamma(2, 6, len(timing)),
            "is_day": ((h >= 7) & (h <= 19)).astype(float),
            "cloud_cover": rng.uniform(0, 100, len(timing)),
            "sunshine_duration": np.where((h >= 7) & (h <= 19), rng.uniform(0, 3600, len(timing)), 0),
            "precipitation": rain,
            "rain": rain,
        })
        df["apparent_temperature"] = df["temperature_2m"] - 0.1 * df["wind_speed_10m"]
        # sensor outages: drop a few random blocks of hours
        for start in rng.integers(0, len(df) - 30, 3):
            df = df.drop(df.index[start:start + rng.integers(2, 30)], errors="ignore")
        rows.append(df)

    hourly = pd.concat(rows, ignore_index=True)
    # the last station starts late, like stations that only appear in the test period
    late = hourly["site_id"] == n_sites
    hourly = hourly[~late | (hourly["timing"] > timing[int(len(timing) * 0.9)])]
    return sites, hourly[["site_id", "timing", "bicycle_count", *config.WEATHER_VARS]].reset_index(drop=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sites", type=int, default=12)
    p.add_argument("--days", type=int, default=240)
    a = p.parse_args()
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    sites, hourly = make(a.sites, a.days)
    sites.to_parquet(config.SITES_TABLE, index=False)
    hourly.to_parquet(config.HOURLY_TABLE, index=False)
    print(f"Synthetic data: {len(hourly):,} rows, {a.sites} stations")


if __name__ == "__main__":
    main()

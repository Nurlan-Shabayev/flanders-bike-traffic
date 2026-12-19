"""Serving logic used by the app: load the planner model once, score on request."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from bikecast import config, weather
from bikecast.features import build_serving_frame, to_model_input

FORECAST_HORIZON_DAYS = 15


def haversine_km(lat, lon, lats, lons) -> np.ndarray:
    lat, lon, lats, lons = map(np.radians, (lat, lon, np.asarray(lats), np.asarray(lons)))
    a = np.sin((lats - lat) / 2) ** 2 + np.cos(lat) * np.cos(lats) * np.sin((lons - lon) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


@dataclass
class Forecaster:
    model: lgb.Booster
    sites: pd.DataFrame
    climatology: pd.DataFrame
    site_categories: list

    @classmethod
    def load(cls, artifact_dir: Path = config.ARTIFACT_DIR) -> Forecaster:
        meta = json.loads((artifact_dir / "meta.json").read_text())
        return cls(
            model=lgb.Booster(model_file=str(artifact_dir / "planner.txt")),
            sites=pd.read_csv(artifact_dir / "sites.csv"),
            climatology=pd.read_parquet(artifact_dir / "climatology.parquet"),
            site_categories=meta["site_categories"],
        )

    def nearest(self, lat: float, lon: float, k: int = 3) -> pd.DataFrame:
        known = self.sites[self.sites["site_id"].isin(self.site_categories)].copy()
        known["distance_km"] = haversine_km(lat, lon, known["lat"], known["lon"])
        return known.nsmallest(k, "distance_km").reset_index(drop=True)

    def _typical(self, sites: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
        c = self.climatology
        rows = c[(c["site_id"].isin(sites["site_id"])) & (c["month"] == day.month)
                 & (c["is_weekday"] == int(day.dayofweek < 5))].copy()
        rows["timing"] = day.normalize() + pd.to_timedelta(rows["hour"], unit="h")
        return rows

    def day_profile(self, sites: pd.DataFrame, day, weather_mode: str = "auto",
                    manual: dict | None = None) -> tuple[pd.DataFrame, str]:
        """Predicted and typical counts for every hour of `day` at the given stations."""
        day = pd.Timestamp(day).normalize()
        typical = self._typical(sites, day)
        source = "historical average for this month and day type"
        wx = typical[["site_id", "timing", *config.WEATHER_VARS]].copy()

        if weather_mode == "manual" and manual:
            for k, v in manual.items():
                wx[k] = v
            source = "entered manually"
        elif 0 <= (day - pd.Timestamp.today().normalize()).days <= FORECAST_HORIZON_DAYS:
            first = sites.iloc[0]
            fc = weather.forecast(first["lat"], first["lon"], day)
            if fc is not None and fc[config.WEATHER_STATE].notna().all().all():
                wx = fc.drop(columns="site_id")
                source = "Open-Meteo forecast"

        frame = build_serving_frame(sites, pd.date_range(day, periods=24, freq="h"), wx)
        X = to_model_input(frame, "planner", self.site_categories)
        frame["predicted"] = np.clip(self.model.predict(X), 0, None)
        frame = frame.merge(typical[["site_id", "timing", "typical_count"]], on=["site_id", "timing"], how="left")
        return frame[["site_id", "timing", "predicted", "typical_count", *config.WEATHER_VARS]], source

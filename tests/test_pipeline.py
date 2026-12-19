"""End to end on synthetic data: train, build app tables, serve a prediction."""

import json
import sys

import pandas as pd

from bikecast import app_data, config, synthetic, train
from bikecast.predict import Forecaster


def test_pipeline_end_to_end(tmp_path, monkeypatch):
    for name, sub in [("PROCESSED_DIR", "processed"), ("ARTIFACT_DIR", "artifacts"), ("REPORT_DIR", "reports")]:
        monkeypatch.setattr(config, name, tmp_path / sub)
    monkeypatch.setattr(config, "HOURLY_TABLE", tmp_path / "processed" / "hourly.parquet")
    monkeypatch.setattr(config, "SITES_TABLE", tmp_path / "processed" / "sites.parquet")

    monkeypatch.setattr(sys, "argv", ["synthetic", "--sites", "6", "--days", "120"])
    synthetic.main()
    monkeypatch.setattr(sys, "argv", ["train", "--quick", "--new-site-sample", "1.0"])
    train.main()
    app_data.main()

    results = json.loads((tmp_path / "reports" / "metrics.json").read_text())
    assert results["planner"]["test"]["seen_stations"]["R2"] > 0.5
    assert (tmp_path / "reports" / "figures" / "importance_planner.png").exists()

    fc = Forecaster.load(tmp_path / "artifacts")
    stations = fc.nearest(51.0, 4.0, k=3)
    profile, source = fc.day_profile(stations, "2024-03-12", weather_mode="manual", manual={"temperature_2m": 15.0})
    assert len(profile) == 3 * 24
    assert (profile["predicted"] >= 0).all()
    assert source == "entered manually"
    assert pd.api.types.is_datetime64_any_dtype(profile["timing"])

import numpy as np
import pandas as pd
import pytest

from bikecast import calendar_be, config
from bikecast.assemble import read_month
from bikecast.features import (
    FEATURE_SETS,
    add_history_features,
    add_time_features,
    build_serving_frame,
    prepare_training_frame,
    to_model_input,
)
from bikecast.synthetic import make
from bikecast.train import time_split


@pytest.fixture(scope="module")
def synthetic():
    return make(n_sites=4, n_days=30, seed=1)


def _series(values, start="2025-03-03 00:00", site=1):
    t = pd.date_range(start, periods=len(values), freq="h")
    df = pd.DataFrame({"site_id": site, "timing": t, "bicycle_count": np.asarray(values, float)})
    for v in config.WEATHER_VARS:
        df[v] = 1.0
    return df


def test_history_features_use_only_the_past():
    df = add_history_features(_series(range(10, 40)))
    assert np.isnan(df.loc[0, "count_lag_1h"])
    assert (df["count_lag_1h"].iloc[1:].to_numpy() == df["bicycle_count"].iloc[:-1].to_numpy()).all()
    # the 3h average at row 5 is the mean of rows 2, 3, 4 and never includes row 5 itself
    assert df.loc[5, "count_sma_3h"] == pytest.approx(np.mean([12, 13, 14]))

    changed = _series(range(10, 40))
    changed.loc[5, "bicycle_count"] = 10_000
    assert add_history_features(changed).loc[5, "count_sma_3h"] == df.loc[5, "count_sma_3h"]


def test_lags_do_not_jump_over_sensor_outages():
    df = _series(range(48))
    df = df.drop(index=[20, 21, 22]).reset_index(drop=True)  # three hours offline
    out = add_history_features(df)
    after_gap = out[out["timing"] == pd.Timestamp("2025-03-03 23:00")].iloc[0]
    assert np.isnan(after_gap["count_lag_1h"])  # 22:00 is missing, so no lag
    assert np.isnan(after_gap["count_sma_3h"])  # 20:00 to 22:00 are all missing
    assert after_gap["count_sma_24h"] == pytest.approx(np.mean(range(20)))  # only the hours that exist


def test_month_encoding_is_cyclic():
    df = add_time_features(pd.DataFrame({"timing": pd.to_datetime(["2025-01-15", "2025-12-15", "2025-07-15"])}))
    assert df.loc[0, "sin_month"] == pytest.approx(0) and df.loc[0, "cos_month"] == pytest.approx(1)
    jan, dec, jul = df[["sin_month", "cos_month"]].to_numpy()
    assert np.linalg.norm(jan - dec) < np.linalg.norm(jan - jul)


def test_calendar():
    days = pd.Series(pd.to_datetime(["2025-07-21", "2025-01-15", "2025-12-25"]))
    assert calendar_be.is_public_holiday(days).tolist() == [1, 0, 1]
    assert calendar_be.school_holiday_type(days).tolist() == ["summer", "none", "christmas"]


def test_time_split_has_no_overlap(synthetic):
    sites, hourly = synthetic
    df = prepare_training_frame(hourly, sites)
    train, test, valid_start, test_start = time_split(df)
    assert train["timing"].max() < test["timing"].min() == test_start
    assert valid_start < test_start
    assert len(train) + len(test) == len(df)


def test_serving_features_match_training(synthetic):
    """The app must build exactly the features the model was trained on."""
    sites, hourly = synthetic
    train = prepare_training_frame(hourly, sites)
    day = train["timing"].dt.normalize().iloc[len(train) // 2]
    expected = train[train["timing"].dt.normalize() == day].sort_values(["site_id", "timing"])

    served = build_serving_frame(sites, pd.date_range(day, periods=24, freq="h"), hourly)
    served = served.merge(expected[["site_id", "timing"]], on=["site_id", "timing"])  # same rows
    served = served.sort_values(["site_id", "timing"])

    cats = sorted(sites["site_id"])
    a = to_model_input(expected, "planner", cats).reset_index(drop=True)
    b = to_model_input(served, "planner", cats).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)
    assert list(a.columns) == FEATURE_SETS["planner"]


def test_offline_hours_are_dropped_not_zero(tmp_path):
    rows = []
    for q, minute in enumerate([0, 15, 30, 45]):
        for direction in ["IN", "OUT"]:
            rows.append([1, direction, "FIETSERS", f"2025-03-03 08:{minute:02d}:00", "x", 2])
            rows.append([1, direction, "FIETSERS", f"2025-03-03 09:{minute:02d}:00", "x", "" if q == 1 else 3])
    rows.append([1, "IN", "VOETGANGERS", "2025-03-03 08:00:00", "x", 99])
    path = tmp_path / "month.csv"
    pd.DataFrame(rows).to_csv(path, header=False, index=False)

    hourly = read_month(path)
    assert hourly["timing"].tolist() == [pd.Timestamp("2025-03-03 08:00")]
    assert hourly["bicycle_count"].iloc[0] == 16  # 4 quarters x 2 directions x 2, pedestrians ignored

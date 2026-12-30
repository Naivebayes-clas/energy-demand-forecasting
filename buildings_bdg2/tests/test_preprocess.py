"""Tests for preprocessing, temporal splits, and metric edge cases."""

import numpy as np
import pandas as pd

from src.models import EnergyForecaster
from src.preprocess import EnergyPreprocessor


def make_synthetic_data(hours=600):
    dates = pd.date_range("2020-01-01", periods=hours, freq="h")
    frames = []

    for building_id, site_id, offset in (
        ("building_a", "site_a", 100.0),
        ("building_b", "site_b", 1000.0),
    ):
        values = offset + np.arange(hours, dtype=float) * 0.01

        # Include real zero-demand observations; feature engineering should
        # preserve them as targets rather than replacing or dropping them.
        values[300:310] = 0.0

        frame = pd.DataFrame({
            "building_id": building_id,
            "site_id": site_id,
            "date": dates,
            "electricity_kwh": values,
            "airTemperature": 20.0 + np.sin(np.arange(hours) / 24),
            "dewTemperature": 10.0 + np.sin(np.arange(hours) / 24),
            "windSpeed": 3.0,
        })
        frames.append(frame)

    return pd.concat(frames, ignore_index=True)


def test_features_are_lagged_per_building_and_keep_zero_targets():
    processor = EnergyPreprocessor({
        "target_buildings": ["building_a", "building_b"]
    })
    result = processor.engineer_features(make_synthetic_data())
    feature_cols = processor.get_feature_columns()
    assert len(feature_cols) == len(set(feature_cols))

    assert "lag_24" in result.columns
    assert "lag_168" in result.columns
    assert "rolling_mean_24" in result.columns
    assert result[processor.get_feature_columns()].notna().all().all()

    # At this timestamp, building_a's one-hour lag should come from its own
    # previous hour, not building_b's much larger value.
    timestamp = pd.Timestamp("2020-01-10 00:00")
    row_a = result[
        (result["building_id"] == "building_a")
        & (result["date"] == timestamp)
    ].iloc[0]
    expected_a_lag_1 = 100.0 + (9 * 24 - 1) * 0.01
    assert np.isclose(row_a["lag_1"], expected_a_lag_1)

    row_b = result[
        (result["building_id"] == "building_b")
        & (result["date"] == timestamp)
    ].iloc[0]
    expected_b_lag_1 = 1000.0 + (9 * 24 - 1) * 0.01
    assert np.isclose(row_b["lag_1"], expected_b_lag_1)

    # A known, valid zero target must remain in the engineered output.
    zero_rows = result[
        (result["building_id"] == "building_a")
        & (result["date"] == pd.Timestamp("2020-01-13 12:00"))
    ]
    assert len(zero_rows) == 1
    assert zero_rows.iloc[0]["electricity_kwh"] == 0.0


def test_split_is_chronological_and_keeps_same_timestamp_together():
    processor = EnergyPreprocessor({
        "target_buildings": ["building_a", "building_b"]
    })
    featured = processor.engineer_features(make_synthetic_data())
    train, validation, test = processor.split(featured)

    assert train["date"].max() < validation["date"].min()
    assert validation["date"].max() < test["date"].min()

    train_dates = set(train["date"])
    validation_dates = set(validation["date"])
    test_dates = set(test["date"])

    assert train_dates.isdisjoint(validation_dates)
    assert train_dates.isdisjoint(test_dates)
    assert validation_dates.isdisjoint(test_dates)

    # All buildings that have a row at a timestamp are assigned to the same split.
    split_for_date = {}
    for split_name, frame in (
        ("train", train),
        ("validation", validation),
        ("test", test),
    ):
        for date in frame["date"].unique():
            assert date not in split_for_date
            split_for_date[date] = split_name


def test_all_zero_metric_is_defined_without_infinite_wape():
    actual = np.zeros(5)
    pred = np.zeros(5)

    metrics = EnergyForecaster.metrics(actual, pred)

    assert metrics["MAE"] == 0.0
    assert metrics["RMSE"] == 0.0
    assert metrics["WAPE_percent"] is None
    assert metrics["zero_target_rate_percent"] == 100.0


def test_negative_predictions_are_clipped_for_scoring():
    actual = np.array([0.0, 10.0])
    raw_predictions = np.array([-5.0, 8.0])

    metrics = EnergyForecaster.metrics(actual, raw_predictions)

    # Scoring uses clipped predictions [0, 8].
    assert np.isclose(metrics["MAE"], 1.0)
    assert metrics["negative_raw_predictions"] == 1
    assert metrics["prediction_clipped_to_zero"] is True

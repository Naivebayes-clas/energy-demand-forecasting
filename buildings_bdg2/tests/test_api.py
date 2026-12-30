"""Tests for the inference API contract."""

import numpy as np
from fastapi.testclient import TestClient

from api.app import create_app


class FakeModel:
    def __init__(self, prediction):
        self.prediction = prediction

    def predict(self, frame):
        return np.array([self.prediction], dtype=float)


class FakeBundle:
    feature_columns = ["lag_1", "hour_sin"]
    matrix_columns = [
        "lag_1",
        "hour_sin",
        "building_building_a",
        "building_building_b",
    ]
    building_ids = ["building_a", "building_b"]
    models = {
        "lightgbm": FakeModel(-2.5),
        "xgboost": FakeModel(12.0),
    }

    def schema(self):
        return {
            "task": "one_step_ahead_forecast",
            "input_kind": "engineered_features",
            "building_ids": self.building_ids,
            "models": sorted(self.models),
            "feature_columns": self.feature_columns,
        }

    def predict(self, building_id, model_name, supplied_features):
        if building_id not in self.building_ids:
            raise ValueError(f"Unknown building_id {building_id!r}.")

        if model_name not in self.models:
            raise ValueError(f"Model {model_name!r} is unavailable.")

        expected = set(self.feature_columns)
        supplied = set(supplied_features)
        if supplied != expected:
            missing = sorted(expected - supplied)
            extra = sorted(supplied - expected)
            raise ValueError(
                f"Feature schema mismatch; missing={missing}, extra={extra}"
            )

        for name, value in supplied_features.items():
            try:
                numeric_value = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Feature {name!r} must be numeric.") from exc
            if not np.isfinite(numeric_value):
                raise ValueError(f"Feature {name!r} must be finite.")

        raw = float(self.models[model_name].predict(None)[0])
        return {
            "building_id": building_id,
            "model": model_name,
            "forecast_horizon": "one_step_ahead",
            "raw_prediction_kwh": raw,
            "prediction_kwh": max(raw, 0.0),
            "clipped_to_zero": raw < 0,
        }


def make_client():
    app = create_app(bundle_loader=FakeBundle)
    return TestClient(app)


def test_health_and_schema():
    with make_client() as client:
        assert client.get("/health/live").status_code == 200

        ready = client.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json()["status"] == "ready"

        schema = client.get("/schema")
        assert schema.status_code == 200
        assert schema.json()["feature_columns"] == ["lag_1", "hour_sin"]


def test_prediction_reports_raw_and_clipped_values():
    with make_client() as client:
        response = client.post(
            "/predict",
            json={
                "building_id": "building_a",
                "model": "lightgbm",
                "features": {"lag_1": 10.0, "hour_sin": 0.5},
            },
        )

    assert response.status_code == 200
    result = response.json()
    assert result["raw_prediction_kwh"] == -2.5
    assert result["prediction_kwh"] == 0.0
    assert result["clipped_to_zero"] is True


def test_missing_feature_is_rejected():
    with make_client() as client:
        response = client.post(
            "/predict",
            json={
                "building_id": "building_a",
                "model": "lightgbm",
                "features": {"lag_1": 10.0},
            },
        )

    assert response.status_code == 422


def test_unknown_building_is_rejected():
    with make_client() as client:
        response = client.post(
            "/predict",
            json={
                "building_id": "not_a_building",
                "model": "lightgbm",
                "features": {"lag_1": 10.0, "hour_sin": 0.5},
            },
        )

    assert response.status_code == 422
    assert "Unknown building_id" in response.json()["detail"]


def test_non_finite_feature_is_rejected():
    # JSON has no standard NaN value. A string is valid JSON and Pydantic
    # converts it to float NaN, which the request validator should reject.
    with make_client() as client:
        response = client.post(
            "/predict",
            json={
                "building_id": "building_a",
                "model": "lightgbm",
                "features": {"lag_1": "NaN", "hour_sin": 0.5},
            },
        )

    assert response.status_code == 422

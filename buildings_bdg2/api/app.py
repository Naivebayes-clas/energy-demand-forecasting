"""FastAPI inference service for saved energy forecasting models.

Run locally from the repository root:
    uvicorn api.app:app --host 127.0.0.1 --port 8000

The request contains the engineered feature values listed by GET /schema.
Predictions are one-step-ahead. Negative raw predictions are clipped to zero
for the forecast, and both the raw prediction and clipping status are returned.
"""

import logging
import os
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator
from contextlib import asynccontextmanager


LOGGER = logging.getLogger("energy_forecast_api")


class PredictRequest(BaseModel):
    """Single-row feature request."""

    model_config = ConfigDict(extra="forbid")

    building_id: str = Field(min_length=1, max_length=200)
    model: Literal["lightgbm", "xgboost"] = "lightgbm"
    features: dict[str, float]

    @field_validator("building_id")
    @classmethod
    def strip_building_id(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("building_id cannot be blank.")
        return value

    @field_validator("features")
    @classmethod
    def validate_feature_values(cls, values: dict[str, float]):
        if not values:
            raise ValueError("features cannot be empty.")

        for name, value in values.items():
            if not name or not isinstance(name, str):
                raise ValueError("Feature names must be non-empty strings.")
            if not np.isfinite(value):
                raise ValueError(f"Feature {name!r} must be finite.")
        return values


class ModelBundle:
    """Load model artifacts and score validated feature rows."""

    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        metadata_path = self.model_dir / "model_metadata.json"

        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"Model metadata not found: {metadata_path}. "
                "Run src/train.py first."
            )

        import json

        with metadata_path.open(encoding="utf-8") as file:
            metadata = json.load(file)

        self.feature_columns = metadata.get("feature_columns")
        self.matrix_columns = metadata.get("matrix_columns")
        self.building_ids = metadata.get("building_ids")

        if not self.feature_columns or not self.matrix_columns:
            raise ValueError(
                "model_metadata.json must contain non-empty "
                "feature_columns and matrix_columns."
            )
        if not self.building_ids:
            raise ValueError(
                "model_metadata.json must contain building_ids."
            )

        self.feature_columns = [str(value) for value in self.feature_columns]
        self.matrix_columns = [str(value) for value in self.matrix_columns]
        self.building_ids = [str(value) for value in self.building_ids]

        if len(set(self.feature_columns)) != len(self.feature_columns):
            raise ValueError("Duplicate feature names in model metadata.")
        if len(set(self.matrix_columns)) != len(self.matrix_columns):
            raise ValueError("Duplicate matrix column names in model metadata.")

        self.models = {}
        for model_name in ("lightgbm", "xgboost"):
            model_path = self.model_dir / f"{model_name}_final.pkl"
            if not model_path.is_file():
                LOGGER.info("Model artifact not found, skipping: %s", model_path)
                continue

            try:
                self.models[model_name] = joblib.load(model_path)
            except Exception as exc:
                raise RuntimeError(
                    f"Could not load {model_name} artifact at {model_path}. "
                    "Use compatible dependency versions from the training "
                    "environment."
                ) from exc

        if not self.models:
            raise FileNotFoundError(
                f"No supported model artifacts found in {self.model_dir}. "
                "Expected lightgbm_final.pkl and/or xgboost_final.pkl."
            )

        for model_name, model in self.models.items():
            if not callable(getattr(model, "predict", None)):
                raise TypeError(
                    f"Loaded artifact {model_name!r} has no predict() method."
                )

    def schema(self) -> dict:
        return {
            "task": "one_step_ahead_forecast",
            "input_kind": "engineered_features",
            "building_ids": self.building_ids,
            "models": sorted(self.models),
            "feature_columns": self.feature_columns,
            "prediction_postprocessing": (
                "Raw predictions below zero are clipped to zero."
            ),
        }

    def predict(
        self,
        building_id: str,
        model_name: str,
        supplied_features: dict[str, float],
    ) -> dict:
        if building_id not in self.building_ids:
            raise ValueError(
                f"Unknown building_id {building_id!r}. "
                f"Expected one of: {self.building_ids}"
            )

        if model_name not in self.models:
            raise ValueError(
                f"Model {model_name!r} is unavailable. "
                f"Available models: {sorted(self.models)}"
            )

        expected = set(self.feature_columns)
        supplied = set(supplied_features)
        missing = sorted(expected - supplied)
        extra = sorted(supplied - expected)

        if missing or extra:
            details = []
            if missing:
                details.append(f"missing features: {missing}")
            if extra:
                details.append(f"unexpected features: {extra}")
            raise ValueError("; ".join(details))

        row = {}
        for feature_name in self.feature_columns:
            try:
                value = float(supplied_features[feature_name])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Feature {feature_name!r} must be numeric."
                ) from exc

            if not np.isfinite(value):
                raise ValueError(
                    f"Feature {feature_name!r} must be finite."
                )
            row[feature_name] = value

        numeric_frame = pd.DataFrame(
            [row],
            columns=self.feature_columns,
            dtype=float,
        )
        building_frame = pd.DataFrame({
            f"building_{building_id}": [1.0]
        })

        model_frame = pd.concat(
            [numeric_frame, building_frame],
            axis=1,
        ).reindex(columns=self.matrix_columns, fill_value=0.0)

        if not np.isfinite(model_frame.to_numpy(dtype=float)).all():
            raise ValueError("Assembled model input contains non-finite values.")

        raw_prediction = float(
            np.asarray(self.models[model_name].predict(model_frame)).reshape(-1)[0]
        )
        if not np.isfinite(raw_prediction):
            raise RuntimeError("Model returned a non-finite prediction.")

        prediction = max(raw_prediction, 0.0)
        return {
            "building_id": building_id,
            "model": model_name,
            "forecast_horizon": "one_step_ahead",
            "raw_prediction_kwh": raw_prediction,
            "prediction_kwh": prediction,
            "clipped_to_zero": raw_prediction < 0,
        }


def load_model_bundle() -> ModelBundle:
    model_dir = Path(
        os.environ.get(
            "MODEL_DIR",
            str(Path(__file__).resolve().parent.parent / "models"),
        )
    )
    return ModelBundle(model_dir)


def create_app(bundle_loader=load_model_bundle) -> FastAPI:
    """Application factory, also used by API tests."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            app.state.bundle = bundle_loader()
            LOGGER.info(
                "Loaded forecasting artifacts. Models: %s",
                sorted(app.state.bundle.models),
            )
            yield
        except Exception:
            LOGGER.exception("Failed to load model artifacts.")
            raise
        finally:
            # Release the reference when the application shuts down.
            if hasattr(app.state, "bundle"):
                del app.state.bundle

    app = FastAPI(
        title="Energy Demand Forecast API",
        version=os.environ.get("APP_VERSION", "0.1.0"),
        description=(
            "One-step-ahead inference from validated engineered features. "
            "See /schema for the required feature names."
        ),
        lifespan=lifespan,
    )

    @app.get("/health/live", tags=["health"])
    def live():
        return {"status": "alive"}

    @app.get("/health/ready", tags=["health"])
    def ready(request: Request):
        if not hasattr(request.app.state, "bundle"):
            raise HTTPException(
                status_code=503,
                detail="Model artifacts are not loaded.",
            )
        return {
            "status": "ready",
            "models": sorted(request.app.state.bundle.models),
        }

    @app.get("/schema", tags=["inference"])
    def schema(request: Request):
        bundle = getattr(request.app.state, "bundle", None)
        if bundle is None:
            raise HTTPException(status_code=503, detail="Service is not ready.")
        return bundle.schema()

    @app.post("/predict", tags=["inference"])
    def predict(payload: PredictRequest, request: Request):
        bundle = getattr(request.app.state, "bundle", None)
        if bundle is None:
            raise HTTPException(status_code=503, detail="Service is not ready.")

        try:
            return bundle.predict(
                building_id=payload.building_id,
                model_name=payload.model,
                supplied_features=payload.features,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            LOGGER.exception("Prediction failed.")
            raise HTTPException(
                status_code=500,
                detail="Prediction failed. Check server logs.",
            ) from exc

    return app

app = create_app()

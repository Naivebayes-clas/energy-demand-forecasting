"""Validation-only weather-feature ablation for the NPG 48-hour forecast.

Run from the project root:
    python scripts/validation_weather_ablation.py

Compares identical LightGBM models/splits using:
1. Weather + meter-history + calendar features
2. Meter-history + calendar features, with weather excluded

Both provisional energy timestamp interpretations use the same common origins.
This script evaluates validation rows only; it does not score the test split.
"""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "npg_processed"
EVALUATION_DIR = PROCESSED_DIR / "evaluation_48h_PROVISIONAL"
OUTPUT_DIR = EVALUATION_DIR / "validation_weather_ablation"

FEEDER_ID = "7642596-B"
SCENARIOS = ("start_labelled", "end_labelled")
EXPECTED_LEADS = list(range(1, 49))
EMBARGO = pd.Timedelta("48h")
SEED = 42

WEATHER_FEATURES = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "cloud_cover",
]

HISTORY_FEATURES = [
    "lag_1h_kwh",
    "lag_24h_kwh",
    "lag_168h_kwh",
    "rolling_mean_24h_kwh",
    "rolling_mean_168h_kwh",
]

CALENDAR_FEATURES = [
    "lead_hours",
    "valid_hour_sin",
    "valid_hour_cos",
    "valid_dow_sin",
    "valid_dow_cos",
    "valid_month_sin",
    "valid_month_cos",
]

FEATURE_SETS = {
    "with_weather": WEATHER_FEATURES + HISTORY_FEATURES + CALENDAR_FEATURES,
    "without_weather": HISTORY_FEATURES + CALENDAR_FEATURES,
}

# Keep model settings identical between feature sets and alignment scenarios.
MODEL_PARAMS = {
    "n_estimators": 500,
    "num_leaves": 31,
    "learning_rate": 0.04,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 2.0,
    "random_state": SEED,
    "n_jobs": -1,
    "verbosity": -1,
}


def load_scenario(scenario: str) -> pd.DataFrame:
    path = EVALUATION_DIR / (
        f"{FEEDER_ID}_samples_{scenario}_PROVISIONAL.parquet"
    )
    if not path.is_file():
        raise FileNotFoundError(
            f"Candidate sample file not found: {path}\n"
            "Run scripts/evaluate_npg_48h.py first."
        )

    frame = pd.read_parquet(path)
    required = {
        "forecast_origin_utc",
        "valid_time",
        "lead_hours",
        "target_kwh",
        *WEATHER_FEATURES,
        *HISTORY_FEATURES,
        *CALENDAR_FEATURES,
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"{path.name} is missing required columns: {sorted(missing)}"
        )

    frame["forecast_origin_utc"] = pd.to_datetime(
        frame["forecast_origin_utc"], utc=True, errors="coerce"
    )
    frame["valid_time"] = pd.to_datetime(
        frame["valid_time"], utc=True, errors="coerce"
    )
    frame["lead_hours"] = pd.to_numeric(
        frame["lead_hours"], errors="coerce"
    )
    frame["target_kwh"] = pd.to_numeric(
        frame["target_kwh"], errors="coerce"
    )

    if frame["forecast_origin_utc"].isna().any():
        raise ValueError(f"Invalid origin timestamps in {path.name}")
    if frame["valid_time"].isna().any():
        raise ValueError(f"Invalid valid-time timestamps in {path.name}")

    return frame.sort_values(
        ["forecast_origin_utc", "lead_hours"]
    ).reset_index(drop=True)


def common_origins(frames: dict[str, pd.DataFrame]) -> list[pd.Timestamp]:
    """Return origins present with exactly leads 1..48 in both scenarios."""
    origin_sets = []

    for scenario, frame in frames.items():
        valid = set()
        for origin, group in frame.groupby("forecast_origin_utc", sort=True):
            leads = sorted(
                pd.to_numeric(group["lead_hours"], errors="coerce")
                .dropna()
                .astype(int)
                .tolist()
            )
            if (
                len(group) == 48
                and leads == EXPECTED_LEADS
                and group["target_kwh"].notna().all()
            ):
                valid.add(origin)

        origin_sets.append(valid)
        print(f"{scenario}: {len(valid)} complete origins before intersection")

    shared = sorted(set.intersection(*origin_sets))
    if len(shared) < 20:
        raise ValueError(
            f"Only {len(shared)} common complete origins. "
            "Not enough for this chronological evaluation."
        )
    return shared


def assign_train_validation_origins(
    origins: list[pd.Timestamp],
) -> tuple[set, set, dict]:
    """Make chronological train/validation partitions with a 48-hour purge.

    The latest 15% is reserved and discarded by this validation-only script.
    It does not calculate test scores.
    """
    if len(origins) < 20:
        raise ValueError("Need at least 20 complete origins.")

    boundary_1 = origins[int(len(origins) * 0.70)]
    boundary_2 = origins[int(len(origins) * 0.85)]

    train_origins = {
        origin for origin in origins
        if origin < boundary_1 - EMBARGO
    }
    validation_origins = {
        origin for origin in origins
        if boundary_1 <= origin < boundary_2 - EMBARGO
    }

    if not train_origins or not validation_origins:
        raise ValueError(
            "Train or validation origins are empty after the 48-hour purge."
        )

    metadata = {
        "origin_count": len(origins),
        "train_origin_count": len(train_origins),
        "validation_origin_count": len(validation_origins),
        "reserved_late_origin_count": sum(
            origin >= boundary_2 for origin in origins
        ),
        "boundary_1_utc": boundary_1.isoformat(),
        "boundary_2_utc": boundary_2.isoformat(),
        "embargo_hours": 48,
        "late_period_scored": False,
    }
    return train_origins, validation_origins, metadata


def fit_predict(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    feature_columns: list[str],
) -> np.ndarray:
    """Fit the fixed LightGBM configuration and predict validation rows."""
    for name, frame in (("train", train), ("validation", validation)):
        values = frame[feature_columns].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(
                f"{name} features contain NaN or infinite values for "
                f"feature set {feature_columns!r}."
            )
        targets = frame["target_kwh"].to_numpy(dtype=float)
        if not np.isfinite(targets).all():
            raise ValueError(f"{name} targets contain invalid values.")

    model = lgb.LGBMRegressor(**MODEL_PARAMS)
    model.fit(
        train[feature_columns],
        train["target_kwh"].to_numpy(dtype=float),
    )

    # Return raw values so negative forecasts can be counted before clipping.
    return np.asarray(model.predict(validation[feature_columns]), dtype=float)


def calculate_metrics(y_true, raw_predictions) -> dict:
    """Score after clipping negative energy predictions to zero."""
    y = np.asarray(y_true, dtype=float)
    raw = np.asarray(raw_predictions, dtype=float)

    if len(y) != len(raw):
        raise ValueError("Target and prediction lengths differ.")
    if len(y) == 0:
        return {
            "n": 0,
            "MAE_kWh": None,
            "RMSE_kWh": None,
            "WAPE_percent": None,
            "negative_raw_predictions": 0,
        }
    if not np.isfinite(y).all() or not np.isfinite(raw).all():
        raise ValueError("Targets or predictions contain non-finite values.")

    negatives = int((raw < 0).sum())
    predictions = np.maximum(raw, 0.0)
    denominator = float(np.abs(y).sum())
    wape = (
        float(np.abs(y - predictions).sum() / denominator * 100)
        if denominator > 0 else None
    )

    return {
        "n": int(len(y)),
        "MAE_kWh": float(np.mean(np.abs(y - predictions))),
        "RMSE_kWh": float(np.sqrt(np.mean((y - predictions) ** 2))),
        "WAPE_percent": wape,
        "negative_raw_predictions": negatives,
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    frames = {
        scenario: load_scenario(scenario)
        for scenario in SCENARIOS
    }
    origins = common_origins(frames)
    train_origins, validation_origins, split_metadata = (
        assign_train_validation_origins(origins)
    )

    print(f"\nShared complete origins: {len(origins)}")
    print(f"Training origins: {len(train_origins)}")
    print(f"Validation origins: {len(validation_origins)}")
    print("Late period: reserved, not scored by this script")
    print("Weather features are assessed using validation only.")

    metric_rows = []
    prediction_frames = []

    for scenario in SCENARIOS:
        frame = frames[scenario]
        frame = frame[frame["forecast_origin_utc"].isin(
            train_origins | validation_origins
        )].copy()

        train = frame[
            frame["forecast_origin_utc"].isin(train_origins)
        ].copy()
        validation = frame[
            frame["forecast_origin_utc"].isin(validation_origins)
        ].copy()

        for feature_set_name, feature_columns in FEATURE_SETS.items():
            raw_predictions = fit_predict(
                train,
                validation,
                feature_columns,
            )

            scored = validation[[
                "forecast_origin_utc",
                "valid_time",
                "lead_hours",
                "target_kwh",
            ]].copy()
            scored["scenario"] = scenario
            scored["feature_set"] = feature_set_name
            scored["raw_prediction_kwh"] = raw_predictions
            scored["prediction_kwh"] = np.maximum(raw_predictions, 0.0)
            prediction_frames.append(scored)

            overall = calculate_metrics(
                scored["target_kwh"],
                scored["raw_prediction_kwh"],
            )
            metric_rows.append({
                "scenario": scenario,
                "feature_set": feature_set_name,
                "scope": "all_validation_leads",
                "lead_hours": None,
                **overall,
            })

            print(
                f"\n{scenario} — {feature_set_name} — validation overall"
            )
            print(
                f"  MAE={overall['MAE_kWh']:.4f} kWh, "
                f"RMSE={overall['RMSE_kWh']:.4f} kWh, "
                f"WAPE={overall['WAPE_percent']}, "
                f"negative raw predictions="
                f"{overall['negative_raw_predictions']}"
            )

            # Per-lead metrics, hours 1 through 48.
            for lead, lead_frame in scored.groupby(
                "lead_hours", sort=True
            ):
                metrics = calculate_metrics(
                    lead_frame["target_kwh"],
                    lead_frame["raw_prediction_kwh"],
                )
                metric_rows.append({
                    "scenario": scenario,
                    "feature_set": feature_set_name,
                    "scope": "single_lead",
                    "lead_hours": int(lead),
                    **metrics,
                })

            # Four 12-hour summaries make the lead curve easier to interpret.
            for band_start in (1, 13, 25, 37):
                band_end = band_start + 11
                band = scored[
                    scored["lead_hours"].between(band_start, band_end)
                ]
                metrics = calculate_metrics(
                    band["target_kwh"],
                    band["raw_prediction_kwh"],
                )
                metric_rows.append({
                    "scenario": scenario,
                    "feature_set": feature_set_name,
                    "scope": f"lead_{band_start:02d}_{band_end:02d}",
                    "lead_hours": None,
                    **metrics,
                })

    metrics_frame = pd.DataFrame(metric_rows)
    predictions_frame = pd.concat(prediction_frames, ignore_index=True)

    metrics_path = OUTPUT_DIR / (
        f"{FEEDER_ID}_validation_weather_ablation_PROVISIONAL.csv"
    )
    predictions_path = OUTPUT_DIR / (
        f"{FEEDER_ID}_validation_weather_ablation_predictions_PROVISIONAL.csv"
    )
    metadata_path = OUTPUT_DIR / (
        f"{FEEDER_ID}_validation_weather_ablation_metadata_PROVISIONAL.json"
    )

    metrics_frame.to_csv(metrics_path, index=False)
    predictions_frame.to_csv(predictions_path, index=False)

    metadata = {
        "feeder_id": FEEDER_ID,
        "evaluation": "validation-only weather-feature ablation",
        "forecast_horizon_hours": 48,
        "timestamp_scenarios": list(SCENARIOS),
        "feature_sets": {
            "with_weather": WEATHER_FEATURES + HISTORY_FEATURES + CALENDAR_FEATURES,
            "without_weather": HISTORY_FEATURES + CALENDAR_FEATURES,
        },
        "model": "LightGBMRegressor with identical parameters for both feature sets",
        "model_parameters": MODEL_PARAMS,
        "split": split_metadata,
        "test_scored": False,
        "weather_availability_delay_hours": 6,
        "weather_availability_delay_verified": False,
        "energy_timestamp_convention": "unverified; scenarios kept separate",
        "limitations": [
            "One feeder and a limited historical period.",
            "The source half-hour timestamp start/end convention is unresolved.",
            "The assumed six-hour weather availability delay is unverified.",
            "This comparison assesses validation performance only; do not tune on test.",
        ],
        "metrics_csv": str(metrics_path),
        "predictions_csv": str(predictions_path),
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    # Print direct with-vs-without-weather MAE differences on validation.
    overall = metrics_frame[
        metrics_frame["scope"] == "all_validation_leads"
    ]
    pivot = overall.pivot(
        index="scenario",
        columns="feature_set",
        values="MAE_kWh",
    )
    pivot["weather_minus_no_weather_MAE_kWh"] = (
        pivot["with_weather"] - pivot["without_weather"]
    )

    print("\nValidation MAE ablation (positive difference means weather was worse):")
    print(pivot.to_string())

    print(f"\nPer-lead and band metrics: {metrics_path}")
    print(f"Validation predictions: {predictions_path}")
    print(f"Run metadata: {metadata_path}")
    print(
        "\nThe test period was not scored or used for feature selection. "
        "These are limited historical validation results; energy timestamp "
        "alignment and weather publication delay remain unverified."
    )


if __name__ == "__main__":
    main()

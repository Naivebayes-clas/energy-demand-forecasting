"""Build and evaluate provisional 48-hour NPG feeder forecasts.

Run from the project root:
    python scripts/evaluate_npg_48h.py

For each daily forecast origin:
- use meter readings from hourly intervals completed by the origin;
- use archived ECMWF IFS weather for the next 48 valid hours;
- predict hourly feeder energy for lead hours 1 through 48;
- compare persistence, weekly seasonal persistence, and LightGBM.

The source timestamp convention is unverified. Results are calculated
separately for the start-labelled and end-labelled energy scenarios.
The 06:00 UTC weather availability time is also an explicit assumption.
"""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "npg_processed"
WEATHER_DIR = (
    ROOT / "data" / "weather_archive" / "npg_7642596-B_ecmwf_ifs"
)
OUTPUT_DIR = PROCESSED_DIR / "evaluation_48h_PROVISIONAL"

FEEDER_ID = "7642596-B"
SCENARIOS = ("start_labelled", "end_labelled")
EXPECTED_HOURS = 48
EMBARGO = pd.Timedelta(hours=48)
SEED = 42
ASSUMED_DELAY_HOURS = 6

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

FEATURES = WEATHER_FEATURES + HISTORY_FEATURES + CALENDAR_FEATURES


def load_weather() -> pd.DataFrame:
    """Load downloaded daily weather runs and validate each 48-hour window."""
    paths = sorted(WEATHER_DIR.glob("*_operational_48h.csv"))
    if not paths:
        raise FileNotFoundError(f"No weather CSV files found in {WEATHER_DIR}")

    required = {
        "forecast_origin_utc",
        "valid_time",
        "lead_hours_from_issue",
        *WEATHER_FEATURES,
    }
    parts = []

    for path in paths:
        frame = pd.read_csv(path)
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(
                f"{path.name} is missing columns: {sorted(missing)}"
            )

        frame["forecast_origin_utc"] = pd.to_datetime(
            frame["forecast_origin_utc"], utc=True, errors="coerce"
        )
        frame["valid_time"] = pd.to_datetime(
            frame["valid_time"], utc=True, errors="coerce"
        )

        if frame["forecast_origin_utc"].isna().any():
            raise ValueError(f"Invalid forecast origin in {path.name}")
        if frame["valid_time"].isna().any():
            raise ValueError(f"Invalid valid_time in {path.name}")
        if len(frame) != EXPECTED_HOURS:
            raise ValueError(
                f"{path.name} has {len(frame)} rows; expected {EXPECTED_HOURS}."
            )
        if frame[WEATHER_FEATURES].isna().any().any():
            raise ValueError(f"Missing weather values in {path.name}")

        origin = frame["forecast_origin_utc"].iloc[0]
        expected_times = pd.date_range(
            start=origin + pd.Timedelta(hours=1),
            periods=EXPECTED_HOURS,
            freq="h",
        )
        actual_times = pd.DatetimeIndex(frame["valid_time"])
        if not actual_times.equals(expected_times):
            raise ValueError(
                f"{path.name} does not contain the expected 48 consecutive "
                "valid times after its forecast origin."
            )

        frame["weather_source_file"] = path.name
        parts.append(frame)

    weather = pd.concat(parts, ignore_index=True)
    if weather.duplicated(["forecast_origin_utc", "valid_time"]).any():
        raise ValueError("Duplicate origin/valid-time pairs in weather files.")

    return weather.sort_values(
        ["forecast_origin_utc", "valid_time"]
    ).reset_index(drop=True)


def load_energy(scenario: str) -> pd.DataFrame:
    """Load one provisional hourly-energy interpretation."""
    path = PROCESSED_DIR / (
        f"{FEEDER_ID}_2024-01_to_2025-06_"
        f"{scenario}_PROVISIONAL.parquet"
    )
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing hourly scenario: {path}\n"
            "Run scripts/build_npg_hourly_scenarios.py first."
        )

    energy = pd.read_parquet(path)
    required = {
        "hour_utc",
        "hourly_kwh",
        "complete_two_reading_hour",
    }
    missing = required - set(energy.columns)
    if missing:
        raise ValueError(
            f"{path.name} is missing columns: {sorted(missing)}"
        )

    energy["hour_utc"] = pd.to_datetime(
        energy["hour_utc"], utc=True, errors="coerce"
    )
    energy["hourly_kwh"] = pd.to_numeric(
        energy["hourly_kwh"], errors="coerce"
    )
    energy = energy[
        energy["complete_two_reading_hour"].fillna(False)
        & energy["hourly_kwh"].notna()
    ].copy()

    if energy["hour_utc"].duplicated().any():
        raise ValueError(f"Duplicate hourly energy labels in {path.name}")

    return energy.sort_values("hour_utc").reset_index(drop=True)


def calendar_features(valid_time: pd.Timestamp, lead: int) -> dict:
    """Create calendar features from the target valid hour, in UTC."""
    hour = valid_time.hour
    dow = valid_time.dayofweek
    month = valid_time.month - 1

    return {
        "lead_hours": float(lead),
        "valid_hour_sin": float(np.sin(2 * np.pi * hour / 24)),
        "valid_hour_cos": float(np.cos(2 * np.pi * hour / 24)),
        "valid_dow_sin": float(np.sin(2 * np.pi * dow / 7)),
        "valid_dow_cos": float(np.cos(2 * np.pi * dow / 7)),
        "valid_month_sin": float(np.sin(2 * np.pi * month / 12)),
        "valid_month_cos": float(np.cos(2 * np.pi * month / 12)),
    }


def history_features(
    energy_by_hour: pd.Series,
    origin: pd.Timestamp,
) -> dict | None:
    """Build history features from completed hours only.

    The provisional hourly label denotes the start of the grouped hour under
    each scenario. Therefore a row at hour t is available by origin only if
    t + 1 hour <= origin. No meter target after the origin is read here.
    """
    completed = energy_by_hour[
        energy_by_hour.index + pd.Timedelta(hours=1) <= origin
    ].dropna()

    if completed.empty:
        return None

    last_hour = completed.index[-1]
    lag_1_time = last_hour
    lag_24_time = last_hour - pd.Timedelta(hours=23)
    lag_168_time = last_hour - pd.Timedelta(hours=167)

    # Require continuous hourly history for the lag/rolling features.
    history_24 = completed.loc[
        (completed.index > last_hour - pd.Timedelta(hours=24))
        & (completed.index <= last_hour)
    ]
    history_168 = completed.loc[
        (completed.index > last_hour - pd.Timedelta(hours=168))
        & (completed.index <= last_hour)
    ]

    if len(history_24) != 24 or len(history_168) != 168:
        return None

    # Exact lag timestamps relative to the last completed hour.
    lag_24_time = last_hour - pd.Timedelta(hours=24)
    lag_168_time = last_hour - pd.Timedelta(hours=168)

    needed = (lag_1_time, lag_24_time, lag_168_time)
    if any(timestamp not in completed.index for timestamp in needed):
        return None

    return {
        "lag_1h_kwh": float(completed.loc[lag_1_time]),
        "lag_24h_kwh": float(completed.loc[lag_24_time]),
        "lag_168h_kwh": float(completed.loc[lag_168_time]),
        "rolling_mean_24h_kwh": float(history_24.mean()),
        "rolling_mean_168h_kwh": float(history_168.mean()),
        "persistence_prediction_kwh": float(completed.loc[lag_1_time]),
    }


def make_scenario_samples(
    scenario: str,
    weather: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create long-format origin × lead samples and origin audit."""
    energy = load_energy(scenario)
    energy_by_hour = energy.set_index("hour_utc")["hourly_kwh"].sort_index()

    records = []
    audit_records = []

    for origin, weather_group in weather.groupby(
        "forecast_origin_utc", sort=True
    ):
        weather_group = weather_group.sort_values("valid_time").reset_index(
            drop=True
        )

        hist = history_features(energy_by_hour, origin)
        if hist is None:
            audit_records.append({
                "scenario": scenario,
                "forecast_origin_utc": origin,
                "status": "insufficient_or_discontinuous_history",
                "weather_rows": len(weather_group),
                "targets_found": 0,
                "expected_targets": EXPECTED_HOURS,
            })
            continue

        origin_records = []
        for row in weather_group.itertuples(index=False):
            valid_time = pd.Timestamp(row.valid_time)
            lead = int(
                (valid_time - origin).total_seconds() // 3600
            )

            if not 1 <= lead <= EXPECTED_HOURS:
                continue

            target = energy_by_hour.get(valid_time, np.nan)
            feature_row = {
                "scenario": scenario,
                "feeder_id": FEEDER_ID,
                "forecast_origin_utc": origin,
                "valid_time": valid_time,
                "lead_hours": float(lead),
                "target_kwh": (
                    float(target) if pd.notna(target) else np.nan
                ),
                "persistence_prediction_kwh": hist[
                    "persistence_prediction_kwh"
                ],
                "weekly_prediction_kwh": (
                    float(energy_by_hour.get(
                        valid_time - pd.Timedelta(hours=168), np.nan
                    ))
                ),
            }

            for name in WEATHER_FEATURES:
                feature_row[name] = float(getattr(row, name))

            feature_row.update({
                key: value
                for key, value in hist.items()
                if key != "persistence_prediction_kwh"
            })
            feature_row.update(calendar_features(valid_time, lead))
            origin_records.append(feature_row)

        targets_found = sum(
            pd.notna(row["target_kwh"]) for row in origin_records
        )
        continuous_leads = (
            len(origin_records) == EXPECTED_HOURS
            and [int(row["lead_hours"]) for row in origin_records]
            == list(range(1, EXPECTED_HOURS + 1))
        )
        complete = (
            continuous_leads
            and targets_found == EXPECTED_HOURS
            and all(
                pd.notna(row["weekly_prediction_kwh"])
                for row in origin_records
            )
        )

        audit_records.append({
            "scenario": scenario,
            "forecast_origin_utc": origin,
            "status": "complete" if complete else "incomplete_target_window",
            "weather_rows": len(weather_group),
            "targets_found": targets_found,
            "expected_targets": EXPECTED_HOURS,
        })

        if complete:
            records.extend(origin_records)

    return pd.DataFrame(records), pd.DataFrame(audit_records)


def split_origins(
    samples: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Chronologically split origins, purging 48 hours before boundaries."""
    origins = pd.DatetimeIndex(
        sorted(samples["forecast_origin_utc"].unique())
    )
    if len(origins) < 20:
        raise ValueError(
            f"Only {len(origins)} complete origins; too few for this split."
        )

    boundary_1 = origins[int(len(origins) * 0.70)]
    boundary_2 = origins[int(len(origins) * 0.85)]

    # Purge the final 48 hours of the preceding block so its 48-hour target
    # windows do not overlap targets in the next block.
    train_mask = samples["forecast_origin_utc"] < boundary_1 - EMBARGO
    validation_mask = (
        (samples["forecast_origin_utc"] >= boundary_1)
        & (samples["forecast_origin_utc"] < boundary_2 - EMBARGO)
    )
    test_mask = samples["forecast_origin_utc"] >= boundary_2

    samples = samples.copy()
    samples["split"] = "excluded_embargo"
    samples.loc[train_mask, "split"] = "train"
    samples.loc[validation_mask, "split"] = "validation"
    samples.loc[test_mask, "split"] = "test"

    split_info = {
        "boundary_1": boundary_1.isoformat(),
        "boundary_2": boundary_2.isoformat(),
        "embargo_hours": int(EMBARGO.total_seconds() // 3600),
        "counts_by_split_origins": {
            name: int(
                samples.loc[samples["split"] == name,
                             "forecast_origin_utc"].nunique()
            )
            for name in ("train", "validation", "test", "excluded_embargo")
        },
    }

    for name in ("train", "validation", "test"):
        if not (samples["split"] == name).any():
            raise ValueError(f"Chronological split {name!r} is empty.")

    return samples, split_info


def score(y_true, y_pred) -> dict:
    """Calculate non-negative MAE, RMSE, WAPE, and raw-negative count."""
    y_true = np.asarray(y_true, dtype=float)
    raw = np.asarray(y_pred, dtype=float)

    valid = np.isfinite(y_true) & np.isfinite(raw)
    y_true = y_true[valid]
    raw = raw[valid]

    if len(y_true) == 0:
        return {
            "n": 0,
            "MAE_kWh": None,
            "RMSE_kWh": None,
            "WAPE_percent": None,
            "negative_raw_predictions": 0,
        }

    negative_count = int((raw < 0).sum())
    pred = np.maximum(raw, 0.0)
    denominator = float(np.abs(y_true).sum())
    wape = (
        float(np.abs(y_true - pred).sum() / denominator * 100)
        if denominator > 0 else None
    )

    return {
        "n": int(len(y_true)),
        "MAE_kWh": float(np.mean(np.abs(y_true - pred))),
        "RMSE_kWh": float(np.sqrt(np.mean((y_true - pred) ** 2))),
        "WAPE_percent": wape,
        "negative_raw_predictions": negative_count,
    }


def evaluate_scenario(
    scenario: str,
    samples: pd.DataFrame,
    output_dir: Path,
) -> tuple[list[dict], dict]:
    """Fit one LightGBM model and evaluate it against two baselines."""
    samples, split_info = split_origins(samples)

    feature_names = WEATHER_FEATURES + HISTORY_FEATURES + CALENDAR_FEATURES
    model_settings = {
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

    train = samples[samples["split"] == "train"]
    validation = samples[samples["split"] == "validation"]
    test = samples[samples["split"] == "test"]

    model = lgb.LGBMRegressor(**model_settings)
    model.fit(
        train[feature_names],
        train["target_kwh"],
    )

    predictions = samples.copy()
    predictions["lightgbm_raw_prediction_kwh"] = model.predict(
        predictions[feature_names]
    )
    predictions["lightgbm_prediction_kwh"] = np.maximum(
        predictions["lightgbm_raw_prediction_kwh"], 0.0
    )

    metric_rows = []
    prediction_columns = {
        "persistence": "persistence_prediction_kwh",
        "weekly": "weekly_prediction_kwh",
        "lightgbm": "lightgbm_raw_prediction_kwh",
    }

    for split_name in ("validation", "test"):
        split_frame = predictions[predictions["split"] == split_name]

        print(f"\n{scenario} — {split_name}")
        for model_name, prediction_column in prediction_columns.items():
            metrics = score(
                split_frame["target_kwh"],
                split_frame[prediction_column],
            )
            metric_rows.append({
                "scenario": scenario,
                "split": split_name,
                "model": model_name,
                "scope": "all_leads",
                "lead_hours": None,
                **metrics,
            })
            print(
                f"  {model_name:12s} "
                f"MAE={metrics['MAE_kWh']:.4f} kWh, "
                f"RMSE={metrics['RMSE_kWh']:.4f} kWh, "
                f"WAPE={metrics['WAPE_percent']}, "
                f"negative raw predictions="
                f"{metrics['negative_raw_predictions']}"
            )

    # Keep lead-specific test scores so degradation with horizon is visible.
    test_frame = predictions[predictions["split"] == "test"]
    for lead, lead_frame in test_frame.groupby("lead_hours", sort=True):
        for model_name, prediction_column in prediction_columns.items():
            metrics = score(
                lead_frame["target_kwh"],
                lead_frame[prediction_column],
            )
            metric_rows.append({
                "scenario": scenario,
                "split": "test",
                "model": model_name,
                "scope": "single_lead",
                "lead_hours": int(lead),
                **metrics,
            })

    predictions_path = output_dir / (
        f"{FEEDER_ID}_predictions_{scenario}_PROVISIONAL.csv"
    )
    predictions.to_csv(predictions_path, index=False)

    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    importance_path = output_dir / (
        f"{FEEDER_ID}_feature_importance_{scenario}_PROVISIONAL.csv"
    )
    importance.to_csv(importance_path, index=False)

    print(f"\nPredictions saved: {predictions_path}")
    print(f"Feature importance saved: {importance_path}")

    return metric_rows, split_info


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    weather = load_weather()
    print(f"Loaded validated weather rows: {len(weather):,}")
    print(
        "Weather forecast origins:",
        weather["forecast_origin_utc"].nunique(),
    )

    scenario_samples = {}
    scenario_audits = {}

    # Build samples for both meter timestamp interpretations.
    for scenario in SCENARIOS:
        samples, audit = make_scenario_samples(scenario, weather)
        scenario_samples[scenario] = samples
        scenario_audits[scenario] = audit

        audit_path = OUTPUT_DIR / (
            f"{FEEDER_ID}_sample_coverage_{scenario}_PROVISIONAL.csv"
        )
        audit.to_csv(audit_path, index=False)

        sample_path = OUTPUT_DIR / (
            f"{FEEDER_ID}_samples_{scenario}_PROVISIONAL.parquet"
        )
        samples.to_parquet(sample_path, index=False)

        complete_origins = samples["forecast_origin_utc"].nunique()
        print(
            f"\n{scenario}: {complete_origins} complete origins, "
            f"{len(samples):,} origin-lead rows"
        )
        print(f"  Coverage audit: {audit_path}")
        print(f"  Samples: {sample_path}")

    # Compare the scenarios using identical forecast origins only.
    complete_origin_sets = {
        scenario: set(
            scenario_samples[scenario]["forecast_origin_utc"].unique()
        )
        for scenario in SCENARIOS
    }
    common_origins = set.intersection(*complete_origin_sets.values())

    if len(common_origins) < 20:
        raise ValueError(
            "Fewer than 20 common complete origins remain across scenarios; "
            "not enough for the configured chronological evaluation."
        )

    for scenario in SCENARIOS:
        scenario_samples[scenario] = scenario_samples[scenario][
            scenario_samples[scenario]["forecast_origin_utc"].isin(
                common_origins
            )
        ].copy()

    print(
        f"\nUsing the same {len(common_origins)} complete origins "
        "for both timestamp scenarios."
    )

    all_metrics = []
    split_metadata = {}

    for scenario in SCENARIOS:
        metrics, split_info = evaluate_scenario(
            scenario=scenario,
            samples=scenario_samples[scenario],
            output_dir=OUTPUT_DIR,
        )
        all_metrics.extend(metrics)
        split_metadata[scenario] = split_info

    metrics_frame = pd.DataFrame(all_metrics)
    metrics_path = OUTPUT_DIR / (
        f"{FEEDER_ID}_metrics_both_scenarios_PROVISIONAL.csv"
    )
    metrics_frame.to_csv(metrics_path, index=False)

    results = {
        "project": "Weather-Aware 48-Hour Electricity Feeder Forecasting",
        "feeder_id": FEEDER_ID,
        "task": "48-hour hourly feeder energy forecast",
        "weather_model_requested": "ecmwf_ifs",
        "weather_run_frequency": "daily 00 UTC",
        "weather_assumed_availability_delay_hours": ASSUMED_DELAY_HOURS,
        "weather_delay_is_verified": False,
        "energy_timestamp_convention": "unverified",
        "energy_alignment_scenarios": list(SCENARIOS),
        "common_complete_forecast_origins": len(common_origins),
        "target_unit": "kWh per hour",
        "models": [
            "persistence",
            "weekly seasonal persistence",
            "LightGBM",
        ],
        "validation_and_test_note": (
            "Chronological split with a 48-hour purge between blocks. "
            "Test results are historical diagnostics on this limited period, "
            "not proof of broad future performance."
        ),
        "data_limitations": [
            "The feeder interval timestamp start/end convention is unknown.",
            "The six-hour weather-run availability delay is an assumption.",
            "The data covers a limited historical period and one feeder.",
            "Both energy alignment scenarios must be reported separately.",
        ],
        "split_metadata": split_metadata,
        "metrics_csv": str(metrics_path),
    }

    results_path = OUTPUT_DIR / (
        f"{FEEDER_ID}_results_both_scenarios_PROVISIONAL.json"
    )
    with results_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, allow_nan=False)

    print(f"\nMetrics saved: {metrics_path}")
    print(f"Results metadata saved: {results_path}")
    print(
        "\nCaution: timestamp and weather-availability assumptions remain "
        "unverified. Treat these as provisional historical diagnostics, "
        "not definitive forecast-performance claims."
    )


if __name__ == "__main__":
    main()

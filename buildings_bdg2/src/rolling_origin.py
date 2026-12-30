"""Separate rolling-origin evaluations for recent and transition periods.

Run from the repository root:
    python src/rolling_origin.py --config configs/default.json

Tracks:
- recent: recent fixed-length validation windows before the old test period
- transition: calendar-month windows from September 2016 through January 2017

The task is one-step-ahead forecasting. Predictions within a validation window
may use earlier observed readings from that same window as lag features.
Missing target readings are not filled; coverage is reported per building.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models import EnergyForecaster
from src.preprocess import EnergyPreprocessor


def _as_timestamp(value, setting_name):
    """Parse a configuration value as a pandas Timestamp."""
    try:
        return pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid rolling_origin.{setting_name}: {value!r}"
        ) from exc


def _make_fold(
    development: pd.DataFrame,
    fold_name: str,
    validation_start: pd.Timestamp,
    validation_end_exclusive: pd.Timestamp,
    minimum_train_days: int,
) -> dict:
    """Make an expanding-window fold with training strictly before validation."""
    first_date = pd.Timestamp(development["date"].min())

    if validation_start - first_date < pd.Timedelta(
        days=int(minimum_train_days)
    ):
        raise ValueError(
            f"{fold_name}: insufficient training history before "
            f"{validation_start}. Required at least {minimum_train_days} days."
        )

    train = development[
        development["date"] < validation_start
    ].copy()

    validation = development[
        (development["date"] >= validation_start)
        & (development["date"] < validation_end_exclusive)
    ].copy()

    if train.empty:
        raise ValueError(f"{fold_name}: training data is empty.")
    if validation.empty:
        raise ValueError(
            f"{fold_name}: validation data is empty for "
            f"{validation_start} to {validation_end_exclusive}."
        )

    train = train.sort_values(
        ["date", "building_id"]
    ).reset_index(drop=True)
    validation = validation.sort_values(
        ["date", "building_id"]
    ).reset_index(drop=True)

    if train["date"].max() >= validation["date"].min():
        raise AssertionError(
            f"{fold_name}: training and validation dates overlap."
        )

    return {
        "fold_name": fold_name,
        "validation_start": validation_start,
        "validation_end_exclusive": validation_end_exclusive,
        "train": train,
        "validation": validation,
    }


def make_recent_folds(
    development: pd.DataFrame,
    folds_count: int,
    validation_days: int,
    minimum_train_days: int,
) -> list:
    """Create consecutive recent validation windows ending at development end."""
    folds_count = int(folds_count)
    validation_days = int(validation_days)
    minimum_train_days = int(minimum_train_days)

    if folds_count < 1:
        raise ValueError("recent_folds must be at least 1.")
    if validation_days < 1:
        raise ValueError("recent_validation_days must be at least 1.")

    final_exclusive = (
        pd.Timestamp(development["date"].max()) + pd.Timedelta(hours=1)
    )
    window = pd.Timedelta(days=validation_days)
    first_start = final_exclusive - window * folds_count

    folds = []
    for index in range(folds_count):
        start = first_start + window * index
        end = start + window

        folds.append(
            _make_fold(
                development=development,
                fold_name=f"recent_{index + 1:02d}",
                validation_start=start,
                validation_end_exclusive=end,
                minimum_train_days=minimum_train_days,
            )
        )

    return folds


def make_transition_folds(
    development: pd.DataFrame,
    transition_start: str,
    transition_end: str,
    minimum_train_days: int,
) -> list:
    """Create one expanding-window fold per calendar month.

    transition_end is exclusive. The defaults cover September 2016 through
    January 2017, with 2017-02-01 as the exclusive end.
    """
    start = _as_timestamp(transition_start, "transition_start")
    end = _as_timestamp(transition_end, "transition_end")

    if start >= end:
        raise ValueError("transition_start must precede transition_end.")
    if start != start.normalize() or end != end.normalize():
        raise ValueError(
            "transition_start and transition_end must be midnight boundaries."
        )
    if start.day != 1 or end.day != 1:
        raise ValueError(
            "transition_start and transition_end must be the first day "
            "of a calendar month."
        )

    boundaries = list(pd.date_range(start=start, end=end, freq="MS"))
    if not boundaries or boundaries[0] != start:
        raise ValueError("Could not construct transition month boundaries.")
    if boundaries[-1] != end:
        boundaries.append(end)

    folds = []
    for index in range(len(boundaries) - 1):
        month_start = pd.Timestamp(boundaries[index])
        month_end = pd.Timestamp(boundaries[index + 1])

        folds.append(
            _make_fold(
                development=development,
                fold_name=f"transition_{month_start:%Y_%m}",
                validation_start=month_start,
                validation_end_exclusive=month_end,
                minimum_train_days=minimum_train_days,
            )
        )

    return folds


def report_fold_coverage(
    fold: dict,
    expected_buildings: list,
    warning_threshold_percent: float,
) -> dict:
    """Report observed target rows versus expected hourly rows per building."""
    start = pd.Timestamp(fold["validation_start"])
    end = pd.Timestamp(fold["validation_end_exclusive"])
    expected_hours = int((end - start).total_seconds() // 3600)
    validation = fold["validation"]

    coverage = {}
    print("  Validation target coverage:")

    for building_id in expected_buildings:
        rows = validation[
            validation["building_id"].astype(str) == str(building_id)
        ]
        observed_rows = len(rows)
        coverage_percent = (
            100.0 * observed_rows / expected_hours
            if expected_hours > 0
            else None
        )
        zero_rate = (
            100.0 * (rows["electricity_kwh"] == 0).mean()
            if observed_rows > 0
            else None
        )

        coverage[str(building_id)] = {
            "expected_hourly_rows": expected_hours,
            "observed_target_rows": observed_rows,
            "coverage_percent": coverage_percent,
            "zero_target_rate_percent": zero_rate,
            "below_coverage_warning_threshold": (
                coverage_percent is None
                or coverage_percent < warning_threshold_percent
            ),
        }

        if observed_rows == 0:
            print(
                f"    {building_id}: 0/{expected_hours} rows, "
                "no usable target observations"
            )
        else:
            warning = (
                "  WARNING: low coverage"
                if coverage_percent < warning_threshold_percent
                else ""
            )
            print(
                f"    {building_id}: {observed_rows}/{expected_hours} hours "
                f"({coverage_percent:.1f}%), "
                f"zero targets={zero_rate:.1f}%{warning}"
            )

    return coverage


def evaluate_predictions(frame: pd.DataFrame, predictions: dict) -> dict:
    """Calculate aligned overall and per-building metrics."""
    frame = frame.reset_index(drop=True)
    result = {}

    for model_name, raw_predictions in predictions.items():
        raw_predictions = np.asarray(
            raw_predictions, dtype=float
        ).reshape(-1)

        if len(raw_predictions) != len(frame):
            raise ValueError(
                f"{model_name}: received {len(raw_predictions)} predictions "
                f"for {len(frame)} validation rows."
            )

        result[model_name] = {
            "overall": EnergyForecaster.metrics(
                frame["electricity_kwh"].to_numpy(dtype=float),
                raw_predictions,
            ),
            "by_building": {},
        }

        for building_id, group in frame.groupby("building_id", sort=True):
            positions = group.index.to_numpy()
            result[model_name]["by_building"][str(building_id)] = (
                EnergyForecaster.metrics(
                    group["electricity_kwh"].to_numpy(dtype=float),
                    raw_predictions[positions],
                )
            )

    return result


def evaluate_track(
    track_name: str,
    folds: list,
    feature_cols: list,
    config: dict,
    expected_buildings: list,
    coverage_warning_threshold_percent: float,
) -> tuple:
    """Fit and score models for one evaluation track."""
    fold_results = []
    detail_records = []

    print(f"\n{'=' * 72}")
    print(f"{track_name.upper()} ROLLING-ORIGIN EVALUATION")
    print("=" * 72)

    for fold in folds:
        fold_name = fold["fold_name"]
        train = fold["train"]
        validation = fold["validation"]

        print(
            f"\n{fold_name}: train through {train['date'].max()}, "
            f"validate {validation['date'].min()} through "
            f"{validation['date'].max()}"
        )

        coverage = report_fold_coverage(
            fold=fold,
            expected_buildings=expected_buildings,
            warning_threshold_percent=coverage_warning_threshold_percent,
        )

        # Baselines and models predict only rows with observed target labels.
        # Feature engineering leaves missing labels out rather than converting
        # them to zero.
        predictions = EnergyForecaster.baseline_predictions(validation)
        forecaster = EnergyForecaster(config).fit(train, feature_cols)
        predictions.update(forecaster.predict(validation))

        metrics = evaluate_predictions(validation, predictions)

        fold_results.append({
            "fold": fold_name,
            "train_start": str(train["date"].min()),
            "train_end": str(train["date"].max()),
            "validation_start": str(validation["date"].min()),
            "validation_end": str(validation["date"].max()),
            "coverage_by_building": coverage,
            "metrics": metrics,
        })

        for model_name, model_result in metrics.items():
            overall = model_result["overall"]
            print(
                f"  {model_name:16s} "
                f"MAE={overall['MAE']:.4f} "
                f"RMSE={overall['RMSE']:.4f} "
                f"WAPE={overall['WAPE_percent']} "
                f"negative_raw_preds="
                f"{overall['negative_raw_predictions']}"
            )

            for building_id, building_metrics in model_result[
                "by_building"
            ].items():
                detail_records.append({
                    "track": track_name,
                    "fold": fold_name,
                    "model": model_name,
                    "building_id": building_id,
                    **building_metrics,
                })

    return fold_results, detail_records


def make_summary(detail: pd.DataFrame) -> pd.DataFrame:
    """Summarize fold-level metrics without combining evaluation tracks."""
    summary = (
        detail.groupby(
            ["track", "model", "building_id"],
            as_index=False,
            sort=True,
        )
        .agg(
            folds=("fold", "nunique"),
            mean_MAE=("MAE", "mean"),
            std_MAE=("MAE", "std"),
            mean_RMSE=("RMSE", "mean"),
            std_RMSE=("RMSE", "std"),
            mean_zero_target_rate_percent=(
                "zero_target_rate_percent", "mean"
            ),
            total_negative_raw_predictions=(
                "negative_raw_predictions", "sum"
            ),
        )
    )

    return summary.replace([np.inf, -np.inf], np.nan)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "default.json"),
        help="Path to project JSON configuration.",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (Path.cwd() / config_path).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with config_path.open() as file:
        config = json.load(file)

    rolling = config.get("rolling_origin", {})
    recent_fold_count = int(rolling.get("recent_folds", 4))
    recent_validation_days = int(
        rolling.get("recent_validation_days", 28)
    )
    minimum_train_days = int(
        rolling.get("minimum_train_days", 180)
    )
    transition_start = rolling.get(
        "transition_start", "2016-09-01"
    )
    transition_end = rolling.get(
        "transition_end", "2017-02-01"
    )
    coverage_threshold = float(
        rolling.get("coverage_warning_threshold_percent", 95.0)
    )

    if not 0 <= coverage_threshold <= 100:
        raise ValueError(
            "coverage_warning_threshold_percent must be between 0 and 100."
        )

    data_dir = ROOT / config.get("data_dir", "data/raw")
    output_dir = ROOT / config.get("output_dir", "docs")
    output_dir.mkdir(parents=True, exist_ok=True)

    preprocessor = EnergyPreprocessor(config)
    df = preprocessor.load_and_clean(data_dir)
    df = preprocessor.engineer_features(df)

    # Remove duplicate feature names defensively. Some preprocessing revisions
    # may append the same engineered feature once per building.
    feature_cols = list(dict.fromkeys(preprocessor.get_feature_columns()))
    expected_buildings = [
        str(value) for value in config["target_buildings"]
    ]

    train, validation, diagnostic_test = preprocessor.split(df)
    development = pd.concat(
        [train, validation], ignore_index=True
    ).sort_values(
        ["date", "building_id"]
    ).reset_index(drop=True)

    print(
        "Rolling-origin evaluation uses development data through "
        f"{development['date'].max()}."
    )
    print(
        "Previously inspected test period starts "
        f"{diagnostic_test['date'].min()} and is excluded."
    )
    print(
        "Transition and recent tracks are reported separately. "
        "Low target coverage is shown per building and fold."
    )

    recent_folds = make_recent_folds(
        development=development,
        folds_count=recent_fold_count,
        validation_days=recent_validation_days,
        minimum_train_days=minimum_train_days,
    )

    transition_folds = make_transition_folds(
        development=development,
        transition_start=transition_start,
        transition_end=transition_end,
        minimum_train_days=minimum_train_days,
    )

    recent_results, recent_records = evaluate_track(
        track_name="recent",
        folds=recent_folds,
        feature_cols=feature_cols,
        config=config,
        expected_buildings=expected_buildings,
        coverage_warning_threshold_percent=coverage_threshold,
    )

    transition_results, transition_records = evaluate_track(
        track_name="transition",
        folds=transition_folds,
        feature_cols=feature_cols,
        config=config,
        expected_buildings=expected_buildings,
        coverage_warning_threshold_percent=coverage_threshold,
    )

    detail = pd.DataFrame(recent_records + transition_records)
    if detail.empty:
        raise RuntimeError("No rolling-origin evaluation results were produced.")

    summary = make_summary(detail)

    detail_path = output_dir / "rolling_origin_by_building.csv"
    summary_path = output_dir / "rolling_origin_summary.csv"
    results_path = output_dir / "rolling_origin_results.json"

    detail.to_csv(detail_path, index=False)
    summary.to_csv(summary_path, index=False)

    results = {
        "evaluation": "expanding_window_rolling_origin",
        "forecast_horizon": "one_step_ahead",
        "test_period_used_for_model_selection": False,
        "coverage_warning_threshold_percent": coverage_threshold,
        "tracks": {
            "recent": {
                "description": (
                    "Recent fixed-length validation windows ending before "
                    "the previously inspected test period."
                ),
                "folds": recent_results,
            },
            "transition": {
                "description": (
                    "Calendar-month folds covering the historical transition "
                    "period. Interpret separately from recent folds."
                ),
                "transition_start": transition_start,
                "transition_end_exclusive": transition_end,
                "folds": transition_results,
            },
        },
        "warning": (
            "The historical test period was previously inspected and is "
            "diagnostic, not an untouched final holdout. Missing target readings "
            "are excluded from scoring, and per-building coverage is reported. "
            "These results do not establish performance on future data or "
            "prediction of an unannounced regime change."
        ),
        "detail_csv": str(detail_path),
        "summary_csv": str(summary_path),
    }

    with results_path.open("w") as file:
        json.dump(results, file, indent=2, allow_nan=False)

    print(f"\nSaved fold details: {detail_path}")
    print(f"Saved summary:      {summary_path}")
    print(f"Saved results:      {results_path}")
    print("\nSummary by track, model, and building:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

"""Train, compare, refit, and evaluate the energy forecasting pipeline.

Run from the repository root:
    python src/train.py --config configs/default.json
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models import EnergyForecaster
from src.preprocess import EnergyPreprocessor


def score_split(frame, predictions):
    result = {}
    for model_name, pred in predictions.items():
        overall = EnergyForecaster.metrics(frame["electricity_kwh"], pred)
        by_building = {}
        for building_id, group in frame.groupby("building_id", sort=True):
            positions = group.index.to_numpy()
            # Prediction arrays are aligned to frame's row order.
            local_positions = frame.index.get_indexer(positions)
            local_pred = np.asarray(pred)[local_positions]
            by_building[str(building_id)] = EnergyForecaster.metrics(
                group["electricity_kwh"], local_pred
            )
        result[model_name] = {
            "overall": overall,
            "by_building": by_building,
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "default.json"),
        help="Path to JSON configuration.",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (Path.cwd() / config_path).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with config_path.open() as file:
        config = json.load(file)

    data_dir = ROOT / config.get("data_dir", "data/raw")
    model_dir = ROOT / config.get("model_dir", "models")
    output_dir = ROOT / config.get("output_dir", "docs")
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PREPROCESSING")
    print("=" * 70)
    preprocessor = EnergyPreprocessor(config)
    df = preprocessor.load_and_clean(data_dir)
    df = preprocessor.engineer_features(df)
    feature_cols = preprocessor.get_feature_columns()
    train, validation, test = preprocessor.split(df)

    for name, frame in (
        ("train", train),
        ("validation", validation),
        ("test", test),
    ):
        print(
            f"{name:10s}: {len(frame):,} rows, "
            f"{frame['building_id'].nunique()} buildings, "
            f"{frame['date'].min()} -> {frame['date'].max()}"
        )
        for building, group in frame.groupby("building_id"):
            print(
                f"  {building}: zero target rate="
                f"{(group['electricity_kwh'] == 0).mean():.1%}"
            )

    # Validation estimates model performance. The final model is refit on
    # train+validation only after validation predictions have been recorded.
    print("\n" + "=" * 70)
    print("VALIDATION")
    print("=" * 70)
    validation_predictions = EnergyForecaster.baseline_predictions(validation)
    validation_forecaster = EnergyForecaster(config).fit(train, feature_cols)
    validation_predictions.update(validation_forecaster.predict(validation))

    validation_metrics = score_split(validation, validation_predictions)
    for name, values in validation_metrics.items():
        metrics = values["overall"]
        print(
            f"{name:16s} MAE={metrics['MAE']:.4f} "
            f"RMSE={metrics['RMSE']:.4f} "
            f"WAPE={metrics['WAPE_percent']} "
            f"zeros={metrics['zero_target_rate_percent']:.1f}%"
        )

    # Fit final models on train + validation, preserving test as future holdout.
    final_train = pd.concat([train, validation], ignore_index=True)
    final_forecaster = EnergyForecaster(config).fit(final_train, feature_cols)

    print("\n" + "=" * 70)
    print("FINAL TEST")
    print("=" * 70)
    test_predictions = EnergyForecaster.baseline_predictions(test)
    test_predictions.update(final_forecaster.predict(test))
    test_metrics = score_split(test, test_predictions)

    for name, values in test_metrics.items():
        metrics = values["overall"]
        print(
            f"{name:16s} MAE={metrics['MAE']:.4f} "
            f"RMSE={metrics['RMSE']:.4f} "
            f"WAPE={metrics['WAPE_percent']} "
            f"zeros={metrics['zero_target_rate_percent']:.1f}%"
        )
        for building, per_building in values["by_building"].items():
            print(
                f"  {building}: MAE={per_building['MAE']:.4f}, "
                f"RMSE={per_building['RMSE']:.4f}, "
                f"zero rate={per_building['zero_target_rate_percent']:.1f}%, "
                f"negative raw preds={per_building['negative_raw_predictions']}"
            )

    # Save row-aligned predictions. Metrics are computed after clipping negatives
    # to zero; negative raw predictions are counted in the metrics.
    prediction_frame = test[
        ["date", "building_id", "electricity_kwh"]
    ].copy()
    prediction_frame = prediction_frame.rename(
        columns={"electricity_kwh": "actual"}
    )
    for name, values in test_predictions.items():
        prediction_frame[name] = np.maximum(np.asarray(values), 0.0)
    prediction_frame.to_csv(output_dir / "test_predictions.csv", index=False)

    results = {
        "task": "one_step_ahead_forecast",
        "target": "electricity_kwh",
        "test_set_note": (
            "Use per-building metrics. Mouse has a major zero-demand regime "
            "change in the source data."
        ),
        "validation": validation_metrics,
        "test": test_metrics,
        "feature_columns": feature_cols,
        "split_dates": {
            "train_start": str(train["date"].min()),
            "train_end": str(train["date"].max()),
            "validation_start": str(validation["date"].min()),
            "validation_end": str(validation["date"].max()),
            "test_start": str(test["date"].min()),
            "test_end": str(test["date"].max()),
        },
    }
    with (output_dir / "results.json").open("w") as file:
        json.dump(results, file, indent=2, allow_nan=False)

    for name, model in final_forecaster.models.items():
        joblib.dump(model, model_dir / f"{name}_final.pkl")

    with (model_dir / "model_metadata.json").open("w") as file:
        json.dump(
            {
                "feature_columns": feature_cols,
                "matrix_columns": final_forecaster.matrix_columns,
                "building_ids": sorted(df["building_id"].astype(str).unique()),
                "task": "one_step_ahead_forecast",
            },
            file,
            indent=2,
        )

    print(f"\nMetrics: {output_dir / 'results.json'}")
    print(f"Predictions: {output_dir / 'test_predictions.csv'}")
    print(f"Models: {model_dir}")


if __name__ == "__main__":
    main()

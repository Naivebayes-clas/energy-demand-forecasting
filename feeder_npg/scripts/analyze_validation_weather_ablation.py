"""Analyze validation-only weather ablation by forecast lead.

Uses saved validation predictions only. Positive improvement means adding
weather reduced MAE compared with the same model without weather.

Uncertainty intervals resample whole forecast origins so the 48 hourly
predictions from one origin are kept together.
"""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = (
    ROOT / "data" / "npg_processed" /
    "evaluation_48h_PROVISIONAL" / "validation_weather_ablation"
)
PREDICTIONS_PATH = (
    EVAL_DIR /
    "7642596-B_validation_weather_ablation_predictions_PROVISIONAL.csv"
)
OUTPUT_DIR = EVAL_DIR
SEED = 42
BOOTSTRAP_REPLICATES = 3000


def load_predictions() -> pd.DataFrame:
    if not PREDICTIONS_PATH.is_file():
        raise FileNotFoundError(
            f"Validation prediction file not found: {PREDICTIONS_PATH}\n"
            "Run scripts/validation_weather_ablation.py first."
        )

    df = pd.read_csv(
        PREDICTIONS_PATH,
        parse_dates=["forecast_origin_utc", "valid_time"],
    )

    required = {
        "forecast_origin_utc",
        "valid_time",
        "lead_hours",
        "target_kwh",
        "scenario",
        "feature_set",
        "prediction_kwh",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Prediction file lacks columns: {sorted(missing)}")

    if "test" in df.columns and df["test"].astype(str).str.lower().eq("true").any():
        raise ValueError("This script must only analyze validation predictions.")

    expected_sets = {"with_weather", "without_weather"}
    present_sets = set(df["feature_set"].dropna().unique())
    if present_sets != expected_sets:
        raise ValueError(
            f"Expected feature sets {expected_sets}, found {present_sets}."
        )

    df["forecast_origin_utc"] = pd.to_datetime(
        df["forecast_origin_utc"], utc=True
    )
    df["valid_time"] = pd.to_datetime(df["valid_time"], utc=True)
    df["lead_hours"] = pd.to_numeric(df["lead_hours"], errors="raise").astype(int)
    df["target_kwh"] = pd.to_numeric(df["target_kwh"], errors="raise")
    df["prediction_kwh"] = pd.to_numeric(
        df["prediction_kwh"], errors="raise"
    )

    if not df["lead_hours"].between(1, 48).all():
        raise ValueError("Found lead hours outside 1–48.")
    if not np.isfinite(df[["target_kwh", "prediction_kwh"]]).all().all():
        raise ValueError("Found non-finite target or prediction values.")

    return df


def paired_origin_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    """Return one row per origin/lead with paired absolute errors."""
    keys = [
        "scenario",
        "forecast_origin_utc",
        "valid_time",
        "lead_hours",
        "target_kwh",
        "feature_set",
    ]
    if frame.duplicated(keys).any():
        raise ValueError("Duplicate predictions found for a scenario/origin/lead.")

    wide = frame.pivot(
        index=[
            "scenario",
            "forecast_origin_utc",
            "valid_time",
            "lead_hours",
            "target_kwh",
        ],
        columns="feature_set",
        values="prediction_kwh",
    ).reset_index()

    if wide[["with_weather", "without_weather"]].isna().any().any():
        raise ValueError(
            "Could not pair predictions. One feature set is missing an origin/lead."
        )

    wide["abs_error_with_weather"] = (
        wide["target_kwh"] - wide["with_weather"]
    ).abs()
    wide["abs_error_without_weather"] = (
        wide["target_kwh"] - wide["without_weather"]
    ).abs()

    # Positive means weather reduced absolute error.
    wide["weather_MAE_improvement_kWh"] = (
        wide["abs_error_without_weather"]
        - wide["abs_error_with_weather"]
    )
    return wide


def bootstrap_mean_ci(values, rng):
    """Percentile 95% interval; values must be independent sampling units."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan, np.nan, np.nan

    draws = rng.choice(
        values,
        size=(BOOTSTRAP_REPLICATES, len(values)),
        replace=True,
    ).mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(values.mean()), float(low), float(high)


def summarize_group(frame, rng, label: str, lead=None):
    """Summarize MAE and paired weather improvement for a group."""
    y = frame["target_kwh"].to_numpy(dtype=float)
    pred_weather = frame["with_weather"].to_numpy(dtype=float)
    pred_no_weather = frame["without_weather"].to_numpy(dtype=float)

    mae_weather = float(np.mean(np.abs(y - pred_weather)))
    mae_no_weather = float(np.mean(np.abs(y - pred_no_weather)))

    # Aggregate each origin's improvement first. This preserves the 48-hour
    # forecast window as the bootstrap unit for overall/band summaries.
    by_origin = (
        frame.groupby("forecast_origin_utc")["weather_MAE_improvement_kWh"]
        .mean()
    )
    mean_gain, ci_low, ci_high = bootstrap_mean_ci(
        by_origin.to_numpy(), rng
    )

    per_row_gain = frame["weather_MAE_improvement_kWh"].to_numpy()
    weather_win_rate = float(np.mean(per_row_gain > 0))

    return {
        "scenario": label,
        "lead_hours": lead,
        "origins": int(frame["forecast_origin_utc"].nunique()),
        "rows": int(len(frame)),
        "MAE_with_weather_kWh": mae_weather,
        "MAE_without_weather_kWh": mae_no_weather,
        "weather_MAE_improvement_kWh": mean_gain,
        "improvement_CI95_low_kWh": ci_low,
        "improvement_CI95_high_kWh": ci_high,
        "lead_rows_weather_win_rate": weather_win_rate,
    }


def main():
    predictions = load_predictions()
    paired = paired_origin_matrix(predictions)
    rng = np.random.default_rng(SEED)

    summaries = []

    for scenario, scenario_frame in paired.groupby("scenario", sort=True):
        # Whole validation period.
        summaries.append(
            summarize_group(scenario_frame, rng, scenario, lead="all")
        )

        # 12-hour lead bands.
        for start, end in ((1, 12), (13, 24), (25, 36), (37, 48)):
            band = scenario_frame[
                scenario_frame["lead_hours"].between(start, end)
            ]
            summaries.append(
                summarize_group(
                    band, rng, scenario, lead=f"{start}-{end}"
                )
            )

        # Each individual lead.
        for lead, lead_frame in scenario_frame.groupby(
            "lead_hours", sort=True
        ):
            summaries.append(
                summarize_group(
                    lead_frame, rng, scenario, lead=int(lead)
                )
            )

    summary = pd.DataFrame(summaries)

    # Save paired per-origin/per-lead errors for transparent follow-up analysis.
    paired_path = OUTPUT_DIR / (
        "7642596-B_validation_weather_paired_errors_PROVISIONAL.csv"
    )
    summary_path = OUTPUT_DIR / (
        "7642596-B_validation_weather_by_lead_PROVISIONAL.csv"
    )

    paired.to_csv(paired_path, index=False)
    summary.to_csv(summary_path, index=False)

    print("Validation-only weather ablation")
    print("Positive weather_MAE_improvement means weather helped.")
    print(
        "Confidence intervals bootstrap whole origins; they describe "
        "validation-origin variability, not a guarantee of future performance."
    )

    overall = summary[summary["lead_hours"] == "all"]
    print("\nOverall validation:")
    print(overall[[
        "scenario",
        "origins",
        "MAE_with_weather_kWh",
        "MAE_without_weather_kWh",
        "weather_MAE_improvement_kWh",
        "improvement_CI95_low_kWh",
        "improvement_CI95_high_kWh",
        "lead_rows_weather_win_rate",
    ]].to_string(index=False))

    bands = summary[
        summary["lead_hours"].isin(["1-12", "13-24", "25-36", "37-48"])
    ]
    print("\nValidation by 12-hour lead band:")
    print(bands[[
        "scenario",
        "lead_hours",
        "MAE_with_weather_kWh",
        "MAE_without_weather_kWh",
        "weather_MAE_improvement_kWh",
        "improvement_CI95_low_kWh",
        "improvement_CI95_high_kWh",
    ]].to_string(index=False))

    print(f"\nSaved lead and band analysis: {summary_path}")
    print(f"Saved paired errors:          {paired_path}")


if __name__ == "__main__":
    main()

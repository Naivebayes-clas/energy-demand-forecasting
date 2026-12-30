"""Join archived weather runs to provisional NPG hourly targets.

Run from the project root:
    python scripts/build_npg_backtest_samples.py

Creates one long-form file per energy timestamp-alignment scenario, plus an
origin coverage report. Does not train models or calculate accuracy.
"""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "npg_processed"
WEATHER_DIR = (
    ROOT / "data" / "weather_archive" / "npg_7642596-B_ecmwf_ifs"
)
FEEDER_ID = "7642596-B"
EXPECTED_HOURS_PER_ORIGIN = 48

SCENARIOS = (
    "start_labelled",
    "end_labelled",
)

WEATHER_COLUMNS = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "cloud_cover",
]


def load_weather() -> pd.DataFrame:
    """Load and validate downloaded weather-run CSVs."""
    paths = sorted(WEATHER_DIR.glob("*_operational_48h.csv"))
    if not paths:
        raise FileNotFoundError(
            f"No weather run CSVs found in {WEATHER_DIR}"
        )

    parts = []
    required = {
        "forecast_origin_utc",
        "valid_time",
        "lead_hours_from_issue",
        *WEATHER_COLUMNS,
    }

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
            raise ValueError(
                f"{path.name} contains invalid forecast origins."
            )
        if frame["valid_time"].isna().any():
            raise ValueError(
                f"{path.name} contains invalid valid_time values."
            )

        if len(frame) != EXPECTED_HOURS_PER_ORIGIN:
            raise ValueError(
                f"{path.name} has {len(frame)} rows; "
                f"expected {EXPECTED_HOURS_PER_ORIGIN}."
            )

        if frame.duplicated(
            ["forecast_origin_utc", "valid_time"]
        ).any():
            raise ValueError(
                f"{path.name} contains duplicate origin/valid-time pairs."
            )

        if frame[WEATHER_COLUMNS].isna().any().any():
            raise ValueError(
                f"{path.name} contains missing weather values."
            )

        frame["weather_file"] = path.name
        parts.append(frame)

    weather = pd.concat(parts, ignore_index=True)

    if weather.duplicated(
        ["forecast_origin_utc", "valid_time"]
    ).any():
        raise ValueError(
            "Duplicate forecast-origin/valid-time pairs across weather files."
        )

    weather = weather.sort_values(
        ["forecast_origin_utc", "valid_time"]
    ).reset_index(drop=True)
    return weather


def load_energy(scenario: str) -> pd.DataFrame:
    """Load complete provisional hourly target rows for one scenario."""
    path = PROCESSED_DIR / (
        f"{FEEDER_ID}_2024-01_to_2025-06_"
        f"{scenario}_PROVISIONAL.parquet"
    )
    if not path.is_file():
        raise FileNotFoundError(
            f"Hourly scenario not found: {path}. "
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
        raise ValueError(
            f"{path.name} has duplicate hourly target timestamps."
        )

    return energy[["hour_utc", "hourly_kwh"]].sort_values(
        "hour_utc"
    ).reset_index(drop=True)


def assemble_scenario(
    scenario: str,
    weather: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Join one energy alignment to weather and audit each forecast origin."""
    energy = load_energy(scenario)

    joined = weather.merge(
        energy,
        left_on="valid_time",
        right_on="hour_utc",
        how="left",
        validate="many_to_one",
    )

    joined["energy_target_present"] = joined["hourly_kwh"].notna()

    # Require exactly the 48 expected hourly targets, in order, and with no
    # missing energy labels for an origin.
    origin_records = []
    for origin, group in joined.groupby(
        "forecast_origin_utc", sort=True
    ):
        group = group.sort_values("valid_time")
        times = pd.DatetimeIndex(group["valid_time"])

        expected_times = pd.date_range(
            start=origin + pd.Timedelta(hours=1),
            periods=EXPECTED_HOURS_PER_ORIGIN,
            freq="h",
        )

        target_count = int(group["energy_target_present"].sum())
        complete = (
            len(group) == EXPECTED_HOURS_PER_ORIGIN
            and target_count == EXPECTED_HOURS_PER_ORIGIN
            and times.equals(expected_times)
        )

        origin_records.append({
            "scenario": scenario,
            "forecast_origin_utc": origin,
            "weather_rows": len(group),
            "energy_targets_present": target_count,
            "expected_targets": EXPECTED_HOURS_PER_ORIGIN,
            "complete_48h_target_window": complete,
            "first_valid_time": times.min() if len(times) else pd.NaT,
            "last_valid_time": times.max() if len(times) else pd.NaT,
        })

    coverage = pd.DataFrame(origin_records)

    # Save only complete windows to the modeling-candidate file. Incomplete
    # origins remain visible in the separate coverage report.
    complete_origins = set(
        coverage.loc[
            coverage["complete_48h_target_window"],
            "forecast_origin_utc",
        ]
    )
    samples = joined[
        joined["forecast_origin_utc"].isin(complete_origins)
    ].copy()

    samples.insert(0, "alignment_scenario", scenario)
    if "feeder_id" in samples.columns:
        samples["feeder_id"] = FEEDER_ID
    else:
        samples.insert(1, "feeder_id", FEEDER_ID)
    samples = samples.sort_values(
        ["forecast_origin_utc", "valid_time"]
    ).reset_index(drop=True)

    return samples, coverage


def main():
    weather = load_weather()

    print(f"Validated weather rows: {len(weather):,}")
    print(
        "Weather origins:",
        weather["forecast_origin_utc"].nunique(),
    )
    print(
        "Forecast valid-time range:",
        weather["valid_time"].min(),
        "to",
        weather["valid_time"].max(),
    )

    all_coverage = []

    for scenario in SCENARIOS:
        samples, coverage = assemble_scenario(scenario, weather)
        all_coverage.append(coverage)

        sample_path = PROCESSED_DIR / (
            f"{FEEDER_ID}_backtest_samples_{scenario}_PROVISIONAL.parquet"
        )
        coverage_path = PROCESSED_DIR / (
            f"{FEEDER_ID}_origin_coverage_{scenario}_PROVISIONAL.csv"
        )

        samples.to_parquet(sample_path, index=False)
        coverage.to_csv(coverage_path, index=False)

        complete_count = int(
            coverage["complete_48h_target_window"].sum()
        )
        total_origins = len(coverage)

        print(f"\nScenario: {scenario}")
        print(f"  Origins: {total_origins}")
        print(f"  Complete 48-hour origins: {complete_count}")
        print(f"  Incomplete origins: {total_origins - complete_count}")
        print(f"  Sample rows saved: {len(samples):,}")
        print(f"  Samples: {sample_path}")
        print(f"  Coverage: {coverage_path}")

    combined_coverage = pd.concat(all_coverage, ignore_index=True)
    combined_coverage_path = PROCESSED_DIR / (
        f"{FEEDER_ID}_origin_coverage_both_scenarios_PROVISIONAL.csv"
    )
    combined_coverage.to_csv(combined_coverage_path, index=False)

    # Compare availability of complete origins between interpretations.
    complete_sets = {}
    for scenario in SCENARIOS:
        subset = combined_coverage[
            (combined_coverage["scenario"] == scenario)
            & combined_coverage["complete_48h_target_window"]
        ]
        complete_sets[scenario] = set(subset["forecast_origin_utc"])

    common_origins = (
        complete_sets[SCENARIOS[0]] & complete_sets[SCENARIOS[1]]
    )

    print("\nCommon complete forecast origins across both scenarios:")
    print(f"  {len(common_origins)}")
    print(f"\nCombined coverage report: {combined_coverage_path}")
    print(
        "\nThese are candidate backtest rows only. Do not interpret them as "
        "model performance. Both energy timestamp scenarios remain provisional."
    )


if __name__ == "__main__":
    main()

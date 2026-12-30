"""Build hourly NPG feeder targets under both possible timestamp conventions.

Run from the project root:
    python scripts/build_npg_hourly_scenarios.py

Outputs are provisional because the source documentation does not confirm
whether data_collection_log_timestamp labels each interval's start or end.
Do not use them for definitive performance claims.
"""

import json
from calendar import monthrange
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "data" / "npg_sample"
OUTPUT_DIR = ROOT / "data" / "npg_processed"

FEEDER_ID = "7642596-B"
MONTHS = [
    (2024, 1), (2024, 2), (2024, 3), (2024, 4), (2024, 5), (2024, 6),
    (2024, 7), (2024, 8), (2024, 9), (2024, 10), (2024, 11), (2024, 12),
    (2025, 1), (2025, 2), (2025, 3), (2025, 4), (2025, 5), (2025, 6),
]
MONTH_NAMES = [
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
]
FILE_PREFIX = (
    "energy_systems_catapult."
    "npg_aggregated_smart_meter_usage.npg_"
)
REQUIRED_COLUMNS = [
    "dataset_id",
    "lv_feeder_id",
    "secondary_substation_latitude",
    "secondary_substation_longitude",
    "aggregated_device_count_active",
    "total_consumption_active_import",
    "data_collection_log_timestamp",
]


def monthly_file(year: int, month: int) -> Path:
    filename = f"{FILE_PREFIX}{MONTH_NAMES[month - 1]}{year}.parquet"
    return INPUT_DIR / filename


def expected_month_index(year: int, month: int) -> pd.DatetimeIndex:
    count = monthrange(year, month)[1] * 48
    start = pd.Timestamp(year=year, month=month, day=1, tz="UTC")
    return pd.date_range(start=start, periods=count, freq="30min")


def load_and_validate_half_hours() -> tuple[pd.DataFrame, list[str]]:
    """Load the requested months and verify feeder rows and half-hour grids."""
    parts = []
    source_files = []

    for year, month in MONTHS:
        path = monthly_file(year, month)
        if not path.is_file():
            raise FileNotFoundError(f"Required monthly table is missing: {path}")

        frame = pd.read_parquet(path)
        missing_columns = set(REQUIRED_COLUMNS) - set(frame.columns)
        if missing_columns:
            raise ValueError(
                f"{path.name} lacks required columns: {sorted(missing_columns)}"
            )

        frame["lv_feeder_id"] = frame["lv_feeder_id"].astype("string")
        frame = frame[frame["lv_feeder_id"] == FEEDER_ID].copy()
        if frame.empty:
            raise ValueError(f"Feeder {FEEDER_ID} is absent from {path.name}")

        frame["timestamp_utc"] = pd.to_datetime(
            frame["data_collection_log_timestamp"],
            utc=True,
            errors="coerce",
        )
        frame["consumption_wh"] = pd.to_numeric(
            frame["total_consumption_active_import"],
            errors="coerce",
        )
        frame["active_devices"] = pd.to_numeric(
            frame["aggregated_device_count_active"],
            errors="coerce",
        )

        if frame["timestamp_utc"].isna().any():
            raise ValueError(f"Invalid timestamps in {path.name}")

        if frame["timestamp_utc"].duplicated().any():
            raise ValueError(f"Duplicate feeder timestamps in {path.name}")

        expected = expected_month_index(year, month)
        observed = pd.DatetimeIndex(frame["timestamp_utc"]).sort_values()
        missing = expected.difference(observed)
        unexpected = observed.difference(expected)

        if len(missing) or len(unexpected) or len(frame) != len(expected):
            raise ValueError(
                f"Half-hour grid check failed for {year}-{month:02d}: "
                f"rows={len(frame)}, expected={len(expected)}, "
                f"missing timestamps={len(missing)}, "
                f"unexpected timestamps={len(unexpected)}"
            )

        if frame["consumption_wh"].isna().any():
            missing_values = int(frame["consumption_wh"].isna().sum())
            raise ValueError(
                f"{path.name} has {missing_values} missing consumption values. "
                "Resolve/report these rather than silently filling them."
            )

        frame["source_file"] = path.name
        parts.append(frame[[
            "dataset_id",
            "lv_feeder_id",
            "timestamp_utc",
            "consumption_wh",
            "active_devices",
            "secondary_substation_latitude",
            "secondary_substation_longitude",
            "source_file",
        ]])
        source_files.append(path.name)

    data = (
        pd.concat(parts, ignore_index=True)
        .sort_values("timestamp_utc")
        .reset_index(drop=True)
    )

    if data["timestamp_utc"].duplicated().any():
        raise ValueError("Duplicate timestamps found across monthly tables.")

    return data, source_files


def build_hourly(
    half_hours: pd.DataFrame,
    convention: str,
) -> pd.DataFrame:
    """Aggregate half-hour Wh readings into provisional hourly kWh."""
    frame = half_hours.copy()

    if convention == "start_labelled":
        # Each label is treated as the start of its half-hour interval.
        frame["represented_interval_start_utc"] = frame["timestamp_utc"]

    elif convention == "end_labelled":
        # Each label is treated as the end of its half-hour interval.
        # Shift each reading to its represented interval start before binning.
        frame["represented_interval_start_utc"] = (
            frame["timestamp_utc"] - pd.Timedelta(minutes=30)
        )

    else:
        raise ValueError(f"Unknown timestamp convention: {convention}")

    frame["hour_utc"] = (
        frame["represented_interval_start_utc"].dt.floor("h")
    )

    grouped = frame.groupby("hour_utc", sort=True).agg(
        halfhour_rows=("timestamp_utc", "size"),
        valid_consumption_readings=("consumption_wh", "count"),
        hourly_wh=("consumption_wh", lambda values: values.sum(min_count=2)),
        minimum_active_devices=("active_devices", "min"),
        maximum_active_devices=("active_devices", "max"),
    )

    # Build an explicit continuous hourly grid over this input span. In the
    # end-labelled case, this includes the partial hour just before January.
    grid_start = pd.Timestamp(grouped.index.min())
    grid_end = pd.Timestamp(grouped.index.max())
    hourly_index = pd.date_range(grid_start, grid_end, freq="h", tz="UTC")

    hourly = grouped.reindex(hourly_index)
    hourly.index.name = "hour_utc"
    hourly = hourly.reset_index()

    hourly["halfhour_rows"] = hourly["halfhour_rows"].fillna(0).astype(int)
    hourly["valid_consumption_readings"] = (
        hourly["valid_consumption_readings"].fillna(0).astype(int)
    )

    hourly["complete_two_reading_hour"] = (
        hourly["halfhour_rows"].eq(2)
        & hourly["valid_consumption_readings"].eq(2)
    )
    hourly.loc[~hourly["complete_two_reading_hour"], "hourly_wh"] = pd.NA
    hourly["hourly_kwh"] = (
        pd.to_numeric(hourly["hourly_wh"], errors="coerce") / 1000.0
    )

    return hourly


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    half_hours, source_files = load_and_validate_half_hours()

    print(f"Feeder: {FEEDER_ID}")
    print(f"Source tables: {len(source_files)}")
    print(f"Half-hour readings: {len(half_hours):,}")
    print(
        "Source timestamp range:",
        half_hours["timestamp_utc"].min(),
        "to",
        half_hours["timestamp_utc"].max(),
    )

    for convention in ("start_labelled", "end_labelled"):
        hourly = build_hourly(half_hours, convention)

        stem = (
            f"{FEEDER_ID}_2024-01_to_2025-06_"
            f"{convention}_PROVISIONAL"
        )
        parquet_path = OUTPUT_DIR / f"{stem}.parquet"
        csv_path = OUTPUT_DIR / f"{stem}.csv"
        metadata_path = OUTPUT_DIR / f"{stem}_metadata.json"

        hourly.to_parquet(parquet_path, index=False)
        hourly.to_csv(csv_path, index=False)

        metadata = {
            "feeder_id": FEEDER_ID,
            "source_files": source_files,
            "source_field": "total_consumption_active_import",
            "source_unit": "Wh per half-hour interval",
            "output_unit": "kWh per grouped hour",
            "timezone": "UTC",
            "timestamp_convention_scenario": convention,
            "timestamp_convention_verified": False,
            "aggregation": (
                "Sum the two half-hour Wh readings assigned to an hour, "
                "then divide by 1000."
            ),
            "missing_data_policy": (
                "No imputation. Hourly value is null unless exactly two "
                "valid half-hour readings are present."
            ),
            "data_span": "January 2024 through June 2025",
            "excluded_source_months": [
                "December 2023: timestamps present but target values missing",
                "July 2025: timestamps present but target values missing",
            ],
            "weather_backtest_window": "March 2024 through June 2025",
            "use_limit": (
                "Provisional alignment scenario for pipeline development and "
                "sensitivity analysis. Timestamp boundary convention has not "
                "been verified; do not present definitive performance claims."
            ),
        }
        metadata_path.write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )

        complete_count = int(hourly["complete_two_reading_hour"].sum())
        incomplete_count = len(hourly) - complete_count

        print(f"\n{convention}")
        print(f"  Hourly bins: {len(hourly):,}")
        print(f"  Complete two-reading hours: {complete_count:,}")
        print(f"  Incomplete boundary/data bins: {incomplete_count:,}")
        print(
            f"  Range: {hourly['hour_utc'].min()} "
            f"to {hourly['hour_utc'].max()}"
        )
        print(f"  Parquet: {parquet_path}")
        print(f"  CSV:     {csv_path}")
        print(f"  Metadata:{metadata_path}")

    print(
        "\nBoth timestamp interpretations were saved separately. "
        "Compare later model results on common complete hours and disclose "
        "whether the alignment assumption changes conclusions."
    )


if __name__ == "__main__":
    main()

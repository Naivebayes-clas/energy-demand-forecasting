"""Audit monthly coverage for one NPG low-voltage feeder.

Run from the repository root:
    python scripts/audit_npg_feeder_months.py

The script checks monthly Parquet tables in data/npg_sample/ and writes:
    data/npg_processed/7642596-B_monthly_coverage_audit.csv
"""

import calendar
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "npg_sample"
OUTPUT_DIR = ROOT / "data" / "npg_processed"

FEEDER_ID = "7642596-B"
MONTHS = [
    (2023, 11), (2023, 12),
    (2024, 1), (2024, 2), (2024, 3), (2024, 4),
    (2024, 5), (2024, 6), (2024, 7), (2024, 8),
    (2024, 9), (2024, 10), (2024, 11), (2024, 12),
    (2025, 1), (2025, 2), (2025, 3), (2025, 4),
    (2025, 5), (2025, 6), (2025, 7),
]

MONTH_NAMES = [
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
]

FILE_PREFIX = (
    "energy_systems_catapult."
    "npg_aggregated_smart_meter_usage.npg_"
)

COLUMNS = [
    "dataset_id",
    "lv_feeder_id",
    "secondary_substation_latitude",
    "secondary_substation_longitude",
    "aggregated_device_count_active",
    "total_consumption_active_import",
    "data_collection_log_timestamp",
]


def expected_filename(year: int, month: int) -> str:
    """Return the expected monthly Parquet filename."""
    return f"{FILE_PREFIX}{MONTH_NAMES[month - 1]}{year}.parquet"


def empty_month_result(year: int, month: int, path: Path) -> dict:
    """Create a consistent audit row for absent or unusable monthly data."""
    expected_rows = calendar.monthrange(year, month)[1] * 48

    return {
        "month": f"{year}-{month:02d}",
        "file": path.name,
        "file_present": path.is_file(),
        "feeder_present": False,
        "expected_halfhour_rows": expected_rows,
        "feeder_rows": 0,
        "unique_timestamps": 0,
        "missing_timestamps": expected_rows,
        "duplicate_rows": 0,
        "invalid_timestamps": 0,
        "missing_consumption_rows": None,
        "valid_consumption_rows": 0,
        "valid_consumption_timestamps": 0,
        "timestamp_coverage_percent": 0.0,
        "target_coverage_percent": 0.0,
        "minimum_active_devices": None,
        "latitude": None,
        "longitude": None,
        "first_timestamp_utc": None,
        "last_timestamp_utc": None,
        "status": "missing_file" if not path.is_file() else "feeder_absent",
    }


def audit_month(year: int, month: int) -> dict:
    """Audit one monthly table for feeder presence and data completeness."""
    path = DATA_DIR / expected_filename(year, month)
    result = empty_month_result(year, month, path)

    if not path.is_file():
        return result

    frame = pd.read_parquet(path)

    missing_columns = set(COLUMNS) - set(frame.columns)
    if missing_columns:
        raise ValueError(
            f"{path.name} is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    frame["lv_feeder_id"] = frame["lv_feeder_id"].astype("string")
    frame = frame[frame["lv_feeder_id"] == FEEDER_ID].copy()

    if frame.empty:
        return result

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

    expected_rows = calendar.monthrange(year, month)[1] * 48
    month_start = pd.Timestamp(
        datetime(year, month, 1, tzinfo=timezone.utc)
    )
    expected_index = pd.date_range(
        start=month_start,
        periods=expected_rows,
        freq="30min",
    )
    month_end_exclusive = pd.Timestamp(
        datetime(year + (month == 12), (month % 12) + 1, 1, tzinfo=timezone.utc)
    )

    invalid_timestamp_rows = int(frame["timestamp_utc"].isna().sum())
    valid_timestamp_rows = frame.dropna(subset=["timestamp_utc"]).copy()

    # Restrict coverage calculations to timestamps within the expected month.
    in_month = valid_timestamp_rows[
        (valid_timestamp_rows["timestamp_utc"] >= month_start)
        & (valid_timestamp_rows["timestamp_utc"] < month_end_exclusive)
    ].copy()

    duplicate_rows = int(in_month["timestamp_utc"].duplicated(keep=False).sum())
    unique_timestamps = pd.DatetimeIndex(
        in_month["timestamp_utc"].drop_duplicates()
    ).sort_values()
    missing_index = expected_index.difference(unique_timestamps)

    # Count distinct expected timestamps having at least one valid consumption
    # value. This avoids coverage being inflated by duplicate rows.
    valid_consumption = in_month.dropna(subset=["consumption_wh"])
    valid_consumption_timestamps = int(
        valid_consumption["timestamp_utc"].nunique()
    )

    timestamp_coverage = (
        100.0 * len(unique_timestamps) / expected_rows
        if expected_rows else 0.0
    )
    target_coverage = (
        100.0 * valid_consumption_timestamps / expected_rows
        if expected_rows else 0.0
    )

    devices = in_month["active_devices"].dropna()
    latitudes = pd.to_numeric(
        in_month["secondary_substation_latitude"], errors="coerce"
    ).dropna()
    longitudes = pd.to_numeric(
        in_month["secondary_substation_longitude"], errors="coerce"
    ).dropna()

    if invalid_timestamp_rows:
        status = "invalid_timestamps"
    elif duplicate_rows:
        status = "duplicate_timestamps"
    elif valid_consumption_timestamps == 0:
        status = "no_consumption_values"
    elif (
        len(unique_timestamps) == expected_rows
        and valid_consumption_timestamps == expected_rows
        and int(in_month["consumption_wh"].isna().sum()) == 0
    ):
        status = "complete"
    else:
        status = "partial_consumption_or_timestamp_gaps"

    result.update({
        "feeder_present": True,
        "feeder_rows": len(frame),
        "unique_timestamps": len(unique_timestamps),
        "missing_timestamps": len(missing_index),
        "duplicate_rows": duplicate_rows,
        "invalid_timestamps": invalid_timestamp_rows,
        "missing_consumption_rows": int(in_month["consumption_wh"].isna().sum()),
        "valid_consumption_rows": int(
            in_month["consumption_wh"].notna().sum()
        ),
        "valid_consumption_timestamps": valid_consumption_timestamps,
        "timestamp_coverage_percent": timestamp_coverage,
        "target_coverage_percent": target_coverage,
        "minimum_active_devices": (
            float(devices.min()) if not devices.empty else None
        ),
        "latitude": (
            float(latitudes.iloc[0]) if not latitudes.empty else None
        ),
        "longitude": (
            float(longitudes.iloc[0]) if not longitudes.empty else None
        ),
        "first_timestamp_utc": (
            in_month["timestamp_utc"].min().isoformat()
            if not in_month.empty else None
        ),
        "last_timestamp_utc": (
            in_month["timestamp_utc"].max().isoformat()
            if not in_month.empty else None
        ),
        "status": status,
    })

    return result


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report = pd.DataFrame([
        audit_month(year, month)
        for year, month in MONTHS
    ])

    output_path = (
        OUTPUT_DIR / f"{FEEDER_ID}_monthly_coverage_audit.csv"
    )
    report.to_csv(output_path, index=False)

    print(f"Feeder: {FEEDER_ID}")
    print(
        "Monthly tables found: "
        f"{int(report['file_present'].sum())}/{len(MONTHS)}"
    )
    print("\nMonthly coverage:")
    print(report[[
        "month",
        "file_present",
        "feeder_present",
        "feeder_rows",
        "expected_halfhour_rows",
        "unique_timestamps",
        "missing_timestamps",
        "duplicate_rows",
        "invalid_timestamps",
        "valid_consumption_rows",
        "missing_consumption_rows",
        "timestamp_coverage_percent",
        "target_coverage_percent",
        "minimum_active_devices",
        "status",
    ]].to_string(index=False))

    complete = report[report["status"] == "complete"]
    print(f"\nComplete months for this feeder: {len(complete)}/{len(MONTHS)}")
    if not complete.empty:
        print(
            "First complete month:",
            complete["month"].iloc[0],
        )
        print(
            "Last complete month:",
            complete["month"].iloc[-1],
        )

    print(f"\nSaved audit: {output_path}")
    print(
        "\nCoverage is calculated separately for timestamps and valid target "
        "readings. This audit does not determine whether source timestamps "
        "label interval starts or ends."
    )


if __name__ == "__main__":
    main()

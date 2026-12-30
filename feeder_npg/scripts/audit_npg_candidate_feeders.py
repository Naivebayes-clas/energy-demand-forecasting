"""Rank NPG feeders by meter-data coverage in the weather-overlap period.

Run from the project root:
    python scripts/audit_npg_candidate_feeders.py

Writes monthly coverage and feeder summary CSVs under data/npg_processed/.
"""

import calendar
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "npg_sample"
OUTPUT_DIR = ROOT / "data" / "npg_processed"

FILE_PREFIX = (
    "energy_systems_catapult."
    "npg_aggregated_smart_meter_usage.npg_"
)
MONTHS = [
    (2024, 3), (2024, 4), (2024, 5), (2024, 6), (2024, 7),
    (2024, 8), (2024, 9), (2024, 10), (2024, 11), (2024, 12),
    (2025, 1), (2025, 2), (2025, 3), (2025, 4), (2025, 5), (2025, 6),
]
MONTH_NAMES = [
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
]
COLUMNS = [
    "lv_feeder_id",
    "secondary_substation_latitude",
    "secondary_substation_longitude",
    "aggregated_device_count_active",
    "total_consumption_active_import",
    "data_collection_log_timestamp",
]


def monthly_path(year, month):
    return DATA_DIR / (
        f"{FILE_PREFIX}{MONTH_NAMES[month - 1]}{year}.parquet"
    )


def audit_one_month(year, month):
    path = monthly_path(year, month)
    if not path.is_file():
        raise FileNotFoundError(f"Missing required monthly table: {path}")

    frame = pd.read_parquet(path, columns=COLUMNS)
    frame["lv_feeder_id"] = frame["lv_feeder_id"].astype("string")
    frame["timestamp_utc"] = pd.to_datetime(
        frame["data_collection_log_timestamp"],
        utc=True,
        errors="coerce",
    )
    frame["usage_wh"] = pd.to_numeric(
        frame["total_consumption_active_import"], errors="coerce"
    )
    frame["active_devices"] = pd.to_numeric(
        frame["aggregated_device_count_active"], errors="coerce"
    )
    frame["lat"] = pd.to_numeric(
        frame["secondary_substation_latitude"], errors="coerce"
    )
    frame["lon"] = pd.to_numeric(
        frame["secondary_substation_longitude"], errors="coerce"
    )

    expected_count = calendar.monthrange(year, month)[1] * 48
    month_start = pd.Timestamp(
        f"{year}-{month:02d}-01 00:00:00", tz="UTC"
    )
    expected = pd.date_range(
        start=month_start,
        periods=expected_count,
        freq="30min",
    )

    records = []
    for feeder, group in frame.groupby("lv_feeder_id", sort=False):
        group = group.dropna(subset=["timestamp_utc"]).copy()
        group = group[
            (group["timestamp_utc"] >= month_start)
            & (group["timestamp_utc"] < month_start + pd.DateOffset(months=1))
        ]

        times = pd.DatetimeIndex(group["timestamp_utc"].unique()).sort_values()
        missing = expected.difference(times)
        valid_target_times = group.loc[
            group["usage_wh"].notna(), "timestamp_utc"
        ].nunique()

        duplicate_rows = int(group["timestamp_utc"].duplicated().sum())
        devices = group["active_devices"].dropna()
        latitudes = group["lat"].dropna().round(6).unique()
        longitudes = group["lon"].dropna().round(6).unique()

        timestamp_coverage = 100 * len(times) / expected_count
        target_coverage = 100 * valid_target_times / expected_count

        records.append({
            "month": f"{year}-{month:02d}",
            "feeder_id": str(feeder),
            "expected_halfhour_rows": expected_count,
            "rows": len(group),
            "unique_timestamps": len(times),
            "missing_timestamps": len(missing),
            "duplicate_rows": duplicate_rows,
            "valid_target_timestamps": valid_target_times,
            "missing_target_rows": int(group["usage_wh"].isna().sum()),
            "timestamp_coverage_percent": timestamp_coverage,
            "target_coverage_percent": target_coverage,
            "minimum_active_devices": (
                float(devices.min()) if not devices.empty else None
            ),
            "latitude": float(latitudes[0]) if len(latitudes) == 1 else None,
            "longitude": float(longitudes[0]) if len(longitudes) == 1 else None,
            "coordinate_count": min(len(latitudes), len(longitudes)),
            "complete_target_month": (
                len(times) == expected_count
                and valid_target_times == expected_count
                and duplicate_rows == 0
            ),
        })

    return records


def longest_consecutive_run(months, complete_months):
    best = current = 0
    for month in months:
        if month in complete_months:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    monthly_records = []
    for year, month in MONTHS:
        monthly_records.extend(audit_one_month(year, month))

    monthly = pd.DataFrame(monthly_records)
    monthly_path = OUTPUT_DIR / "npg_candidate_feeder_monthly_coverage.csv"
    monthly.to_csv(monthly_path, index=False)

    month_labels = [f"{year}-{month:02d}" for year, month in MONTHS]
    summary_records = []

    for feeder_id, group in monthly.groupby("feeder_id", sort=True):
        complete_months = set(
            group.loc[group["complete_target_month"], "month"]
        )
        complete_count = len(complete_months)
        longest_run = longest_consecutive_run(month_labels, complete_months)

        valid_coords = group.dropna(subset=["latitude", "longitude"])
        stable_location = (
            valid_coords[["latitude", "longitude"]]
            .drop_duplicates()
            .shape[0] == 1
        )

        active_counts = group["minimum_active_devices"].dropna()
        summary_records.append({
            "feeder_id": feeder_id,
            "complete_months_of_16": complete_count,
            "longest_consecutive_complete_months": longest_run,
            "stable_coordinates": stable_location,
            "latitude": (
                float(valid_coords["latitude"].iloc[0])
                if stable_location and not valid_coords.empty else None
            ),
            "longitude": (
                float(valid_coords["longitude"].iloc[0])
                if stable_location and not valid_coords.empty else None
            ),
            "lowest_monthly_min_active_devices": (
                float(active_counts.min()) if not active_counts.empty else None
            ),
        })

    summary = pd.DataFrame(summary_records).sort_values(
        [
            "longest_consecutive_complete_months",
            "complete_months_of_16",
            "lowest_monthly_min_active_devices",
        ],
        ascending=[False, False, False],
    )

    summary_path = OUTPUT_DIR / "npg_candidate_feeder_summary.csv"
    summary.to_csv(summary_path, index=False)

    print(f"Feeders assessed: {len(summary):,}")
    print(f"Monthly audit: {monthly_path}")
    print(f"Feeder summary: {summary_path}")
    print("\nTop 20 feeder candidates:")
    print(summary.head(20).to_string(index=False))


if __name__ == "__main__":
    main()

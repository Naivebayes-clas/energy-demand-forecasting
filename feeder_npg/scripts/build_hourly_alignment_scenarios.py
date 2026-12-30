"""Build hourly feeder targets under both possible timestamp conventions.

The source docs say each timestamp represents a half-hour period but do not
specify start-labelled versus end-labelled timestamps. This script creates
both interpretations so we can perform a sensitivity analysis.

Do not present results as definitive until the convention is verified.
"""

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "data" / "npg_sample"
OUTPUT_DIR = ROOT / "data" / "npg_processed"

FEEDER_ID = "7642596-B"
FILE_PATTERN = (
    "energy_systems_catapult."
    "npg_aggregated_smart_meter_usage.npg_*.parquet"
)

COLUMNS = [
    "dataset_id",
    "lv_feeder_id",
    "secondary_substation_id",
    "secondary_substation_latitude",
    "secondary_substation_longitude",
    "aggregated_device_count_active",
    "total_consumption_active_import",
    "data_collection_log_timestamp",
]


def load_feeder_half_hours() -> pd.DataFrame:
    files = sorted(INPUT_DIR.glob(FILE_PATTERN))
    if not files:
        raise FileNotFoundError(f"No NPG monthly Parquet files in {INPUT_DIR}")

    parts = []
    for path in files:
        frame = pd.read_parquet(path, columns=COLUMNS)
        frame["lv_feeder_id"] = frame["lv_feeder_id"].astype("string")
        frame = frame[frame["lv_feeder_id"] == FEEDER_ID].copy()

        if frame.empty:
            continue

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
        frame["source_file"] = path.name
        parts.append(frame)

    if not parts:
        raise ValueError(f"Feeder {FEEDER_ID} not found in monthly tables.")

    data = (
        pd.concat(parts, ignore_index=True)
        .sort_values("timestamp_utc")
        .reset_index(drop=True)
    )

    if data["timestamp_utc"].isna().any():
        raise ValueError("Invalid source timestamps found.")
    if data["timestamp_utc"].duplicated().any():
        raise ValueError("Duplicate feeder timestamps across input files.")

    # Confirm that the sample is on the expected 30-minute UTC grid.
    minute = data["timestamp_utc"].dt.minute
    if not minute.isin([0, 30]).all():
        raise ValueError("Found timestamps outside the :00/:30 half-hour grid.")

    return data


def build_hourly(data: pd.DataFrame, convention: str) -> pd.DataFrame:
    """Group two interval-energy readings into each hour.

    start_labelled:
        Source timestamp is the start of its half-hour interval.
    end_labelled:
        Source timestamp is the end of its half-hour interval. Shift its
        represented interval start back by 30 minutes before hourly grouping.
    """
    frame = data.copy()

    if convention == "start_labelled":
        frame["hour_utc"] = frame["timestamp_utc"].dt.floor("h")
    elif convention == "end_labelled":
        # An exact-hour end timestamp belongs to the interval before it.
        # The tiny subtraction also assigns :30 readings to their containing hour.
        frame["hour_utc"] = (
            frame["timestamp_utc"] - pd.Timedelta(nanoseconds=1)
        ).dt.floor("h")
    else:
        raise ValueError(f"Unknown convention: {convention}")


    hourly = frame.groupby("hour_utc", sort=True).agg(
        halfhour_rows=("timestamp_utc", "size"),
        valid_consumption_readings=("consumption_wh", "count"),
        hourly_wh=("consumption_wh", lambda values: values.sum(min_count=2)),
        minimum_active_devices=("active_devices", "min"),
        maximum_active_devices=("active_devices", "max"),
    )

    hourly["complete_two_reading_hour"] = (
        hourly["halfhour_rows"].eq(2)
        & hourly["valid_consumption_readings"].eq(2)
    )
    hourly.loc[~hourly["complete_two_reading_hour"], "hourly_wh"] = pd.NA
    hourly["hourly_kwh"] = (
        pd.to_numeric(hourly["hourly_wh"], errors="coerce") / 1000.0
    )
    hourly = hourly.reset_index()

    return hourly


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    half_hours = load_feeder_half_hours()

    print(f"Feeder: {FEEDER_ID}")
    print(f"Source half-hour rows: {len(half_hours):,}")
    print(
        "Source timestamp range:",
        half_hours["timestamp_utc"].min(),
        "to",
        half_hours["timestamp_utc"].max(),
    )

    for convention in ("start_labelled", "end_labelled"):
        hourly = build_hourly(half_hours, convention)

        stem = f"{FEEDER_ID}_2024-07_to_2024-09_{convention}_PROVISIONAL"
        parquet_path = OUTPUT_DIR / f"{stem}.parquet"
        csv_path = OUTPUT_DIR / f"{stem}.csv"
        metadata_path = OUTPUT_DIR / f"{stem}_metadata.json"

        hourly.to_parquet(parquet_path, index=False)
        hourly.to_csv(csv_path, index=False)

        metadata = {
            "feeder_id": FEEDER_ID,
            "source_unit": "Wh per half-hour interval",
            "output_unit": "kWh per grouped hour",
            "timezone": "UTC",
            "timestamp_convention_scenario": convention,
            "timestamp_convention_verified": False,
            "scenario_definition": (
                "Timestamp marks interval start."
                if convention == "start_labelled"
                else "Timestamp marks interval end; shift back 30 minutes "
                     "to locate the represented interval."
            ),
            "aggregation": (
                "Sum two half-hour Wh readings, then divide by 1000."
            ),
            "missing_data_policy": (
                "Do not impute. Hourly energy is null unless both half-hour "
                "readings are present and numeric."
            ),
            "use_limit": (
                "Sensitivity analysis and pipeline development only. "
                "Do not report definitive model performance until the source "
                "timestamp convention is known."
            ),
        }
        metadata_path.write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )

        complete_count = int(hourly["complete_two_reading_hour"].sum())
        print(f"\n{convention}")
        print(f"  Hourly rows: {len(hourly):,}")
        print(f"  Complete two-reading hours: {complete_count:,}")
        print(
            "  Range:",
            hourly["hour_utc"].min(),
            "to",
            hourly["hour_utc"].max(),
        )
        print(f"  Saved: {parquet_path}")
        print(f"  Saved: {csv_path}")
        print(f"  Saved: {metadata_path}")

    print(
        "\nBoth outputs are provisional scenarios. Compare models on the "
        "timestamps common to both scenarios; report whether conclusions "
        "change under the one-hour alignment shift."
    )


if __name__ == "__main__":
    main()

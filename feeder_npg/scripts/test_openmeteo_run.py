"""Test one archived Open-Meteo ECMWF IFS run for the NPG pilot feeder.

Run from the project root:
    python scripts/test_openmeteo_run.py

This is a sample availability test, not a historical backtest.

Operational assumption:
- The 00:00 UTC weather run is treated as available at 06:00 UTC.
- The forecast window is the following 48 hours: valid times 07:00 UTC
  through 06:00 UTC two days later.
"""

from pathlib import Path

import pandas as pd
import requests


LATITUDE = 54.991201
LONGITUDE = -1.420294

ISSUE_TIME = pd.Timestamp("2024-08-01T00:00:00Z")
ASSUMED_AVAILABLE_HOURS_AFTER_ISSUE = 6
FORECAST_HOURS = 48

WEATHER_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "cloud_cover",
]

API_URL = "https://single-runs-api.open-meteo.com/v1/forecast"
OUTPUT_DIR = Path("data/weather_archive/openmeteo_sample")
OUTPUT_PATH = OUTPUT_DIR / "7642596-B_ecmwf_ifs_20240801T00_operational_48h.csv"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    assumed_available_time = ISSUE_TIME + pd.Timedelta(
        hours=ASSUMED_AVAILABLE_HOURS_AFTER_ISSUE
    )
    last_valid_time = assumed_available_time + pd.Timedelta(
        hours=FORECAST_HOURS
    )

    # Request from lead 0 through lead 54 inclusive. The API's hourly response
    # includes the run's lead-0 time, so 55 requested hours are needed here.
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "run": ISSUE_TIME.strftime("%Y-%m-%dT%H:%M"),
        "models": "ecmwf_ifs",
        "hourly": ",".join(WEATHER_VARIABLES),
        "forecast_hours": 55,
        "timezone": "UTC",
    }

    response = requests.get(API_URL, params=params, timeout=90)
    response.raise_for_status()
    payload = response.json()

    if "hourly" not in payload or "time" not in payload["hourly"]:
        raise RuntimeError(
            "Unexpected API response: no hourly time data. "
            f"Response keys: {list(payload)}"
        )

    hourly_data = payload["hourly"]
    returned_variables = [
        variable for variable in WEATHER_VARIABLES
        if variable in hourly_data
    ]
    missing_variables = sorted(set(WEATHER_VARIABLES) - set(returned_variables))
    if missing_variables:
        raise RuntimeError(
            f"API response is missing requested variables: {missing_variables}"
        )

    frame = pd.DataFrame({
        "valid_time": pd.to_datetime(hourly_data["time"], utc=True)
    })

    for variable in WEATHER_VARIABLES:
        values = hourly_data[variable]
        if len(values) != len(frame):
            raise RuntimeError(
                f"{variable}: got {len(values)} values for {len(frame)} times."
            )
        frame[variable] = values

    frame["issue_time"] = ISSUE_TIME
    frame["assumed_available_time"] = assumed_available_time
    frame["forecast_origin"] = assumed_available_time
    frame["lead_hours_from_issue"] = (
        (frame["valid_time"] - ISSUE_TIME).dt.total_seconds() / 3600
    )

    # Include valid hours strictly after assumed availability and through
    # 48 hours after it. This should correspond to run leads +7 through +54.
    frame = frame[
        (frame["valid_time"] > assumed_available_time)
        & (frame["valid_time"] <= last_valid_time)
    ].copy()

    frame = frame.sort_values("valid_time").reset_index(drop=True)

    if len(frame) != FORECAST_HOURS:
        raise RuntimeError(
            f"Expected {FORECAST_HOURS} forecast rows, got {len(frame)}. "
            "Inspect the response times and API availability."
        )

    expected_times = pd.date_range(
        start=assumed_available_time + pd.Timedelta(hours=1),
        periods=FORECAST_HOURS,
        freq="h",
    )
    actual_times = pd.DatetimeIndex(frame["valid_time"])

    if not actual_times.equals(expected_times):
        raise RuntimeError(
            "Returned valid times are not the expected uninterrupted hourly "
            "sequence. Inspect the saved API response before proceeding."
        )

    if frame[WEATHER_VARIABLES].isna().any().any():
        missing_counts = frame[WEATHER_VARIABLES].isna().sum()
        raise RuntimeError(
            "Weather response contains missing values:\n"
            f"{missing_counts[missing_counts > 0].to_string()}"
        )

    output_columns = [
        "issue_time",
        "assumed_available_time",
        "forecast_origin",
        "valid_time",
        "lead_hours_from_issue",
        *WEATHER_VARIABLES,
    ]
    frame = frame[output_columns]
    frame.to_csv(OUTPUT_PATH, index=False)

    print(f"API endpoint: {API_URL}")
    print(f"Model requested: {params['models']}")
    print(f"Coordinates: {LATITUDE}, {LONGITUDE}")
    print(f"Run issue time: {ISSUE_TIME}")
    print(f"Assumed available time: {assumed_available_time}")
    print(f"Forecast origin: {assumed_available_time}")
    print(f"Forecast rows: {len(frame)}")
    print(
        "Valid-time range:",
        frame["valid_time"].min(),
        "to",
        frame["valid_time"].max(),
    )
    print("Returned timezone:", payload.get("timezone"))
    print("Returned timezone abbreviation:", payload.get("timezone_abbreviation"))
    print("\nFirst five rows:")
    print(frame.head().to_string(index=False))
    print(f"\nSaved weather sample: {OUTPUT_PATH}")
    print(
        "\nCaveat: 06:00 UTC availability is an assumed conservative delay, "
        "not a verified historical publication timestamp for this run."
    )


if __name__ == "__main__":
    main()

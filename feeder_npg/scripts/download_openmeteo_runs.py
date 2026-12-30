"""Incrementally download daily 00Z ECMWF IFS weather runs from Open-Meteo.

Run from the project root:
    python scripts/download_openmeteo_runs.py

Downloads one run per day for the NPG feeder location. Each run is treated as
available at 06:00 UTC, a conservative assumed delay after its 00:00 UTC
initialization. It saves the 48 hourly valid times after that assumed
availability time.

This is a weather-archive downloader, not yet a model-training/backtest script.
"""

import json
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "data" / "weather_archive" / "npg_7642596-B_ecmwf_ifs"
MANIFEST_PATH = OUTPUT_DIR / "download_manifest.csv"

API_URL = "https://single-runs-api.open-meteo.com/v1/forecast"

FEEDER_ID = "7642596-B"
LATITUDE = 54.991201
LONGITUDE = -1.420294
MODEL = "ecmwf_ifs"

START_DATE = date(2024, 3, 14)
END_DATE = date(2025, 6, 28)  # inclusive

ASSUMED_DELAY_HOURS = 6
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

# Be courteous to the public API. Increase this delay if you encounter 429s.
REQUEST_DELAY_SECONDS = 1.0
MAX_ATTEMPTS = 5
TIMEOUT = (15, 120)

MANIFEST_COLUMNS = [
    "run_date",
    "issue_time_utc",
    "assumed_available_time_utc",
    "forecast_origin_utc",
    "file",
    "status",
    "rows",
    "detail",
]


def run_dates():
    """Yield each requested UTC run date, inclusive."""
    return pd.date_range(
        start=START_DATE.isoformat(),
        end=END_DATE.isoformat(),
        freq="D",
    )


def paths_for_run(run_date: pd.Timestamp):
    """Return the output path for one date."""
    date_text = run_date.strftime("%Y%m%d")
    filename = f"{FEEDER_ID}_{MODEL}_{date_text}T00_operational_48h.csv"
    return OUTPUT_DIR / filename


def read_valid_existing_file(path: Path, issue_time: pd.Timestamp) -> bool:
    """Skip a previously downloaded file only if it passes basic validation."""
    if not path.is_file():
        return False

    try:
        frame = pd.read_csv(path, parse_dates=["valid_time"])
        required = {
            "issue_time_utc",
            "assumed_available_time_utc",
            "forecast_origin_utc",
            "valid_time",
            "lead_hours_from_issue",
            *WEATHER_VARIABLES,
        }
        if len(frame) != FORECAST_HOURS or not required.issubset(frame.columns):
            return False

        valid_times = pd.DatetimeIndex(
            pd.to_datetime(frame["valid_time"], utc=True)
        )
        expected_start = issue_time + pd.Timedelta("7h")
        expected = pd.date_range(
            start=expected_start,
            periods=FORECAST_HOURS,
            freq="h",
        )

        if not valid_times.equals(expected):
            return False

        if frame[WEATHER_VARIABLES].isna().any().any():
            return False

        return True
    except Exception:
        return False


def write_manifest(records: list[dict]):
    """Atomically update the manifest after each run."""
    frame = pd.DataFrame(records, columns=MANIFEST_COLUMNS)
    temp_path = MANIFEST_PATH.with_suffix(".csv.tmp")
    frame.to_csv(temp_path, index=False)
    temp_path.replace(MANIFEST_PATH)


def fetch_one_run(
    session: requests.Session,
    issue_time: pd.Timestamp,
) -> pd.DataFrame:
    """Fetch one run and return its operational 48-hour weather window."""
    assumed_available = issue_time + pd.Timedelta(
        hours=ASSUMED_DELAY_HOURS
    )
    end_valid_time = assumed_available + pd.Timedelta(
        hours=FORECAST_HOURS
    )

    # Request lead 0 through 54, then retain lead 7 through lead 54.
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "run": issue_time.strftime("%Y-%m-%dT%H:%M"),
        "models": MODEL,
        "hourly": ",".join(WEATHER_VARIABLES),
        "forecast_hours": 55,
        "timezone": "UTC",
    }

    last_error = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = session.get(
                API_URL,
                params=params,
                timeout=TIMEOUT,
            )

            # A 404 can mean this individual archive run is unavailable.
            if response.status_code == 404:
                raise FileNotFoundError(
                    f"Run unavailable (HTTP 404): {response.text[:500]}"
                )

            # Retry rate limiting and temporary server errors.
            if response.status_code == 429 or response.status_code >= 500:
                retry_after = response.headers.get("Retry-After")
                if retry_after:
                    try:
                        sleep_seconds = float(retry_after)
                    except ValueError:
                        sleep_seconds = 2 ** attempt
                else:
                    sleep_seconds = min(2 ** attempt, 60)

                if attempt < MAX_ATTEMPTS:
                    time.sleep(sleep_seconds)
                    continue

            response.raise_for_status()
            payload = response.json()

            if "hourly" not in payload or "time" not in payload["hourly"]:
                raise ValueError(
                    "Unexpected API response, missing hourly time data."
                )

            hourly = payload["hourly"]
            missing_variables = [
                name for name in WEATHER_VARIABLES if name not in hourly
            ]
            if missing_variables:
                raise ValueError(
                    f"API response missing variables: {missing_variables}"
                )

            frame = pd.DataFrame({
                "valid_time": pd.to_datetime(hourly["time"], utc=True)
            })

            for variable in WEATHER_VARIABLES:
                if len(hourly[variable]) != len(frame):
                    raise ValueError(
                        f"{variable} length does not match returned time array."
                    )
                frame[variable] = hourly[variable]

            frame["issue_time_utc"] = issue_time
            frame["assumed_available_time_utc"] = assumed_available
            frame["forecast_origin_utc"] = assumed_available
            frame["lead_hours_from_issue"] = (
                (frame["valid_time"] - issue_time).dt.total_seconds() / 3600
            )

            # Keep 48 valid hours after assumed availability:
            # +7 through +54 hours from the 00Z run.
            frame = frame[
                (frame["valid_time"] > assumed_available)
                & (frame["valid_time"] <= end_valid_time)
            ].copy()
            frame = frame.sort_values("valid_time").reset_index(drop=True)

            expected_times = pd.date_range(
                start=assumed_available + pd.Timedelta("1h"),
                periods=FORECAST_HOURS,
                freq="h",
            )
            actual_times = pd.DatetimeIndex(frame["valid_time"])

            if len(frame) != FORECAST_HOURS:
                raise ValueError(
                    f"Expected {FORECAST_HOURS} rows, got {len(frame)}."
                )
            if not actual_times.equals(expected_times):
                raise ValueError(
                    "Returned valid times are not a continuous expected "
                    "hourly sequence."
                )
            if frame[WEATHER_VARIABLES].isna().any().any():
                missing_counts = frame[WEATHER_VARIABLES].isna().sum()
                raise ValueError(
                    "Missing weather values: "
                    f"{missing_counts[missing_counts > 0].to_dict()}"
                )

            frame.insert(0, "feeder_id", FEEDER_ID)
            frame.insert(1, "latitude", LATITUDE)
            frame.insert(2, "longitude", LONGITUDE)
            frame.insert(3, "model_requested", MODEL)
            return frame

        except FileNotFoundError:
            # Don't retry a genuinely unavailable run.
            raise
        except requests.HTTPError as exc:
            last_error = exc
            status = (
                exc.response.status_code
                if exc.response is not None
                else None
            )
            # Non-transient 4xx errors are likely request/configuration errors.
            if status is not None and 400 <= status < 500 and status != 429:
                raise
            if attempt < MAX_ATTEMPTS:
                time.sleep(min(2 ** attempt, 60))
        except (requests.RequestException, ValueError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt < MAX_ATTEMPTS:
                time.sleep(min(2 ** attempt, 60))

    raise RuntimeError(
        f"Request failed after {MAX_ATTEMPTS} attempts: {last_error}"
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    if MANIFEST_PATH.is_file():
        try:
            old_manifest = pd.read_csv(MANIFEST_PATH)
            records = old_manifest.to_dict("records")
        except Exception:
            # Preserve a malformed old manifest rather than relying on it.
            backup = MANIFEST_PATH.with_name("download_manifest_previous.csv")
            MANIFEST_PATH.replace(backup)
            records = []

    # Keep just the latest manifest row per run date; reruns replace old status.
    record_by_date = {
        str(row.get("run_date")): row
        for row in records
        if row.get("run_date") is not None
    }
    session = requests.Session()
    dates = list(run_dates())

    print(f"Feeder: {FEEDER_ID}")
    print(f"Location: {LATITUDE}, {LONGITUDE}")
    print(f"Model requested: {MODEL}")
    print(f"Run dates: {START_DATE} through {END_DATE} inclusive")
    print(f"Number of daily runs: {len(dates)}")
    print(
        "Each 00Z run is assumed available at 06Z; saving valid hours "
        "+7 through +54."
    )
    print(f"Output folder: {OUTPUT_DIR}")
    print(f"Manifest: {MANIFEST_PATH}\n")

    try:
        for index, run_date in enumerate(dates, start=1):
            issue_time = pd.Timestamp(
                f"{run_date.strftime('%Y-%m-%d')}T00:00:00Z"
            )
            path = paths_for_run(run_date)
            date_text = run_date.strftime("%Y-%m-%d")

            if read_valid_existing_file(path, issue_time):
                print(f"[{index}/{len(dates)}] SKIP {date_text}: valid file exists")
                record_by_date[date_text] = {
                    "run_date": date_text,
                    "issue_time_utc": issue_time.isoformat(),
                    "assumed_available_time_utc": (
                        issue_time + pd.Timedelta(hours=ASSUMED_DELAY_HOURS)
                    ).isoformat(),
                    "forecast_origin_utc": (
                        issue_time + pd.Timedelta(hours=ASSUMED_DELAY_HOURS)
                    ).isoformat(),
                    "file": path.name,
                    "status": "downloaded",
                    "rows": FORECAST_HOURS,
                    "detail": "validated existing file",
                }
                write_manifest(list(record_by_date.values()))
                continue

            print(f"[{index}/{len(dates)}] GET  {date_text} 00Z")
            try:
                weather = fetch_one_run(session, issue_time)

                # Write atomically so interrupted runs don't leave a partial CSV.
                temp_path = path.with_suffix(".csv.tmp")
                weather.to_csv(temp_path, index=False)
                temp_path.replace(path)

                record_by_date[date_text] = {
                    "run_date": date_text,
                    "issue_time_utc": issue_time.isoformat(),
                    "assumed_available_time_utc": (
                        issue_time + pd.Timedelta(hours=ASSUMED_DELAY_HOURS)
                    ).isoformat(),
                    "forecast_origin_utc": (
                        issue_time + pd.Timedelta(hours=ASSUMED_DELAY_HOURS)
                    ).isoformat(),
                    "file": path.name,
                    "status": "downloaded",
                    "rows": len(weather),
                    "detail": "",
                }
                print(f"  saved {path.name} ({len(weather)} rows)")

            except FileNotFoundError as exc:
                record_by_date[date_text] = {
                    "run_date": date_text,
                    "issue_time_utc": issue_time.isoformat(),
                    "assumed_available_time_utc": (
                        issue_time + pd.Timedelta(hours=ASSUMED_DELAY_HOURS)
                    ).isoformat(),
                    "forecast_origin_utc": (
                        issue_time + pd.Timedelta(hours=ASSUMED_DELAY_HOURS)
                    ).isoformat(),
                    "file": path.name,
                    "status": "unavailable",
                    "rows": 0,
                    "detail": str(exc)[:1000],
                }
                print(f"  unavailable: {exc}")

            except Exception as exc:
                record_by_date[date_text] = {
                    "run_date": date_text,
                    "issue_time_utc": issue_time.isoformat(),
                    "assumed_available_time_utc": (
                        issue_time + pd.Timedelta(hours=ASSUMED_DELAY_HOURS)
                    ).isoformat(),
                    "forecast_origin_utc": (
                        issue_time + pd.Timedelta(hours=ASSUMED_DELAY_HOURS)
                    ).isoformat(),
                    "file": path.name,
                    "status": "failed",
                    "rows": 0,
                    "detail": repr(exc)[:1000],
                }
                print(f"  FAILED: {exc}")

            write_manifest(list(record_by_date.values()))
            time.sleep(REQUEST_DELAY_SECONDS)

    except KeyboardInterrupt:
        print("\nInterrupted. Completed statuses are saved in the manifest.")
        write_manifest(list(record_by_date.values()))
        raise

    finally:
        session.close()

    manifest = pd.DataFrame(
        list(record_by_date.values()),
        columns=MANIFEST_COLUMNS,
    )
    if not manifest.empty:
        manifest = manifest.sort_values("run_date")
        manifest.to_csv(MANIFEST_PATH, index=False)

    counts = (
        manifest["status"].value_counts().to_dict()
        if not manifest.empty else {}
    )
    print("\nDownload summary:")
    print(f"  statuses: {counts}")
    print(f"  manifest: {MANIFEST_PATH}")
    print(
        "\nOnly rows with status='downloaded' and a validated 48-row file "
        "should be used to build backtest samples."
    )


if __name__ == "__main__":
    main()

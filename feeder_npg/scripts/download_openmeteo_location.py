"""Incrementally download daily ECMWF IFS weather runs for one NPG location.

Run from project root:
    python scripts/download_openmeteo_location.py

This version downloads weather for 59356-D, which is at a different
substation from feeder 7642596-B. It assumes a 6-hour delay after the
00Z initialization and saves leads +7 through +54, i.e. 48 hourly rows.

The assumed availability delay is not verified historical publication time.
"""

import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests


# One weather location per distinct substation.
SITE_KEY = "substation_148550343"
FEEDER_EXAMPLE = "59356-D"
LATITUDE = 54.987527
LONGITUDE = -1.570075

MODEL = "ecmwf_ifs"
API_URL = "https://single-runs-api.open-meteo.com/v1/forecast"

START_DATE = date(2024, 3, 14)
END_DATE = date(2025, 6, 28)  # inclusive

ASSUMED_DELAY_HOURS = 6
FORECAST_ROWS = 48
WEATHER_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "cloud_cover",
]

OUTPUT_DIR = (
    Path("data/weather_archive/npg_locations")
    / SITE_KEY
)
MANIFEST_PATH = OUTPUT_DIR / "download_manifest.csv"

MAX_ATTEMPTS = 5
REQUEST_DELAY_SECONDS = 1.0


def output_path(issue_time: pd.Timestamp) -> Path:
    stamp = issue_time.strftime("%Y%m%dT%H")
    return OUTPUT_DIR / f"{SITE_KEY}_{MODEL}_{stamp}_operational_48h.csv"


def file_is_valid(path: Path, issue_time: pd.Timestamp) -> bool:
    if not path.is_file():
        return False

    try:
        frame = pd.read_csv(path)
        required = {"valid_time", *WEATHER_VARIABLES}
        if len(frame) != FORECAST_ROWS or not required.issubset(frame.columns):
            return False

        valid_times = pd.DatetimeIndex(
            pd.to_datetime(frame["valid_time"], utc=True)
        )
        origin = issue_time + pd.Timedelta(hours=ASSUMED_DELAY_HOURS)
        expected = pd.date_range(
            start=origin + pd.Timedelta(hours=1),
            periods=FORECAST_ROWS,
            freq="h",
        )
        return (
            valid_times.equals(expected)
            and not frame[WEATHER_VARIABLES].isna().any().any()
        )
    except Exception:
        return False


def fetch_run(session: requests.Session, issue_time: pd.Timestamp) -> pd.DataFrame:
    assumed_available = issue_time + pd.Timedelta(
        hours=ASSUMED_DELAY_HOURS
    )

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "run": issue_time.strftime("%Y-%m-%dT%H:%M"),
        "models": MODEL,
        "hourly": ",".join(WEATHER_VARIABLES),
        "forecast_hours": 55,  # lead 0 through lead 54
        "timezone": "UTC",
    }

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = session.get(
                API_URL,
                params=params,
                timeout=(15, 120),
            )

            if response.status_code == 404:
                raise FileNotFoundError(
                    f"Run unavailable (HTTP 404): {response.text[:400]}"
                )

            if response.status_code == 429 or response.status_code >= 500:
                if attempt == MAX_ATTEMPTS:
                    response.raise_for_status()
                retry_after = response.headers.get("Retry-After")
                delay = float(retry_after) if retry_after else min(2**attempt, 60)
                time.sleep(delay)
                continue

            response.raise_for_status()
            payload = response.json()

            if "hourly" not in payload or "time" not in payload["hourly"]:
                raise ValueError("API response has no hourly time series.")

            hourly = payload["hourly"]
            missing = [name for name in WEATHER_VARIABLES if name not in hourly]
            if missing:
                raise ValueError(f"Missing API variables: {missing}")

            frame = pd.DataFrame({
                "valid_time": pd.to_datetime(hourly["time"], utc=True)
            })
            for name in WEATHER_VARIABLES:
                frame[name] = hourly[name]

            frame["issue_time_utc"] = issue_time
            frame["assumed_available_time_utc"] = assumed_available
            frame["forecast_origin_utc"] = assumed_available
            frame["lead_hours_from_issue"] = (
                (frame["valid_time"] - issue_time).dt.total_seconds() / 3600
            )

            last_valid_time = assumed_available + pd.Timedelta(
                hours=FORECAST_ROWS
            )
            frame = frame[
                (frame["valid_time"] > assumed_available)
                & (frame["valid_time"] <= last_valid_time)
            ].sort_values("valid_time").reset_index(drop=True)

            expected = pd.date_range(
                start=assumed_available + pd.Timedelta(hours=1),
                periods=FORECAST_ROWS,
                freq="h",
            )
            if (
                len(frame) != FORECAST_ROWS
                or not pd.DatetimeIndex(frame["valid_time"]).equals(expected)
                or frame[WEATHER_VARIABLES].isna().any().any()
            ):
                raise ValueError(
                    "Run did not return 48 complete consecutive hourly values."
                )

            frame.insert(0, "site_key", SITE_KEY)
            frame.insert(1, "feeder_example", FEEDER_EXAMPLE)
            frame.insert(2, "latitude", LATITUDE)
            frame.insert(3, "longitude", LONGITUDE)
            frame.insert(4, "model_requested", MODEL)
            return frame

        except FileNotFoundError:
            raise
        except Exception:
            if attempt == MAX_ATTEMPTS:
                raise
            time.sleep(min(2**attempt, 60))

    raise RuntimeError(f"Failed to retrieve run {issue_time}.")


def save_manifest(records: list[dict]):
    manifest = pd.DataFrame(records)
    temp = MANIFEST_PATH.with_suffix(".tmp")
    manifest.to_csv(temp, index=False)
    temp.replace(MANIFEST_PATH)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if MANIFEST_PATH.is_file():
        old = pd.read_csv(MANIFEST_PATH)
        records = {
            str(row["run_date"]): row.to_dict()
            for _, row in old.iterrows()
        }
    else:
        records = {}

    dates = pd.date_range(START_DATE.isoformat(), END_DATE.isoformat(), freq="D")
    session = requests.Session()

    print(f"Location: {SITE_KEY}, {LATITUDE}, {LONGITUDE}")
    print(f"Run dates: {START_DATE} through {END_DATE}, inclusive")
    print(f"Runs to check: {len(dates)}")
    print(
        "Assumption: each 00Z run is usable at 06Z; "
        "forecast targets are valid at leads +7 through +54."
    )

    try:
        for index, run_date in enumerate(dates, start=1):
            issue_time = pd.Timestamp(
                f"{run_date.strftime('%Y-%m-%d')}T00:00:00Z"
            )
            date_text = run_date.strftime("%Y-%m-%d")
            path = output_path(issue_time)

            if file_is_valid(path, issue_time):
                print(f"[{index}/{len(dates)}] SKIP {date_text}")
                status = "downloaded"
                detail = "validated existing file"
            else:
                print(f"[{index}/{len(dates)}] GET {date_text} 00Z")
                try:
                    frame = fetch_run(session, issue_time)
                    temporary = path.with_suffix(".tmp")
                    frame.to_csv(temporary, index=False)
                    temporary.replace(path)
                    status = "downloaded"
                    detail = ""
                    print(f"  saved {path.name}")
                except FileNotFoundError as exc:
                    status = "unavailable"
                    detail = str(exc)[:1000]
                    print(f"  unavailable: {detail}")
                except Exception as exc:
                    status = "failed"
                    detail = repr(exc)[:1000]
                    print(f"  FAILED: {detail}")

                time.sleep(REQUEST_DELAY_SECONDS)

            records[date_text] = {
                "run_date": date_text,
                "issue_time_utc": issue_time.isoformat(),
                "forecast_origin_utc": (
                    issue_time + pd.Timedelta(hours=ASSUMED_DELAY_HOURS)
                ).isoformat(),
                "file": path.name,
                "status": status,
                "rows": FORECAST_ROWS if status == "downloaded" else 0,
                "detail": detail,
            }
            save_manifest(list(records.values()))

    except KeyboardInterrupt:
        print("\nInterrupted. Completed statuses are saved in the manifest.")
        raise
    finally:
        session.close()

    final = pd.DataFrame(records.values()).sort_values("run_date")
    final.to_csv(MANIFEST_PATH, index=False)
    print("\nStatus counts:")
    print(final["status"].value_counts().to_string())
    print(f"Manifest: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()

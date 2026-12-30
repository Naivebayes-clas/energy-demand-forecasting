"""Retrieve a small historical TIGGE sample for both project sites.

Run from the repository root:
    python scripts/test_tigge_download.py

Requires ECDS account/API setup and accepted TIGGE dataset terms.
The sample is a single ECMWF control forecast, initialized at 00 UTC,
with six-hourly lead times through +48 hours.
"""

from pathlib import Path

import cdsapi


OUT = Path("data/weather_archive/tigge_sample")
OUT.mkdir(parents=True, exist_ok=True)

# Bounding box format: [north, west, south, east].
SITES = {
    "cockatoo_ithaca": {
        "area": [43.0, -77.0, 42.0, -76.0],
    },
    "mouse_london": {
        "area": [52.0, -1.0, 51.0, 0.0],
    },
}

# Test an early transition-period date. If this run is unavailable, try another
# date in 2016 after checking the dataset page and available origins.
YEAR = "2016"
MONTH = "09"
DAY = "01"
RUN_TIME = "00:00"

# TIGGE forecasts are six-hourly. These lead times cover forecast hours 0–48.
LEAD_TIMES = [f"{hour:03d}" for hour in range(0, 49, 6)]

VARIABLES = [
    "2m_temperature",
    "2m_dewpoint_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "mean_sea_level_pressure",
    "total_cloud_cover",
    "total_precipitation",
]


def main():
    client = cdsapi.Client()

    for site_name, site in SITES.items():
        target = OUT / f"{site_name}_{YEAR}{MONTH}{DAY}_{RUN_TIME[:2]}z.grib"

        request = {
            "origin": "ecmwf",
            "year": YEAR,
            "month": MONTH,
            "day": DAY,
            "time": RUN_TIME,
            "forecast_type": "control_forecast",
            "level_type": "single_level",
            "variable": VARIABLES,
            "leadtime_hour": LEAD_TIMES,
            "data_format": "grib",
            "area": site["area"],
        }

        print(f"Requesting {site_name} to {target}")
        client.retrieve("tigge-forecasts", request, str(target))

        if not target.is_file() or target.stat().st_size == 0:
            raise RuntimeError(f"Download missing or empty: {target}")

        print(f"Downloaded {target} ({target.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

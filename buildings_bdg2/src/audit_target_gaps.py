"""Audit missing target hours in raw BDG2 electricity data.

Run from the repository root:
    python src/audit_target_gaps.py --config configs/default.json

Outputs:
    docs/target_gap_audit_monthly.csv
    docs/target_gap_intervals.csv
"""

import argparse
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent


def load_raw_electricity(path: Path, building_ids: list[str]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Electricity CSV not found: {path}")

    raw = pd.read_csv(path)
    if raw.empty:
        raise ValueError(f"Electricity CSV is empty: {path}")

    raw = raw.rename(columns={raw.columns[0]: "date"})
    raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
    raw = raw.dropna(subset=["date"]).copy()
    raw.columns = [str(col) for col in raw.columns]

    missing_columns = [building for building in building_ids if building not in raw]
    if missing_columns:
        raise ValueError(
            f"Building columns missing from electricity.csv: {missing_columns}"
        )

    return raw[["date"] + building_ids]


def audit_building(raw: pd.DataFrame, building_id: str):
    values = pd.to_numeric(raw[building_id], errors="coerce")
    series = pd.Series(values.to_numpy(), index=raw["date"])

    # Collapse duplicate timestamps, preserving observed values where possible.
    series = series.groupby(level=0).mean().sort_index()
    start = series.index.min().floor("h")
    end = series.index.max().floor("h")
    hourly_index = pd.date_range(start, end, freq="h")
    hourly = series.reindex(hourly_index)

    # A timestamp is absent if it was not present in the source index at all.
    source_timestamps = set(series.index)
    timestamp_absent = pd.Series(
        [ts not in source_timestamps for ts in hourly_index],
        index=hourly_index,
        dtype=bool,
    )
    # A target value is missing if the timestamp exists but its reading is null.
    value_missing = hourly.isna() & ~timestamp_absent
    any_missing = hourly.isna()

    monthly_rows = []
    month_periods = pd.period_range(
        hourly_index.min().to_period("M"),
        hourly_index.max().to_period("M"),
        freq="M",
    )

    for month in month_periods:
        month_mask = hourly.index.to_period("M") == month
        month_values = hourly.loc[month_mask]
        month_absent = timestamp_absent.loc[month_mask]
        month_value_missing = value_missing.loc[month_mask]
        month_missing = any_missing.loc[month_mask]
        observed = month_values.dropna()

        monthly_rows.append({
            "building_id": building_id,
            "month": str(month),
            "expected_hours_in_covered_range": int(month_mask.sum()),
            "observed_target_hours": int(month_values.notna().sum()),
            "missing_timestamp_hours": int(month_absent.sum()),
            "missing_value_hours": int(month_value_missing.sum()),
            "total_missing_hours": int(month_missing.sum()),
            "zero_target_hours": int((observed == 0).sum()),
            "nonzero_target_hours": int((observed != 0).sum()),
            "coverage_percent": (
                100.0 * month_values.notna().mean()
                if len(month_values) else None
            ),
            "zero_rate_of_observed_percent": (
                100.0 * (observed == 0).mean()
                if len(observed) else None
            ),
            "observed_min": float(observed.min()) if len(observed) else None,
            "observed_max": float(observed.max()) if len(observed) else None,
        })

    # Find contiguous runs of missing hourly target values.
    interval_rows = []
    missing_array = any_missing.to_numpy()
    i = 0
    while i < len(missing_array):
        if not missing_array[i]:
            i += 1
            continue

        start_i = i
        while i + 1 < len(missing_array) and missing_array[i + 1]:
            i += 1
        end_i = i

        interval_index = hourly.index[start_i : end_i + 1]
        reasons = []
        if timestamp_absent.loc[interval_index].any():
            reasons.append("source_timestamp_absent")
        if value_missing.loc[interval_index].any():
            reasons.append("timestamp_present_value_missing")

        interval_rows.append({
            "building_id": building_id,
            "gap_start": interval_index[0],
            "gap_end": interval_index[-1],
            "hours": len(interval_index),
            "reason": "+".join(reasons),
        })
        i += 1

    return monthly_rows, interval_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "default.json"),
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (Path.cwd() / config_path).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with config_path.open() as file:
        config = json.load(file)

    building_ids = [str(value) for value in config["target_buildings"]]
    data_dir = ROOT / config.get("data_dir", "data/raw")
    output_dir = ROOT / config.get("output_dir", "docs")
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = load_raw_electricity(
        data_dir / "electricity.csv",
        building_ids,
    )

    monthly_rows = []
    interval_rows = []

    for building_id in building_ids:
        building_months, building_intervals = audit_building(raw, building_id)
        monthly_rows.extend(building_months)
        interval_rows.extend(building_intervals)

    monthly = pd.DataFrame(monthly_rows)
    intervals = pd.DataFrame(interval_rows)

    monthly_path = output_dir / "target_gap_audit_monthly.csv"
    intervals_path = output_dir / "target_gap_intervals.csv"

    monthly.to_csv(monthly_path, index=False)
    intervals.to_csv(intervals_path, index=False)

    print("Monthly raw-target audit:")
    focus = monthly[
        monthly["month"].between("2016-09", "2017-01")
    ]
    print(focus.to_string(index=False))

    print("\nLongest missing intervals:")
    if intervals.empty:
        print("No missing hourly target intervals found.")
    else:
        print(
            intervals.sort_values("hours", ascending=False)
            .head(30)
            .to_string(index=False)
        )

    print(f"\nSaved monthly audit: {monthly_path}")
    print(f"Saved missing intervals: {intervals_path}")


if __name__ == "__main__":
    main()

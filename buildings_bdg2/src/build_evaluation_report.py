"""Build a transparent Markdown report from rolling-origin JSON results.

Run from the repository root:
    python src/build_evaluation_report.py
"""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def fmt(value, digits=3):
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def build_track_section(track_name: str, track: dict) -> list[str]:
    lines = [
        f"## {track_name.title()} evaluation",
        "",
        track.get("description", ""),
        "",
        "| Fold | Model | Overall MAE | Overall RMSE | Overall WAPE | "
        "Target coverage | Negative raw predictions* |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for fold in track.get("folds", []):
        coverage = fold.get("coverage_by_building", {})
        if coverage:
            observed_total = sum(
                item.get("observed_target_rows", 0) or 0
                for item in coverage.values()
            )
            expected_total = sum(
                item.get("expected_hourly_rows", 0) or 0
                for item in coverage.values()
            )
            coverage_text = (
                f"{100 * observed_total / expected_total:.1f}% "
                f"({observed_total}/{expected_total} building-hours)"
                if expected_total else "n/a"
            )
        else:
            coverage_text = "not recorded"

        for model_name, result in fold.get("metrics", {}).items():
            overall = result.get("overall", {})
            lines.append(
                f"| {fold.get('fold', '')} | {model_name} "
                f"| {fmt(overall.get('MAE'))} "
                f"| {fmt(overall.get('RMSE'))} "
                f"| {fmt(overall.get('WAPE_percent'))}% "
                f"| {coverage_text} "
                f"| {overall.get('negative_raw_predictions', 'n/a')} |"
            )

    lines.extend([
        "",
        "### Per-building fold results",
        "",
        "| Fold | Model | Building | Coverage | MAE | RMSE | "
        "Zero-target rate | Negative raw predictions* |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ])

    for fold in track.get("folds", []):
        coverage_by_building = fold.get("coverage_by_building", {})
        for model_name, result in fold.get("metrics", {}).items():
            for building_id, metrics in result.get("by_building", {}).items():
                coverage_item = coverage_by_building.get(building_id, {})
                coverage_percent = coverage_item.get("coverage_percent")
                coverage_text = (
                    f"{coverage_percent:.1f}%"
                    if coverage_percent is not None
                    else "not recorded"
                )
                lines.append(
                    f"| {fold.get('fold', '')} | {model_name} | {building_id} "
                    f"| {coverage_text} "
                    f"| {fmt(metrics.get('MAE'))} "
                    f"| {fmt(metrics.get('RMSE'))} "
                    f"| {fmt(metrics.get('zero_target_rate_percent'))}% "
                    f"| {metrics.get('negative_raw_predictions', 'n/a')} |"
                )

    lines.extend([
        "",
        "Fold-level standard deviations, if shown in the CSV summary, describe "
        "variation across the evaluated folds. They are **not confidence "
        "intervals**.",
        "",
    ])
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default=str(ROOT / "docs" / "rolling_origin_results.json"),
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "docs" / "evaluation_report.md"),
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    if not input_path.is_file():
        raise FileNotFoundError(
            f"Rolling-origin results not found: {input_path}. "
            "Run src/rolling_origin.py first."
        )

    with input_path.open() as file:
        results = json.load(file)

    lines = [
        "# Energy Forecasting Evaluation",
        "",
        f"**Evaluation:** {results.get('evaluation', 'not specified')}",
        f"**Forecast horizon:** {results.get('forecast_horizon', 'not specified')}",
        "",
        "> Results are reported separately by evaluation track. Do not combine "
        "recent and transition scores into one headline metric.",
        "",
        "## Interpretation and limitations",
        "",
        "- This is a **one-step-ahead** evaluation, not a 48-hour-ahead forecast.",
        "- Missing target readings are excluded from scoring, not treated as zero.",
        "- MAE/RMSE are scored after clipping negative predictions to zero.",
        "- `negative_raw_predictions` counts predictions below zero **before "
        "clipping**; it is a diagnostic count, not an error metric.",
        "- WAPE is not defined for a building/fold whose actual target sum is zero.",
        "- Fold standard deviation is variation across folds, not a confidence "
        "interval.",
        "- The historical test period was previously inspected. It is diagnostic, "
        "not an untouched final holdout.",
        "- A future final-holdout claim requires later, previously unused data.",
        "",
    ]

    tracks = results.get("tracks", {})
    for track_name in ("recent", "transition"):
        if track_name in tracks:
            lines.extend(build_track_section(track_name, tracks[track_name]))

    for track_name, track in tracks.items():
        if track_name not in {"recent", "transition"}:
            lines.extend(build_track_section(track_name, track))

    lines.extend([
        "## Data-gap audit",
        "",
        "Run `python src/audit_target_gaps.py --config configs/default.json` to "
        "generate raw-meter monthly coverage and contiguous missing-hour reports. "
        "Review missing readings separately from valid zero readings.",
        "",
    ])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved evaluation report: {output_path}")


if __name__ == "__main__":
    main()

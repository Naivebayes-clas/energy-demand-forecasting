"""Plot NPG feeder history, one matched weather window, and validation MAE.

Run from the project root:
    python scripts/plot_npg_pilot.py

Writes PNGs under docs/npg_pilot_plots/.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "npg_processed"
WEATHER_DIR = (
    ROOT / "data" / "weather_archive" / "openmeteo_sample"
)
ABLATION_DIR = (
    PROCESSED / "evaluation_48h_PROVISIONAL" /
    "validation_weather_ablation"
)
OUTPUT_DIR = ROOT / "docs" / "npg_pilot_plots"
FEEDER_ID = "7642596-B"


def load_energy(scenario):
    path = PROCESSED / (
        f"{FEEDER_ID}_2024-01_to_2025-06_"
        f"{scenario}_PROVISIONAL.parquet"
    )
    df = pd.read_parquet(path)
    df["hour_utc"] = pd.to_datetime(df["hour_utc"], utc=True)
    df["hourly_kwh"] = pd.to_numeric(df["hourly_kwh"], errors="coerce")
    return df.sort_values("hour_utc")


def plot_energy_history():
    fig, ax = plt.subplots(figsize=(15, 5))

    for scenario, label in (
        ("start_labelled", "Start-labelled (provisional)"),
        ("end_labelled", "End-labelled (provisional)"),
    ):
        df = load_energy(scenario)
        daily = (
            df.set_index("hour_utc")["hourly_kwh"]
            .resample("D")
            .mean()
        )
        ax.plot(daily.index, daily, linewidth=1.3, label=label)

    ax.set_title(f"{FEEDER_ID}: daily average feeder electricity")
    ax.set_xlabel("Date (UTC)")
    ax.set_ylabel("Mean hourly energy (kWh)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()

    path = OUTPUT_DIR / "npg_feeder_daily_energy_alignment_scenarios.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"Saved {path}")


def plot_one_weather_match():
    weather_path = (
        WEATHER_DIR /
        f"{FEEDER_ID}_ecmwf_ifs_20240801T00_operational_48h.csv"
    )
    if not weather_path.is_file():
        raise FileNotFoundError(weather_path)

    weather = pd.read_csv(weather_path)
    weather["valid_time"] = pd.to_datetime(weather["valid_time"], utc=True)

    fig, axes = plt.subplots(2, 1, figsize=(15, 9), sharex=True)

    # Top: actual feeder target at each weather valid time under both
    # timestamp interpretations.
    for scenario, label in (
        ("start_labelled", "Start-labelled target (provisional)"),
        ("end_labelled", "End-labelled target (provisional)"),
    ):
        energy = load_energy(scenario)
        joined = weather[["valid_time"]].merge(
            energy[["hour_utc", "hourly_kwh"]],
            left_on="valid_time",
            right_on="hour_utc",
            how="left",
        )
        axes[0].plot(
            joined["valid_time"],
            joined["hourly_kwh"],
            marker=".",
            markersize=3,
            linewidth=1,
            label=label,
        )

    axes[0].set_title(
        "One archived forecast window: observed feeder energy targets"
    )
    axes[0].set_ylabel("Hourly energy (kWh)")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    # Bottom: forecast weather for the exact same valid times.
    axes[1].plot(
        weather["valid_time"],
        weather["temperature_2m"],
        color="tab:red",
        label="Forecast temperature (°C)",
    )
    axes[1].set_ylabel("Temperature (°C)", color="tab:red")
    axes[1].tick_params(axis="y", labelcolor="tab:red")
    axes[1].grid(alpha=0.25)

    precip_ax = axes[1].twinx()
    precip_ax.bar(
        weather["valid_time"],
        weather["precipitation"],
        width=0.025,
        color="tab:blue",
        alpha=0.3,
        label="Forecast precipitation",
    )
    precip_ax.set_ylabel("Precipitation (mm)", color="tab:blue")
    precip_ax.tick_params(axis="y", labelcolor="tab:blue")

    lines1, labels1 = axes[1].get_legend_handles_labels()
    lines2, labels2 = precip_ax.get_legend_handles_labels()
    axes[1].legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    axes[1].set_xlabel("Weather valid time (UTC)")
    axes[1].set_title(
        "Weather forecast issued at 00Z; assumed available at 06Z"
    )

    fig.suptitle(
        "Energy and weather are joined by valid time, not by matching units",
        y=1.01,
    )
    fig.tight_layout()

    path = OUTPUT_DIR / "npg_one_run_energy_weather_pairing.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_validation_mae_by_lead():
    predictions_path = (
        ABLATION_DIR /
        f"{FEEDER_ID}_validation_weather_ablation_predictions_PROVISIONAL.csv"
    )
    if not predictions_path.is_file():
        raise FileNotFoundError(
            f"{predictions_path} not found. "
            "Run scripts/validation_weather_ablation.py first."
        )

    df = pd.read_csv(predictions_path)

    required = {
        "scenario",
        "feature_set",
        "lead_hours",
        "target_kwh",
        "prediction_kwh",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Validation prediction file is missing columns: {sorted(missing)}"
        )

    df["lead_hours"] = pd.to_numeric(df["lead_hours"], errors="coerce")
    df["target_kwh"] = pd.to_numeric(df["target_kwh"], errors="coerce")
    df["prediction_kwh"] = pd.to_numeric(df["prediction_kwh"], errors="coerce")
    df = df.dropna(
        subset=["lead_hours", "target_kwh", "prediction_kwh"]
    ).copy()

    df["absolute_error_kwh"] = (
        df["target_kwh"] - df["prediction_kwh"]
    ).abs()

    lead_mae = (
        df.groupby(["scenario", "feature_set", "lead_hours"], as_index=False)
        ["absolute_error_kwh"]
        .mean()
        .rename(columns={"absolute_error_kwh": "MAE_kWh"})
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)

    for ax, scenario in zip(
        axes,
        ("start_labelled", "end_labelled"),
    ):
        scenario_data = lead_mae[lead_mae["scenario"] == scenario]

        for feature_set, label in (
            ("with_weather", "With weather"),
            ("without_weather", "Without weather"),
        ):
            series = scenario_data[
                scenario_data["feature_set"] == feature_set
            ].sort_values("lead_hours")
            ax.plot(
                series["lead_hours"],
                series["MAE_kWh"],
                marker=".",
                markersize=4,
                linewidth=1.5,
                label=label,
            )

        ax.set_title(f"{scenario.replace('_', ' ').title()}")
        ax.set_xlabel("Forecast lead (hours)")
        ax.set_xticks([1, 6, 12, 18, 24, 30, 36, 42, 48])
        ax.grid(alpha=0.25)
        ax.legend()

    axes[0].set_ylabel("Validation MAE (kWh)")
    fig.suptitle("Weather ablation by forecast lead, validation only")
    fig.tight_layout()

    path = OUTPUT_DIR / "npg_validation_mae_by_lead.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"Saved {path}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    plot_energy_history()
    plot_one_weather_match()
    plot_validation_mae_by_lead()

    print(f"\nAll plots saved under: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

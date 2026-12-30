"""Generate diagnostic plots from docs/test_predictions.csv."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"


def main():
    predictions_path = DOCS / "test_predictions.csv"
    if not predictions_path.is_file():
        raise FileNotFoundError(
            f"{predictions_path} not found. Run python src/train.py first."
        )

    df = pd.read_csv(predictions_path, parse_dates=["date"])
    if df.empty:
        raise ValueError("test_predictions.csv contains no rows.")
    if not {"date", "building_id", "actual"}.issubset(df.columns):
        raise ValueError(
            "Prediction file must include date, building_id, and actual columns."
        )

    model_names = [
        col for col in (
            "persistence_24h",
            "weekly_168h",
            "xgboost",
            "lightgbm",
        )
        if col in df.columns
    ]
    if not model_names:
        raise ValueError("No model prediction columns found in the CSV.")

    DOCS.mkdir(parents=True, exist_ok=True)

    # Plot each building independently; their load scales may differ greatly.
    for building_id, group in df.groupby("building_id", sort=True):
        group = group.sort_values("date")

        fig, ax = plt.subplots(figsize=(14, 5))
        ax.plot(
            group["date"],
            group["actual"],
            color="black",
            linewidth=1.2,
            label="Actual",
        )
        for model_name in model_names:
            ax.plot(
                group["date"],
                group[model_name],
                linewidth=1,
                alpha=0.85,
                label=model_name,
            )

        ax.set_title(f"One-step-ahead test forecasts: {building_id}")
        ax.set_xlabel("Date")
        ax.set_ylabel("Electricity (kWh)")
        ax.legend()
        fig.tight_layout()

        safe_id = "".join(
            char if char.isalnum() or char in "-_" else "_"
            for char in str(building_id)
        )
        output_path = DOCS / f"forecast_{safe_id}.png"
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        print(f"Saved {output_path}")

    # Calculate diagnostic metrics from the saved predictions.
    metric_rows = []
    for building_id, group in df.groupby("building_id", sort=True):
        actual = group["actual"].to_numpy(dtype=float)
        for model_name in model_names:
            pred = group[model_name].to_numpy(dtype=float)
            error = pred - actual
            metric_rows.append({
                "building_id": str(building_id),
                "model": model_name,
                "MAE": abs(error).mean(),
                "RMSE": (error ** 2).mean() ** 0.5,
                "zero_actual_rate_percent": (actual == 0).mean() * 100,
            })

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(DOCS / "plot_metrics_by_building.csv", index=False)

    # One MAE chart per building makes different demand levels easier to compare.
    for building_id, group in metrics.groupby("building_id", sort=True):
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(group["model"], group["MAE"], color="steelblue")
        ax.set_title(f"Test MAE: {building_id}")
        ax.set_xlabel("Model")
        ax.set_ylabel("MAE (kWh)")
        ax.tick_params(axis="x", rotation=20)
        fig.tight_layout()

        safe_id = "".join(
            char if char.isalnum() or char in "-_" else "_"
            for char in str(building_id)
        )
        output_path = DOCS / f"mae_{safe_id}.png"
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        print(f"Saved {output_path}")

    print(f"Saved per-building metrics to {DOCS / 'plot_metrics_by_building.csv'}")


if __name__ == "__main__":
    main()

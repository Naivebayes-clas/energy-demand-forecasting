"""Leakage-aware preprocessing for hourly BDG2 energy forecasting.

Missing electricity targets are never imputed. Actual zero readings are
preserved. Missing past observations may be forward-filled for feature
construction only, with indicators and observation-age features to make that
imputation visible to the model.
"""

from pathlib import Path

import numpy as np
import pandas as pd


WEATHER_CANDIDATES = (
    "airTemperature",
    "dewTemperature",
    "precipDepth1HR",
    "precipDepth6HR",
    "seaLvlPressure",
    "windSpeed",
    "cloudCoverage",
    "windDirection",
)


class EnergyPreprocessor:
    def __init__(self, config: dict):
        self.config = config
        self.feature_cols = []

    @staticmethod
    def _metadata_path(raw_dir: Path) -> Path:
        candidates = (
            raw_dir / "metadata.csv",
            raw_dir / "metadata" / "metadata.csv",
        )
        for path in candidates:
            if path.is_file():
                return path
        raise FileNotFoundError(
            "Could not find metadata.csv in data/raw/ or data/raw/metadata/."
        )

    def load_and_clean(self, raw_dir: Path) -> pd.DataFrame:
        """Load sources, make each building hourly, and join site weather."""
        raw_dir = Path(raw_dir)

        electricity_path = raw_dir / "electricity.csv"
        weather_path = raw_dir / "weather.csv"
        metadata_path = self._metadata_path(raw_dir)

        for path in (electricity_path, weather_path, metadata_path):
            if not path.is_file():
                raise FileNotFoundError(f"Required input file not found: {path}")

        electricity = pd.read_csv(electricity_path)
        weather = pd.read_csv(weather_path)
        metadata = pd.read_csv(metadata_path)

        if electricity.empty or weather.empty or metadata.empty:
            raise ValueError("One or more input CSV files are empty.")

        # BDG2 electricity has timestamps in the first column and one column
        # per building.
        electricity = electricity.rename(
            columns={electricity.columns[0]: "date"}
        )
        electricity.columns = [str(col) for col in electricity.columns]
        electricity["date"] = pd.to_datetime(
            electricity["date"], errors="coerce"
        )
        electricity = electricity.dropna(subset=["date"])

        targets = self.config.get("target_buildings")
        if not isinstance(targets, list) or not targets:
            raise ValueError(
                "Set a non-empty 'target_buildings' list in the config."
            )
        targets = [str(value) for value in targets]

        missing_columns = [
            building for building in targets if building not in electricity.columns
        ]
        if missing_columns:
            raise ValueError(
                f"Building columns missing from electricity.csv: {missing_columns}"
            )

        if not {"building_id", "site_id"}.issubset(metadata.columns):
            raise ValueError(
                "metadata.csv must contain building_id and site_id columns."
            )

        metadata = metadata[["building_id", "site_id"]].copy()
        metadata["building_id"] = metadata["building_id"].astype(str)
        metadata["site_id"] = metadata["site_id"].astype(str)
        metadata = metadata.drop_duplicates()

        if metadata["building_id"].duplicated().any():
            raise ValueError(
                "metadata.csv maps a building_id to multiple site IDs."
            )

        site_lookup = metadata.set_index("building_id")["site_id"]
        missing_metadata = [
            building for building in targets if building not in site_lookup.index
        ]
        if missing_metadata:
            raise ValueError(
                f"Missing metadata for selected buildings: {missing_metadata}"
            )

        long = electricity[["date"] + targets].melt(
            id_vars="date",
            var_name="building_id",
            value_name="electricity_kwh",
        )
        long["building_id"] = long["building_id"].astype(str)
        long["electricity_kwh"] = pd.to_numeric(
            long["electricity_kwh"], errors="coerce"
        )

        # Preserve missing target values as NaN. Do not turn them into zero.
        long = (
            long.groupby(["building_id", "date"], as_index=False)
            ["electricity_kwh"].mean()
        )
        long["site_id"] = long["building_id"].map(site_lookup)

        # Build a regular hourly index for each building. This makes shifts
        # correspond to elapsed hours, including across missing observations.
        hourly_parts = []
        for building_id, group in long.groupby("building_id", sort=False):
            group = group.sort_values("date").set_index("date")
            hourly_index = pd.date_range(
                group.index.min().floor("h"),
                group.index.max().floor("h"),
                freq="h",
            )
            group = group.reindex(hourly_index)
            group.index.name = "date"
            group["building_id"] = str(building_id)
            group["site_id"] = str(site_lookup.loc[str(building_id)])
            hourly_parts.append(group.reset_index())

        df = pd.concat(hourly_parts, ignore_index=True)

        # Normalize weather timestamp naming and validate its join keys.
        if "timestamp" in weather.columns and "date" not in weather.columns:
            weather = weather.rename(columns={"timestamp": "date"})
        if not {"date", "site_id"}.issubset(weather.columns):
            raise ValueError(
                "weather.csv must contain site_id and timestamp/date columns."
            )

        weather["date"] = pd.to_datetime(weather["date"], errors="coerce")
        weather = weather.dropna(subset=["date"])
        weather["site_id"] = weather["site_id"].astype(str)

        weather_cols = [
            col for col in WEATHER_CANDIDATES if col in weather.columns
        ]
        if not weather_cols:
            raise ValueError(
                "No recognized weather fields found. "
                f"Available columns: {weather.columns.tolist()}"
            )

        for col in weather_cols:
            weather[col] = pd.to_numeric(weather[col], errors="coerce")

        weather = (
            weather[["site_id", "date"] + weather_cols]
            .groupby(["site_id", "date"], as_index=False)
            .mean(numeric_only=True)
            .sort_values(["site_id", "date"])
        )

        # Causal weather fill: only earlier weather values are propagated.
        for col in weather_cols:
            weather[col] = weather.groupby("site_id", sort=False)[col].ffill(
                limit=24
            )

        df = df.merge(
            weather,
            on=["site_id", "date"],
            how="left",
            validate="many_to_one",
        )
        return df.sort_values(["building_id", "date"]).reset_index(drop=True)

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create causal features without discarding rows after target gaps."""
        required = {"building_id", "date", "electricity_kwh"}
        if not required.issubset(df.columns):
            raise ValueError(f"Input dataframe must contain {sorted(required)}")

        df = df.copy()
        df["building_id"] = df["building_id"].astype(str)
        df["date"] = pd.to_datetime(df["date"])
        df["electricity_kwh"] = pd.to_numeric(
            df["electricity_kwh"], errors="coerce"
        )
        df = df.sort_values(["building_id", "date"]).reset_index(drop=True)

        dt = df["date"].dt
        df["hour_sin"] = np.sin(2 * np.pi * dt.hour / 24)
        df["hour_cos"] = np.cos(2 * np.pi * dt.hour / 24)
        df["dow_sin"] = np.sin(2 * np.pi * dt.day_of_week / 7)
        df["dow_cos"] = np.cos(2 * np.pi * dt.day_of_week / 7)
        df["month_sin"] = np.sin(2 * np.pi * (dt.month - 1) / 12)
        df["month_cos"] = np.cos(2 * np.pi * (dt.month - 1) / 12)
        df["is_weekend"] = (dt.day_of_week >= 5).astype(int)

        # Weather missingness is explicitly flagged. Use causal forward-fill
        # within the site; any remaining leading/long gaps get a neutral zero
        # fallback plus the missingness indicator.
        weather_features = []
        for col in WEATHER_CANDIDATES:
            if col not in df.columns:
                continue

            df[col] = pd.to_numeric(df[col], errors="coerce")
            missing_col = f"{col}_missing"
            df[missing_col] = df[col].isna().astype(int)

            if "site_id" in df.columns:
                df[col] = df.groupby("site_id", sort=False)[col].ffill(limit=24)
            df[col] = df[col].fillna(0.0)

            weather_features.extend([col, missing_col])

        lag_features = []
        rolling_features = []
        working_parts = []

        # Process each building independently so no feature can cross between
        # buildings, even if they share a site.
        for _, group in df.groupby("building_id", sort=False):
            group = group.copy().sort_values("date")
            target = group["electricity_kwh"]
            observed = target.notna()

            # These filled values are used only as past-history features.
            # The target column itself is never modified.
            history = target.ffill()

            for lag in (1, 24, 168):
                lag_name = f"lag_{lag}"
                observed_name = f"lag_{lag}_observed"

                group[lag_name] = history.shift(lag)
                group[observed_name] = (
                      observed.shift(lag, fill_value=False).astype("int8")
                )
                lag_features.extend([lag_name, observed_name])

            previous_history = history.shift(1)
            previous_observed = observed.shift(1)

            for window in (24, 168):
                mean_name = f"rolling_mean_{window}"
                std_name = f"rolling_std_{window}"
                count_name = f"observed_count_{window}"

                rolling = previous_history.rolling(
                    window=window,
                    min_periods=1,
                )
                group[mean_name] = rolling.mean()
                group[std_name] = rolling.std().fillna(0.0)
                group[count_name] = (
                    previous_observed.astype(float)
                    .rolling(window=window, min_periods=1)
                    .sum()
                )
                rolling_features.extend(
                    [mean_name, std_name, count_name]
                )

            # Age of the most recent observed target, measured at prediction
            # time using information strictly before the current timestamp.
            last_observed_date = group["date"].where(observed).ffill().shift(1)
            group["hours_since_target_observation"] = (
                group["date"] - last_observed_date
            ).dt.total_seconds() / 3600.0

            # If no earlier reading exists, the feature remains missing and
            # that initial warm-up row will be excluded below.
            working_parts.append(group)

        df = pd.concat(working_parts, ignore_index=True)
        df = df.sort_values(["building_id", "date"]).reset_index(drop=True)

        calendar_features = [
            "hour_sin", "hour_cos",
            "dow_sin", "dow_cos",
            "month_sin", "month_cos",
            "is_weekend",
        ]

        extra_features = ["hours_since_target_observation"]

        if "airTemperature" in df.columns:
            prior_temperature_mean = (
                df.groupby("building_id", sort=False)["airTemperature"]
                .transform(
                    lambda s: s.shift(1).rolling(
                        window=168,
                        min_periods=1,
                    ).mean()
                )
            )
            df["temp_anomaly"] = df["airTemperature"] - prior_temperature_mean
            extra_features.append("temp_anomaly")

        self.feature_cols = list(dict.fromkeys(
            calendar_features
            + weather_features
            + lag_features
            + rolling_features
            + extra_features
        ))

        df = df.replace([np.inf, -np.inf], np.nan)

        # Drop missing target labels and only rows without any available prior
        # history. Missing target readings do not cause subsequent rows to be
        # discarded; lag/history features use causal forward-fill instead.
        df = df.dropna(
            subset=["electricity_kwh"] + self.feature_cols
        ).reset_index(drop=True)

        if df.empty:
            raise ValueError(
                "No rows remain after feature engineering. Check target history "
                "and selected buildings."
            )
        return df

    def get_feature_columns(self) -> list:
        if not self.feature_cols:
            raise RuntimeError(
                "Call engineer_features() before get_feature_columns()."
            )
        return list(self.feature_cols)

    def split(self, df: pd.DataFrame) -> tuple:
        """Chronological split on timestamps; buildings at each hour stay together."""
        if df.empty:
            raise ValueError("Cannot split an empty dataframe.")

        timestamps = np.array(sorted(pd.to_datetime(df["date"]).unique()))
        if len(timestamps) < 10:
            raise ValueError("Need at least 10 unique timestamps to split data.")

        train_fraction = float(self.config.get("train_fraction", 0.70))
        validation_fraction = float(self.config.get("validation_fraction", 0.15))

        if (
            train_fraction <= 0
            or validation_fraction <= 0
            or train_fraction + validation_fraction >= 1
        ):
            raise ValueError(
                "Require positive train/validation fractions whose sum is < 1."
            )

        train_end = int(len(timestamps) * train_fraction)
        validation_end = int(
            len(timestamps) * (train_fraction + validation_fraction)
        )
        train_end = min(max(train_end, 1), len(timestamps) - 2)
        validation_end = min(
            max(validation_end, train_end + 1), len(timestamps) - 1
        )

        date_sets = (
            set(timestamps[:train_end]),
            set(timestamps[train_end:validation_end]),
            set(timestamps[validation_end:]),
        )

        parts = [
            df[df["date"].isin(date_set)].copy()
            for date_set in date_sets
        ]
        if any(part.empty for part in parts):
            raise ValueError("At least one chronological split is empty.")

        return tuple(
            part.sort_values(["date", "building_id"]).reset_index(drop=True)
            for part in parts
        )

"""Leakage-conscious tabular models and forecasting baselines."""

import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    import xgboost as xgb
except ImportError:
    xgb = None

try:
    import lightgbm as lgb
except ImportError:
    lgb = None


class EnergyForecaster:
    """Fit pooled models with explicit building indicators.

    Prediction outputs are clipped at zero because negative electricity
    consumption is not physically meaningful. The number of clipped predictions
    is reported so clipping does not conceal model behavior.
    """

    def __init__(self, config: dict):
        self.config = config
        self.feature_cols = []
        self.matrix_columns = []
        self.models = {}

    @staticmethod
    def make_features(frame: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
        numeric = frame[feature_cols].astype(float).reset_index(drop=True)
        building = pd.get_dummies(
            frame["building_id"].astype(str),
            prefix="building",
            dtype=float,
        ).reset_index(drop=True)
        return pd.concat([numeric, building], axis=1)

    @staticmethod
    def baseline_predictions(frame: pd.DataFrame) -> dict:
        return {
            "persistence_24h": frame["lag_24"].to_numpy(dtype=float),
            "weekly_168h": frame["lag_168"].to_numpy(dtype=float),
        }

    @staticmethod
    def metrics(y_true, y_pred) -> dict:
        y_true = np.asarray(y_true, dtype=float).reshape(-1)
        raw_pred = np.asarray(y_pred, dtype=float).reshape(-1)
        if len(y_true) != len(raw_pred):
            raise ValueError("Target and prediction lengths differ.")
        if len(y_true) == 0:
            raise ValueError("Cannot evaluate an empty split.")
        if not np.isfinite(y_true).all() or not np.isfinite(raw_pred).all():
            raise ValueError("Targets or predictions contain non-finite values.")

        negative_count = int((raw_pred < 0).sum())
        pred = np.maximum(raw_pred, 0.0)
        denom = float(np.abs(y_true).sum())
        wape = (
            float(np.abs(y_true - pred).sum() / denom * 100)
            if denom > 0
            else None
        )

        return {
            "MAE": float(mean_absolute_error(y_true, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, pred))),
            "WAPE_percent": wape,
            "R2": float(r2_score(y_true, pred)) if len(y_true) > 1 else None,
            "zero_target_rate_percent": float((y_true == 0).mean() * 100),
            "negative_raw_predictions": negative_count,
            "prediction_clipped_to_zero": True,
        }

    def fit(self, train: pd.DataFrame, feature_cols: list):
        """Fit available models on the supplied training rows."""
        self.feature_cols = list(feature_cols)
        X = self.make_features(train, self.feature_cols)
        self.matrix_columns = X.columns.tolist()
        y = train["electricity_kwh"].to_numpy(dtype=float)

        model_settings = self.config.get("models", {})
        xgb_settings = model_settings.get("xgboost", {})
        lgb_settings = model_settings.get("lightgbm", {})

        if xgb is not None and xgb_settings.get("enabled", True):
            params = {
                "n_estimators": int(xgb_settings.get("n_estimators", 500)),
                "max_depth": int(xgb_settings.get("max_depth", 5)),
                "learning_rate": float(xgb_settings.get("learning_rate", 0.04)),
                "subsample": float(xgb_settings.get("subsample", 0.8)),
                "colsample_bytree": float(xgb_settings.get("colsample_bytree", 0.8)),
                "reg_lambda": float(xgb_settings.get("reg_lambda", 2.0)),
                "objective": "reg:squarederror",
                "random_state": int(self.config.get("seed", 42)),
                "n_jobs": int(xgb_settings.get("n_jobs", -1)),
            }
            model = xgb.XGBRegressor(**params)
            model.fit(X, y)
            self.models["xgboost"] = model
        elif xgb_settings.get("enabled", True):
            warnings.warn("xgboost is not installed; skipping that model.")

        if lgb is not None and lgb_settings.get("enabled", True):
            params = {
                "n_estimators": int(lgb_settings.get("n_estimators", 500)),
                "num_leaves": int(lgb_settings.get("num_leaves", 31)),
                "learning_rate": float(lgb_settings.get("learning_rate", 0.04)),
                "subsample": float(lgb_settings.get("subsample", 0.8)),
                "colsample_bytree": float(lgb_settings.get("colsample_bytree", 0.8)),
                "reg_lambda": float(lgb_settings.get("reg_lambda", 2.0)),
                "random_state": int(self.config.get("seed", 42)),
                "n_jobs": int(lgb_settings.get("n_jobs", -1)),
                "verbosity": -1,
            }
            model = lgb.LGBMRegressor(**params)
            model.fit(X, y)
            self.models["lightgbm"] = model
        elif lgb_settings.get("enabled", True):
            warnings.warn("lightgbm is not installed; skipping that model.")

        if not self.models:
            raise RuntimeError(
                "No tree model was fitted. Install xgboost and/or lightgbm, "
                "or enable one in the config."
            )
        return self

    def predict(self, frame: pd.DataFrame) -> dict:
        """Return raw predictions.

        metrics() records how many are negative, then clips them to zero for
        scoring. Keeping this method raw prevents the diagnostic count being
        erased before evaluation.
        """
        if not self.models:
            raise RuntimeError("Call fit() before predict().")

        X = self.make_features(frame, self.feature_cols)
        X = X.reindex(columns=self.matrix_columns, fill_value=0.0)

        return {
            name: np.asarray(model.predict(X), dtype=float)
            for name, model in self.models.items()
        }

"""
DemandForecaster — LightGBM-based daily demand forecasting per product.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
    _LGBM_AVAILABLE = True
except ImportError:
    _LGBM_AVAILABLE = False
    warnings.warn("[DemandForecaster] LightGBM not installed. Falling back to sklearn GradientBoosting.")
    from sklearn.ensemble import GradientBoostingRegressor

try:
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import mean_absolute_error, mean_squared_error
except ImportError as exc:
    raise ImportError("scikit-learn is required.") from exc

try:
    from ..config import (
        LGBM_LEARNING_RATE,
        LGBM_N_ESTIMATORS,
        LGBM_NUM_LEAVES,
        MODELS_DIR,
        TRAIN_SPLIT_RATIO,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from config import (
        LGBM_LEARNING_RATE,
        LGBM_N_ESTIMATORS,
        LGBM_NUM_LEAVES,
        MODELS_DIR,
        TRAIN_SPLIT_RATIO,
    )

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


class DemandForecaster:
    """
    Trains a LightGBM regressor on (product × date) aggregated demand,
    then produces 30-day ahead forecasts per product.
    """

    LAG_DAYS: List[int] = [7, 14, 28]
    ROLLING_WINDOWS: List[int] = [7, 28]

    def __init__(self) -> None:
        self._model = None
        self._cat_encoder = LabelEncoder()
        self._features_df: Optional[pd.DataFrame] = None
        self._train_df: Optional[pd.DataFrame] = None
        self._test_df: Optional[pd.DataFrame] = None
        self._feature_cols: List[str] = []
        self._product_cat_map: Dict[str, str] = {}

    # ------------------------------------------------------------------
    # Feature preparation
    # ------------------------------------------------------------------

    def prepare_features(self, master_df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate to (product_id, date) and add temporal + lag features.
        """
        df = master_df.copy()
        df["date"] = df["order_purchase_timestamp"].dt.date
        df["date"] = pd.to_datetime(df["date"])

        # Store product→category map for later use
        self._product_cat_map = (
            df.drop_duplicates("product_id")
            .set_index("product_id")["product_category_name_english"]
            .to_dict()
        )

        agg = (
            df.groupby(["product_id", "date", "product_category_name_english"])
            .agg(
                daily_units=("order_id", "count"),
                daily_revenue=("price", "sum"),
            )
            .reset_index()
        )

        # Encode category
        agg["category_encoded"] = self._cat_encoder.fit_transform(
            agg["product_category_name_english"].fillna("unknown")
        )

        # Temporal features
        agg["day_of_week"] = agg["date"].dt.dayofweek
        agg["month"] = agg["date"].dt.month
        agg["week_of_year"] = agg["date"].dt.isocalendar().week.astype(int)

        # Sort for lag/rolling
        agg = agg.sort_values(["product_id", "date"])

        # Lag features per product
        for lag in self.LAG_DAYS:
            agg[f"lag_{lag}"] = agg.groupby("product_id")["daily_units"].shift(lag)

        # Rolling features per product
        for window in self.ROLLING_WINDOWS:
            agg[f"rolling_mean_{window}"] = (
                agg.groupby("product_id")["daily_units"]
                .transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
            )
            if window == 7:
                agg[f"rolling_std_{window}"] = (
                    agg.groupby("product_id")["daily_units"]
                    .transform(lambda s: s.shift(1).rolling(window, min_periods=1).std().fillna(0))
                )

        agg = agg.dropna(subset=[f"lag_{self.LAG_DAYS[-1]}"])
        self._features_df = agg
        return agg

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, master_df: pd.DataFrame) -> None:
        """
        Train on the first TRAIN_SPLIT_RATIO of dates.
        """
        features_df = self.prepare_features(master_df)

        dates = sorted(features_df["date"].unique())
        split_idx = int(len(dates) * TRAIN_SPLIT_RATIO)
        split_date = dates[split_idx]

        train = features_df[features_df["date"] < split_date].copy()
        test = features_df[features_df["date"] >= split_date].copy()

        self._feature_cols = [
            "day_of_week", "month", "week_of_year",
            "category_encoded",
        ] + [f"lag_{l}" for l in self.LAG_DAYS] + [
            f"rolling_mean_{w}" for w in self.ROLLING_WINDOWS
        ] + ["rolling_std_7"]

        X_train = train[self._feature_cols].fillna(0)
        y_train = train["daily_units"]
        X_test = test[self._feature_cols].fillna(0)
        y_test = test["daily_units"]

        if _LGBM_AVAILABLE:
            self._model = lgb.LGBMRegressor(
                n_estimators=LGBM_N_ESTIMATORS,
                learning_rate=LGBM_LEARNING_RATE,
                num_leaves=LGBM_NUM_LEAVES,
                random_state=42,
                verbose=-1,
            )
        else:
            from sklearn.ensemble import GradientBoostingRegressor
            self._model = GradientBoostingRegressor(
                n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42
            )

        self._model.fit(X_train, y_train)
        self._train_df = train
        self._test_df = test

        print(f"[DemandForecaster] Trained on {len(train):,} rows, test on {len(test):,} rows.")

        metrics = self.evaluate()
        print(f"[DemandForecaster] MAE={metrics['mae']:.2f}, RMSE={metrics['rmse']:.2f}, MAPE={metrics['mape']:.2%}")

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(
        self,
        product_id: str,
        n_days: int = 30,
        event_multipliers: Optional[Dict[str, float]] = None,
    ) -> pd.DataFrame:
        """
        Generate n_days ahead forecast for a specific product.

        Returns DataFrame with: date, predicted_units, lower_bound, upper_bound.
        """
        if self._features_df is None or self._model is None:
            raise RuntimeError("Model not trained. Call train() first.")

        product_hist = self._features_df[
            self._features_df["product_id"] == product_id
        ].sort_values("date")

        if product_hist.empty:
            # Return zeros for unknown product
            future_dates = pd.date_range(
                start=self._features_df["date"].max() + pd.Timedelta(days=1),
                periods=n_days,
            )
            return pd.DataFrame(
                {
                    "date": future_dates,
                    "predicted_units": 0.0,
                    "lower_bound": 0.0,
                    "upper_bound": 0.0,
                }
            )

        last_date = product_hist["date"].max()
        category = self._product_cat_map.get(product_id, "unknown")

        # Initialise rolling buffer from historical data
        history_units = list(product_hist["daily_units"].values)

        future_rows = []
        for i in range(1, n_days + 1):
            pred_date = last_date + pd.Timedelta(days=i)

            lag_7 = history_units[-7] if len(history_units) >= 7 else np.mean(history_units)
            lag_14 = history_units[-14] if len(history_units) >= 14 else lag_7
            lag_28 = history_units[-28] if len(history_units) >= 28 else lag_7

            roll_7 = np.mean(history_units[-7:]) if len(history_units) >= 7 else np.mean(history_units)
            roll_28 = np.mean(history_units[-28:]) if len(history_units) >= 28 else np.mean(history_units)
            roll_std_7 = np.std(history_units[-7:]) if len(history_units) >= 7 else 0.0

            try:
                cat_enc = self._cat_encoder.transform([category])[0]
            except ValueError:
                cat_enc = 0

            features = {
                "day_of_week": pred_date.dayofweek,
                "month": pred_date.month,
                "week_of_year": pred_date.isocalendar()[1],
                "category_encoded": cat_enc,
                "lag_7": lag_7,
                "lag_14": lag_14,
                "lag_28": lag_28,
                "rolling_mean_7": roll_7,
                "rolling_mean_28": roll_28,
                "rolling_std_7": roll_std_7,
            }

            X = pd.DataFrame([features])[self._feature_cols].fillna(0)
            pred = float(self._model.predict(X)[0])
            pred = max(pred, 0)

            # Apply event multiplier if applicable
            if event_multipliers:
                for evt_cat, mult in event_multipliers.items():
                    if evt_cat.lower() in category.lower() or category.lower() in evt_cat.lower():
                        pred *= mult
                        break

            std_est = max(roll_std_7, pred * 0.15)  # at least 15% uncertainty
            future_rows.append(
                {
                    "date": pred_date,
                    "predicted_units": round(pred, 2),
                    "lower_bound": round(max(pred - 1.64 * std_est, 0), 2),
                    "upper_bound": round(pred + 1.64 * std_est, 2),
                }
            )
            history_units.append(pred)

        return pd.DataFrame(future_rows)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self) -> Dict[str, float]:
        """Compute MAE, RMSE, MAPE on the held-out test set."""
        if self._test_df is None or self._model is None:
            return {"mae": np.nan, "rmse": np.nan, "mape": np.nan}

        X_test = self._test_df[self._feature_cols].fillna(0)
        y_test = self._test_df["daily_units"].values
        preds = self._model.predict(X_test)

        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))

        # MAPE — ignore zero actuals
        mask = y_test > 0
        if mask.sum() > 0:
            mape = float(np.mean(np.abs((y_test[mask] - preds[mask]) / y_test[mask])))
        else:
            mape = np.nan

        return {"mae": mae, "rmse": rmse, "mape": mape}

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def plot_forecast(
        self,
        product_id: str,
        event_multipliers: Optional[Dict[str, float]] = None,
        save_path: Optional[Path] = None,
    ) -> plt.Figure:
        """
        Plot historical demand + 30-day forecast (with and without event multipliers).
        """
        if self._features_df is None:
            raise RuntimeError("Model not trained.")

        hist = (
            self._features_df[self._features_df["product_id"] == product_id]
            .sort_values("date")
            .tail(90)
        )
        forecast_base = self.predict(product_id, n_days=30)
        forecast_event = (
            self.predict(product_id, n_days=30, event_multipliers=event_multipliers)
            if event_multipliers
            else None
        )

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(hist["date"], hist["daily_units"], label="Historical", color="steelblue")
        ax.plot(forecast_base["date"], forecast_base["predicted_units"],
                label="Forecast (base)", color="orange", linestyle="--")
        ax.fill_between(
            forecast_base["date"],
            forecast_base["lower_bound"],
            forecast_base["upper_bound"],
            alpha=0.2, color="orange",
        )
        if forecast_event is not None:
            ax.plot(forecast_event["date"], forecast_event["predicted_units"],
                    label="Forecast (with event)", color="red", linestyle="--")

        ax.set_title(f"Demand Forecast — Product {product_id[:20]}")
        ax.set_xlabel("Date")
        ax.set_ylabel("Units")
        ax.legend()
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=120)
        return fig

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Optional[Path] = None) -> Path:
        save_path = path or (MODELS_DIR / "demand_forecaster.joblib")
        joblib.dump(
            {
                "model": self._model,
                "cat_encoder": self._cat_encoder,
                "feature_cols": self._feature_cols,
                "features_df": self._features_df,
                "product_cat_map": self._product_cat_map,
            },
            save_path,
        )
        print(f"[DemandForecaster] Saved to {save_path}")
        return save_path

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "DemandForecaster":
        load_path = path or (MODELS_DIR / "demand_forecaster.joblib")
        data = joblib.load(load_path)
        obj = cls()
        obj._model = data["model"]
        obj._cat_encoder = data["cat_encoder"]
        obj._feature_cols = data["feature_cols"]
        obj._features_df = data["features_df"]
        obj._product_cat_map = data.get("product_cat_map", {})
        print(f"[DemandForecaster] Loaded from {load_path}")
        return obj

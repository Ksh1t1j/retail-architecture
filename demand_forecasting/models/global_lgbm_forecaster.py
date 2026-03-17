"""
Global LightGBM Demand Forecaster
===================================
ONE model trained on ALL A/B-item series simultaneously.

Why global beats per-series:
  • Cross-series learning: "Diwali lifts electronics by 3x" is learned from
    thousands of electronics series, not just one SKU with limited history.
  • Handles new series: a new SKU gets reasonable forecasts on day 1 because
    the model has learned patterns for its category/price tier.
  • One training job: minutes, not days.
  • Better feature interactions: category × holiday × price_sensitivity
    can only be discovered with enough data — global model has it all.

Key design decisions:
  1. Series identity via FEATURES, not one-hot (avoids dimensionality explosion).
     Category, site, brand are target-encoded (mean demand).
  2. Log-transform on target (handles skew, normalises across scales).
  3. Stockout-flagged rows are EXCLUDED from training (censored demand).
  4. External signal multipliers are included as features at both train + predict.
  5. Point forecast (P50) + optional quantile models for P10/P90.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore", category=UserWarning)


# ─────────────────────────────────────────────────────────────────────────────
# Feature specification
# ─────────────────────────────────────────────────────────────────────────────

LAG_DAYS        = [1, 7, 14, 21, 28, 56, 84]
ROLLING_WINDOWS = [7, 14, 28, 84]
CATEGORICAL_COLS = ["site_id", "article_id", "category_l1", "category_l2",
                    "brand", "site_city_tier", "lifecycle_stage"]
TARGET_COL      = "units_sold"
DATE_COL        = "date"


# ─────────────────────────────────────────────────────────────────────────────
# Feature engineering
# ─────────────────────────────────────────────────────────────────────────────

class FeatureFactory:
    """
    Builds the model feature matrix from a long-format daily sales DataFrame.

    Input columns required:
        date, site_id, article_id, units_sold,
        category_l1, category_l2, brand (from product master),
        current_price, is_on_promo, promo_discount_pct,
        is_in_stock, days_of_cover,
        site_city_tier (1/2/3), lifecycle_stage,
        [optional] event_demand_multiplier, holiday_weight,
        [optional] pre_holiday_flag_7d, pre_holiday_flag_3d,
        [optional] weather_max_temp, weather_precipitation
    """

    def __init__(self):
        self._encoders: Dict[str, LabelEncoder] = {}
        self._target_means: Dict[str, pd.Series] = {}

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Full feature engineering pipeline (training time)."""
        df = df.copy().sort_values([DATE_COL])
        df = self._add_lag_features(df)
        df = self._add_rolling_features(df)
        df = self._add_calendar_features(df)
        df = self._encode_categoricals(df, fit=True)
        df = self._add_target_encoding(df, fit=True)
        df = self._add_cross_features(df)
        df = self._fill_na(df)
        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Feature engineering at inference time (no fit)."""
        df = df.copy().sort_values([DATE_COL])
        df = self._add_lag_features(df)
        df = self._add_rolling_features(df)
        df = self._add_calendar_features(df)
        df = self._encode_categoricals(df, fit=False)
        df = self._add_target_encoding(df, fit=False)
        df = self._add_cross_features(df)
        df = self._fill_na(df)
        return df

    # ── Lags ──────────────────────────────────────────────────────────────────
    def _add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.sort_values([DATE_COL])
        for lag in LAG_DAYS:
            df[f"lag_{lag}"] = (
                df.groupby(["site_id", "article_id"])[TARGET_COL]
                .shift(lag)
            )
        return df

    # ── Rolling stats ──────────────────────────────────────────────────────────
    def _add_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.sort_values([DATE_COL])
        grp = df.groupby(["site_id", "article_id"])[TARGET_COL]
        for w in ROLLING_WINDOWS:
            # shift(1) prevents data leakage
            rolled = grp.shift(1).rolling(w, min_periods=max(1, w // 2))
            df[f"rolling_mean_{w}"]  = rolled.mean().reset_index(level=[0, 1], drop=True)
            df[f"rolling_std_{w}"]   = rolled.std().reset_index(level=[0, 1], drop=True)
            df[f"rolling_max_{w}"]   = rolled.max().reset_index(level=[0, 1], drop=True)
        # Exponentially weighted mean
        df["ewm_mean"] = (
            grp.shift(1)
            .transform(lambda x: x.ewm(alpha=0.3, adjust=False).mean())
        )
        return df

    # ── Calendar ──────────────────────────────────────────────────────────────
    def _add_calendar_features(self, df: pd.DataFrame) -> pd.DataFrame:
        d = pd.to_datetime(df[DATE_COL])
        df["day_of_week"]    = d.dt.dayofweek
        df["day_of_month"]   = d.dt.day
        df["week_of_year"]   = d.dt.isocalendar().week.astype(int)
        df["month"]          = d.dt.month
        df["quarter"]        = d.dt.quarter
        df["is_weekend"]     = (d.dt.dayofweek >= 5).astype(int)
        df["is_month_start"] = (d.dt.day == 1).astype(int)
        df["is_month_end"]   = (d.dt.day == d.dt.days_in_month).astype(int)
        df["is_payday"]      = (
            (d.dt.day == 1) | (d.dt.day == 15) | (d.dt.day == d.dt.days_in_month)
        ).astype(int)
        return df

    # ── Label encoding ─────────────────────────────────────────────────────────
    def _encode_categoricals(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        for col in CATEGORICAL_COLS:
            if col not in df.columns:
                continue
            if fit:
                enc = LabelEncoder()
                df[f"{col}_enc"] = enc.fit_transform(
                    df[col].fillna("__unknown__").astype(str)
                )
                self._encoders[col] = enc
            else:
                enc = self._encoders.get(col)
                if enc is None:
                    df[f"{col}_enc"] = 0
                    continue
                known = set(enc.classes_)
                safe  = df[col].fillna("__unknown__").astype(str).apply(
                    lambda v: v if v in known else enc.classes_[0]
                )
                df[f"{col}_enc"] = enc.transform(safe)
        return df

    # ── Target encoding ────────────────────────────────────────────────────────
    def _add_target_encoding(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        """Mean-encode category and site (proxy for embedding)."""
        for col in ["category_l1", "category_l2", "site_id", "brand"]:
            if col not in df.columns:
                continue
            enc_col = f"{col}_target_mean"
            if fit:
                means = df.groupby(col)[TARGET_COL].mean()
                self._target_means[col] = means
                df[enc_col] = df[col].map(means).fillna(df[TARGET_COL].mean())
            else:
                means = self._target_means.get(col, pd.Series(dtype=float))
                global_mean = means.mean() if len(means) else 0.0
                df[enc_col] = df[col].map(means).fillna(global_mean)
        return df

    # ── Cross-features ─────────────────────────────────────────────────────────
    def _add_cross_features(self, df: pd.DataFrame) -> pd.DataFrame:
        # Payday × weekend (impulse buying moment)
        df["payday_weekend"] = (
            df.get("is_payday", 0) * df.get("is_weekend", 0)
        )
        # Price vs rolling mean (relative price position)
        if "current_price" in df.columns and "rolling_mean_28" in df.columns:
            df["price_vs_rolling"] = (
                df["current_price"] / df["rolling_mean_28"].replace(0, np.nan)
            ).fillna(1.0)
        # Event × category interaction (only meaningful for A items)
        if "event_demand_multiplier" in df.columns:
            df["event_x_lag7"] = (
                df["event_demand_multiplier"].fillna(1.0) * df.get("lag_7", 0).fillna(0)
            )
        return df

    # ── Fill NA ────────────────────────────────────────────────────────────────
    def _fill_na(self, df: pd.DataFrame) -> pd.DataFrame:
        lag_cols     = [c for c in df.columns if c.startswith("lag_")]
        rolling_cols = [c for c in df.columns if c.startswith("rolling_")]
        for c in lag_cols + rolling_cols + ["ewm_mean"]:
            if c in df.columns:
                df[c] = df[c].fillna(0)
        for c in ["event_demand_multiplier", "holiday_weight"]:
            if c in df.columns:
                df[c] = df[c].fillna(1.0)
        for c in ["pre_holiday_flag_7d", "pre_holiday_flag_3d",
                  "weather_max_temp", "weather_precipitation",
                  "is_in_stock", "promo_discount_pct"]:
            if c in df.columns:
                df[c] = df[c].fillna(0)
        return df

    @property
    def feature_cols(self) -> List[str]:
        """Return the expected feature column names (for model.fit)."""
        lag_feats     = [f"lag_{l}" for l in LAG_DAYS]
        rolling_feats = [f"rolling_{s}_{w}" for s in ["mean", "std", "max"]
                         for w in ROLLING_WINDOWS]
        calendar      = ["day_of_week", "day_of_month", "week_of_year",
                          "month", "quarter", "is_weekend", "is_month_start",
                          "is_month_end", "is_payday", "payday_weekend"]
        encoded       = [f"{c}_enc" for c in CATEGORICAL_COLS]
        target_enc    = [f"{c}_target_mean"
                         for c in ["category_l1", "category_l2", "site_id", "brand"]]
        external      = ["event_demand_multiplier", "holiday_weight",
                          "pre_holiday_flag_7d", "pre_holiday_flag_3d",
                          "weather_max_temp", "weather_precipitation"]
        price         = ["current_price", "is_on_promo", "promo_discount_pct",
                          "price_vs_rolling"]
        inventory     = ["is_in_stock", "days_of_cover"]
        cross         = ["payday_weekend", "event_x_lag7", "ewm_mean"]
        return (lag_feats + rolling_feats + calendar + encoded + target_enc
                + external + price + inventory + cross)


# ─────────────────────────────────────────────────────────────────────────────
# Forecaster
# ─────────────────────────────────────────────────────────────────────────────

class GlobalLGBMForecaster:
    """
    Global LightGBM forecaster for A/B items.

    Supports:
      • Point forecast (P50)
      • Quantile forecasts (P10, P90) via separate models
      • Event multiplier injection at inference time
      • Walk-forward backtesting
    """

    def __init__(
        self,
        n_estimators:   int   = 1000,
        learning_rate:  float = 0.05,
        num_leaves:     int   = 127,
        min_child_samples: int = 20,
        feature_fraction: float = 0.8,
        bagging_fraction: float = 0.8,
        bagging_freq:   int   = 5,
        quantiles:      List[float] = None,
        early_stopping: int   = 50,
    ):
        self.params_base = dict(
            objective       = "regression",
            metric          = "mae",
            n_estimators    = n_estimators,
            learning_rate   = learning_rate,
            num_leaves      = num_leaves,
            min_child_samples= min_child_samples,
            feature_fraction = feature_fraction,
            bagging_fraction = bagging_fraction,
            bagging_freq    = bagging_freq,
            n_jobs          = -1,
            verbose         = -1,
            random_state    = 42,
        )
        self.quantiles        = quantiles or [0.1, 0.9]
        self.early_stopping   = early_stopping

        self.feature_factory  = FeatureFactory()
        self._model_p50: Optional[lgb.LGBMRegressor] = None
        self._models_q:  Dict[float, lgb.LGBMRegressor] = {}
        self._feature_cols: List[str] = []
        self._log_transform: bool = True

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(
        self,
        train_df:    pd.DataFrame,
        val_df:      pd.DataFrame | None = None,
        segment:     str = "A",
        exclude_oos: bool = True,
    ) -> "GlobalLGBMForecaster":
        """
        Train the point forecast model (+ quantile models if configured).

        Parameters
        ----------
        train_df : pd.DataFrame
            Long-format daily (site × article) data with all feature columns.
        val_df : pd.DataFrame, optional
            Held-out validation set for early stopping.
        segment : "A" or "B"
            A = daily granularity, B = weekly (aggregate before calling).
        exclude_oos : bool
            If True, rows where is_in_stock == 0 are excluded from training
            (censored demand correction).
        """
        df = self.feature_factory.fit_transform(train_df)

        # Stockout exclusion (censored demand)
        if exclude_oos and "is_in_stock" in df.columns:
            n_before = len(df)
            df = df[df["is_in_stock"].fillna(1) > 0]
            print(f"  Stockout exclusion: removed {n_before - len(df):,} rows "
                  f"({100*(n_before-len(df))/n_before:.1f}%)")

        available = [c for c in self.feature_factory.feature_cols if c in df.columns]
        self._feature_cols = available

        X_train = df[available]
        y_train = df[TARGET_COL]
        if self._log_transform:
            y_train = np.log1p(y_train)

        callbacks = [lgb.early_stopping(self.early_stopping, verbose=False),
                     lgb.log_evaluation(period=100)]

        # ── P50 model ──────────────────────────────────────────────────────────
        self._model_p50 = lgb.LGBMRegressor(**self.params_base)
        if val_df is not None:
            val_feat = self.feature_factory.transform(val_df)
            X_val    = val_feat[[c for c in available if c in val_feat.columns]]
            y_val    = np.log1p(val_feat[TARGET_COL]) if self._log_transform \
                       else val_feat[TARGET_COL]
            self._model_p50.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                callbacks=callbacks,
            )
        else:
            self._model_p50.fit(X_train, y_train)

        # ── Quantile models ────────────────────────────────────────────────────
        for q in self.quantiles:
            q_params = {**self.params_base,
                        "objective": "quantile",
                        "alpha": q,
                        "metric": "quantile"}
            qm = lgb.LGBMRegressor(**q_params)
            qm.fit(X_train, y_train)
            self._models_q[q] = qm

        print(f"  Training complete. Features: {len(available)}, "
              f"Rows: {len(X_train):,}")
        return self

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict(
        self,
        df:                pd.DataFrame,
        event_multipliers: Dict[str, float] | None = None,
        return_quantiles:  bool = False,
    ) -> pd.DataFrame:
        """
        Generate forecasts for the given DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            Same schema as training data (with lag features for future dates
            filled from the last known actuals — recursive forecasting).
        event_multipliers : dict, optional
            {category: multiplier} overrides from the event impact graph.
            Applied AFTER model prediction (multiplicative adjustment).
        return_quantiles : bool
            If True, also return P10 and P90.

        Returns
        -------
        pd.DataFrame
            date, site_id, article_id, forecast_p50, [forecast_p10, forecast_p90]
        """
        if self._model_p50 is None:
            raise RuntimeError("Model not trained — call fit() first.")

        feat_df = self.feature_factory.transform(df)

        # Apply event multipliers into features before prediction
        if event_multipliers and "category_l1" in feat_df.columns:
            feat_df["event_demand_multiplier"] = feat_df["category_l1"].map(
                event_multipliers
            ).fillna(1.0)

        X = feat_df[[c for c in self._feature_cols if c in feat_df.columns]]

        raw_p50 = self._model_p50.predict(X)
        p50     = np.expm1(raw_p50) if self._log_transform else raw_p50
        p50     = np.maximum(p50, 0)

        result = pd.DataFrame({
            "date":        df[DATE_COL].values,
            "site_id":     df["site_id"].values,
            "article_id":  df["article_id"].values,
            "forecast_p50": p50,
        })

        # Apply event multiplier post-hoc (belt-and-suspenders)
        if event_multipliers and "category_l1" in df.columns:
            result["category_l1"] = df["category_l1"].values
            result["event_multiplier"] = result["category_l1"].map(
                event_multipliers
            ).fillna(1.0)
            result["forecast_p50"] *= result["event_multiplier"]
            result = result.drop(columns=["category_l1", "event_multiplier"])

        if return_quantiles and self._models_q:
            for q, qm in self._models_q.items():
                raw_q = qm.predict(X)
                pq    = np.expm1(raw_q) if self._log_transform else raw_q
                result[f"forecast_p{int(q*100)}"] = np.maximum(pq, 0)

        return result

    # ── Evaluation ────────────────────────────────────────────────────────────

    def evaluate(self, test_df: pd.DataFrame) -> Dict[str, float]:
        """
        Returns WAPE, Bias, and FA on the test set.
        These are the preferred metrics — NOT MAPE (undefined at zero).
        """
        pred = self.predict(test_df)
        merged = test_df.merge(pred, on=["date", "site_id", "article_id"])

        actual   = merged[TARGET_COL].values
        forecast = merged["forecast_p50"].values

        wape  = np.sum(np.abs(actual - forecast)) / np.sum(actual) if np.sum(actual) > 0 else np.nan
        bias  = (np.sum(forecast - actual) / np.sum(actual)) if np.sum(actual) > 0 else np.nan
        fa    = 1 - wape
        rmse  = np.sqrt(np.mean((actual - forecast) ** 2))

        metrics = {
            "WAPE":  round(float(wape),  4),
            "Bias":  round(float(bias),  4),
            "FA":    round(float(fa),    4),
            "RMSE":  round(float(rmse),  2),
            "N":     len(actual),
        }
        print(f"\n  Evaluation: WAPE={wape:.1%}, Bias={bias:+.1%}, FA={fa:.1%}")
        return metrics

    def backtest(
        self,
        df:          pd.DataFrame,
        n_splits:    int  = 4,
        horizon_days: int = 28,
    ) -> pd.DataFrame:
        """
        Walk-forward backtesting — the only valid way to evaluate a time series model.
        Trains on first n weeks, tests on next horizon_days, slides forward.
        """
        df = df.sort_values(DATE_COL)
        dates  = pd.to_datetime(df[DATE_COL])
        max_d  = dates.max()
        min_d  = dates.min()
        total_days = (max_d - min_d).days

        results = []
        split_size = (total_days - horizon_days) // n_splits

        for i in range(n_splits):
            train_end = min_d + pd.Timedelta(days=split_size * (i + 1))
            test_end  = train_end + pd.Timedelta(days=horizon_days)

            tr = df[dates <= train_end]
            te = df[(dates > train_end) & (dates <= test_end)]

            if len(te) == 0:
                continue

            # Train a fresh model for each fold
            fold_model = GlobalLGBMForecaster(**{k: v for k, v in {
                "n_estimators": self.params_base["n_estimators"],
                "learning_rate": self.params_base["learning_rate"],
                "num_leaves": self.params_base["num_leaves"],
            }.items()})
            fold_model.fit(tr)
            metrics = fold_model.evaluate(te)
            metrics["fold"] = i + 1
            metrics["train_end"] = str(train_end.date())
            metrics["test_end"]  = str(test_end.date())
            results.append(metrics)
            print(f"  Fold {i+1}: WAPE={metrics['WAPE']:.1%}, Bias={metrics['Bias']:+.1%}")

        return pd.DataFrame(results)

    def feature_importance(self, top_n: int = 30) -> pd.DataFrame:
        if self._model_p50 is None:
            return pd.DataFrame()
        imp = pd.DataFrame({
            "feature":    self._feature_cols,
            "importance": self._model_p50.feature_importances_,
        }).sort_values("importance", ascending=False).head(top_n)
        return imp

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._model_p50,       path / "model_p50.joblib")
        joblib.dump(self._models_q,        path / "models_quantile.joblib")
        joblib.dump(self.feature_factory,  path / "feature_factory.joblib")
        joblib.dump(self._feature_cols,    path / "feature_cols.joblib")
        print(f"  Model saved → {path}")

    @classmethod
    def load(cls, path: str | Path) -> "GlobalLGBMForecaster":
        path = Path(path)
        inst = cls.__new__(cls)
        inst._model_p50       = joblib.load(path / "model_p50.joblib")
        inst._models_q        = joblib.load(path / "models_quantile.joblib")
        inst.feature_factory  = joblib.load(path / "feature_factory.joblib")
        inst._feature_cols    = joblib.load(path / "feature_cols.joblib")
        inst._log_transform   = True
        print(f"  Model loaded ← {path}")
        return inst

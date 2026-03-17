"""
Two-Part (Hurdle) Model — Best for Lumpy + High-Volume Spikes
=============================================================
Separates the lumpy demand problem into two questions:

  Part 1: WILL demand occur?    → Binary classifier (XGBoost / LightGBM)
  Part 2: HOW MUCH when it does? → Conditional regression (LightGBM log-normal)

  E[demand] = P(demand > 0 | X) × E[demand | demand > 0, X]

This is the correct statistical approach because:
  • A single model tries to jointly model occurrence + size → poor fit for both
  • Part 1 can use different features than Part 2 (leading indicators vs size drivers)
  • Uncertainty can be separately quantified for each part

Example:
  • A bulk order of 500 units arriving once a month
  • P(demand > 0) ≈ 0.03  (3% of days)
  • E[demand | demand > 0] ≈ 500 units
  • E[demand any day] = 0.03 × 500 = 15 units/day

  Croston/SBA: attempts to estimate 15 directly from lumpy history → unreliable
  Two-Part: estimates each component cleanly → much more reliable
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import TimeSeriesSplit


class SpikeCleaner:
    """
    Step 0 before fitting any model: detect and classify spikes.

    Spikes are classified as:
      REAL  — aligned with a known event (promo, holiday, external signal)
              → keep in training + add event covariate
      NOISE — isolated anomaly with no corresponding event
              → winsorise / replace with rolling median
    """

    def __init__(
        self,
        iqr_multiplier:     float = 3.0,   # threshold: Q3 + k×IQR
        seasonal_window:    int   = 4,     # compare to same period k weeks ago
        min_series_length:  int   = 28,    # minimum length for spike detection
    ):
        self.iqr_mult   = iqr_multiplier
        self.seas_win   = seasonal_window
        self.min_len    = min_series_length

    def detect(self, series: pd.Series, event_dates: List = None) -> pd.Series:
        """
        Returns boolean mask where True = spike detected.
        series: pd.Series with DatetimeIndex.
        event_dates: list of known event dates (promos, holidays).
        """
        if len(series) < self.min_len:
            return pd.Series(False, index=series.index)

        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        upper = Q3 + self.iqr_mult * IQR

        spike_mask = series > upper
        return spike_mask

    def clean(
        self,
        series:      pd.Series,
        event_dates: List = None,
        strategy:    str  = "rolling_median",  # or "winsorise"
    ) -> Tuple[pd.Series, pd.Series]:
        """
        Returns (cleaned_series, spike_flag_series).
        Real spikes are kept; noise spikes are replaced.
        """
        spike_mask = self.detect(series, event_dates)
        cleaned    = series.copy()
        event_set  = set(event_dates) if event_dates else set()

        for idx in series[spike_mask].index:
            is_real = idx in event_set

            if not is_real:
                # Replace noise spike with rolling median (28-day lookback)
                window_start = max(0, series.index.get_loc(idx) - 28)
                window_end   = series.index.get_loc(idx)
                window_vals  = series.iloc[window_start:window_end]
                replacement  = window_vals.median()
                if strategy == "winsorise":
                    Q3  = series.quantile(0.75)
                    IQR = series.quantile(0.75) - series.quantile(0.25)
                    replacement = Q3 + 1.5 * IQR
                cleaned.iloc[series.index.get_loc(idx)] = replacement

        spike_series = spike_mask.astype(int)
        return cleaned, spike_series


class TwoPartModel:
    """
    Two-part (Hurdle) model for lumpy demand forecasting.

    Both parts share a common feature set but are trained separately:
      • occurrence_model: LightGBM binary classifier → P(demand > 0)
      • size_model:       LightGBM regressor on log(demand) → E[demand | demand > 0]

    Features must be pre-computed (lags, rolling stats, calendar, external signals).
    See GlobalLGBMForecaster.FeatureFactory for the feature pipeline.
    """

    def __init__(
        self,
        # Occurrence model params
        occ_n_estimators:    int   = 500,
        occ_learning_rate:   float = 0.05,
        occ_num_leaves:      int   = 63,
        occ_min_child:       int   = 10,
        # Size model params
        size_n_estimators:   int   = 500,
        size_learning_rate:  float = 0.05,
        size_num_leaves:     int   = 63,
        size_min_child:      int   = 5,
        # Training options
        calibrate_occurrence: bool = True,   # Platt scaling on classifier
        log_transform_size:   bool = True,
        early_stopping:       int  = 40,
    ):
        self._occ_params = dict(
            objective="binary", metric="binary_logloss",
            n_estimators=occ_n_estimators, learning_rate=occ_learning_rate,
            num_leaves=occ_num_leaves, min_child_samples=occ_min_child,
            n_jobs=-1, verbose=-1, random_state=42,
        )
        self._size_params = dict(
            objective="regression", metric="mae",
            n_estimators=size_n_estimators, learning_rate=size_learning_rate,
            num_leaves=size_num_leaves, min_child_samples=size_min_child,
            n_jobs=-1, verbose=-1, random_state=42,
        )
        self.calibrate_occurrence = calibrate_occurrence
        self.log_transform_size   = log_transform_size
        self.early_stopping       = early_stopping

        self._occ_model:  Optional[lgb.LGBMClassifier]   = None
        self._size_model: Optional[lgb.LGBMRegressor]    = None
        self._feature_cols: List[str] = []

        self.spike_cleaner = SpikeCleaner()

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(
        self,
        train_df:     pd.DataFrame,
        feature_cols: List[str],
        target_col:   str  = "units_sold",
        val_df:       Optional[pd.DataFrame] = None,
        event_dates:  Optional[List] = None,
    ) -> "TwoPartModel":
        """
        Train occurrence + size models.

        Parameters
        ----------
        train_df : pd.DataFrame
            Long-format dataframe with feature_cols + target_col.
        feature_cols : list
            Pre-computed feature columns (from FeatureFactory).
        target_col : str
            Demand column name.
        val_df : pd.DataFrame, optional
            Validation set (for early stopping).
        event_dates : list, optional
            Known event dates (for spike classification).
        """
        self._feature_cols = feature_cols

        df = train_df.copy()

        # ── Occurrence model ──────────────────────────────────────────────────
        df["_has_demand"] = (df[target_col] > 0).astype(int)

        X_occ = df[feature_cols]
        y_occ = df["_has_demand"]

        occ_clf = lgb.LGBMClassifier(**self._occ_params)

        if val_df is not None:
            val_feat  = val_df.copy()
            val_feat["_has_demand"] = (val_feat[target_col] > 0).astype(int)
            X_val = val_feat[feature_cols]
            y_val = val_feat["_has_demand"]
            occ_clf.fit(
                X_occ, y_occ,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(self.early_stopping, verbose=False),
                           lgb.log_evaluation(period=200)],
            )
        else:
            occ_clf.fit(X_occ, y_occ)

        # Platt scaling for probability calibration
        if self.calibrate_occurrence:
            self._occ_model = CalibratedClassifierCV(occ_clf, cv="prefit")
            self._occ_model.fit(X_occ, y_occ)
        else:
            self._occ_model = occ_clf

        print(f"  Occurrence model: "
              f"{y_occ.mean():.1%} positive rate, "
              f"{feature_cols.__len__()} features")

        # ── Size model (train ONLY on non-zero demand rows) ───────────────────
        nonzero_df = df[df[target_col] > 0].copy()

        X_size = nonzero_df[feature_cols]
        y_size = nonzero_df[target_col]
        if self.log_transform_size:
            y_size = np.log1p(y_size)

        self._size_model = lgb.LGBMRegressor(**self._size_params)

        if val_df is not None:
            val_nz   = val_feat[val_feat[target_col] > 0]
            if len(val_nz) > 0:
                X_val_s = val_nz[feature_cols]
                y_val_s = (np.log1p(val_nz[target_col])
                           if self.log_transform_size
                           else val_nz[target_col])
                self._size_model.fit(
                    X_size, y_size,
                    eval_set=[(X_val_s, y_val_s)],
                    callbacks=[lgb.early_stopping(self.early_stopping, verbose=False),
                               lgb.log_evaluation(period=200)],
                )
            else:
                self._size_model.fit(X_size, y_size)
        else:
            self._size_model.fit(X_size, y_size)

        print(f"  Size model: {len(nonzero_df):,} non-zero rows")
        return self

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict(
        self,
        df:                   pd.DataFrame,
        return_components:    bool = False,
        return_quantiles:     bool = False,
        event_multipliers:    Optional[Dict[str, float]] = None,
    ) -> pd.DataFrame:
        """
        Generate two-part forecasts.

        Returns
        -------
        pd.DataFrame
            Columns: forecast_p50, [p_occurrence, expected_size_given_demand],
                     [forecast_p10, forecast_p90]
        """
        if self._occ_model is None or self._size_model is None:
            raise RuntimeError("Call fit() first.")

        X = df[[c for c in self._feature_cols if c in df.columns]]

        # Part 1: P(demand > 0)
        p_occ = self._occ_model.predict_proba(X)[:, 1]  # probability of demand

        # Part 2: E[demand | demand > 0]
        raw_size = self._size_model.predict(X)
        cond_size = np.expm1(raw_size) if self.log_transform_size else raw_size
        cond_size = np.maximum(cond_size, 0.0)

        # Combined forecast
        forecast = p_occ * cond_size

        # Apply event multipliers post-hoc if provided
        if event_multipliers and "category_l1" in df.columns:
            multiplier_vec = df["category_l1"].map(event_multipliers).fillna(1.0).values
            # For demand spikes from events: boost occurrence probability too
            p_occ_adj    = np.clip(p_occ * np.sqrt(multiplier_vec), 0, 1)
            cond_size_adj = cond_size * multiplier_vec
            forecast      = p_occ_adj * cond_size_adj

        result = pd.DataFrame({"forecast_p50": forecast})

        if return_components:
            result["p_occurrence"]       = p_occ
            result["expected_size"]      = cond_size

        if return_quantiles:
            # Approximate quantiles via beta (occurrence) × log-normal (size)
            p10, p90 = self._compute_quantiles(p_occ, cond_size)
            result["forecast_p10"] = p10
            result["forecast_p90"] = p90

        return result

    def _compute_quantiles(
        self,
        p_occ:     np.ndarray,
        cond_size: np.ndarray,
        n_samples: int = 1000,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Monte Carlo quantile estimation for the two-part model.
        Samples occurrence from Bernoulli(p_occ) × log-normal(cond_size, σ).
        """
        N  = len(p_occ)
        σ  = 0.5  # log-normal dispersion (calibrate on held-out set in production)

        # Sample occurrence × size
        samples = np.random.binomial(1, p_occ[:, None], (N, n_samples)) * \
                  np.random.lognormal(
                      np.log(np.maximum(cond_size[:, None], 1e-6)), σ, (N, n_samples)
                  )

        p10 = np.percentile(samples, 10, axis=1)
        p90 = np.percentile(samples, 90, axis=1)
        return np.maximum(p10, 0), np.maximum(p90, 0)

    # ── Evaluation ────────────────────────────────────────────────────────────

    def evaluate(
        self,
        test_df:     pd.DataFrame,
        target_col:  str = "units_sold",
    ) -> Dict[str, float]:
        """
        Evaluate both parts separately + combined.
        """
        X    = test_df[[c for c in self._feature_cols if c in test_df.columns]]
        y    = test_df[target_col].values
        y_bin = (y > 0).astype(int)

        # Occurrence metrics
        p_occ = self._occ_model.predict_proba(X)[:, 1]
        auc   = roc_auc_score(y_bin, p_occ) if y_bin.sum() > 0 else np.nan
        ap    = average_precision_score(y_bin, p_occ) if y_bin.sum() > 0 else np.nan

        # Size metrics (non-zero only)
        nonzero   = y > 0
        size_pred = self._size_model.predict(X[nonzero])
        size_pred = np.expm1(size_pred) if self.log_transform_size else size_pred
        size_act  = y[nonzero]
        size_wape = (np.abs(size_act - size_pred).sum() /
                     size_act.sum()) if size_act.sum() > 0 else np.nan

        # Combined forecast metrics
        pred  = self.predict(test_df)
        wape  = (np.abs(y - pred["forecast_p50"].values).sum() /
                 np.maximum(y.sum(), 1e-6))
        bias  = (pred["forecast_p50"].values.sum() - y.sum()) / np.maximum(y.sum(), 1e-6)

        return {
            "Occurrence_AUC":  round(float(auc),       4),
            "Occurrence_AP":   round(float(ap),        4),
            "Size_WAPE":       round(float(size_wape), 4),
            "Combined_WAPE":   round(float(wape),      4),
            "Combined_Bias":   round(float(bias),      4),
            "Combined_FA":     round(1 - float(wape),  4),
            "N_total":         len(y),
            "N_nonzero":       int(nonzero.sum()),
        }

    def feature_importance(self) -> pd.DataFrame:
        """Returns combined feature importance from both models."""
        rows = []
        if self._occ_model is not None:
            try:
                imp = getattr(self._occ_model, "feature_importances_", None)
                if imp is None and hasattr(self._occ_model, "estimator"):
                    imp = self._occ_model.estimator.feature_importances_
                if imp is not None:
                    for feat, score in zip(self._feature_cols, imp):
                        rows.append({"feature": feat, "model": "occurrence", "importance": score})
            except Exception:
                pass

        if self._size_model is not None:
            imp = self._size_model.feature_importances_
            for feat, score in zip(self._feature_cols, imp):
                rows.append({"feature": feat, "model": "size", "importance": score})

        return (pd.DataFrame(rows)
                .groupby("feature")["importance"].sum()
                .sort_values(ascending=False)
                .reset_index())

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._occ_model,    p / "occurrence_model.joblib")
        joblib.dump(self._size_model,   p / "size_model.joblib")
        joblib.dump(self._feature_cols, p / "feature_cols.joblib")

    @classmethod
    def load(cls, path: str | Path) -> "TwoPartModel":
        p    = Path(path)
        inst = cls.__new__(cls)
        inst._occ_model    = joblib.load(p / "occurrence_model.joblib")
        inst._size_model   = joblib.load(p / "size_model.joblib")
        inst._feature_cols = joblib.load(p / "feature_cols.joblib")
        inst.log_transform_size   = True
        inst.calibrate_occurrence = True
        inst.spike_cleaner = SpikeCleaner()
        return inst

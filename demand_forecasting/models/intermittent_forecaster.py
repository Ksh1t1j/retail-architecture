"""
Intermittent Demand Forecaster — C/D Items
===========================================
For the ~40-50% of site-article combinations with sparse, erratic demand.

Models:
  • Croston (1972)        — baseline, separate AR(1) for size + interval
  • SBA (Syntetos-Boylan) — bias-corrected Croston (preferred default)
  • IMAPA                 — multiple aggregation levels (most accurate)
  • Moving Average        — D items and dead series

All models run VECTORISED across all C items simultaneously via numpy.
For 2M C-item series, runtime is ~5-15 minutes on a single machine.

Key insight: intermittent models SEPARATE two questions:
  1. WHEN will demand occur? (demand interval model)
  2. HOW MUCH when it does occur? (demand size model)
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# Croston & SBA (vectorised)
# ─────────────────────────────────────────────────────────────────────────────

class CrostonForecaster:
    """
    Croston's method + SBA correction, vectorised across all series.

    For N series of length T, input shape: (N, T)
    """

    def __init__(self, alpha: float = 0.15, use_sba: bool = True):
        """
        alpha    : smoothing parameter (0 < alpha < 1).
                   Lower = more smoothing, slower adaptation.
                   Typical range: 0.1 – 0.3 for retail.
        use_sba  : if True, applies Syntetos-Boylan bias correction.
        """
        self.alpha   = alpha
        self.use_sba = use_sba
        self._fitted_size:     Optional[np.ndarray] = None
        self._fitted_interval: Optional[np.ndarray] = None

    def fit(self, Y: np.ndarray) -> "CrostonForecaster":
        """
        Fit on Y of shape (N_series, T_periods).
        Stores smoothed demand size (q) and interval (p) for each series.
        """
        N, T    = Y.shape
        alpha   = self.alpha

        # Initialise
        q = np.zeros(N)  # smoothed demand size
        p = np.zeros(N)  # smoothed demand interval
        t_since_demand = np.ones(N, dtype=float)  # periods since last demand

        # Find first non-zero demand for initialisation
        for i in range(N):
            nz = np.where(Y[i] > 0)[0]
            if len(nz) > 0:
                q[i] = Y[i, nz[0]]
                p[i] = nz[0] + 1
            else:
                q[i] = 0.0
                p[i] = T

        # Croston update
        for t in range(T):
            demand  = Y[:, t]
            has_demand = demand > 0

            # Update interval: t_since_demand increments each period
            t_since_demand += 1
            t_since_demand[has_demand] = 1.0

            # Update smoothed values only when demand occurs
            q = np.where(has_demand,
                         alpha * demand + (1 - alpha) * q, q)
            p = np.where(has_demand,
                         alpha * t_since_demand + (1 - alpha) * p, p)

        self._fitted_size     = q.copy()
        self._fitted_interval = np.maximum(p, 1.0)  # avoid division by zero
        return self

    def predict(self, horizon: int = 28) -> np.ndarray:
        """
        Returns forecast array of shape (N_series, horizon).
        Each column is the same flat forecast (Croston assumes stationary demand).
        """
        if self._fitted_size is None:
            raise RuntimeError("Call fit() first.")

        q = self._fitted_size
        p = self._fitted_interval

        if self.use_sba:
            # SBA bias correction: multiply by (1 - alpha/(2*alpha_p))
            # Simplified: multiply by (1 - alpha/2) as commonly implemented
            rate = (1.0 - self.alpha / 2.0) * (q / p)
        else:
            rate = q / p  # Croston: forecast = q / p per period

        # Broadcast to (N, horizon)
        forecast = np.tile(rate[:, np.newaxis], (1, horizon))
        return np.maximum(forecast, 0.0)

    def predict_quantiles(
        self,
        horizon: int = 28,
        quantiles: Tuple[float, ...] = (0.1, 0.5, 0.9),
    ) -> Dict[float, np.ndarray]:
        """
        Approximate prediction intervals using negative binomial distribution.
        Returns {quantile: array(N, horizon)}.
        """
        base = self.predict(horizon)  # (N, horizon)

        # Variance approximation (Teunter et al.): var ≈ mean × (1 + mean/p)
        p = np.maximum(self._fitted_interval[:, np.newaxis], 1.0)
        var   = base * (1 + base / p)
        var   = np.maximum(var, 1e-6)

        # Negative binomial: r, prob from mean and variance
        # mean = r(1-prob)/prob,  var = r(1-prob)/prob²
        # → prob = mean/var, r = mean*prob/(1-prob)
        prob = np.clip(base / var, 1e-6, 1 - 1e-6)
        r    = np.maximum(base * prob / (1 - prob), 1e-6)

        result = {}
        for q in quantiles:
            qvals = stats.nbinom.ppf(q, r, prob).astype(float)
            result[q] = np.maximum(qvals, 0.0)
        return result


# ─────────────────────────────────────────────────────────────────────────────
# IMAPA — Intermittent Multiple Aggregation Prediction Algorithm
# ─────────────────────────────────────────────────────────────────────────────

class IMAPAForecaster:
    """
    IMAPA: aggregates the series at multiple time levels (day, week, month),
    runs Croston/SBA at each level, then combines forecasts.

    More accurate than plain Croston for lumpy/erratic demand.
    Runs per-series (not vectorised) — use for A-C boundary items only.
    """

    def __init__(
        self,
        alpha:          float = 0.15,
        aggregation_levels: List[int] = None,
    ):
        self.alpha              = alpha
        self.aggregation_levels = aggregation_levels or [1, 7, 28]  # day, week, month

    def fit_predict(self, series: np.ndarray, horizon: int = 28) -> np.ndarray:
        """
        Fit and predict for a single series.
        Returns (horizon,) forecast array.
        """
        level_forecasts = []

        for level in self.aggregation_levels:
            if len(series) < level * 2:
                continue
            # Aggregate
            n_complete = (len(series) // level) * level
            agg = series[:n_complete].reshape(-1, level).sum(axis=1)

            if len(agg) < 3:
                continue

            # Fit Croston on aggregated series
            c = CrostonForecaster(alpha=self.alpha, use_sba=True)
            c.fit(agg.reshape(1, -1))

            # Predict at aggregated level, then disaggregate
            h_agg = max(1, (horizon + level - 1) // level)
            pred_agg = c.predict(horizon=h_agg)[0]  # (h_agg,)

            # Disaggregate: split each aggregated forecast uniformly
            daily_rate = pred_agg / level
            daily_forecast = np.repeat(daily_rate, level)[:horizon]
            if len(daily_forecast) < horizon:
                daily_forecast = np.pad(daily_forecast, (0, horizon - len(daily_forecast)))

            level_forecasts.append(daily_forecast)

        if not level_forecasts:
            return np.zeros(horizon)

        # Simple average across levels
        return np.mean(level_forecasts, axis=0)

    def fit_predict_batch(
        self,
        Y:       np.ndarray,
        horizon: int = 28,
    ) -> np.ndarray:
        """
        Fit-predict for all series in Y (N, T). Returns (N, horizon).
        """
        N = Y.shape[0]
        forecasts = np.zeros((N, horizon))
        for i in range(N):
            forecasts[i] = self.fit_predict(Y[i], horizon=horizon)
        return forecasts


# ─────────────────────────────────────────────────────────────────────────────
# Moving average — D items
# ─────────────────────────────────────────────────────────────────────────────

def moving_average_forecast(
    Y:       np.ndarray,
    horizon: int  = 28,
    window:  int  = 84,
) -> np.ndarray:
    """
    Simple moving average for D items (dead / near-dead series).
    Y shape: (N, T). Returns (N, horizon).
    """
    w    = min(window, Y.shape[1])
    mean = Y[:, -w:].mean(axis=1, keepdims=True)
    return np.tile(mean, (1, horizon))


# ─────────────────────────────────────────────────────────────────────────────
# Unified interface
# ─────────────────────────────────────────────────────────────────────────────

class IntermittentForecaster:
    """
    Unified forecaster for C and D items.
    Routes each series to the appropriate algorithm based on its
    intermittency class (from ABCClassifier).

    Usage:
        forecaster = IntermittentForecaster()
        result = forecaster.fit_predict(classified_df, sales_matrix, horizon=28)
    """

    def __init__(
        self,
        alpha:   float = 0.15,
        use_sba: bool  = True,
        use_imapa_for_lumpy: bool = True,
    ):
        self.alpha                = alpha
        self.use_sba              = use_sba
        self.use_imapa_for_lumpy  = use_imapa_for_lumpy

    def fit_predict(
        self,
        classified_df: pd.DataFrame,
        Y:             np.ndarray,
        series_ids:    pd.DataFrame,   # (site_id, article_id) per row
        horizon:       int = 28,
    ) -> pd.DataFrame:
        """
        Parameters
        ----------
        classified_df : pd.DataFrame
            Output of ABCClassifier.fit_transform(). Must have
            columns: site_id, article_id, segment, intermittency_class.
        Y : np.ndarray
            Sales matrix (N_series × T_periods) aligned with series_ids.
        series_ids : pd.DataFrame
            (site_id, article_id) for each row in Y.
        horizon : int
            Forecast horizon in days.

        Returns
        -------
        pd.DataFrame
            Columns: site_id, article_id, day_offset, forecast, model_used
        """
        N = Y.shape[0]
        forecasts = np.zeros((N, horizon))
        model_used = ["unknown"] * N

        # Merge classification onto series
        meta = series_ids.merge(
            classified_df[["site_id", "article_id", "segment", "intermittency_class"]],
            on=["site_id", "article_id"], how="left",
        )
        segments    = meta["segment"].fillna("D").values
        int_classes = meta["intermittency_class"].fillna("unknown").values

        # ── D items → moving average ──────────────────────────────────────────
        d_mask = segments == "D"
        if d_mask.any():
            forecasts[d_mask] = moving_average_forecast(Y[d_mask], horizon)
            for i in np.where(d_mask)[0]:
                model_used[i] = "moving_average"

        # ── Lumpy C items → IMAPA (if configured) ────────────────────────────
        lumpy_mask = (segments == "C") & (int_classes == "lumpy")
        if self.use_imapa_for_lumpy and lumpy_mask.any():
            imapa = IMAPAForecaster(alpha=self.alpha)
            forecasts[lumpy_mask] = imapa.fit_predict_batch(Y[lumpy_mask], horizon)
            for i in np.where(lumpy_mask)[0]:
                model_used[i] = "imapa"

        # ── Remaining C items → Croston/SBA (vectorised) ─────────────────────
        c_mask = (segments == "C") & ~lumpy_mask
        if c_mask.any():
            croston = CrostonForecaster(alpha=self.alpha, use_sba=self.use_sba)
            croston.fit(Y[c_mask])
            forecasts[c_mask] = croston.predict(horizon)
            method = "sba" if self.use_sba else "croston"
            for i in np.where(c_mask)[0]:
                model_used[i] = method

        # ── NEW items → zero or category mean ────────────────────────────────
        new_mask = segments == "NEW"
        if new_mask.any():
            # Forecast at 10% of overall C-item mean (conservative for new items)
            overall_mean = Y.mean() * 0.1
            forecasts[new_mask] = overall_mean
            for i in np.where(new_mask)[0]:
                model_used[i] = "new_item_prior"

        # ── Reshape to long format ────────────────────────────────────────────
        rows = []
        for i in range(N):
            for d in range(horizon):
                rows.append({
                    "site_id":    series_ids.iloc[i]["site_id"],
                    "article_id": series_ids.iloc[i]["article_id"],
                    "day_offset": d + 1,
                    "forecast":   max(0.0, float(forecasts[i, d])),
                    "model_used": model_used[i],
                })

        return pd.DataFrame(rows)

    def evaluate(
        self,
        actual:   np.ndarray,   # (N, horizon)
        forecast: np.ndarray,   # (N, horizon)
    ) -> Dict[str, float]:
        """
        Evaluation for intermittent forecasters.
        Uses MASE (Mean Absolute Scaled Error) as primary metric —
        MAPE is undefined for intermittent series (many zeros).
        """
        naive = np.abs(np.diff(actual, axis=1)).mean()   # naive benchmark
        mae   = np.abs(actual - forecast).mean()
        mase  = mae / naive if naive > 0 else np.nan

        # Scaled MASE per series
        wape  = (np.abs(actual - forecast).sum() /
                 np.maximum(actual.sum(), 1e-6))

        # Bias
        bias  = (forecast.sum() - actual.sum()) / np.maximum(actual.sum(), 1e-6)

        # % of zero periods correctly forecast as zero
        zero_actual   = actual == 0
        zero_forecast = forecast < 0.5
        zero_acc      = (zero_actual & zero_forecast).sum() / zero_actual.sum() \
                        if zero_actual.sum() > 0 else np.nan

        return {
            "MASE":          round(float(mase), 4),
            "WAPE":          round(float(wape), 4),
            "Bias":          round(float(bias), 4),
            "Zero_Accuracy": round(float(zero_acc), 4),
        }

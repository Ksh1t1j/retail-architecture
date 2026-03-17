"""
Demand Forecast Evaluation Metrics
=====================================
Primary metrics: WAPE, Bias, FA — NOT MAPE.

Why NOT MAPE:
  • Undefined when actual = 0 (common in retail — intermittent demand)
  • Asymmetric: over-forecast of 100% → error of 100%;
    under-forecast of 100% → error of infinity
  • Biased towards forecasting low values
  • Gives equal weight to a 1-unit SKU and a 1M-unit SKU

Preferred metric suite:
  WAPE  — aggregate accuracy, handles zeros, comparable across scales
  Bias  — direction of error (positive = over-forecast, negative = under)
  FA    — 1 - WAPE, easy to communicate to business ("75% accurate")
  MASE  — for intermittent series where WAPE is also problematic
  CRPS  — for probabilistic forecasts (P10/P50/P90 evaluation)
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd


def wape(actual: np.ndarray, forecast: np.ndarray) -> float:
    """
    Weighted Absolute Percentage Error.
    WAPE = Σ|actual - forecast| / Σ actual
    Range: 0 (perfect) to ∞.  Target < 0.30 for A items, < 0.50 for B.
    """
    denom = np.sum(np.abs(actual))
    return float(np.sum(np.abs(actual - forecast)) / denom) if denom > 0 else np.nan


def bias(actual: np.ndarray, forecast: np.ndarray) -> float:
    """
    Signed percentage error.
    Positive = over-forecast (risk: excess stock).
    Negative = under-forecast (risk: stockout).
    Target: -0.03 to +0.03 (within ±3%).
    """
    denom = np.sum(np.abs(actual))
    return float(np.sum(forecast - actual) / denom) if denom > 0 else np.nan


def forecast_accuracy(actual: np.ndarray, forecast: np.ndarray) -> float:
    """FA = 1 - WAPE. Business-friendly representation."""
    return 1.0 - wape(actual, forecast)


def mase(actual: np.ndarray, forecast: np.ndarray, seasonality: int = 1) -> float:
    """
    Mean Absolute Scaled Error.
    Scales MAE by the in-sample naive forecast error (seasonal walk-forward).
    Preferred for intermittent series where WAPE breaks down.

    mase < 1  → better than naive  (good)
    mase = 1  → same as naive      (baseline)
    mase > 1  → worse than naive   (bad)
    """
    mae   = np.mean(np.abs(actual - forecast))
    naive = np.mean(np.abs(np.diff(actual, n=seasonality)))
    return float(mae / naive) if naive > 0 else np.nan


def crps(
    actual:    np.ndarray,
    q10:       np.ndarray,
    q50:       np.ndarray,
    q90:       np.ndarray,
) -> float:
    """
    Continuous Ranked Probability Score — measures calibration of prediction
    intervals. Lower is better.

    Approximated via pinball loss at three quantiles.
    """
    def pinball(y: np.ndarray, q_hat: np.ndarray, q: float) -> float:
        err = y - q_hat
        return float(np.mean(np.where(err >= 0, q * err, (q - 1) * err)))

    return float(
        (pinball(actual, q10, 0.1) +
         pinball(actual, q50, 0.5) +
         pinball(actual, q90, 0.9)) / 3
    )


def interval_coverage(
    actual: np.ndarray,
    lower:  np.ndarray,
    upper:  np.ndarray,
) -> float:
    """
    % of actual values that fall within [lower, upper].
    For a 80% PI (P10-P90), target ≈ 0.80.
    """
    covered = (actual >= lower) & (actual <= upper)
    return float(covered.mean())


def evaluate_full(
    results_df: pd.DataFrame,
    actual_col:   str = "actual",
    forecast_col: str = "forecast_p50",
    q10_col:      Optional[str] = None,
    q90_col:      Optional[str] = None,
    group_by:     Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Comprehensive evaluation, optionally grouped by segment / category / region.

    Parameters
    ----------
    results_df : pd.DataFrame
        Must contain actual and forecast columns.
    group_by : list of str, optional
        e.g. ["segment", "category_l1"] to get per-group metrics.

    Returns
    -------
    pd.DataFrame
        One row per group (or one row total if no grouping).
    """
    def _eval_group(df: pd.DataFrame) -> Dict[str, float]:
        act  = df[actual_col].values.astype(float)
        fct  = df[forecast_col].values.astype(float)
        out  = {
            "WAPE":  wape(act, fct),
            "Bias":  bias(act, fct),
            "FA":    forecast_accuracy(act, fct),
            "MASE":  mase(act, fct),
            "N":     len(act),
            "Actual_Total":   float(act.sum()),
            "Forecast_Total": float(fct.sum()),
        }
        if q10_col and q90_col and q10_col in df.columns:
            out["PI_Coverage"] = interval_coverage(
                act, df[q10_col].values, df[q90_col].values
            )
            out["CRPS"] = crps(act, df[q10_col].values, fct, df[q90_col].values)
        return out

    if not group_by:
        return pd.DataFrame([_eval_group(results_df)])

    rows = []
    for keys, grp in results_df.groupby(group_by):
        row = _eval_group(grp)
        if isinstance(keys, tuple):
            for col, val in zip(group_by, keys):
                row[col] = val
        else:
            row[group_by[0]] = keys
        rows.append(row)

    return pd.DataFrame(rows).sort_values("WAPE")


def print_scorecard(metrics_df: pd.DataFrame) -> None:
    """Pretty-print a metrics DataFrame."""
    print("\n" + "=" * 75)
    print("  DEMAND FORECAST SCORECARD")
    print("=" * 75)
    display_cols = [c for c in ["segment", "category_l1", "N",
                                 "WAPE", "Bias", "FA", "MASE",
                                 "PI_Coverage", "CRPS"] if c in metrics_df.columns]
    fmt_cols = {
        "WAPE": "{:.1%}",
        "Bias": "{:+.1%}",
        "FA":   "{:.1%}",
        "MASE": "{:.2f}",
        "PI_Coverage": "{:.1%}",
        "CRPS": "{:.3f}",
    }
    df_display = metrics_df[display_cols].copy()
    for col, fmt in fmt_cols.items():
        if col in df_display.columns:
            df_display[col] = df_display[col].apply(
                lambda v: fmt.format(v) if pd.notna(v) else "—"
            )
    print(df_display.to_string(index=False))
    print("=" * 75)
    print("  Targets: WAPE < 30% (A items), Bias within ±3%, FA > 70%")
    print("=" * 75 + "\n")

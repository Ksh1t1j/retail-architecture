"""
Neural Forecasters — N-BEATS, N-HiTS, TFT, DeepAR
===================================================
Unified wrappers using Nixtla's `neuralforecast` library.

Install: pip install neuralforecast

Why Nixtla neuralforecast over raw PyTorch?
  • All models share one training loop and evaluation API
  • Built-in time-series CV, quantile output, early stopping
  • Scales to millions of series via Ray integration
  • State-of-the-art implementations benchmarked on M4/M5

Model selection guide:
  N-BEATS:  Smooth/erratic series with 2+ years of history. No covariates.
  N-HiTS:   Same as N-BEATS but better for long horizons (30-90 days).
  TFT:      Rich covariates (holiday, price, events). Top A items only.
  DeepAR:   Need P10/P50/P90 probabilistic output. Robust to different scales.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── neuralforecast availability check ─────────────────────────────────────────
try:
    from neuralforecast import NeuralForecast
    from neuralforecast.models import (
        NBEATS,
        NHITS,
        TFT,
        DeepAR,
        PatchTST,
    )
    from neuralforecast.losses.pytorch import MAE, QuantileLoss, MQLoss
    NF_AVAILABLE = True
except ImportError:
    NF_AVAILABLE = False
    print("WARNING: neuralforecast not installed. "
          "Run: pip install neuralforecast")


def _require_nf() -> None:
    if not NF_AVAILABLE:
        raise ImportError(
            "neuralforecast is required for neural models.\n"
            "Install: pip install neuralforecast"
        )


# ── Data format helpers ────────────────────────────────────────────────────────
# neuralforecast uses a LONG DataFrame with columns:
#   unique_id : series identifier  (e.g. "site_001__sku_123")
#   ds        : date (DatetimeIndex)
#   y         : target (units_sold)
#   [futr_exog_*] : future-known covariates (holidays, events, price plan)
#   [hist_exog_*] : historical-only covariates (actual price, inventory)
#   [stat_exog_*] : static (per-series) covariates (category, site type)

def to_nixtla_format(
    df:          pd.DataFrame,
    id_cols:     List[str]     = None,
    target_col:  str           = "units_sold",
    date_col:    str           = "date",
    futr_cols:   List[str]     = None,
    hist_cols:   List[str]     = None,
    stat_cols:   List[str]     = None,
) -> pd.DataFrame:
    """
    Convert a wide retail DataFrame to Nixtla long format.

    Parameters
    ----------
    id_cols : list
        Columns that together identify a series (e.g. ["site_id","article_id"]).
        They are joined with "__" to form unique_id.
    """
    id_cols   = id_cols   or ["site_id", "article_id"]
    futr_cols = futr_cols or []
    hist_cols = hist_cols or []
    stat_cols = stat_cols or []

    out = df.copy()
    out["unique_id"] = out[id_cols].astype(str).agg("__".join, axis=1)
    out["ds"]        = pd.to_datetime(out[date_col])
    out["y"]         = out[target_col].astype(float)

    keep = ["unique_id", "ds", "y"] + futr_cols + hist_cols
    # Static covariates are joined differently in neuralforecast
    return out[keep].sort_values(["unique_id", "ds"]).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# N-BEATS Wrapper
# ─────────────────────────────────────────────────────────────────────────────

class NBeatsForecaster:
    """
    N-BEATS: Neural Basis Expansion Analysis for Time Series.
    Best for smooth/erratic A-items with no covariate support needed.

    Reference: Oreshkin et al. (2019) — won M4 forecasting competition.

    Key hyperparameters:
      horizon:     forecast horizon (days)
      input_size:  lookback window = horizon × input_multiplier
      n_stacks:    2 (trend + seasonality)
      n_blocks:    3 per stack

    For retail with daily data:
      Short horizon (7d):   input_size = 7×4 = 28d
      Medium (28d):         input_size = 28×4 = 112d
      Long (90d):           input_size = 90×4 = 360d → use N-HiTS instead
    """

    def __init__(
        self,
        horizon:         int   = 28,
        input_multiplier: int  = 4,     # input_size = horizon × multiplier
        n_stacks:        int   = 2,
        n_blocks:        int   = 3,
        max_steps:       int   = 1000,
        learning_rate:   float = 1e-3,
        batch_size:      int   = 32,
        quantiles:       List[float] = None,
    ):
        _require_nf()
        self.horizon   = horizon
        self.quantiles = quantiles
        input_size     = horizon * input_multiplier

        loss = (MQLoss(quantiles=quantiles) if quantiles
                else MAE())

        self._model = NeuralForecast(
            models=[NBEATS(
                h=horizon,
                input_size=input_size,
                n_stacks=n_stacks,
                n_blocks=[n_blocks] * n_stacks,
                loss=loss,
                max_steps=max_steps,
                learning_rate=learning_rate,
                batch_size=batch_size,
                early_stop_patience_steps=10,
                val_check_steps=50,
            )],
            freq="D",
        )
        self._fitted = False

    def fit(self, df: pd.DataFrame) -> "NBeatsForecaster":
        """df must be in Nixtla format (unique_id, ds, y)."""
        self._model.fit(df)
        self._fitted = True
        return self

    def predict(self) -> pd.DataFrame:
        """Returns horizon-step ahead forecasts for all series."""
        if not self._fitted:
            raise RuntimeError("Call fit() first.")
        return self._model.predict()


# ─────────────────────────────────────────────────────────────────────────────
# N-HiTS Wrapper
# ─────────────────────────────────────────────────────────────────────────────

class NHiTSForecaster:
    """
    N-HiTS: Neural Hierarchical Interpolation for Time Series.
    Better than N-BEATS for long horizons (30-90 days).

    Multi-rate sampling pools at different frequencies:
      n_pool_kernel_size = [2, 4, 8] → day, 4-day, 8-day rates
    This is the neural equivalent of IMAPA's aggregation approach.

    Use N-HiTS when:
      • Forecast horizon > 14 days (where N-BEATS degrades)
      • 30/60/90-day replenishment horizon
      • Seasonal series where multiple frequencies matter
    """

    def __init__(
        self,
        horizon:            int   = 28,
        input_multiplier:   int   = 5,
        n_stacks:           int   = 3,
        n_blocks:           int   = 1,
        pool_kernel_sizes:  List[int] = None,
        max_steps:          int   = 1000,
        learning_rate:      float = 1e-3,
        batch_size:         int   = 32,
        quantiles:          List[float] = None,
    ):
        _require_nf()
        self.horizon   = horizon
        self.quantiles = quantiles
        input_size     = horizon * input_multiplier
        pool_kernels   = pool_kernel_sizes or [2, 2, 1]

        loss = (MQLoss(quantiles=quantiles) if quantiles
                else MAE())

        self._model = NeuralForecast(
            models=[NHITS(
                h=horizon,
                input_size=input_size,
                n_stacks=n_stacks,
                n_blocks=[n_blocks] * n_stacks,
                n_pool_kernel_size=pool_kernels,
                loss=loss,
                max_steps=max_steps,
                learning_rate=learning_rate,
                batch_size=batch_size,
                early_stop_patience_steps=10,
                val_check_steps=50,
            )],
            freq="D",
        )
        self._fitted = False

    def fit(self, df: pd.DataFrame) -> "NHiTSForecaster":
        self._model.fit(df)
        self._fitted = True
        return self

    def predict(self) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("Call fit() first.")
        return self._model.predict()


# ─────────────────────────────────────────────────────────────────────────────
# TFT Wrapper
# ─────────────────────────────────────────────────────────────────────────────

class TFTForecaster:
    """
    Temporal Fusion Transformer — best model for A items with rich signals.

    TFT is uniquely suited to retail because it natively handles:
      • KNOWN FUTURE inputs (holiday calendar, promo plan, event schedule)
      • HISTORICAL inputs (actual sales, price, inventory)
      • STATIC inputs (category, site tier, brand)
      • Multi-horizon: one model, all forecast steps at once
      • Interpretable: attention shows which past periods drove the forecast

    Setup note: TFT requires separating features into three groups:
      futr_exog: future-known covariates (holidays, planned promos, events)
      hist_exog: historical-only (actual price, inventory, review score)
      stat_exog: static per-series (category_l1_encoded, site_type_encoded)
    """

    def __init__(
        self,
        horizon:         int   = 28,
        input_multiplier: int  = 4,
        hidden_size:     int   = 64,
        n_heads:         int   = 4,
        n_lstm_layers:   int   = 2,
        dropout:         float = 0.1,
        max_steps:       int   = 2000,
        learning_rate:   float = 1e-3,
        batch_size:      int   = 32,
        quantiles:       List[float] = None,
        futr_exog_list:  List[str]  = None,
        hist_exog_list:  List[str]  = None,
        stat_exog_list:  List[str]  = None,
    ):
        _require_nf()
        self.horizon   = horizon
        self.quantiles = quantiles

        futr  = futr_exog_list or []
        hist  = hist_exog_list or []
        stat  = stat_exog_list or []

        loss = (MQLoss(quantiles=quantiles) if quantiles
                else MAE())

        self._model = NeuralForecast(
            models=[TFT(
                h=horizon,
                input_size=horizon * input_multiplier,
                hidden_size=hidden_size,
                n_heads=n_heads,
                n_lstm_layers=n_lstm_layers,
                dropout=dropout,
                loss=loss,
                max_steps=max_steps,
                learning_rate=learning_rate,
                batch_size=batch_size,
                early_stop_patience_steps=15,
                val_check_steps=100,
                futr_exog_list=futr if futr else None,
                hist_exog_list=hist if hist else None,
                stat_exog_list=stat if stat else None,
            )],
            freq="D",
        )
        self._fitted = False

    def fit(
        self,
        df:      pd.DataFrame,     # Nixtla format + futr/hist/stat cols
        val_df:  Optional[pd.DataFrame] = None,
    ) -> "TFTForecaster":
        self._model.fit(df, val_size=int(self.horizon))
        self._fitted = True
        return self

    def predict(
        self,
        df: Optional[pd.DataFrame] = None,  # if future exog needed
    ) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("Call fit() first.")
        return self._model.predict(futr_df=df)

    def get_attention_weights(self) -> Optional[pd.DataFrame]:
        """Extract variable importances from TFT attention mechanism."""
        try:
            model = self._model.models[0]
            # Access internal variable selection weights
            return pd.DataFrame(
                model.variable_importance,
                columns=["variable", "importance"]
            )
        except Exception:
            return None


# ─────────────────────────────────────────────────────────────────────────────
# DeepAR Wrapper
# ─────────────────────────────────────────────────────────────────────────────

class DeepARForecaster:
    """
    DeepAR — Probabilistic Global Forecasting.

    Best when you NEED P10/P50/P90 and the series scales vary wildly
    (e.g. a mix of fast-moving and slow-moving in one model).

    DeepAR learns a shared LSTM across all series, then outputs
    distribution parameters (mean + variance for Gaussian, or
    α/β for NegBin for count data).

    For intermittent/count data: use NegBin distribution.
    For continuous sales data: use Gaussian or StudentT.
    """

    def __init__(
        self,
        horizon:         int   = 28,
        input_multiplier: int  = 4,
        lstm_hidden:     int   = 64,
        n_lstm_layers:   int   = 2,
        dropout:         float = 0.1,
        max_steps:       int   = 1000,
        learning_rate:   float = 1e-3,
        batch_size:      int   = 32,
        distribution:    str   = "Normal",  # "Normal" | "NegBinomial"
        quantiles:       List[float] = None,
        futr_exog_list:  List[str]  = None,
    ):
        _require_nf()
        self.horizon   = horizon
        self.quantiles = quantiles or [0.1, 0.5, 0.9]
        futr           = futr_exog_list or []

        self._model = NeuralForecast(
            models=[DeepAR(
                h=horizon,
                input_size=horizon * input_multiplier,
                lstm_hidden_size=lstm_hidden,
                n_lstm_layers=n_lstm_layers,
                dropout_prob_theta=dropout,
                loss=MQLoss(quantiles=self.quantiles),
                max_steps=max_steps,
                learning_rate=learning_rate,
                batch_size=batch_size,
                early_stop_patience_steps=10,
                futr_exog_list=futr if futr else None,
            )],
            freq="D",
        )
        self._fitted = False

    def fit(self, df: pd.DataFrame) -> "DeepARForecaster":
        self._model.fit(df, val_size=int(self.horizon))
        self._fitted = True
        return self

    def predict(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("Call fit() first.")
        return self._model.predict(futr_df=df)


# ─────────────────────────────────────────────────────────────────────────────
# Cross-Validation helper
# ─────────────────────────────────────────────────────────────────────────────

def cross_validate_neural(
    model,
    df:       pd.DataFrame,
    n_windows: int = 3,
    horizon:   int = 28,
) -> pd.DataFrame:
    """
    Walk-forward cross-validation using neuralforecast's built-in CV.
    Returns a DataFrame with cutoff dates and forecast errors.
    """
    _require_nf()
    cv_df = model._model.cross_validation(
        df=df,
        n_windows=n_windows,
        step_size=horizon,
    )
    # Compute WAPE per cutoff
    actual = cv_df["y"].values
    pred   = cv_df.filter(like="NBEATS").values.squeeze() \
             if "NBEATS" in "".join(cv_df.columns) \
             else cv_df.filter(like="NHITS").values.squeeze()

    if pred.ndim == 0 or len(pred) == 0:
        return cv_df

    wape = np.abs(actual - pred).sum() / np.maximum(actual.sum(), 1e-6)
    bias = (pred - actual).sum() / np.maximum(actual.sum(), 1e-6)

    print(f"\n  Neural CV: WAPE={wape:.1%}, Bias={bias:+.1%}, "
          f"Windows={n_windows}")
    return cv_df

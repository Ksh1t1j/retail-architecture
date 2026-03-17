"""
Foundation Model Wrappers — Chronos & TimesFM
==============================================
Zero-shot forecasters. No training required.

Use cases in the 10M scale architecture:
  • NEW items (day 1, no sales history)
  • C/D items where Croston has < 30 data points
  • Series transitioning between segments (reclassification lag)
  • Rapid what-if analysis without re-training

Install:
  pip install chronos-forecasting    # Amazon Chronos
  pip install timesfm                # Google TimesFM

Key insight:
  These models are pre-trained on billions of time series data points.
  They have "seen" lumpy, intermittent, seasonal, and trending demand
  patterns across many industries. For series with sparse data, they
  outperform statistical models that need sufficient history to fit.

Limitation:
  They do NOT accept external covariates (holidays, events, price).
  They work purely from the raw series history.
  For A items with rich features, LightGBM + TFT still win.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# Availability guards
# ─────────────────────────────────────────────────────────────────────────────

def _check_chronos():
    try:
        from chronos import ChronosPipeline
        return True
    except ImportError:
        return False

def _check_timesfm():
    try:
        import timesfm
        return True
    except ImportError:
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Chronos Wrapper
# ─────────────────────────────────────────────────────────────────────────────

class ChronosForecaster:
    """
    Amazon Chronos — LLM-style foundation model for time series.

    Architecture:
      • T5 encoder-decoder transformer
      • Time series are tokenised into bins (like text tokens)
      • Pre-trained on 100B tokens from M4, M5, Wikipedia pageviews,
        synthetic data, and internal Amazon datasets
      • Probabilistic: samples multiple trajectories → quantiles

    Model sizes:
      tiny   (8M params)   — fastest, good for C/D items
      mini   (20M params)  — good balance
      small  (46M params)  — recommended for intermittent/lumpy
      base   (200M params) — best accuracy, needs GPU
      large  (710M params) — state-of-the-art, GPU required

    Paper: Ansari et al. (2024) "Chronos: Learning the Language of Time Series"
    """

    SIZE_URLS = {
        "tiny":  "amazon/chronos-t5-tiny",
        "mini":  "amazon/chronos-t5-mini",
        "small": "amazon/chronos-t5-small",
        "base":  "amazon/chronos-t5-base",
        "large": "amazon/chronos-t5-large",
    }

    def __init__(
        self,
        model_size:  str   = "small",
        device:      str   = "auto",    # "cpu" | "cuda" | "auto"
        torch_dtype: str   = "bfloat16",  # "bfloat16" | "float32"
    ):
        if not _check_chronos():
            raise ImportError(
                "chronos-forecasting not installed.\n"
                "Run: pip install chronos-forecasting"
            )
        from chronos import ChronosPipeline

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        dtype = torch.bfloat16 if torch_dtype == "bfloat16" else torch.float32

        self.pipeline = ChronosPipeline.from_pretrained(
            self.SIZE_URLS.get(model_size, self.SIZE_URLS["small"]),
            device_map=device,
            torch_dtype=dtype,
        )
        self.device     = device
        self.model_size = model_size

    def predict(
        self,
        series_list: List[np.ndarray],   # list of 1D arrays (variable length)
        horizon:     int   = 28,
        num_samples: int   = 100,         # more samples = better quantiles
        quantiles:   Tuple[float, ...] = (0.1, 0.5, 0.9),
        batch_size:  int   = 32,          # process N series at a time
    ) -> List[Dict[str, np.ndarray]]:
        """
        Zero-shot forecast for a list of time series.

        Parameters
        ----------
        series_list : list of np.ndarray
            Each element is a 1D array of historical demand values.
            Can be different lengths (Chronos handles variable input).
        horizon : int
            Forecast horizon in periods.
        num_samples : int
            Number of sample trajectories to generate.
            More samples → smoother quantile estimates.
        quantiles : tuple
            Which quantiles to compute from the samples.
        batch_size : int
            Number of series per inference batch (for memory management).

        Returns
        -------
        list of dicts
            Each dict: {q: np.ndarray(horizon) for q in quantiles}
        """
        results = []
        n       = len(series_list)

        for start in range(0, n, batch_size):
            batch = series_list[start : start + batch_size]

            # Convert to torch tensors
            tensors = [
                torch.tensor(s, dtype=torch.float32)
                for s in batch
            ]

            # Chronos inference
            forecast = self.pipeline.predict(
                context=tensors,
                prediction_length=horizon,
                num_samples=num_samples,
            )
            # forecast shape: (batch_size, num_samples, horizon)

            for i in range(len(batch)):
                samples  = forecast[i].numpy()  # (num_samples, horizon)
                q_dict   = {}
                for q in quantiles:
                    q_dict[q] = np.percentile(samples, q * 100, axis=0)
                results.append(q_dict)

        return results

    def predict_dataframe(
        self,
        df:          pd.DataFrame,
        id_col:      str   = "unique_id",
        date_col:    str   = "ds",
        target_col:  str   = "y",
        horizon:     int   = 28,
        num_samples: int   = 100,
        quantiles:   Tuple[float, ...] = (0.1, 0.5, 0.9),
    ) -> pd.DataFrame:
        """
        Convenience method: takes Nixtla-format df, returns forecast df.
        """
        series_map: Dict[str, np.ndarray] = {}
        for uid, grp in df.groupby(id_col):
            series_map[uid] = grp.sort_values(date_col)[target_col].values

        ids     = list(series_map.keys())
        arrays  = [series_map[i] for i in ids]
        results = self.predict(arrays, horizon=horizon,
                               num_samples=num_samples, quantiles=quantiles)

        rows = []
        for uid, qdict in zip(ids, results):
            for step in range(horizon):
                row = {id_col: uid, "step": step + 1}
                for q, vals in qdict.items():
                    row[f"q{int(q*100)}"] = vals[step]
                rows.append(row)

        return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# TimesFM Wrapper
# ─────────────────────────────────────────────────────────────────────────────

class TimesFMForecaster:
    """
    Google TimesFM — 200M parameter decoder-only foundation model.

    Architecture:
      • PatchTST-inspired: splits time series into patches (tokens)
      • Decoder-only (like GPT) — auto-regressive in patch space
      • Pre-trained on Google's internal + public time series
      • Patch-based → handles variable length inputs natively

    Key advantages over Chronos:
      • Faster inference (non-autoregressive for long horizons)
      • Better point forecast accuracy in some benchmarks
      • Fine-tuneable on proprietary data

    Key limitation:
      • Point forecast only by default (no native uncertainty)
      • Needs ~2GB GPU memory for inference

    Paper: Das et al. (2024) "A Decoder-Only Foundation Model for Time-Series Forecasting"
    """

    def __init__(
        self,
        backend:    str = "gpu",      # "gpu" | "cpu" | "tpu"
        per_core_batch_size: int = 32,
        context_len: int = 512,       # max context length (patches)
    ):
        if not _check_timesfm():
            raise ImportError(
                "timesfm not installed.\n"
                "Run: pip install timesfm"
            )
        import timesfm

        self.tfm = timesfm.TimesFm(
            context_len=context_len,
            horizon_len=None,         # set at inference time
            input_patch_len=32,
            output_patch_len=128,
            num_layers=20,
            model_dims=1280,
            backend=backend,
            per_core_batch_size=per_core_batch_size,
        )
        self.tfm.load_from_checkpoint(
            repo_id="google/timesfm-1.0-200m"
        )
        self.context_len = context_len

    def predict(
        self,
        series_list:   List[np.ndarray],
        horizon:       int = 28,
        freq:          int = 0,   # 0=daily, 1=weekly (frequency hint)
    ) -> List[np.ndarray]:
        """
        Zero-shot point forecast for a list of series.

        Returns list of np.ndarray(horizon,) — one per series.
        """
        # TimesFM expects list of lists
        inputs     = [s.tolist() for s in series_list]
        input_pads = [0] * len(inputs)           # no custom padding

        forecasts, _ = self.tfm.forecast(
            inputs,
            freq=[freq] * len(inputs),
        )
        # forecasts shape: (N, horizon)
        return [forecasts[i][:horizon] for i in range(len(inputs))]

    def predict_dataframe(
        self,
        df:         pd.DataFrame,
        id_col:     str = "unique_id",
        date_col:   str = "ds",
        target_col: str = "y",
        horizon:    int = 28,
        freq:       int = 0,
    ) -> pd.DataFrame:
        """Nixtla-format input → forecast output."""
        series_map: Dict[str, np.ndarray] = {}
        for uid, grp in df.groupby(id_col):
            series_map[uid] = grp.sort_values(date_col)[target_col].values

        ids     = list(series_map.keys())
        arrays  = [series_map[i] for i in ids]
        results = self.predict(arrays, horizon=horizon, freq=freq)

        rows = []
        for uid, preds in zip(ids, results):
            for step, val in enumerate(preds):
                rows.append({id_col: uid, "step": step + 1, "forecast": float(val)})

        return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Foundation Model Router
# ─────────────────────────────────────────────────────────────────────────────

class FoundationModelRouter:
    """
    Automatically routes series to the right foundation model based on
    availability and series characteristics.

    Priority:
      1. Chronos (best for probabilistic, intermittent)
      2. TimesFM (best for point forecast, speed)
      3. Fallback: simple moving average
    """

    def __init__(
        self,
        prefer: str = "chronos",   # "chronos" | "timesfm"
        horizon: int = 28,
    ):
        self.prefer  = prefer
        self.horizon = horizon
        self._model  = None
        self._type   = None

        if prefer == "chronos" and _check_chronos():
            try:
                self._model = ChronosForecaster(model_size="small")
                self._type  = "chronos"
                print("  Foundation model: Chronos (small) loaded")
            except Exception as e:
                print(f"  Chronos load failed: {e}")

        if self._model is None and _check_timesfm():
            try:
                self._model = TimesFMForecaster()
                self._type  = "timesfm"
                print("  Foundation model: TimesFM loaded")
            except Exception as e:
                print(f"  TimesFM load failed: {e}")

        if self._model is None:
            print("  No foundation model available — using moving average fallback")
            self._type = "moving_average"

    def predict_batch(
        self,
        series_list: List[np.ndarray],
        quantiles:   Tuple[float, ...] = (0.1, 0.5, 0.9),
    ) -> List[Dict[str, np.ndarray]]:
        """
        Predict for a batch of series, returning quantile dicts.
        """
        if self._type == "chronos":
            return self._model.predict(
                series_list, horizon=self.horizon, quantiles=quantiles
            )
        elif self._type == "timesfm":
            preds   = self._model.predict(series_list, horizon=self.horizon)
            results = []
            for p in preds:
                results.append({q: p.copy() for q in quantiles})
            return results
        else:
            # Fallback: moving average with simple CI
            results = []
            for s in series_list:
                w       = min(84, len(s))
                mean    = float(np.mean(s[-w:])) if len(s) > 0 else 0.0
                std     = float(np.std(s[-w:])) if len(s) > 1 else mean * 0.3
                base    = np.full(self.horizon, max(mean, 0))
                results.append({
                    0.1: np.maximum(base - 1.28 * std, 0),
                    0.5: base,
                    0.9: base + 1.28 * std,
                })
            return results

    @property
    def model_type(self) -> str:
        return self._type

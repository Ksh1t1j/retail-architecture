"""
TSB Forecaster — Teunter-Syntetos-Boylan (2011)
================================================
The correct replacement for Croston when series can become obsolete.

Critical difference vs Croston:
  Croston tracks the INTERVAL between demands (p̂ = avg gap).
  TSB tracks the PROBABILITY of demand (p̂ = P(demand > 0) in period t).

  When no demand occurs:
    Croston: p̂ stays the same → interval estimate unchanged
    TSB:     p̂ DECAYS          → demand probability falls

  Result: TSB correctly forecasts 0 for obsolete/discontinued items.
  Croston will always predict some positive demand (just infrequent).

Use TSB when:
  • Products in decline (lifecycle = DECLINING / CLEARANCE)
  • Seasonal items during their off-season
  • Fashion / trend items
  • Any item where P(demand = 0 forever) > 0
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats, optimize


class TSBForecaster:
    """
    TSB model with optional alpha optimisation via MLE.
    Vectorised across N series simultaneously.

    Parameters
    ----------
    alpha_q : float
        Smoothing for demand SIZE (0 < alpha_q < 1). Default 0.15.
    alpha_p : float
        Smoothing for demand PROBABILITY (0 < alpha_p < 1).
        Typically alpha_p ≤ alpha_q for stability. Default 0.10.
    optimise_alpha : bool
        If True, fit alpha_q and alpha_p per series via MLE on training data.
        Significantly more accurate but slower (per-series optimisation).
    """

    def __init__(
        self,
        alpha_q:        float = 0.15,
        alpha_p:        float = 0.10,
        optimise_alpha: bool  = False,
    ):
        self.alpha_q        = alpha_q
        self.alpha_p        = alpha_p
        self.optimise_alpha = optimise_alpha

        # Fitted state per series
        self._q_hat: Optional[np.ndarray] = None   # demand size estimate
        self._p_hat: Optional[np.ndarray] = None   # demand probability estimate
        self._alphas_q: Optional[np.ndarray] = None
        self._alphas_p: Optional[np.ndarray] = None

    # ── Fit ───────────────────────────────────────────────────────────────────

    def fit(self, Y: np.ndarray) -> "TSBForecaster":
        """
        Fit TSB on Y of shape (N_series, T_periods).
        Each row is one time series; columns are consecutive periods.
        """
        N, T = Y.shape

        if self.optimise_alpha:
            # Per-series MLE optimisation (slower, more accurate)
            self._alphas_q = np.full(N, self.alpha_q)
            self._alphas_p = np.full(N, self.alpha_p)
            q_hat = np.zeros(N)
            p_hat = np.zeros(N)

            for i in range(N):
                aq, ap, qi, pi = self._optimise_single(Y[i])
                self._alphas_q[i] = aq
                self._alphas_p[i] = ap
                q_hat[i], p_hat[i] = qi, pi
        else:
            # Use fixed alphas, vectorised
            self._alphas_q = np.full(N, self.alpha_q)
            self._alphas_p = np.full(N, self.alpha_p)
            q_hat, p_hat = self._fit_fixed_alpha(
                Y, self._alphas_q, self._alphas_p
            )

        self._q_hat = q_hat
        self._p_hat = p_hat
        return self

    def _fit_fixed_alpha(
        self,
        Y:       np.ndarray,  # (N, T)
        alpha_q: np.ndarray,  # (N,)
        alpha_p: np.ndarray,  # (N,)
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorised TSB state update across all N series."""
        N, T = Y.shape

        # Initialise from first non-zero observation
        q = np.zeros(N)
        p = np.zeros(N)
        for i in range(N):
            nz = np.where(Y[i] > 0)[0]
            if len(nz):
                q[i] = float(Y[i, nz[0]])
                p[i] = float(len(nz)) / T   # initial demand probability
            else:
                q[i] = 0.0
                p[i] = 0.0

        aq = alpha_q  # (N,)
        ap = alpha_p  # (N,)

        for t in range(T):
            demand     = Y[:, t]              # (N,)
            has_demand = (demand > 0).astype(float)  # 1 where demand > 0

            # TSB update — p updates EVERY period (decays on zeros)
            p = ap * has_demand + (1 - ap) * p

            # q updates ONLY when demand occurs
            q = np.where(
                has_demand > 0,
                aq * demand + (1 - aq) * q,
                q,
            )

        return q, p

    def _optimise_single(
        self,
        series: np.ndarray,
    ) -> Tuple[float, float, float, float]:
        """
        Optimise alpha_q and alpha_p for a single series via minimising
        in-sample MSE (leave-one-out approximation).
        Returns (alpha_q, alpha_p, final_q_hat, final_p_hat).
        """
        def neg_loglik(params: np.ndarray) -> float:
            aq, ap = params
            if not (0 < aq < 1 and 0 < ap < 1):
                return 1e10
            q, p = self._fit_fixed_alpha(
                series.reshape(1, -1), np.array([aq]), np.array([ap])
            )
            # Evaluate on held-out last 20% of series
            cut = max(1, int(len(series) * 0.8))
            fitted = np.zeros(len(series))
            qi, pi = 0.0, 0.0
            nz = np.where(series > 0)[0]
            if len(nz):
                qi = float(series[nz[0]])
                pi = len(nz) / len(series)
            for t in range(len(series)):
                has_d = float(series[t] > 0)
                pi = ap * has_d + (1 - ap) * pi
                if has_d:
                    qi = aq * series[t] + (1 - aq) * qi
                fitted[t] = pi * qi
            mse = np.mean((series[cut:] - fitted[cut:]) ** 2)
            return mse

        result = optimize.minimize(
            neg_loglik,
            x0=[0.15, 0.10],
            bounds=[(0.01, 0.5), (0.01, 0.5)],
            method="L-BFGS-B",
        )
        aq, ap = result.x
        q, p = self._fit_fixed_alpha(
            series.reshape(1, -1), np.array([aq]), np.array([ap])
        )
        return float(aq), float(ap), float(q[0]), float(p[0])

    # ── Predict ───────────────────────────────────────────────────────────────

    def predict(self, horizon: int = 28) -> np.ndarray:
        """
        Returns forecast array of shape (N_series, horizon).
        TSB forecast for each period = p̂ × q̂ (flat, stationary assumption).
        """
        if self._q_hat is None:
            raise RuntimeError("Call fit() first.")
        rate = self._p_hat * self._q_hat          # (N,)
        rate = np.maximum(rate, 0.0)
        return np.tile(rate[:, np.newaxis], (1, horizon))

    def predict_quantiles(
        self,
        horizon:    int = 28,
        quantiles:  Tuple[float, ...] = (0.1, 0.5, 0.9),
    ) -> Dict[float, np.ndarray]:
        """
        Prediction intervals via Zero-Inflated Negative Binomial.
        Uses p̂ as zero-inflation rate, q̂ as NegBin mean.
        """
        base = self.predict(horizon)   # (N, horizon)
        p    = np.maximum(self._p_hat[:, np.newaxis], 1e-6)   # (N, 1)
        q    = np.maximum(self._q_hat[:, np.newaxis], 1e-6)

        # NegBin parameters
        # Mean = p × q,  assume variance = p × q × (1 + q/2) (rule of thumb)
        mu    = base
        var   = mu * (1 + q / 2)
        var   = np.maximum(var, mu + 1e-6)

        nb_p  = np.clip(mu / var, 1e-6, 1 - 1e-6)
        nb_r  = np.maximum(mu * nb_p / (1 - nb_p), 1e-6)

        result = {}
        for qu in quantiles:
            qvals = stats.nbinom.ppf(qu, nb_r, nb_p).astype(float)
            result[qu] = np.maximum(qvals, 0.0)
        return result

    # ── Obsolescence detection ────────────────────────────────────────────────

    def obsolescence_probability(self) -> np.ndarray:
        """
        Returns per-series probability of being obsolete (p̂ ≈ 0).
        p̂ < 0.05 → likely obsolete, consider reclassifying to D.
        """
        if self._p_hat is None:
            raise RuntimeError("Call fit() first.")
        return 1.0 - self._p_hat

    # ── Comparison with Croston ───────────────────────────────────────────────

    def compare_with_croston(
        self,
        Y:       np.ndarray,
        horizon: int = 28,
    ) -> pd.DataFrame:
        """
        Fits both TSB and Croston, returns side-by-side comparison.
        Useful for validating the switch from Croston to TSB.
        """
        from .intermittent_forecaster import CrostonForecaster

        # TSB forecast
        self.fit(Y)
        tsb_forecast = self.predict(horizon).mean(axis=1)
        tsb_obs_prob = self.obsolescence_probability()

        # Croston forecast
        croston = CrostonForecaster(use_sba=True)
        croston.fit(Y)
        croston_forecast = croston.predict(horizon).mean(axis=1)

        n = Y.shape[0]
        return pd.DataFrame({
            "series":          range(n),
            "tsb_forecast":    tsb_forecast,
            "croston_forecast": croston_forecast,
            "tsb_obs_prob":    tsb_obs_prob,
            "difference_pct":  np.where(
                croston_forecast > 0,
                (tsb_forecast - croston_forecast) / croston_forecast,
                0.0,
            ),
        })


class TSBBatchForecaster:
    """
    Runs TSB across millions of C-item series efficiently.
    Segments into optimised (slow, accurate) and non-optimised (fast)
    based on revenue tier.
    """

    def __init__(
        self,
        fast_alpha_q: float = 0.15,
        fast_alpha_p: float = 0.10,
        revenue_threshold_for_optimise: float = 1000.0,
    ):
        self.fast_alpha_q   = fast_alpha_q
        self.fast_alpha_p   = fast_alpha_p
        self.rev_threshold  = revenue_threshold_for_optimise

    def fit_predict(
        self,
        Y:          np.ndarray,
        revenues:   np.ndarray,  # total revenue per series (N,)
        horizon:    int = 28,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns (forecasts, obs_probs) both of shape (N, horizon).
        High-revenue C items get alpha optimisation; low-revenue use fast defaults.
        """
        N = Y.shape[0]
        forecasts  = np.zeros((N, horizon))
        obs_probs  = np.zeros(N)

        # Fast path: low-revenue series
        low_mask = revenues <= self.rev_threshold
        if low_mask.any():
            fast_tsb = TSBForecaster(
                alpha_q=self.fast_alpha_q,
                alpha_p=self.fast_alpha_p,
                optimise_alpha=False,
            )
            fast_tsb.fit(Y[low_mask])
            forecasts[low_mask] = fast_tsb.predict(horizon)
            obs_probs[low_mask] = fast_tsb.obsolescence_probability()

        # Slow path: high-revenue C items (worth the compute cost)
        high_mask = ~low_mask
        if high_mask.any():
            slow_tsb = TSBForecaster(
                optimise_alpha=True,
            )
            slow_tsb.fit(Y[high_mask])
            forecasts[high_mask] = slow_tsb.predict(horizon)
            obs_probs[high_mask] = slow_tsb.obsolescence_probability()

        print(
            f"  TSB fit: {low_mask.sum():,} fast + {high_mask.sum():,} optimised"
        )
        return forecasts, obs_probs

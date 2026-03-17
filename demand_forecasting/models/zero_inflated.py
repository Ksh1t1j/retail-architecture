"""
Zero-Inflated Negative Binomial (ZINB) Forecaster
===================================================
Probabilistic companion to the Two-Part model for lumpy demand.

Why ZINB instead of (or alongside) Two-Part?
────────────────────────────────────────────
• Two-Part is discriminative  : LightGBM classification × regression
• ZINB      is generative     : full probability distribution over counts

ZINB distribution:
  P(Y = 0)   = π + (1 - π) · (r / (r + μ))^r
  P(Y = k>0) = (1 - π) · NegBin(k ; r, μ)

Parameters
  π  ∈ [0,1)  — structural zero probability (obsolescence / no-demand)
  μ  > 0      — mean of the NB component (demand size when active)
  r  > 0      — dispersion (overdispersion ↓ as r → ∞ → Poisson)

Use-cases in retail demand forecasting
  1. Slow-moving SKUs with many genuine zeros (structural + sampling zeros)
  2. Lumpy demand where you want full predictive interval, not just P50
  3. Safety-stock calculation — need tail of the distribution, not just mean
  4. Promotion planning — P(demand > target) under various promo levels

Fitting methods implemented
  A. MLE     via scipy.optimize (exact, medium data)
  B. EM      Expectation-Maximisation (fast, large batches)
  C. GLM     log-linear covariates on μ and π (regression version)

Output
  • forecast_mean   (horizon,)          — E[Y_t] = (1-π) · μ
  • forecast_p10    (horizon,)          — 10th percentile
  • forecast_p50    (horizon,)          — median
  • forecast_p90    (horizon,)          — 90th percentile
  • p_nonzero       (horizon,)          — 1 - P(Y=0)
  • p_exceed_safety (horizon,)          — P(Y > safety_stock_level)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# Core ZINB distribution helpers
# ─────────────────────────────────────────────────────────────────────────────

def _nb_pmf(k: np.ndarray, mu: float, r: float) -> np.ndarray:
    """NegBin PMF in (mu, r) parameterisation."""
    p  = r / (r + mu)
    lp = (
        special.gammaln(k + r)
        - special.gammaln(r)
        - special.gammaln(k + 1)
        + r * np.log(p)
        + k * np.log(1.0 - p + 1e-12)
    )
    return np.exp(lp)


def _zinb_pmf(k: np.ndarray, pi: float, mu: float, r: float) -> np.ndarray:
    """Full ZINB PMF."""
    nb   = _nb_pmf(k, mu, r)
    pmf  = (1.0 - pi) * nb
    pmf[k == 0] += pi
    return np.clip(pmf, 0.0, 1.0)


def _zinb_loglik(params: np.ndarray, y: np.ndarray) -> float:
    """Negative log-likelihood for ZINB (used by MLE)."""
    logit_pi, log_mu, log_r = params
    pi  = 1.0 / (1.0 + np.exp(-logit_pi))      # sigmoid → [0,1]
    mu  = np.exp(log_mu)
    r   = np.exp(log_r)

    zeros    = y == 0
    non_zero = ~zeros

    # P(Y=0) — scalar shared across all zero observations
    p_nb_zero = (r / (r + mu)) ** r
    ll_zero_val = np.log(pi + (1.0 - pi) * p_nb_zero + 1e-12)
    ll_zero_total = ll_zero_val * zeros.sum()   # replicate for each zero obs

    # P(Y=k>0)
    if non_zero.any():
        ll_pos = np.log(1.0 - pi + 1e-12) + np.log(_nb_pmf(y[non_zero], mu, r) + 1e-12)
    else:
        ll_pos = np.array([0.0])

    return -(ll_zero_total + ll_pos.sum())


def _zinb_quantile(q: float, pi: float, mu: float, r: float,
                   k_max: int = 500) -> float:
    """ZINB quantile by CDF inversion."""
    cumsum = 0.0
    for k in range(k_max + 1):
        cumsum += _zinb_pmf(np.array([k]), pi, mu, r)[0]
        if cumsum >= q:
            return float(k)
    return float(k_max)


def _zinb_quantile_batch(
    quantiles: Sequence[float],
    pi: float, mu: float, r: float,
    k_max: int = 500,
) -> Dict[float, float]:
    """Compute multiple quantiles in one CDF sweep."""
    qs      = sorted(quantiles)
    result  = {}
    cumsum  = 0.0
    qi      = 0
    for k in range(k_max + 1):
        cumsum += _zinb_pmf(np.array([k]), pi, mu, r)[0]
        while qi < len(qs) and cumsum >= qs[qi]:
            result[qs[qi]] = float(k)
            qi += 1
        if qi >= len(qs):
            break
    for q in qs:
        if q not in result:
            result[q] = float(k_max)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Fitted ZINB parameters for one series
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ZINBParams:
    pi:     float    # structural zero probability
    mu:     float    # NB mean (demand size when non-zero)
    r:      float    # NB dispersion parameter
    converged: bool = True
    loglik:    float = 0.0

    @property
    def mean(self) -> float:
        """E[Y] = (1-π) · μ"""
        return (1.0 - self.pi) * self.mu

    @property
    def variance(self) -> float:
        """Var[Y] in ZINB."""
        m = self.mean
        v_nb = self.mu + self.mu ** 2 / self.r
        return (1.0 - self.pi) * (v_nb + self.pi * self.mu ** 2)

    @property
    def p_zero(self) -> float:
        """P(Y=0) — both structural and sampling zeros."""
        p_nb_zero = (self.r / (self.r + self.mu)) ** self.r
        return self.pi + (1.0 - self.pi) * p_nb_zero

    def quantile(self, q: float) -> float:
        return _zinb_quantile(q, self.pi, self.mu, self.r)

    def quantile_batch(self, quantiles: Sequence[float]) -> Dict[float, float]:
        return _zinb_quantile_batch(quantiles, self.pi, self.mu, self.r)


# ─────────────────────────────────────────────────────────────────────────────
# EM-based Fitting (fast, vectorisable)
# ─────────────────────────────────────────────────────────────────────────────

def _fit_zinb_em(
    y:           np.ndarray,
    max_iter:    int   = 200,
    tol:         float = 1e-6,
    mu_init:     Optional[float] = None,
    pi_init:     Optional[float] = None,
) -> ZINBParams:
    """
    EM algorithm for ZINB.

    E-step: compute posterior P(structural zero | Y=0)
    M-step: update pi, mu, r via moment-matching / NB MLE
    """
    y      = y.astype(float)
    n      = len(y)
    zeros  = y == 0
    n_zero = zeros.sum()

    # Initialise
    pi    = pi_init  if pi_init  is not None else (n_zero / n) * 0.5
    mu    = mu_init  if mu_init  is not None else max(y.mean(), 0.1)
    r     = max(mu ** 2 / max(y.var() - mu, 0.01), 0.1)
    pi    = np.clip(pi, 1e-6, 1.0 - 1e-6)

    prev_loglik = -np.inf
    converged   = False

    for _ in range(max_iter):
        # ── E-step ──────────────────────────────────────────────
        p_nb_zero = (r / (r + mu)) ** r
        denom     = pi + (1.0 - pi) * p_nb_zero + 1e-12
        # Posterior probability of being a structural zero
        z_zero    = pi / denom            # scalar (applies to all observed zeros)

        # Effective number of structural zeros
        n_struct  = n_zero * z_zero
        n_obs_nb  = n - n_struct          # effective NB observations

        # ── M-step: π ───────────────────────────────────────────
        pi_new = n_struct / n
        pi_new = np.clip(pi_new, 1e-6, 1.0 - 1e-6)

        # ── M-step: μ (weighted mean of NB component) ───────────
        # All positive observations are NB; zeros that aren't structural are also NB
        w_zero    = (1.0 - z_zero)        # weight for zero observations being NB
        mu_num    = y[~zeros].sum() + n_zero * w_zero * 0.0   # y=0 contributes 0
        mu_new    = mu_num / max(n_obs_nb, 1e-6)
        mu_new    = max(mu_new, 0.01)

        # ── M-step: r (moment matching for NB dispersion) ───────
        #  Var_NB = μ + μ²/r → r = μ²/(Var_NB - μ)
        nb_mean   = mu_new
        nb_var    = max(np.var(y[~zeros]) if (~zeros).any() else mu_new + 1.0,
                        mu_new + 0.01)
        r_new     = max(nb_mean ** 2 / (nb_var - nb_mean + 1e-6), 0.01)
        r_new     = min(r_new, 1000.0)   # cap to avoid numerical overflow

        pi, mu, r = pi_new, mu_new, r_new

        # ── Convergence check ────────────────────────────────────
        loglik = -_zinb_loglik(
            np.array([np.log(pi / (1 - pi)), np.log(mu), np.log(r)]), y
        )
        if abs(loglik - prev_loglik) < tol:
            converged = True
            break
        prev_loglik = loglik

    return ZINBParams(pi=pi, mu=mu, r=r, converged=converged, loglik=prev_loglik)


def _fit_zinb_mle(y: np.ndarray) -> ZINBParams:
    """
    Direct MLE via scipy L-BFGS-B.
    Slower than EM but more precise for short series.
    """
    # Warm-start from moments
    frac_zero = (y == 0).mean()
    mu_init   = max(y.mean(), 0.1)
    pi_init   = np.clip(frac_zero * 0.4, 1e-3, 0.95)
    r_init    = max(mu_init ** 2 / max(y.var() - mu_init, 0.5), 0.1)

    x0 = np.array([
        np.log(pi_init  / (1 - pi_init)),
        np.log(mu_init),
        np.log(r_init),
    ])

    result = optimize.minimize(
        _zinb_loglik,
        x0,
        args=(y,),
        method="L-BFGS-B",
        options={"maxiter": 500, "ftol": 1e-9},
    )

    logit_pi, log_mu, log_r = result.x
    pi  = 1.0 / (1.0 + np.exp(-logit_pi))
    mu  = np.exp(log_mu)
    r   = np.exp(log_r)

    return ZINBParams(
        pi        = float(np.clip(pi, 1e-6, 1.0 - 1e-6)),
        mu        = float(np.clip(mu, 0.01, 1e6)),
        r         = float(np.clip(r, 0.01, 1000.0)),
        converged = result.success,
        loglik    = -float(result.fun),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Rolling / expanding window fits for temporal forecasting
# ─────────────────────────────────────────────────────────────────────────────

def _rolling_zinb_params(
    y:          np.ndarray,
    window:     int   = 84,    # 12-week look-back
    min_obs:    int   = 28,
    method:     str   = "em",
) -> List[ZINBParams]:
    """
    For each time-step t, fit ZINB on y[max(0, t-window):t].
    Returns list of params — used to build time-varying π and μ.
    """
    fit_fn = _fit_zinb_em if method == "em" else _fit_zinb_mle
    params = []
    for t in range(len(y)):
        start = max(0, t - window)
        yw    = y[start:t]
        if len(yw) < min_obs or yw.sum() == 0:
            params.append(ZINBParams(pi=0.9, mu=0.1, r=1.0, converged=False))
        else:
            params.append(fit_fn(yw))
    return params


# ─────────────────────────────────────────────────────────────────────────────
# ZINB Forecaster
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ZINBForecast:
    """Output of ZINBForecaster for one series."""
    mean:        np.ndarray    # (horizon,)  E[Y_t]
    p10:         np.ndarray    # (horizon,)
    p50:         np.ndarray    # (horizon,)  median
    p90:         np.ndarray    # (horizon,)
    p_nonzero:   np.ndarray    # (horizon,)  P(Y_t > 0)
    params:      ZINBParams    # fitted parameters
    model_used:  str = "zinb"


class ZINBForecaster:
    """
    ZINB forecaster for a batch of time series (N × T matrix).

    Design
    ──────
    • Fits ZINB independently per series on the full training window
    • The fitted (π, μ, r) are assumed STATIONARY within the horizon
      → suitable for slow-moving / lumpy SKUs where stationarity holds
    • For non-stationary series use ZINBGLMForecaster (below)

    Parameters
    ──────────
    window      : look-back days used for fitting
    min_obs     : minimum non-NaN observations required
    method      : "em" (fast) | "mle" (precise)
    horizon     : forecast horizon in days
    quantiles   : output quantiles
    """

    def __init__(
        self,
        window:    int            = 84,
        min_obs:   int            = 28,
        method:    str            = "em",
        horizon:   int            = 28,
        quantiles: Tuple[float, ...]  = (0.1, 0.5, 0.9),
    ):
        self.window    = window
        self.min_obs   = min_obs
        self.method    = method
        self.horizon   = horizon
        self.quantiles = quantiles
        self._params:  List[ZINBParams] = []
        self._is_fit   = False

    def fit(self, Y: np.ndarray) -> "ZINBForecaster":
        """
        Fit ZINB to each row of Y.

        Parameters
        ----------
        Y : (N_series, T_periods)  — non-negative integer demand counts
        """
        assert Y.ndim == 2, "Y must be 2-D (N_series, T_periods)"
        fit_fn = _fit_zinb_em if self.method == "em" else _fit_zinb_mle

        self._params = []
        for i in range(Y.shape[0]):
            y = Y[i]
            # Use only the look-back window
            yw = y[-self.window:] if len(y) > self.window else y
            yw = yw[~np.isnan(yw)]
            if len(yw) < self.min_obs or yw.sum() == 0:
                self._params.append(
                    ZINBParams(pi=0.9, mu=0.05, r=1.0, converged=False)
                )
            else:
                self._params.append(fit_fn(yw.astype(float)))

        self._is_fit = True
        return self

    def predict(self) -> np.ndarray:
        """
        Return point forecast matrix (N, horizon) = E[Y_t].
        Assumes stationarity: same (π, μ, r) across the horizon.
        """
        assert self._is_fit, "Call .fit() first"
        N = len(self._params)
        out = np.zeros((N, self.horizon))
        for i, p in enumerate(self._params):
            out[i, :] = p.mean          # constant across horizon
        return np.maximum(out, 0.0)

    def predict_quantiles(self) -> Dict[float, np.ndarray]:
        """
        Return dict of {quantile: (N, horizon)} arrays.
        """
        assert self._is_fit, "Call .fit() first"
        N   = len(self._params)
        out = {q: np.zeros((N, self.horizon)) for q in self.quantiles}

        for i, p in enumerate(self._params):
            qdict = p.quantile_batch(self.quantiles)
            for q in self.quantiles:
                out[q][i, :] = qdict[q]    # constant across horizon (stationary)

        return out

    def predict_p_nonzero(self) -> np.ndarray:
        """P(Y_t > 0) for each series × horizon. Useful for replenishment triggers."""
        assert self._is_fit, "Call .fit() first"
        N   = len(self._params)
        out = np.zeros((N, self.horizon))
        for i, p in enumerate(self._params):
            out[i, :] = 1.0 - p.p_zero
        return out

    def predict_p_exceed(self, threshold: np.ndarray) -> np.ndarray:
        """
        P(Y_t > threshold[i]) for each series.
        Useful for: "what is the probability we sell more than safety stock?"
        threshold : (N,) array, one threshold per series.
        """
        assert self._is_fit
        N   = len(self._params)
        out = np.zeros((N, self.horizon))
        for i, p in enumerate(self._params):
            # CDF at threshold[i], then P(exceed) = 1 - CDF
            cdf_val = 0.0
            k = 0
            thr = int(threshold[i])
            while k <= thr:
                cdf_val += _zinb_pmf(np.array([k]), p.pi, p.mu, p.r)[0]
                k += 1
            out[i, :] = max(0.0, 1.0 - cdf_val)
        return out

    def safety_stock(
        self,
        service_level: float = 0.95,
        lead_time_days: int  = 3,
    ) -> np.ndarray:
        """
        Compute safety stock for each series using the ZINB distribution.

        Aggregates demand over lead_time_days by convolution approximation:
          μ_LT = lead_time × μ_day
          σ²_LT = lead_time × σ²_day
        Then inverts the ZINB quantile at service_level.

        Returns (N,) integer safety stock levels.
        """
        assert self._is_fit
        N  = len(self._params)
        ss = np.zeros(N, dtype=int)
        for i, p in enumerate(self._params):
            # Scale params to lead-time horizon
            mu_lt  = p.mu * lead_time_days
            var_lt = p.variance * lead_time_days
            # Re-estimate r for lead-time scale
            r_lt   = max(mu_lt ** 2 / max(var_lt - mu_lt, 0.01), 0.01)
            pi_lt  = p.pi ** lead_time_days   # structural zeros compound
            p_lt   = ZINBParams(pi=float(pi_lt), mu=float(mu_lt), r=float(r_lt))
            ss[i]  = int(p_lt.quantile(service_level))
        return ss

    def diagnostics(self, Y: np.ndarray) -> pd.DataFrame:
        """
        Per-series diagnostics: fitted params, goodness-of-fit stats.
        """
        assert self._is_fit
        rows = []
        for i, p in enumerate(self._params):
            y_obs   = Y[i][-self.window:] if Y.shape[1] > self.window else Y[i]
            y_obs   = y_obs[~np.isnan(y_obs)]
            n       = len(y_obs)
            frac_0  = (y_obs == 0).mean() if n > 0 else np.nan
            rows.append({
                "series_idx":   i,
                "pi":           round(p.pi,  4),
                "mu":           round(p.mu,  4),
                "r":            round(p.r,   4),
                "mean_E_Y":     round(p.mean, 4),
                "var":          round(p.variance, 4),
                "p_zero_fitted": round(p.p_zero, 4),
                "p_zero_obs":   round(frac_0, 4),
                "loglik":       round(p.loglik, 2),
                "converged":    p.converged,
                "n_obs":        n,
            })
        return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# ZINB-GLM — time-varying μ via log-linear covariates
# ─────────────────────────────────────────────────────────────────────────────

class ZINBGLMForecaster:
    """
    ZINB-GLM: models log(μ_t) as a linear function of covariates.

    log(μ_t) = β₀ + β₁·day_of_week + β₂·holiday_flag
               + β₃·promo_flag + β₄·trend + …
    logit(π)  = γ₀ + γ₁·lifecycle_score     (lifecycle → pi)

    Fits via Alternating IRLS + EM. Suitable for A/B lumpy items where
    covariates (promotions, holidays) drive the demand SIZE and FREQUENCY.

    For production use, consider statsmodels or pymc for full Bayesian
    treatment; this is a lightweight implementation for prototyping.
    """

    def __init__(
        self,
        horizon:   int   = 28,
        quantiles: Tuple = (0.1, 0.5, 0.9),
        max_iter:  int   = 100,
    ):
        self.horizon   = horizon
        self.quantiles = quantiles
        self.max_iter  = max_iter
        self._beta:   Optional[np.ndarray] = None   # log-μ coefficients
        self._gamma:  Optional[np.ndarray] = None   # logit-π coefficients
        self._r:      float                = 1.0
        self._is_fit  = False

    def fit(
        self,
        y:           np.ndarray,    # (T,) observed demand
        X_mu:        np.ndarray,    # (T, p) covariates for log(μ)
        X_pi:        Optional[np.ndarray] = None,  # (T, q) for logit(π)
    ) -> "ZINBGLMForecaster":
        """
        Fit ZINB-GLM on a single series with covariate matrices.

        X_mu  : design matrix (T × p) — holidays, promos, DoW dummies, etc.
        X_pi  : design matrix (T × q) — lifecycle, seasonality of zeros, etc.
                If None, π is fitted as a scalar intercept.
        """
        T = len(y)
        if X_pi is None:
            X_pi = np.ones((T, 1))

        p   = X_mu.shape[1]
        q   = X_pi.shape[1]

        # Initialise via moment-based ZINB
        init = _fit_zinb_em(y.astype(float))
        self._beta  = np.zeros(p)
        self._beta[0] = np.log(max(init.mu, 0.01))
        self._gamma = np.zeros(q)
        self._gamma[0] = np.log(init.pi / (1 - init.pi + 1e-6))
        self._r     = init.r

        y_f = y.astype(float)

        for _ in range(self.max_iter):
            mu  = np.exp(X_mu @ self._beta)
            pi  = 1.0 / (1.0 + np.exp(-(X_pi @ self._gamma)))
            mu  = np.clip(mu, 0.01, 1e6)
            pi  = np.clip(pi, 1e-6, 1.0 - 1e-6)
            r   = self._r

            # ── E-step: posterior weight for structural zeros ────
            p_nb_zero = (r / (r + mu)) ** r
            denom     = pi + (1.0 - pi) * p_nb_zero + 1e-12
            z         = np.where(y_f == 0, pi / denom, 0.0)  # only for zeros

            # ── M-step: update β (log-μ via weighted NB regression) ─
            # Use Newton step with working weights
            w_nb  = (1.0 - z)                   # obs weight for NB component
            mu_nb = np.clip(mu, 0.01, 1e6)
            # Gradient w.r.t. β (score of log-likelihood)
            resid = w_nb * (y_f - mu_nb)
            grad_beta = X_mu.T @ resid
            # Hessian approximation
            H_beta    = -(X_mu.T * (w_nb * mu_nb)) @ X_mu
            try:
                delta = np.linalg.solve(H_beta - 1e-6 * np.eye(p), grad_beta)
            except np.linalg.LinAlgError:
                break
            self._beta = self._beta - 0.5 * delta     # damped step

            # ── M-step: update γ (logit-π) ───────────────────────
            resid_pi  = z - pi
            grad_gamma = X_pi.T @ (resid_pi * pi * (1.0 - pi))
            H_gamma    = -(X_pi.T * (pi * (1.0 - pi))) @ X_pi
            try:
                delta_g = np.linalg.solve(H_gamma - 1e-6 * np.eye(q), grad_gamma)
            except np.linalg.LinAlgError:
                break
            self._gamma = self._gamma - 0.5 * delta_g

            # ── M-step: update r (moment matching) ───────────────
            nb_obs = (1.0 - z)
            nb_var = np.average((y_f - mu_nb) ** 2, weights=nb_obs)
            self._r = max(mu_nb.mean() ** 2 / max(nb_var - mu_nb.mean(), 0.01), 0.01)
            self._r = min(self._r, 1000.0)

        self._is_fit = True
        return self

    def predict(
        self,
        X_mu_future: np.ndarray,    # (horizon, p) future covariate matrix
        X_pi_future: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Predict for the forecast horizon using future covariates.

        Returns dict with: mean, p10, p50, p90, p_nonzero
        """
        assert self._is_fit, "Call .fit() first"
        if X_pi_future is None:
            X_pi_future = np.ones((self.horizon, 1))

        mu_hat = np.exp(X_mu_future @ self._beta)
        pi_hat = 1.0 / (1.0 + np.exp(-(X_pi_future @ self._gamma)))
        mu_hat = np.clip(mu_hat, 0.01, 1e6)
        pi_hat = np.clip(pi_hat, 1e-6, 1.0 - 1e-6)

        mean      = (1.0 - pi_hat) * mu_hat
        p_nonzero = 1.0 - (pi_hat + (1.0 - pi_hat) * (self._r / (self._r + mu_hat)) ** self._r)

        q_out = {q: np.zeros(self.horizon) for q in self.quantiles}
        for t in range(self.horizon):
            qdict = _zinb_quantile_batch(
                self.quantiles, float(pi_hat[t]), float(mu_hat[t]), self._r
            )
            for q in self.quantiles:
                q_out[q][t] = qdict[q]

        return {
            "mean":      np.maximum(mean, 0.0),
            "p_nonzero": np.maximum(p_nonzero, 0.0),
            **{f"p{int(q*100)}": q_out[q] for q in self.quantiles},
        }


# ─────────────────────────────────────────────────────────────────────────────
# Convenience: batch predict → DataFrame
# ─────────────────────────────────────────────────────────────────────────────

def zinb_forecast_to_df(
    forecaster:  ZINBForecaster,
    profile:     pd.DataFrame,        # must have site_id, article_id columns
    horizon:     int = 28,
) -> pd.DataFrame:
    """
    Convert ZINBForecaster predictions to the standard forecast DataFrame
    used by ForecastDispatcher.
    """
    mean_mat   = forecaster.predict()
    qdict      = forecaster.predict_quantiles()
    p_nonzero  = forecaster.predict_p_nonzero()

    rows = []
    for i, (_, row) in enumerate(profile.iterrows()):
        for d in range(horizon):
            rows.append({
                "site_id":      row["site_id"],
                "article_id":   row["article_id"],
                "day_offset":   d + 1,
                "forecast_p50": float(qdict[0.5][i, d]),
                "forecast_p10": float(qdict[0.1][i, d]),
                "forecast_p90": float(qdict[0.9][i, d]),
                "forecast_mean": float(mean_mat[i, d]),
                "p_nonzero":    float(p_nonzero[i, d]),
                "model_used":   "zinb",
            })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Quick smoke test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    rng = np.random.default_rng(42)

    # Simulate 3 lumpy series
    # Series 0: frequent zeros, medium demand  (slow mover)
    # Series 1: very infrequent demand (near-dead)
    # Series 2: occasional large spikes
    T = 365
    s0 = rng.negative_binomial(n=0.5, p=0.6, size=T) * rng.binomial(1, 0.35, size=T)
    s1 = rng.negative_binomial(n=0.3, p=0.7, size=T) * rng.binomial(1, 0.08, size=T)
    s2 = rng.negative_binomial(n=2.0, p=0.4, size=T) * rng.binomial(1, 0.20, size=T)
    Y  = np.vstack([s0, s1, s2]).astype(float)

    print(f"{'Series':<10} {'Mean':>8} {'Zero%':>8} {'Max':>6}")
    print("-" * 35)
    for i, y in enumerate([s0, s1, s2]):
        print(f"  Series {i}  {y.mean():>8.3f} {(y==0).mean()*100:>7.1f}% {int(y.max()):>5d}")

    forecaster = ZINBForecaster(window=180, method="em", horizon=28)
    forecaster.fit(Y)

    print("\n-- Fitted ZINB Parameters ---------------------------------")
    for i, p in enumerate(forecaster._params):
        print(
            f"  Series {i}: π={p.pi:.3f}  μ={p.mu:.3f}  r={p.r:.3f}  "
            f"E[Y]={p.mean:.3f}  P(zero)={p.p_zero:.3f}  converged={p.converged}"
        )

    qdict = forecaster.predict_quantiles()
    print("\n── 28-day Quantile Forecasts (mean over horizon) ──────")
    for i in range(3):
        print(
            f"  Series {i}: P10={qdict[0.1][i].mean():.2f}  "
            f"P50={qdict[0.5][i].mean():.2f}  "
            f"P90={qdict[0.9][i].mean():.2f}"
        )

    ss = forecaster.safety_stock(service_level=0.95, lead_time_days=3)
    print(f"\n── Safety Stock (95% SL, 3-day lead time) ─────────────")
    for i, s in enumerate(ss):
        print(f"  Series {i}: safety_stock = {s} units")

    diag = forecaster.diagnostics(Y)
    print("\n── Diagnostics ─────────────────────────────────────────")
    print(diag[["series_idx","pi","mu","r","mean_E_Y","p_zero_fitted",
                "p_zero_obs","loglik","converged"]].to_string(index=False))

    # ── ZINB-GLM demo ─────────────────────────────────────────────────────────
    print("\n── ZINB-GLM (with covariates) ──────────────────────────")
    y_glm = s0.astype(float)
    # Build covariate matrix: intercept + trend + weekend flag
    X_mu = np.column_stack([
        np.ones(T),
        np.arange(T) / T,                      # slow trend
        (np.arange(T) % 7 >= 5).astype(float), # weekend
    ])
    X_pi = np.ones((T, 1))  # constant π

    glm = ZINBGLMForecaster(horizon=14)
    glm.fit(y_glm, X_mu, X_pi)

    # Future: 14 days, weekend pattern continues
    idx_future   = np.arange(T, T + 14)
    X_mu_future  = np.column_stack([
        np.ones(14),
        idx_future / T,
        (idx_future % 7 >= 5).astype(float),
    ])
    pred = glm.predict(X_mu_future)
    print(f"  GLM 14-day forecast: P10={pred['p10'].mean():.2f}  "
          f"P50={pred['p50'].mean():.2f}  P90={pred['p90'].mean():.2f}")
    print(f"  Mean demand / day  : {pred['mean'].mean():.3f}")
    print(f"  Avg P(demand>0)    : {pred['p_nonzero'].mean():.3f}")

    print("\n✓ ZINB smoke test passed\n")

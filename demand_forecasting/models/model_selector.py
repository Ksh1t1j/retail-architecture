"""
Automatic Model Selector
=========================
Routes every (site × article) series to the optimal forecasting model
based on its demand pattern, data availability, and revenue tier.

This is the ORCHESTRATION layer that ties all models together.

Decision tree:
  1. Segment (from ABCClassifier)         → which model family
  2. Demand pattern (ADI, CV²)            → which specific model
  3. Revenue tier                         → optimised vs fast path
  4. History length                       → foundation model for cold-start
  5. Lifecycle stage                      → TSB if declining/clearance

Output per series:
  model_used: "lgbm_global" | "lgbm_global_weekly" | "nhits" | "tft" |
              "tsb" | "sba" | "two_part" | "zinb" |
              "foundation_zero_shot" | "moving_average"
  forecast: (horizon,) array
  p10, p90: (horizon,) arrays
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


@dataclass
class ModelSelectionRule:
    """
    A rule that maps series characteristics to a model recommendation.
    Rules are evaluated in priority order; first match wins.
    """
    name:        str
    priority:    int          # lower = evaluated first
    conditions:  Dict         # {field: condition_fn or value}
    model:       str          # model identifier
    reason:      str          # human-readable explanation


# ─────────────────────────────────────────────────────────────────────────────
# Default rule set
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_RULES: List[ModelSelectionRule] = [

    ModelSelectionRule(
        name="dead_item", priority=10,
        conditions={"segment": "D"},
        model="moving_average",
        reason="No recent sales — heuristic only",
    ),
    ModelSelectionRule(
        name="new_item_cold_start", priority=20,
        conditions={"segment": "NEW", "history_days": lambda x: x < 14},
        model="foundation_zero_shot",
        reason="Insufficient history — foundation model zero-shot",
    ),
    ModelSelectionRule(
        name="declining_lifecycle", priority=25,
        conditions={"lifecycle_stage": lambda s: s in ("declining", "clearance")},
        model="tsb",
        reason="Declining demand — TSB handles obsolescence correctly",
    ),
    ModelSelectionRule(
        name="lumpy_high_value_probabilistic", priority=28,
        conditions={
            "intermittency_class": "lumpy",
            "total_revenue": lambda r: r > 50000,   # top-tier lumpy: full dist needed
            "history_days":  lambda x: x >= 90,
        },
        model="zinb",
        reason="Top lumpy item — ZINB gives full predictive distribution for safety stock",
    ),
    ModelSelectionRule(
        name="lumpy_high_value", priority=30,
        conditions={
            "intermittency_class": "lumpy",
            "total_revenue": lambda r: r > 10000,
        },
        model="two_part",
        reason="Lumpy high-value — two-part model for best accuracy",
    ),
    ModelSelectionRule(
        name="lumpy_low_value", priority=35,
        conditions={"intermittency_class": "lumpy"},
        model="tsb",
        reason="Lumpy low-value — TSB (fast, handles irregular demand)",
    ),
    ModelSelectionRule(
        name="intermittent_any", priority=40,
        conditions={"intermittency_class": "intermittent"},
        model="tsb",
        reason="Intermittent — TSB (better than Croston for obsolescence)",
    ),
    ModelSelectionRule(
        name="smooth_a_top_strategic", priority=50,
        conditions={
            "segment": "A",
            "total_revenue": lambda r: r > 500000,   # top-tier revenue
        },
        model="tft",
        reason="Top A item — TFT for best accuracy with covariate support",
    ),
    ModelSelectionRule(
        name="smooth_a_erratic", priority=55,
        conditions={"segment": "A", "intermittency_class": "erratic"},
        model="nhits",
        reason="Erratic A item — N-HiTS handles volatile series well",
    ),
    ModelSelectionRule(
        name="smooth_a_standard", priority=60,
        conditions={"segment": "A"},
        model="lgbm_global",
        reason="Standard A item — Global LightGBM (fast, accurate, interpretable)",
    ),
    ModelSelectionRule(
        name="smooth_b_any", priority=70,
        conditions={"segment": "B"},
        model="lgbm_global_weekly",
        reason="B item — Global LightGBM at weekly granularity",
    ),
    ModelSelectionRule(
        name="c_item_short_history", priority=80,
        conditions={
            "segment": "C",
            "history_days": lambda x: x < 90,
        },
        model="foundation_zero_shot",
        reason="C item with short history — foundation model zero-shot",
    ),
    ModelSelectionRule(
        name="c_item_smooth", priority=90,
        conditions={"segment": "C", "intermittency_class": "smooth"},
        model="sba",
        reason="C item, smooth — SBA (bias-corrected Croston)",
    ),
    ModelSelectionRule(
        name="c_item_default", priority=100,
        conditions={"segment": "C"},
        model="tsb",
        reason="C item — TSB default for C items",
    ),
    ModelSelectionRule(
        name="catch_all", priority=999,
        conditions={},
        model="moving_average",
        reason="Catch-all fallback",
    ),
]


# ─────────────────────────────────────────────────────────────────────────────
# Model Selector
# ─────────────────────────────────────────────────────────────────────────────

class ModelSelector:
    """
    Given a classified series profile, selects the optimal forecasting model.

    Input: pd.DataFrame from ABCClassifier.fit_transform(), enriched with:
      • history_days, lifecycle_stage, total_revenue
    Output: same DataFrame + columns: model_recommended, selection_reason

    Category-aware routing
    ----------------------
    Pass ``with_category_rules=True`` (default) to prepend category-specific
    rules (electronics, fresh_produce, dairy, kitchen, utilities) before the
    generic DEFAULT_RULES.  Category rules have priority < 12, so they are
    evaluated first and override generic segment-only rules.

    Example::

        selector = ModelSelector(with_category_rules=True)
        selected = selector.select(classified_df)   # classified_df has category_l1 column
    """

    def __init__(
        self,
        rules: List[ModelSelectionRule] = None,
        with_category_rules: bool = True,
    ):
        base_rules = list(rules or DEFAULT_RULES)
        if with_category_rules:
            try:
                from demand_forecasting.segmentation.category_taxonomy import build_category_rules
                base_rules = build_category_rules() + base_rules
            except ImportError:
                pass   # category_taxonomy not available — fall back to generic rules

        self.rules = sorted(base_rules, key=lambda r: r.priority)

    def select(self, profile: pd.DataFrame) -> pd.DataFrame:
        """
        Assign model recommendation to each series.
        """
        results = []
        for _, row in profile.iterrows():
            model, reason = self._match(row)
            results.append((model, reason))

        profile = profile.copy()
        profile["model_recommended"] = [r[0] for r in results]
        profile["selection_reason"]  = [r[1] for r in results]
        return profile

    def _match(self, row: pd.Series) -> Tuple[str, str]:
        for rule in self.rules:
            if self._check_conditions(row, rule.conditions):
                return rule.model, rule.reason
        return "moving_average", "No rule matched — fallback"

    def _check_conditions(self, row: pd.Series, conditions: Dict) -> bool:
        for field, condition in conditions.items():
            if field not in row.index:
                return False
            val = row[field]
            if callable(condition):
                if not condition(val):
                    return False
            else:
                if val != condition:
                    return False
        return True

    def summary(self, selected: pd.DataFrame) -> pd.DataFrame:
        """Print model distribution across all series."""
        dist = (
            selected.groupby("model_recommended")
            .agg(
                n_series=("site_id", "count"),
                total_revenue=("total_revenue", "sum"),
            )
            .assign(
                revenue_pct=lambda d: d["total_revenue"] / d["total_revenue"].sum()
            )
            .sort_values("revenue_pct", ascending=False)
        )
        print("\n" + "=" * 65)
        print("  MODEL SELECTION DISTRIBUTION")
        print("=" * 65)
        print(dist.to_string())
        print("=" * 65 + "\n")
        return dist


# ─────────────────────────────────────────────────────────────────────────────
# Forecast Dispatcher — runs the right model for each group
# ─────────────────────────────────────────────────────────────────────────────

class ForecastDispatcher:
    """
    Given the model selection, dispatches each group of series to
    the appropriate forecasting model and collects results.

    This is the top-level orchestrator:
      1. Select model per series    → ModelSelector
      2. Group series by model type → batched inference
      3. Collect + merge results    → one forecast DataFrame

    For 10M series, this runs as a Spark job.
    For prototyping, it runs locally on a subset.
    """

    def __init__(
        self,
        horizon:             int  = 28,
        use_foundation:      bool = True,
        use_neural:          bool = False,   # requires GPU for large scale
        event_multipliers:   Optional[Dict[str, float]] = None,
    ):
        self.horizon           = horizon
        self.use_foundation    = use_foundation
        self.use_neural        = use_neural
        self.event_multipliers = event_multipliers or {}

        # Lazy-load models on first use
        self._lgbm_model      = None
        self._tsb_model       = None
        self._two_part_model  = None
        self._zinb_model      = None
        self._foundation      = None
        self._nhits_model     = None
        self._tft_model       = None

    def dispatch(
        self,
        selected_df:    pd.DataFrame,    # output of ModelSelector.select()
        sales_matrix:   np.ndarray,      # (N_series, T_periods)
        sales_features: pd.DataFrame,    # pre-computed features for ML models
    ) -> pd.DataFrame:
        """
        Run all model groups and return combined forecast DataFrame.

        Returns
        -------
        pd.DataFrame
            Columns: site_id, article_id, day_offset, forecast_p50,
                     forecast_p10, forecast_p90, model_used, selection_reason
        """
        all_forecasts = []

        # Group series by model
        for model_name, group in selected_df.groupby("model_recommended"):
            idx      = group.index.tolist()
            Y        = sales_matrix[idx]
            n_series = len(idx)

            print(f"  Dispatching {n_series:,} series → {model_name}")

            if model_name in ("lgbm_global", "lgbm_global_weekly"):
                forecasts = self._run_lgbm(group, sales_features, model_name)

            elif model_name == "tft" and self.use_neural:
                forecasts = self._run_tft(group, sales_features)

            elif model_name == "nhits" and self.use_neural:
                forecasts = self._run_nhits(group, sales_features)

            elif model_name == "tsb":
                forecasts = self._run_tsb(Y, group)

            elif model_name == "zinb":
                forecasts = self._run_zinb(Y, group)

            elif model_name == "two_part":
                forecasts = self._run_two_part(group, sales_features)

            elif model_name == "sba":
                from .intermittent_forecaster import CrostonForecaster
                m = CrostonForecaster(use_sba=True)
                m.fit(Y)
                raw = m.predict(self.horizon)
                forecasts = self._matrix_to_df(raw, group, "sba")

            elif model_name == "foundation_zero_shot" and self.use_foundation:
                forecasts = self._run_foundation(Y, group)

            else:
                # Moving average fallback (also catches unloadable models)
                from .intermittent_forecaster import moving_average_forecast
                raw = moving_average_forecast(Y, self.horizon)
                forecasts = self._matrix_to_df(raw, group, "moving_average")

            # Apply event multipliers to forecast
            if self.event_multipliers:
                forecasts = self._apply_multipliers(forecasts, group)

            forecasts["selection_reason"] = group["selection_reason"].values[0] \
                                            if len(group) > 0 else ""
            all_forecasts.append(forecasts)

        if not all_forecasts:
            return pd.DataFrame()

        return pd.concat(all_forecasts, ignore_index=True)

    # ── Model runners ──────────────────────────────────────────────────────────

    def _run_lgbm(self, group, features, model_name):
        """Placeholder: in production, use GlobalLGBMForecaster.predict()"""
        if self._lgbm_model is None:
            from .global_lgbm_forecaster import GlobalLGBMForecaster
            # Load pre-trained model
            try:
                self._lgbm_model = GlobalLGBMForecaster.load("models/saved/lgbm_global")
            except Exception:
                self._lgbm_model = "not_loaded"

        if self._lgbm_model == "not_loaded":
            # Fallback to moving average
            n = len(group)
            raw = np.zeros((n, self.horizon))
            return self._matrix_to_df(raw, group, "lgbm_fallback_ma")

        result = self._lgbm_model.predict(
            features[features.index.isin(group.index)],
            event_multipliers=self.event_multipliers,
        )
        return result

    def _run_tsb(self, Y, group):
        from .tsb_forecaster import TSBForecaster
        m = TSBForecaster(optimise_alpha=False)
        m.fit(Y)
        raw   = m.predict(self.horizon)
        qdict = m.predict_quantiles(self.horizon)
        return self._matrix_to_df(raw, group, "tsb",
                                   p10=qdict[0.1], p90=qdict[0.9])

    def _run_zinb(self, Y: np.ndarray, group: pd.DataFrame) -> pd.DataFrame:
        """
        Zero-Inflated Negative Binomial forecaster.
        Returns full predictive distribution (P10/P50/P90) + p_nonzero.
        Used for top-tier lumpy items where safety-stock accuracy matters most.
        """
        from .zero_inflated import ZINBForecaster, zinb_forecast_to_df

        if self._zinb_model is None:
            self._zinb_model = ZINBForecaster(
                window    = 180,
                min_obs   = 28,
                method    = "em",
                horizon   = self.horizon,
                quantiles = (0.1, 0.5, 0.9),
            )

        self._zinb_model.fit(Y)
        return zinb_forecast_to_df(self._zinb_model, group, self.horizon)

    def _run_two_part(self, group, features):
        """Placeholder: in production, use TwoPartModel.predict()"""
        from .intermittent_forecaster import moving_average_forecast
        n   = len(group)
        raw = np.zeros((n, self.horizon))
        return self._matrix_to_df(raw, group, "two_part_placeholder")

    def _run_foundation(self, Y, group):
        if self._foundation is None:
            from .foundation_models import FoundationModelRouter
            self._foundation = FoundationModelRouter(horizon=self.horizon)

        series_list = [Y[i] for i in range(len(Y))]
        results     = self._foundation.predict_batch(
            series_list, quantiles=(0.1, 0.5, 0.9)
        )

        rows = []
        for i, (_, row) in enumerate(group.iterrows()):
            qdict = results[i]
            for d in range(self.horizon):
                rows.append({
                    "site_id":     row["site_id"],
                    "article_id":  row["article_id"],
                    "day_offset":  d + 1,
                    "forecast_p50": float(qdict[0.5][d]),
                    "forecast_p10": float(qdict[0.1][d]),
                    "forecast_p90": float(qdict[0.9][d]),
                    "model_used":  self._foundation.model_type,
                })
        return pd.DataFrame(rows)

    def _run_nhits(self, group, features):
        """Neural N-HiTS — requires neuralforecast installed."""
        from .neural_forecasters import NHiTSForecaster, to_nixtla_format
        # Placeholder
        n = len(group)
        return self._matrix_to_df(np.zeros((n, self.horizon)), group, "nhits_placeholder")

    def _run_tft(self, group, features):
        """Neural TFT — requires neuralforecast + GPU."""
        n = len(group)
        return self._matrix_to_df(np.zeros((n, self.horizon)), group, "tft_placeholder")

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _matrix_to_df(
        self,
        matrix:  np.ndarray,    # (N, horizon)
        group:   pd.DataFrame,
        model:   str,
        p10:     Optional[np.ndarray] = None,
        p90:     Optional[np.ndarray] = None,
    ) -> pd.DataFrame:
        rows = []
        for i, (_, row) in enumerate(group.iterrows()):
            for d in range(self.horizon):
                rows.append({
                    "site_id":      row["site_id"],
                    "article_id":   row["article_id"],
                    "day_offset":   d + 1,
                    "forecast_p50": max(0.0, float(matrix[i, d])),
                    "forecast_p10": max(0.0, float(p10[i, d])) if p10 is not None else None,
                    "forecast_p90": max(0.0, float(p90[i, d])) if p90 is not None else None,
                    "model_used":   model,
                })
        return pd.DataFrame(rows)

    def _apply_multipliers(
        self,
        forecasts:    pd.DataFrame,
        group:        pd.DataFrame,
    ) -> pd.DataFrame:
        """Apply event demand multipliers to forecast output."""
        if "category_l1" not in group.columns:
            return forecasts
        cat_map  = group.set_index("article_id")["category_l1"].to_dict()
        mult_map = self.event_multipliers

        def get_mult(article_id: str) -> float:
            cat = cat_map.get(article_id, "")
            return mult_map.get(cat, 1.0)

        forecasts = forecasts.copy()
        forecasts["_mult"] = forecasts["article_id"].map(get_mult).fillna(1.0)
        for col in ["forecast_p50", "forecast_p10", "forecast_p90"]:
            if col in forecasts.columns and forecasts[col].notna().any():
                forecasts[col] = forecasts[col] * forecasts["_mult"]
        forecasts.drop(columns=["_mult"], inplace=True)
        return forecasts

"""
Demand Forecast Override & Dynamic Pricing Engine
===================================================
How internal signals (reviews, RTO, cancellations) AND external events
jointly modify demand forecasts and pricing decisions.

DESIGN PRINCIPLE
─────────────────
The base demand forecast model (LightGBM / DeepAR / TFT) produces a
"business-as-usual" forecast. This module produces ADJUSTMENTS — both
multipliers and additive shifts — that are layered on top.

TWO SIGNAL STREAMS
───────────────────

  INTERNAL SIGNALS (slower-moving, product quality)
    • Review sentiment trend    → demand correction
    • RTO rate                  → true demand = gross demand × (1 - rto_rate)
    • Cancellation rate         → true demand = gross orders × (1 - cancel_rate)
    • Product quality decline   → forward demand suppression

  EXTERNAL SIGNALS (faster-moving, market context)
    • Supply shock (gas scarcity) → demand surge for substitutes
    • Weather event               → demand surge/drop by category
    • Festival                    → predictable seasonal surge
    • Social trend / viral        → sudden spike, short duration
    • Competitor sale             → demand dip (price competition)
    • Economic shock              → demand shift (value vs premium)

DEMAND FORECASTING INTEGRATION
────────────────────────────────
  Base model produces:  forecast[t] for each SKU for each day
  Adjustment produces:  multiplier[t] × forecast[t] + additive_shock[t]

  Final demand = base_forecast × quality_multiplier × event_multiplier
               + event_additive_shock

PRICING INTEGRATION
────────────────────
  Base price = cost + target_margin
  Event-adjusted = base_price × (1 + demand_elasticity × (multiplier - 1))
  Constrained by: max_raise_pct, brand guidelines, regulatory caps

ARCHITECTURE NOTE
──────────────────
This module produces AdjustedDemandSignal and PricingRecommendation objects
that are written to:
  • Feature Store → demand model covariates
  • Pricing Engine API → real-time price updates
  • Recommendation Ranker → event boost multipliers
  • OMS → inventory reorder triggers
  • Procurement → purchase order upsizing
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum
from typing import Dict, List, Optional, Tuple

from .event_schema import (
    CategoryImpact,
    DemandImpact,
    EventDuration,
    EventType,
    ExternalEvent,
    PricingImpact,
)


# ─────────────────────────────────────────────────────────────────────────────
# Demand Adjustment Signal
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DemandAdjustment:
    """
    A structured demand adjustment for a single SKU over a time window.
    Applied on top of the base forecast model output.
    """
    sku_id:           str
    category:         str

    # Time window of the adjustment
    valid_from:       date
    valid_to:         date   # inclusive

    # Multiplicative override (applied to base forecast)
    # final_forecast[t] = base[t] × demand_multiplier
    demand_multiplier: float = 1.0

    # Additive spike (for sudden, short surges that the model won't capture)
    additive_units:   float = 0.0

    # Confidence: lower confidence = wider forecast intervals
    confidence:       float = 1.0

    # Source breakdown — for explainability and monitoring
    sources: Dict[str, float] = field(default_factory=dict)
    # e.g. {"gas_scarcity_event": 2.5, "declining_reviews": 0.85,
    #        "high_rto_correction": 0.92}

    # Derived final multiplier (product of all sources)
    @property
    def net_multiplier(self) -> float:
        if not self.sources:
            return self.demand_multiplier
        result = 1.0
        for v in self.sources.values():
            result *= v
        return round(result, 4)

    # For inventory: how many extra units to safety-stock?
    extra_safety_stock_units: int = 0


@dataclass
class PricingRecommendation:
    """
    A pricing recommendation for a single SKU given current signals.
    """
    sku_id:                str
    current_price:         float
    recommended_price:     float
    recommended_price_min: float   # lower bound (maintain margin)
    recommended_price_max: float   # upper bound (brand + regulatory cap)

    # Reasoning
    price_change_pct:      float  = 0.0
    rationale:             str    = ""

    # When to apply and how long to hold
    valid_from:            date   = field(default_factory=date.today)
    valid_to:              Optional[date] = None  # None = hold until next review

    # Signals driving the recommendation
    drivers: Dict[str, str] = field(default_factory=dict)
    # e.g. {"demand_surge": "+150%", "rto_cost_burden": "+₹45/unit",
    #        "competitor_price": "₹2,800", "ethical_cap": "max +10%"}

    # Alert flags
    is_price_gouging_risk: bool   = False   # review needed before applying
    requires_approval:     bool   = False   # high-impact change needing human sign-off


# ─────────────────────────────────────────────────────────────────────────────
# Internal Signal Demand Corrector
# ─────────────────────────────────────────────────────────────────────────────

class InternalSignalDemandCorrector:
    """
    Applies corrections to the gross demand signal based on:
      1. RTO / Cancellation rate → net true demand
      2. Review quality trend    → forward demand decay/growth
      3. Fake review adjustment  → correct inflated product scores
      4. Inventory accuracy      → correct for phantom stock

    These corrections run BEFORE the demand forecast model sees the data,
    ensuring the model trains on true net demand, not gross order volume.

    This is architecturally critical: a product with 1,000 orders/day
    but 30% cancellation has TRUE demand of 700 units/day.
    The demand model must see 700, not 1,000.
    """

    def compute_net_demand_multiplier(
        self,
        gross_orders_30d:        float,
        cancellation_rate_30d:   float,
        rto_rate_30d:            float,
        review_rating_trend:     str,    # IMPROVING / STABLE / DECLINING
        avg_review_score_30d:    float,
        avg_review_score_prev:   float,
        fake_review_risk_score:  float,
    ) -> Tuple[float, Dict[str, float]]:
        """
        Returns (net_multiplier, source_breakdown).
        net_multiplier applied to gross_orders gives true_demand.
        """
        sources = {}

        # 1. Cancellation correction — remove cancelled orders from demand signal
        cancel_adj = 1.0 - cancellation_rate_30d
        sources["cancellation_correction"] = round(cancel_adj, 4)

        # 2. RTO correction — remove RTOs from fulfilled demand
        rto_adj = 1.0 - (rto_rate_30d * 0.5)
        # Half weight: RTO = customer did want it, but failed delivery
        # Full weight would over-correct
        sources["rto_correction"] = round(rto_adj, 4)

        # 3. Review quality trend → forward demand modifier
        rating_delta = avg_review_score_30d - avg_review_score_prev
        if review_rating_trend == "DECLINING" and rating_delta < -0.3:
            # Significant decline → forward demand will drop; signal the model
            review_adj = max(0.70, 1.0 + rating_delta * 0.5)
            sources["review_decline_signal"] = round(review_adj, 4)
        elif review_rating_trend == "IMPROVING" and rating_delta > 0.3:
            review_adj = min(1.30, 1.0 + rating_delta * 0.3)
            sources["review_improvement_signal"] = round(review_adj, 4)

        # 4. Fake review correction — if fake risk is high, dampen any
        # recent demand boost (may be driven by fake reviews → inflated clicks)
        if fake_review_risk_score > 0.5:
            fake_adj = 1.0 - (fake_review_risk_score - 0.5) * 0.3
            sources["fake_review_dampening"] = round(fake_adj, 4)

        # Net multiplier = product of all corrections
        net = 1.0
        for v in sources.values():
            net *= v
        return round(net, 4), sources

    def compute_rto_price_adjustment(
        self,
        current_price:   float,
        cost_price:      float,
        rto_rate_30d:    float,
        shipping_cost:   float = 80.0,   # ₹ per shipment, each way
    ) -> Dict[str, float]:
        """
        Computes the true effective margin after accounting for RTO costs.
        RTO costs: 2× shipping (outbound + return) per RTO order.

        If effective margin < floor, recommend price increase.
        """
        rto_cost_per_unit  = rto_rate_30d * 2 * shipping_cost
        effective_margin   = current_price - cost_price - rto_cost_per_unit
        gross_margin_pct   = (current_price - cost_price) / current_price
        effective_margin_pct = effective_margin / current_price if current_price > 0 else 0

        # Minimum acceptable margin (configurable per category)
        min_margin_pct = 0.15

        price_increase_needed = 0.0
        if effective_margin_pct < min_margin_pct:
            target_price = (cost_price + rto_cost_per_unit) / (1 - min_margin_pct)
            price_increase_needed = target_price - current_price

        return {
            "rto_cost_per_unit":         round(rto_cost_per_unit, 2),
            "effective_margin":          round(effective_margin, 2),
            "effective_margin_pct":      round(effective_margin_pct, 4),
            "gross_margin_pct":          round(gross_margin_pct, 4),
            "price_increase_needed":     round(price_increase_needed, 2),
            "rto_margin_squeezed":       effective_margin_pct < min_margin_pct,
        }


# ─────────────────────────────────────────────────────────────────────────────
# External Event Demand Override Engine
# ─────────────────────────────────────────────────────────────────────────────

class ExternalEventDemandOverride:
    """
    Applies external event impacts to per-SKU demand forecasts.

    Given an active ExternalEvent and a product's category,
    returns a DemandAdjustment that overrides the base forecast.

    LAYERING LOGIC
    ───────────────
    Multiple events can be active simultaneously (gas scarcity + heat wave).
    Adjustments are COMPOSED:
      • Demand multipliers are MULTIPLIED (conservative: min of multiplicative sum)
      • Additive spikes are SUMMED
      • Pricing: most restrictive policy wins
        (MUST_HOLD overrides CAN_RAISE; SHOULD_HOLD overrides SHOULD_LOWER)
    """

    PRICING_PRIORITY = {
        PricingImpact.MUST_HOLD:    0,   # highest priority (can't override)
        PricingImpact.SHOULD_HOLD:  1,
        PricingImpact.SHOULD_LOWER: 2,
        PricingImpact.CAN_RAISE:    3,   # lowest priority
    }

    def compute_demand_adjustment(
        self,
        sku_id:       str,
        category:     str,
        active_events: List[ExternalEvent],
        base_daily_units: float,
        today:        date = None,
    ) -> Optional[DemandAdjustment]:
        """
        Returns a DemandAdjustment if any active events affect this category,
        else None (no override needed).
        """
        today = today or date.today()

        matching_impacts: List[Tuple[ExternalEvent, CategoryImpact]] = []
        for event in active_events:
            if not event.is_active:
                continue
            for ci in event.category_impacts:
                if self._category_matches(category, ci):
                    matching_impacts.append((event, ci))

        if not matching_impacts:
            return None

        # Compose multipliers across all active events
        net_multiplier = 1.0
        net_additive   = 0.0
        sources        = {}
        pricing_votes  = []

        for event, ci in matching_impacts:
            # Time-gate: apply only within event duration
            end_date = event.event_end_date or (today + timedelta(days=90))
            if today > end_date:
                continue

            # Lag: some downstream effects kick in later
            effective_start = (event.event_start_date or today) + timedelta(days=ci.impact_lag_days)
            if today < effective_start:
                continue

            net_multiplier *= ci.demand_multiplier
            sources[event.title] = ci.demand_multiplier

            # Additive spike for sudden short-duration events
            if event.duration_estimate == EventDuration.SPIKE:
                net_additive += base_daily_units * (ci.demand_multiplier - 1) * 0.3

            pricing_votes.append(ci.pricing_impact)

        if net_multiplier == 1.0 and net_additive == 0.0:
            return None

        # Duration of adjustment = shortest active event's remaining duration
        min_end = min(
            (event.event_end_date or today + timedelta(days=60))
            for event, _ in matching_impacts
        )

        # Safety stock uplift
        extra_units = int(base_daily_units * (net_multiplier - 1) * 7)

        return DemandAdjustment(
            sku_id             = sku_id,
            category           = category,
            valid_from         = today,
            valid_to           = min_end,
            demand_multiplier  = round(net_multiplier, 3),
            additive_units     = round(net_additive, 1),
            confidence         = 0.8,
            sources            = sources,
            extra_safety_stock_units = extra_units,
        )

    def _category_matches(self, sku_category: str, ci: CategoryImpact) -> bool:
        """Check if a category impact applies to this SKU's category."""
        return (
            sku_category == ci.category_l1
            or (ci.category_l2 and sku_category == ci.category_l2)
            or (ci.category_l3 and sku_category == ci.category_l3)
        )


# ─────────────────────────────────────────────────────────────────────────────
# Dynamic Pricing Engine
# ─────────────────────────────────────────────────────────────────────────────

class DynamicPricingEngine:
    """
    Produces PricingRecommendation objects given all active demand signals.

    Inputs:
      • Base price & cost
      • Price elasticity (from Product Profile)
      • Active event demand adjustments
      • Internal signal: RTO cost burden
      • Internal signal: review trend (quality premium or discount)
      • Competitor price (from competitor feed)
      • Business rules: min margin, max raise pct per event type

    Pricing principles (hardcoded for brand safety):
      1. NEVER price gouge during supply shocks / health alerts → MUST_HOLD
      2. Festival electronics → SHOULD_LOWER (drive volume, build loyalty)
      3. Premium quality products with improving reviews → CAN_RAISE slightly
      4. Declining review products → SHOULD_LOWER to clear + protect reputation
      5. High-RTO products → CAN_RAISE to offset logistics cost

    ETHICAL GUARDRAILS
    ───────────────────
    All price changes capped at ±20% of base price in a single update.
    Any raise > 15% flags for human review before applying.
    MUST_HOLD events cannot be overridden by any automated logic.
    """

    ABSOLUTE_CAP_PCT     = 0.20    # max ±20% change in one update
    HUMAN_REVIEW_PCT     = 0.15    # >15% raise → human approval required
    ETHICAL_CRISIS_TYPES = {EventType.SUPPLY_SHOCK, EventType.HEALTH_ALERT}

    def recommend_price(
        self,
        sku_id:            str,
        current_price:     float,
        cost_price:        float,
        price_elasticity:  float,         # negative (e.g. -1.2)
        demand_adj:        Optional[DemandAdjustment],
        rto_margin_impact: Dict[str, float],
        review_trend:      str,            # IMPROVING / STABLE / DECLINING
        avg_review_score:  float,
        competitor_price:  Optional[float],
        active_events:     List[ExternalEvent],
        min_margin_pct:    float = 0.12,
    ) -> PricingRecommendation:

        target = current_price
        drivers = {}
        pricing_constraint = PricingImpact.SHOULD_HOLD
        max_raise_pct = 0.10

        # ── 1. Determine pricing constraint from active events ─────────────────
        for event in active_events:
            if not event.is_active:
                continue
            for ci in event.category_impacts:
                # Ethical override: supply shocks and health alerts → MUST_HOLD
                if event.event_type in self.ETHICAL_CRISIS_TYPES:
                    pricing_constraint = PricingImpact.MUST_HOLD
                    drivers["ethical_crisis_hold"] = f"Event: {event.title}"
                    break
                if ci.pricing_impact == PricingImpact.CAN_RAISE:
                    if pricing_constraint != PricingImpact.MUST_HOLD:
                        pricing_constraint = PricingImpact.CAN_RAISE
                        max_raise_pct = ci.max_price_raise_pct / 100
                        drivers["event_pricing"] = (
                            f"{event.title}: can raise up to {ci.max_price_raise_pct}%"
                        )
                elif ci.pricing_impact == PricingImpact.SHOULD_LOWER:
                    if pricing_constraint not in (
                        PricingImpact.MUST_HOLD, PricingImpact.CAN_RAISE
                    ):
                        pricing_constraint = PricingImpact.SHOULD_LOWER
                        drivers["event_pricing"] = f"{event.title}: should lower to drive volume"

        # ── 2. Demand surge pricing (elasticity-based) ────────────────────────
        if (demand_adj and demand_adj.demand_multiplier > 1.3
                and pricing_constraint == PricingImpact.CAN_RAISE):
            # Price increase = elasticity × demand surge
            # e.g. elasticity=-1.2, multiplier=2.0 → price raise = (-1/1.2) × (2-1) = 0.083 = 8.3%
            price_raise_from_demand = min(
                (-1 / abs(price_elasticity)) * (demand_adj.demand_multiplier - 1),
                max_raise_pct,
            )
            target *= (1 + price_raise_from_demand)
            drivers["demand_surge_raise"] = f"+{price_raise_from_demand:.1%}"

        # ── 3. RTO cost recovery ──────────────────────────────────────────────
        if rto_margin_impact.get("rto_margin_squeezed"):
            increase = rto_margin_impact["price_increase_needed"]
            if pricing_constraint != PricingImpact.MUST_HOLD:
                target += increase
                drivers["rto_cost_recovery"] = f"+₹{increase:.0f}/unit"

        # ── 4. Review-based quality premium / discount ────────────────────────
        if review_trend == "IMPROVING" and avg_review_score >= 4.3:
            if pricing_constraint in (PricingImpact.CAN_RAISE, PricingImpact.SHOULD_HOLD):
                quality_premium = 0.03   # 3% premium for excellent product
                target *= (1 + quality_premium)
                drivers["review_quality_premium"] = "+3%"
        elif review_trend == "DECLINING" and avg_review_score < 3.5:
            discount = 0.08   # 8% markdown to drive clearance
            target *= (1 - discount)
            drivers["review_decline_markdown"] = "-8%"

        # ── 5. Competitor price anchoring ─────────────────────────────────────
        if competitor_price:
            if target > competitor_price * 1.05:
                # We're >5% above competitor → match down to 2% premium
                target = competitor_price * 1.02
                drivers["competitor_match_down"] = f"capped at competitor+2% (₹{competitor_price})"
            elif target < competitor_price * 0.90:
                # We're > 10% below — missed pricing opportunity or intentional?
                # (log but don't auto-raise — may be strategic)
                drivers["below_competitor_note"] = (
                    f"We're {(1 - target/competitor_price):.1%} below competitor "
                    f"(₹{competitor_price}) — review if intentional"
                )

        # ── 6. Hard constraints ───────────────────────────────────────────────
        # Floor: minimum margin
        min_price = cost_price / (1 - min_margin_pct)
        target = max(target, min_price)

        # Ceiling: ±20% absolute cap
        max_price = current_price * (1 + self.ABSOLUTE_CAP_PCT)
        min_adj   = current_price * (1 - self.ABSOLUTE_CAP_PCT)
        target    = min(max(target, min_adj), max_price)

        # MUST_HOLD override
        if pricing_constraint == PricingImpact.MUST_HOLD:
            target = current_price
            drivers["must_hold_override"] = "Ethical/regulatory constraint — no price change"

        # ── Finalize ──────────────────────────────────────────────────────────
        change_pct = (target - current_price) / current_price

        is_gouging_risk = (
            change_pct > 0.10
            and any(e.event_type in self.ETHICAL_CRISIS_TYPES for e in active_events)
        )

        return PricingRecommendation(
            sku_id               = sku_id,
            current_price        = current_price,
            recommended_price    = round(target, 2),
            recommended_price_min = round(min_price, 2),
            recommended_price_max = round(max_price, 2),
            price_change_pct     = round(change_pct, 4),
            rationale            = pricing_constraint.value,
            drivers              = drivers,
            is_price_gouging_risk = is_gouging_risk,
            requires_approval    = abs(change_pct) > self.HUMAN_REVIEW_PCT or is_gouging_risk,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Unified Signal Integrator — the orchestrating class
# ─────────────────────────────────────────────────────────────────────────────

class UnifiedSignalIntegrator:
    """
    Orchestrates ALL signals — internal + external — into final
    demand adjustments, pricing recommendations, and recommendation boost.

    Called:
      • Nightly batch: for all SKUs (demand + pricing signals refreshed)
      • On event detection: for affected categories (immediate override)
      • At recommendation time: for boost multiplier per SKU

    Outputs written to:
      • Feature Store (offline) → demand model covariates
      • Feature Store (online)  → recommendation boost multiplier per SKU
      • Pricing Engine API       → price updates
      • Kafka topic              → inventory reorder triggers
    """

    def __init__(self):
        self.internal  = InternalSignalDemandCorrector()
        self.external  = ExternalEventDemandOverride()
        self.pricing   = DynamicPricingEngine()

    def integrate(
        self,
        # SKU identifiers
        sku_id:              str,
        category:            str,
        # Internal product signals
        gross_orders_30d:    float,
        cancel_rate_30d:     float,
        rto_rate_30d:        float,
        review_trend:        str,
        avg_review_30d:      float,
        avg_review_prev30d:  float,
        fake_risk:           float,
        # Pricing inputs
        current_price:       float,
        cost_price:          float,
        price_elasticity:    float,
        competitor_price:    Optional[float],
        # External events
        active_events:       List[ExternalEvent],
    ) -> Dict:
        """
        Returns a unified dict with demand adjustment, pricing, and reco boost.
        """
        # 1. Compute internal demand correction
        net_mult, int_sources = self.internal.compute_net_demand_multiplier(
            gross_orders_30d    = gross_orders_30d,
            cancellation_rate_30d = cancel_rate_30d,
            rto_rate_30d        = rto_rate_30d,
            review_rating_trend = review_trend,
            avg_review_score_30d    = avg_review_30d,
            avg_review_score_prev   = avg_review_prev30d,
            fake_review_risk_score  = fake_risk,
        )

        # 2. Compute external event demand override
        base_daily = gross_orders_30d / 30
        ext_adj = self.external.compute_demand_adjustment(
            sku_id        = sku_id,
            category      = category,
            active_events = active_events,
            base_daily_units = base_daily * net_mult,
        )

        # 3. Compose final demand multiplier
        final_mult = net_mult * (ext_adj.demand_multiplier if ext_adj else 1.0)
        combined_sources = {**int_sources}
        if ext_adj:
            combined_sources.update(ext_adj.sources)

        # 4. RTO pricing impact
        rto_impact = self.internal.compute_rto_price_adjustment(
            current_price  = current_price,
            cost_price     = cost_price,
            rto_rate_30d   = rto_rate_30d,
        )

        # 5. Pricing recommendation
        price_rec = self.pricing.recommend_price(
            sku_id           = sku_id,
            current_price    = current_price,
            cost_price       = cost_price,
            price_elasticity = price_elasticity,
            demand_adj       = ext_adj,
            rto_margin_impact = rto_impact,
            review_trend     = review_trend,
            avg_review_score = avg_review_30d,
            competitor_price = competitor_price,
            active_events    = active_events,
        )

        # 6. Recommendation boost (for the ranker)
        reco_boost = 1.0
        if ext_adj:
            reco_boost = max(
                ci.reco_boost_multiplier
                for event in active_events
                for ci in event.category_impacts
                if self.external._category_matches(category, ci)
            ) if active_events else 1.0

        return {
            "sku_id":               sku_id,
            "true_demand_30d":      round(gross_orders_30d * net_mult, 1),
            "demand_multiplier":    round(final_mult, 4),
            "demand_sources":       combined_sources,
            "extra_safety_stock":   ext_adj.extra_safety_stock_units if ext_adj else 0,
            "event_active":         ext_adj is not None,
            "pricing":              price_rec,
            "rto_margin_impact":    rto_impact,
            "reco_boost_multiplier": round(reco_boost, 3),
        }

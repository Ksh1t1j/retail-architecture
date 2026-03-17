"""
Event Impact Propagation Graph
================================
Models how an external event (gas scarcity, heatwave, festival, competitor
sale) propagates across product categories — both DIRECT impact and
multi-hop DOWNSTREAM / SUBSTITUTION effects.

Architecture:
  EventDetector → EventImpactGraph → DemandMultiplierTable
                                   → PricingSignalTable
                                   → RecommendationBoostTable

The graph is a weighted directed multi-edge graph:
  Node  = product_category
  Edge  = (source_cat, target_cat, relation_type, multiplier, decay_days)

Relation types:
  DRIVES_DEMAND   : event/product A causes demand spike in B
  SUBSTITUTES     : A is unavailable → demand shifts to B
  DOWNSTREAM      : buying A typically triggers buying B (accessory/consumable)
  SUPPRESSES      : A is preferred; when A unavailable, B is suppressed
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple

import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# Event and impact data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ExternalEvent:
    event_id:       str
    event_type:     str          # SUPPLY_SHOCK / WEATHER / FESTIVAL / COMPETITOR
                                 # HEALTH / ECONOMIC / REGULATORY / SOCIAL
    description:    str
    detected_date:  date
    estimated_duration_days: int
    confidence:     float        # 0-1, from NLP classifier
    geographic_scope: str        # NATIONAL / REGIONAL / LOCAL
    affected_states: List[str]   # empty = national
    raw_signal:     str = ""     # original headline or weather reading
    source:         str = ""     # GDELT / NewsAPI / Weather / Manual


@dataclass
class CategoryImpact:
    category:       str
    relation:       str          # DRIVES_DEMAND / SUBSTITUTES / DOWNSTREAM / SUPPRESSES
    base_multiplier: float       # multiplier at day 0 (e.g. 2.5 = 150% lift)
    decay_rate:     float        # lambda in exp(-λ*t) decay
    delay_days:     int = 0      # days before impact materialises
    duration_days:  int = 30     # max duration of impact
    pricing_action: str = "HOLD" # HOLD / CAN_RAISE / LOWER / COST_PLUS
    priority:       int = 1      # 1=stock up / recommend, 2=monitor, 3=suppress


# ─────────────────────────────────────────────────────────────────────────────
# The Impact Graph
# ─────────────────────────────────────────────────────────────────────────────

# Prebuilt impact templates keyed by (event_type, trigger_keyword)
IMPACT_TEMPLATES: Dict[str, Dict[str, List[CategoryImpact]]] = {

    "gas_shortage": {
        "_meta": {"event_type": "SUPPLY_SHOCK", "duration_days": 60,
                  "geographic_scope": "REGIONAL"},
        "direct": [
            CategoryImpact("kitchen_appliances",  "DRIVES_DEMAND",  2.8, 0.03, delay_days=0,  duration_days=60, pricing_action="HOLD",     priority=1),
            CategoryImpact("small_appliances",    "DRIVES_DEMAND",  2.5, 0.03, delay_days=0,  duration_days=60, pricing_action="HOLD",     priority=1),
            CategoryImpact("microwave_ovens",     "DRIVES_DEMAND",  3.0, 0.02, delay_days=0,  duration_days=60, pricing_action="HOLD",     priority=1),
        ],
        "downstream_l1": [
            CategoryImpact("cookware",            "DOWNSTREAM",     1.9, 0.04, delay_days=2,  duration_days=45, pricing_action="CAN_RAISE", priority=1),
            CategoryImpact("food_storage",        "DOWNSTREAM",     1.5, 0.05, delay_days=3,  duration_days=30, pricing_action="HOLD",     priority=2),
            CategoryImpact("electric_kettles",    "DOWNSTREAM",     2.0, 0.04, delay_days=1,  duration_days=45, pricing_action="CAN_RAISE", priority=1),
        ],
        "downstream_l2": [
            CategoryImpact("kitchen_accessories", "DOWNSTREAM",     1.3, 0.06, delay_days=7,  duration_days=30, pricing_action="HOLD",     priority=2),
            CategoryImpact("cookbooks",           "DOWNSTREAM",     1.2, 0.07, delay_days=10, duration_days=20, pricing_action="HOLD",     priority=3),
        ],
        "suppressed": [
            CategoryImpact("gas_stoves",          "SUPPRESSES",     0.4, 0.02, delay_days=0,  duration_days=60, pricing_action="LOWER",    priority=3),
            CategoryImpact("lpg_accessories",     "SUPPRESSES",     0.3, 0.02, delay_days=0,  duration_days=60, pricing_action="LOWER",    priority=3),
        ],
    },

    "heatwave": {
        "_meta": {"event_type": "WEATHER", "duration_days": 14,
                  "geographic_scope": "REGIONAL"},
        "direct": [
            CategoryImpact("air_conditioners",    "DRIVES_DEMAND",  3.5, 0.05, delay_days=0, duration_days=14, pricing_action="CAN_RAISE", priority=1),
            CategoryImpact("air_coolers",         "DRIVES_DEMAND",  3.0, 0.05, delay_days=0, duration_days=14, pricing_action="CAN_RAISE", priority=1),
            CategoryImpact("fans",                "DRIVES_DEMAND",  2.5, 0.06, delay_days=0, duration_days=14, pricing_action="CAN_RAISE", priority=1),
            CategoryImpact("beverages",           "DRIVES_DEMAND",  2.0, 0.08, delay_days=0, duration_days=14, pricing_action="HOLD",      priority=1),
            CategoryImpact("ice_cream",           "DRIVES_DEMAND",  2.5, 0.08, delay_days=0, duration_days=14, pricing_action="HOLD",      priority=1),
            CategoryImpact("summer_clothing",     "DRIVES_DEMAND",  1.8, 0.06, delay_days=1, duration_days=12, pricing_action="HOLD",      priority=2),
        ],
        "downstream_l1": [
            CategoryImpact("ac_accessories",      "DOWNSTREAM",     2.0, 0.06, delay_days=2, duration_days=10, pricing_action="HOLD",      priority=2),
            CategoryImpact("sunscreen",           "DOWNSTREAM",     1.8, 0.07, delay_days=0, duration_days=14, pricing_action="HOLD",      priority=2),
            CategoryImpact("water_bottles",       "DOWNSTREAM",     2.0, 0.06, delay_days=0, duration_days=14, pricing_action="HOLD",      priority=1),
        ],
        "suppressed": [
            CategoryImpact("heaters",             "SUPPRESSES",     0.3, 0.05, delay_days=0, duration_days=14, pricing_action="LOWER",     priority=3),
            CategoryImpact("winter_clothing",     "SUPPRESSES",     0.5, 0.05, delay_days=0, duration_days=14, pricing_action="LOWER",     priority=3),
        ],
    },

    "heavy_rain": {
        "_meta": {"event_type": "WEATHER", "duration_days": 7,
                  "geographic_scope": "LOCAL"},
        "direct": [
            CategoryImpact("umbrellas",           "DRIVES_DEMAND",  4.0, 0.10, delay_days=0, duration_days=7,  pricing_action="CAN_RAISE", priority=1),
            CategoryImpact("rainwear",            "DRIVES_DEMAND",  3.0, 0.10, delay_days=0, duration_days=7,  pricing_action="HOLD",      priority=1),
            CategoryImpact("waterproof_footwear", "DRIVES_DEMAND",  2.5, 0.10, delay_days=0, duration_days=7,  pricing_action="HOLD",      priority=1),
            CategoryImpact("home_delivery_food",  "DRIVES_DEMAND",  2.0, 0.12, delay_days=0, duration_days=7,  pricing_action="HOLD",      priority=1),
        ],
        "suppressed": [
            CategoryImpact("garden_tools",        "SUPPRESSES",     0.4, 0.10, delay_days=0, duration_days=7,  pricing_action="HOLD",      priority=3),
            CategoryImpact("outdoor_furniture",   "SUPPRESSES",     0.5, 0.10, delay_days=0, duration_days=7,  pricing_action="HOLD",      priority=3),
        ],
    },

    "competitor_sale": {
        "_meta": {"event_type": "COMPETITOR", "duration_days": 5,
                  "geographic_scope": "NATIONAL"},
        "direct": [
            CategoryImpact("electronics",         "DRIVES_DEMAND",  2.5, 0.15, delay_days=0, duration_days=5,  pricing_action="LOWER",     priority=1),
            CategoryImpact("mobiles",             "DRIVES_DEMAND",  2.8, 0.15, delay_days=0, duration_days=5,  pricing_action="LOWER",     priority=1),
            CategoryImpact("laptops",             "DRIVES_DEMAND",  2.5, 0.15, delay_days=0, duration_days=5,  pricing_action="LOWER",     priority=1),
            CategoryImpact("appliances",          "DRIVES_DEMAND",  2.0, 0.15, delay_days=0, duration_days=5,  pricing_action="LOWER",     priority=1),
        ],
    },

    "economic_inflation": {
        "_meta": {"event_type": "ECONOMIC", "duration_days": 90,
                  "geographic_scope": "NATIONAL"},
        "direct": [
            CategoryImpact("private_label_food",  "DRIVES_DEMAND",  1.8, 0.01, delay_days=0, duration_days=90, pricing_action="HOLD",      priority=1),
            CategoryImpact("budget_electronics",  "DRIVES_DEMAND",  1.5, 0.01, delay_days=7, duration_days=90, pricing_action="HOLD",      priority=1),
            CategoryImpact("secondhand",          "DRIVES_DEMAND",  2.0, 0.01, delay_days=7, duration_days=90, pricing_action="HOLD",      priority=2),
        ],
        "suppressed": [
            CategoryImpact("premium_electronics", "SUPPRESSES",     0.7, 0.01, delay_days=0, duration_days=90, pricing_action="LOWER",     priority=3),
            CategoryImpact("luxury_goods",        "SUPPRESSES",     0.5, 0.01, delay_days=0, duration_days=90, pricing_action="LOWER",     priority=3),
        ],
    },

    "health_alert": {
        "_meta": {"event_type": "HEALTH", "duration_days": 60,
                  "geographic_scope": "NATIONAL"},
        "direct": [
            CategoryImpact("sanitizers",          "DRIVES_DEMAND",  5.0, 0.05, delay_days=0, duration_days=30, pricing_action="HOLD",      priority=1),
            CategoryImpact("masks",               "DRIVES_DEMAND",  6.0, 0.05, delay_days=0, duration_days=30, pricing_action="HOLD",      priority=1),
            CategoryImpact("health_supplements",  "DRIVES_DEMAND",  2.5, 0.03, delay_days=2, duration_days=60, pricing_action="HOLD",      priority=1),
            CategoryImpact("home_fitness",        "DRIVES_DEMAND",  2.0, 0.03, delay_days=7, duration_days=60, pricing_action="HOLD",      priority=2),
            CategoryImpact("pulse_oximeters",     "DRIVES_DEMAND",  8.0, 0.05, delay_days=0, duration_days=30, pricing_action="HOLD",      priority=1),
        ],
        "suppressed": [
            CategoryImpact("travel_accessories",  "SUPPRESSES",     0.3, 0.03, delay_days=0, duration_days=60, pricing_action="LOWER",     priority=3),
            CategoryImpact("event_clothing",      "SUPPRESSES",     0.4, 0.03, delay_days=0, duration_days=60, pricing_action="LOWER",     priority=3),
        ],
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# Impact Graph Engine
# ─────────────────────────────────────────────────────────────────────────────

class EventImpactGraph:
    """
    Given detected external events, computes demand multipliers for each
    (category, date) combination — respecting delay, decay, and duration.

    Usage:
        graph = EventImpactGraph()
        events = [ExternalEvent(
            event_id="EVT-001", event_type="SUPPLY_SHOCK",
            description="Gas cylinder shortage reported",
            detected_date=date.today(), estimated_duration_days=45,
            confidence=0.85, geographic_scope="REGIONAL",
            affected_states=["MH","GJ","RJ"], raw_signal="...",
        )]
        multipliers = graph.compute_multipliers(events, forecast_dates)
        # → pd.DataFrame(date, category, demand_multiplier, pricing_action)
    """

    def __init__(self):
        self.templates = IMPACT_TEMPLATES

    def compute_multipliers(
        self,
        events:          List[ExternalEvent],
        forecast_dates:  pd.DatetimeIndex,
        target_state:    str = "",
    ) -> pd.DataFrame:
        """
        Returns a long-format DataFrame:
          date | category | demand_multiplier | pricing_action | source_event | confidence
        """
        rows = []
        for event in events:
            template_key = self._match_template(event)
            if not template_key:
                continue
            template = self.templates[template_key]

            for section in ("direct", "downstream_l1", "downstream_l2", "suppressed"):
                if section not in template:
                    continue
                impacts: List[CategoryImpact] = template[section]

                for impact in impacts:
                    for dt in forecast_dates:
                        days_elapsed = (dt.date() - event.detected_date).days
                        if days_elapsed < impact.delay_days:
                            continue
                        effective_days = days_elapsed - impact.delay_days
                        if effective_days > impact.duration_days:
                            continue

                        # Decay: multiplier fades exponentially
                        decay = math.exp(-impact.decay_rate * effective_days)
                        raw_mult = (
                            (impact.base_multiplier - 1.0) * decay + 1.0
                        )
                        # Apply confidence of event detection
                        # 1.0 + (raw_mult - 1.0) * confidence
                        final_mult = 1.0 + (raw_mult - 1.0) * event.confidence

                        # Geographic filter
                        if (event.geographic_scope != "NATIONAL"
                                and target_state
                                and event.affected_states
                                and target_state not in event.affected_states):
                            continue

                        rows.append({
                            "date":              dt,
                            "category":          impact.category,
                            "demand_multiplier": round(final_mult, 4),
                            "pricing_action":    impact.pricing_action,
                            "priority":          impact.priority,
                            "relation":          impact.relation,
                            "source_event":      event.event_id,
                            "event_type":        event.event_type,
                            "confidence":        event.confidence,
                            "days_elapsed":      days_elapsed,
                        })

        if not rows:
            return pd.DataFrame(columns=[
                "date", "category", "demand_multiplier",
                "pricing_action", "priority", "relation",
                "source_event", "event_type", "confidence", "days_elapsed"
            ])

        df = pd.DataFrame(rows)

        # When multiple events affect same (date, category): MULTIPLY multipliers
        # (not additive — compound effects)
        combined = (
            df.groupby(["date", "category"])
            .agg(
                demand_multiplier=("demand_multiplier", lambda x: float(x.prod())),
                pricing_action=("pricing_action", "first"),
                priority=("priority", "min"),
                source_event=("source_event", lambda x: "|".join(x.unique())),
                confidence=("confidence", "max"),
            )
            .reset_index()
        )

        # Cap multiplier to prevent extreme values
        combined["demand_multiplier"] = combined["demand_multiplier"].clip(0.1, 10.0)
        return combined.sort_values(["date", "category"])

    def _match_template(self, event: ExternalEvent) -> Optional[str]:
        """Match an event to the closest template key."""
        description_lower = event.description.lower()
        keyword_map = {
            "gas_shortage":    ["gas", "lpg", "cylinder", "fuel scarcity", "cooking fuel"],
            "heatwave":        ["heat", "hot", "temperature", "summer", "heatwave"],
            "heavy_rain":      ["rain", "flood", "storm", "monsoon", "cyclone"],
            "competitor_sale": ["black friday", "big billion", "sale", "competitor",
                                "discount day", "prime day", "great indian"],
            "economic_inflation": ["inflation", "price rise", "recession", "economic"],
            "health_alert":    ["pandemic", "outbreak", "covid", "health emergency",
                                "virus", "epidemic"],
        }
        for key, keywords in keyword_map.items():
            if any(kw in description_lower for kw in keywords):
                return key
        return None

    def get_recommendation_boosts(
        self,
        multipliers_df: pd.DataFrame,
        target_date:    date,
        min_multiplier: float = 1.3,
    ) -> Dict[str, float]:
        """
        Returns {category: boost_factor} for the recommendation engine.
        Only categories with multiplier >= min_multiplier are returned.
        """
        if multipliers_df.empty:
            return {}
        today_df = multipliers_df[
            multipliers_df["date"].dt.date == target_date
        ]
        boosts = {}
        for _, row in today_df.iterrows():
            if row["demand_multiplier"] >= min_multiplier:
                boosts[row["category"]] = float(row["demand_multiplier"])
        return boosts

    def get_pricing_signals(
        self,
        multipliers_df: pd.DataFrame,
        target_date:    date,
    ) -> Dict[str, str]:
        """Returns {category: pricing_action} for the pricing engine."""
        if multipliers_df.empty:
            return {}
        today_df = multipliers_df[
            multipliers_df["date"].dt.date == target_date
        ]
        return dict(zip(today_df["category"], today_df["pricing_action"]))

    def explain(
        self,
        events: List[ExternalEvent],
        category: str,
        target_date: date,
    ) -> str:
        """Human-readable explanation of demand multiplier for a category."""
        lines = [f"Demand impact for '{category}' on {target_date}:"]
        for event in events:
            template_key = self._match_template(event)
            if not template_key:
                continue
            template = self.templates[template_key]
            for section in ("direct", "downstream_l1", "downstream_l2", "suppressed"):
                for impact in template.get(section, []):
                    if impact.category != category:
                        continue
                    days = (target_date - event.detected_date).days
                    decay = math.exp(-impact.decay_rate * max(0, days - impact.delay_days))
                    mult  = (impact.base_multiplier - 1.0) * decay + 1.0
                    adj   = 1.0 + (mult - 1.0) * event.confidence
                    lines.append(
                        f"  • Event '{event.description[:50]}' ({event.event_type})\n"
                        f"    Relation: {impact.relation}, Day {days}/{impact.duration_days}\n"
                        f"    Base ×{impact.base_multiplier:.1f} → decayed ×{adj:.2f} "
                        f"(confidence {event.confidence:.0%})\n"
                        f"    Pricing: {impact.pricing_action}"
                    )
        if len(lines) == 1:
            lines.append("  No active events affecting this category.")
        return "\n".join(lines)

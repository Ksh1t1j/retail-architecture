"""
External Event Schema
======================
Every signal that comes from *outside* the retailer's own systems and can
shift demand, pricing, or recommendation priority.

Event taxonomy:
  SUPPLY_SHOCK    — gas scarcity, port strikes, import bans
  WEATHER         — heat wave, heavy rain, cold snap, cyclone
  FESTIVAL        — Diwali, Eid, Christmas, Holi, New Year (planned)
  SPORTING_EVENT  — Cricket World Cup, IPL, Olympics (planned)
  NEWS_EVENT      — viral news, government policy, recall, health scare
  SOCIAL_TREND    — viral recipe, influencer product, meme commerce
  ECONOMIC        — inflation spike, fuel price change, rate cut/hike
  COMPETITOR      — competitor sale, stockout at competitor, new competitor launch
  HEALTH_ALERT    — pandemic signal, product recall, contamination alert

Each event has:
  • Affected categories (direct + inferred via propagation graph)
  • Demand impact direction: SURGE / DROP / SHIFT
  • Pricing impact: CAN_RAISE / MUST_HOLD / SHOULD_LOWER
  • Duration estimate: SPIKE (1-3d), SHORT (1-2w), MEDIUM (1-3m), STRUCTURAL
  • Confidence: how certain is the impact?
  • Propagation edges: which downstream categories are affected

ARCHITECTURE NOTE
──────────────────
Events are detected by the External Signal Processing Pipeline, which:
  1. Ingests news APIs, weather feeds, social APIs, festival calendar
  2. Runs NLP classification to detect event type + affected categories
  3. Scores impact magnitude and duration
  4. Emits structured ExternalEvent objects to Kafka → all downstream systems
     (demand forecasting, pricing engine, recommendation ranker)
"""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


# ─────────────────────────────────────────────────────────────────────────────
# Enumerations
# ─────────────────────────────────────────────────────────────────────────────

class EventType(str, Enum):
    SUPPLY_SHOCK    = "supply_shock"    # resource scarcity, port strike
    WEATHER         = "weather"         # heat wave, rain, cold
    FESTIVAL        = "festival"        # religious / cultural
    SPORTING_EVENT  = "sporting_event"  # cricket, football, olympics
    NEWS_EVENT      = "news_event"      # breaking news, policy, recall
    SOCIAL_TREND    = "social_trend"    # viral, influencer, meme
    ECONOMIC        = "economic"        # inflation, fuel prices
    COMPETITOR      = "competitor"      # rival sale, stockout, launch
    HEALTH_ALERT    = "health_alert"    # pandemic, recall, contamination


class DemandImpact(str, Enum):
    SURGE       = "surge"       # demand goes up significantly
    MILD_SURGE  = "mild_surge"  # +10-30%
    DROP        = "drop"        # demand falls significantly
    MILD_DROP   = "mild_drop"   # -10-30%
    SHIFT       = "shift"       # demand moves from one category to another
    NONE        = "none"        # no significant impact


class PricingImpact(str, Enum):
    CAN_RAISE    = "can_raise"    # demand inelastic during event — pricing power
    SHOULD_HOLD  = "should_hold"  # maintain price — ethical/regulatory pressure
    SHOULD_LOWER = "should_lower" # use event to drive volume
    MUST_HOLD    = "must_hold"    # regulatory / brand constraint — do NOT raise


class EventDuration(str, Enum):
    SPIKE      = "spike"      # 1-3 days
    SHORT      = "short"      # 1-2 weeks
    MEDIUM     = "medium"     # 1-3 months
    LONG       = "long"       # 3-12 months
    STRUCTURAL = "structural" # permanent shift in demand


class PropagationType(str, Enum):
    DIRECT      = "direct"      # event directly boosts this category
    DOWNSTREAM  = "downstream"  # needs the directly affected category
    SUBSTITUTE  = "substitute"  # replaces the affected category
    COMPLEMENT  = "complement"  # used together with directly affected
    INVERSE     = "inverse"     # negatively affected as others are boosted


# ─────────────────────────────────────────────────────────────────────────────
# Category Impact Node — one per affected category per event
# ─────────────────────────────────────────────────────────────────────────────

class CategoryImpact(BaseModel):
    """
    Describes how a single category is impacted by an event.
    The full set of these forms the impact propagation graph.
    """
    category_l1:        str
    category_l2:        Optional[str]  = None
    category_l3:        Optional[str]  = None

    propagation_type:   PropagationType
    demand_impact:      DemandImpact

    # Quantitative multipliers for demand forecasting
    # Applied to the model's base forecast as a temporary override
    demand_multiplier:  float = 1.0   # e.g. 2.5 = 250% of normal demand
    demand_multiplier_lower:  float = 1.0   # confidence interval lower
    demand_multiplier_upper:  float = 1.0   # confidence interval upper

    # For pricing engine
    pricing_impact:     PricingImpact = PricingImpact.SHOULD_HOLD
    max_price_raise_pct: float = 0.0  # maximum % price increase allowed
    # (even if CAN_RAISE, ethical cap applies — e.g. max +15% during crisis)

    # How many days after event start does this impact kick in?
    impact_lag_days:    int   = 0

    # Specific SKU filters (optional — leave empty to apply to full category)
    relevant_skus:       List[str] = Field(default_factory=list)
    relevant_attributes: Dict[str, str] = Field(
        default_factory=dict
    )  # e.g. {"compatible_with": "induction", "material": "stainless_steel"}

    # Recommendation boost: rank multiplier in the recommendation ranker
    reco_boost_multiplier: float = 1.0   # 1.5 = 50% boost in ranker score


# ─────────────────────────────────────────────────────────────────────────────
# Geography / Context scope
# ─────────────────────────────────────────────────────────────────────────────

class GeographyScope(BaseModel):
    is_national:     bool          = True
    states:          List[str]     = Field(default_factory=list)
    cities:          List[str]     = Field(default_factory=list)
    pincodes:        List[str]     = Field(default_factory=list)
    # Online vs offline impact
    affects_online:  bool          = True
    affects_offline: bool          = True


# ─────────────────────────────────────────────────────────────────────────────
# Root External Event
# ─────────────────────────────────────────────────────────────────────────────

class ExternalEvent(BaseModel):
    """
    A single external event that can shift demand, price, and recommendations.

    Produced by the External Signal Processing Pipeline.
    Consumed by:
      • Demand Forecasting — as a covariate override
      • Pricing Engine     — as a pricing opportunity/constraint
      • Recommendation Ranker — as a boost/suppression signal
      • Inventory Management  — as a restocking trigger
      • Assortment Planning   — as a range expansion trigger

    Examples:
      • Gas scarcity → SUPPLY_SHOCK → boosts induction, microwave, related cookware
      • Diwali       → FESTIVAL    → boosts gifts, lights, sweets, home décor
      • Heat wave    → WEATHER     → boosts ACs, coolers, summer wear, cold drinks
      • IPL cricket  → SPORTING    → boosts TVs, snacks, beverages, team merchandise
    """
    event_id:           str
    event_type:         EventType
    title:              str
    description:        str               = ""

    # Source of signal
    source:             str               = ""   # "news_api", "weather_api", "manual"
    source_url:         Optional[str]    = None
    source_confidence:  float            = 1.0  # 0-1, how confident is the signal source?

    # Timing
    detected_at:        datetime          = Field(default_factory=datetime.now)
    event_start_date:   Optional[date]   = None
    event_end_date:     Optional[date]   = None   # None = open-ended / ongoing
    duration_estimate:  EventDuration     = EventDuration.SHORT

    # Is this event predictable (festival calendar) or sudden (breaking news)?
    is_planned:         bool             = False
    advance_notice_days: int            = 0   # days we knew before event started

    # Geography
    geography:          GeographyScope   = Field(default_factory=GeographyScope)

    # Magnitude (overall severity of the event)
    severity:           float            = 0.5   # 0-1

    # The impact propagation graph
    category_impacts:   List[CategoryImpact] = Field(default_factory=list)

    # Supersedes or is superseded by other events
    related_event_ids:  List[str]        = Field(default_factory=list)

    # Status
    is_active:          bool             = True
    is_resolved:        bool             = False
    resolved_at:        Optional[datetime] = None

    def get_direct_impacts(self) -> List[CategoryImpact]:
        return [ci for ci in self.category_impacts
                if ci.propagation_type == PropagationType.DIRECT]

    def get_impacts_for_category(self, cat_l1: str) -> List[CategoryImpact]:
        return [ci for ci in self.category_impacts
                if ci.category_l1 == cat_l1]

    def max_demand_multiplier(self) -> float:
        if not self.category_impacts:
            return 1.0
        return max(ci.demand_multiplier for ci in self.category_impacts)


# ─────────────────────────────────────────────────────────────────────────────
# Pre-defined festival calendar (planned events)
# ─────────────────────────────────────────────────────────────────────────────

class FestivalCalendarEntry(BaseModel):
    """Static festival calendar — loaded at system start, merged with dynamic events."""
    festival_name:      str
    # Day of year pattern (can repeat annually)
    typical_month:      int
    typical_day_range:  tuple   = (1, 31)   # day-of-month range
    lead_up_days:       int     = 14        # how many days before does demand start rising
    peak_day_offset:    int     = 0         # 0 = festival day is peak
    tail_off_days:      int     = 3         # days after peak before return to normal

    # Which categories are affected
    primary_categories: List[str] = Field(default_factory=list)
    gifting_surge:      bool      = False
    home_decor_surge:   bool      = False
    food_surge:         bool      = False
    travel_surge:       bool      = False
    clothing_surge:     bool      = False

    # Typical demand multipliers at peak
    peak_multipliers: Dict[str, float] = Field(default_factory=dict)


FESTIVAL_CALENDAR: List[FestivalCalendarEntry] = [
    FestivalCalendarEntry(
        festival_name     = "Diwali",
        typical_month     = 10,
        typical_day_range = (15, 30),
        lead_up_days      = 21,
        peak_day_offset   = 0,
        tail_off_days     = 5,
        primary_categories = ["Home Lighting", "Sweets & Dry Fruits",
                               "Electronics", "Clothing", "Home Decor"],
        gifting_surge     = True,
        home_decor_surge  = True,
        food_surge        = True,
        clothing_surge    = True,
        peak_multipliers  = {
            "Home Lighting":        4.5,
            "Sweets & Dry Fruits":  3.2,
            "Electronics":          2.1,
            "Clothing":             2.8,
            "Cleaning Products":    2.0,   # pre-Diwali cleaning
            "Gift Hampers":         5.0,
        }
    ),
    FestivalCalendarEntry(
        festival_name     = "Holi",
        typical_month     = 3,
        typical_day_range = (1, 25),
        lead_up_days      = 7,
        primary_categories = ["Colors & Pichkaris", "White Clothing",
                               "Sweets", "Water Guns"],
        food_surge        = True,
        clothing_surge    = True,
        peak_multipliers  = {
            "Colors & Pichkaris":   6.0,
            "Water Guns":           4.0,
            "White Clothing":       2.5,
        }
    ),
    FestivalCalendarEntry(
        festival_name     = "Eid",
        typical_month     = 4,   # approximate — lunar calendar, recalculate annually
        typical_day_range = (1, 30),
        lead_up_days      = 14,
        primary_categories = ["Clothing", "Sweets", "Perfumes", "Jewellery"],
        gifting_surge     = True,
        clothing_surge    = True,
        food_surge        = True,
        peak_multipliers  = {
            "Clothing":    3.0,
            "Sweets":      2.5,
            "Perfumes":    2.0,
            "Jewellery":   1.8,
        }
    ),
    FestivalCalendarEntry(
        festival_name     = "IPL Cricket Season",
        typical_month     = 3,
        typical_day_range = (25, 31),
        lead_up_days      = 7,
        tail_off_days     = 60,  # season lasts ~2 months
        primary_categories = ["Televisions", "Snacks & Beverages",
                               "Team Merchandise", "Mobile Phones"],
        peak_multipliers  = {
            "Televisions":         1.8,
            "Snacks & Beverages":  1.5,
            "Team Merchandise":    3.5,
        }
    ),
    FestivalCalendarEntry(
        festival_name     = "Summer Season",
        typical_month     = 4,
        typical_day_range = (1, 30),
        lead_up_days      = 14,
        tail_off_days     = 60,
        primary_categories = ["Air Conditioners", "Coolers", "Summer Clothing",
                               "Cold Beverages", "Ice Cream"],
        peak_multipliers  = {
            "Air Conditioners":    3.0,
            "Coolers":             2.5,
            "Summer Clothing":     2.0,
            "Cold Beverages":      1.8,
        }
    ),
]

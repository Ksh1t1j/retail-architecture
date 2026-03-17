"""
User Profile Schema
===================
Pydantic models that define every layer of a retail user profile.
The profile is built incrementally from raw events and stored in the
Feature Store / a document store (e.g. DynamoDB / Firestore).
"""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


# ─────────────────────────────────────────────────────────────────────────────
# Enumerations
# ─────────────────────────────────────────────────────────────────────────────

class PriceSensitivity(str, Enum):
    LOW    = "low"      # buys premium / full-price
    MEDIUM = "medium"
    HIGH   = "high"     # waits for discounts / buys value brands


class LifecycleStage(str, Enum):
    NEW       = "new"         # <30 days since first purchase
    ACTIVE    = "active"
    AT_RISK   = "at_risk"     # engagement declining
    CHURNED   = "churned"     # no purchase in 90+ days
    LAPSED    = "lapsed"      # returning after churn


class ChannelPreference(str, Enum):
    ONLINE_ONLY   = "online_only"
    OFFLINE_ONLY  = "offline_only"
    OMNICHANNEL   = "omnichannel"


# ─────────────────────────────────────────────────────────────────────────────
# Sub-models
# ─────────────────────────────────────────────────────────────────────────────

class Demographics(BaseModel):
    """Explicitly collected or inferred demographic attributes."""
    age_band:        Optional[str]  = None   # e.g. "25-34"
    gender:          Optional[str]  = None
    city:            Optional[str]  = None
    region:          Optional[str]  = None
    household_size:  Optional[int]  = None
    income_band:     Optional[str]  = None   # e.g. "50k-75k"
    # Life-event flags inferred from purchase patterns
    has_infant:      bool = False            # bought diapers/formula recently
    has_pet:         bool = False
    home_owner:      bool = False            # bought furniture/appliances


class PurchaseCyclePattern(BaseModel):
    """Replenishment behaviour for a single SKU or category."""
    product_id:              Optional[str]  = None   # None → category-level pattern
    category:                str
    avg_days_between_orders: float                   # computed from history
    std_days:                float = 0.0             # variance in cycle
    last_purchase_date:      date
    predicted_next_purchase: date                    # = last + avg_days
    confidence:              float = 0.5             # 0-1

    @property
    def days_overdue(self) -> int:
        delta = (date.today() - self.predicted_next_purchase).days
        return max(delta, 0)

    @property
    def is_due_soon(self) -> bool:
        """True if within 20% of the cycle from predicted date."""
        window = max(int(self.avg_days_between_orders * 0.2), 3)
        return (
            0 <= (date.today() - self.predicted_next_purchase).days + window
            <= window * 2
        )


class ProductEvent(BaseModel):
    """A single purchase or behavioural interaction."""
    product_id:    str
    product_name:  str
    category_l1:   str                         # top-level category
    category_l2:   Optional[str] = None        # sub-category
    event_type:    str                         # "purchase" | "view" | "cart" | "search"
    quantity:      float = 1.0
    unit_price:    float = 0.0
    timestamp:     datetime
    channel:       str = "online"              # "online" | "store"
    store_id:      Optional[str] = None


class CategoryAffinity(BaseModel):
    """
    Scored affinity (0-1) to a product category.
    Combines recency, frequency, monetary (RFM) into one signal.
    """
    category:        str
    affinity_score:  float              # 0 (no interest) → 1 (super-fan)
    total_spend:     float = 0.0
    purchase_count:  int   = 0
    last_purchased:  Optional[date] = None
    avg_unit_price:  float = 0.0        # proxy for price tier preference


class BehavioralSignals(BaseModel):
    """Derived from app/web clickstream."""
    top_search_terms:         List[str] = Field(default_factory=list)   # last 30d
    recently_viewed_products: List[str] = Field(default_factory=list)   # last 7d
    abandoned_cart_products:  List[str] = Field(default_factory=list)
    avg_session_duration_min: float = 0.0
    sessions_last_30d:        int   = 0
    preferred_browse_hour:    Optional[int] = None   # 0-23


class LifestyleTag(BaseModel):
    tag:        str     # e.g. "fitness", "home_chef", "gamer", "new_parent"
    confidence: float   # 0-1


class RFMScores(BaseModel):
    """
    Recency / Frequency / Monetary — the backbone of customer value scoring.
    Each is on a 1-5 scale (5 = best).
    """
    recency_score:   int    # days since last purchase → 5=recent
    frequency_score: int    # purchase count in last 90d
    monetary_score:  int    # total spend in last 90d
    rfm_segment:     str    # e.g. "Champion", "Loyal", "At-Risk", "New"
    clv_estimate:    float  # predicted 12-month customer lifetime value ($)
    churn_probability: float  # 0-1


# ─────────────────────────────────────────────────────────────────────────────
# Root Profile Model
# ─────────────────────────────────────────────────────────────────────────────

class UserProfile(BaseModel):
    """
    Unified customer profile stored per user.
    Updated incrementally by the profile-building pipeline.
    """

    # ── Identity ──────────────────────────────────────────────────────────────
    user_id:         str
    created_at:      datetime
    updated_at:      datetime
    profile_version: int = 1

    # ── Demographics ──────────────────────────────────────────────────────────
    demographics: Demographics = Field(default_factory=Demographics)

    # ── Engagement / Lifecycle ────────────────────────────────────────────────
    lifecycle_stage:    LifecycleStage    = LifecycleStage.NEW
    channel_preference: ChannelPreference = ChannelPreference.ONLINE_ONLY
    price_sensitivity:  PriceSensitivity  = PriceSensitivity.MEDIUM
    rfm:                Optional[RFMScores] = None

    # ── Purchase Summary ──────────────────────────────────────────────────────
    total_orders:          int   = 0
    total_spend_lifetime:  float = 0.0
    avg_order_value:       float = 0.0
    first_purchase_date:   Optional[date] = None
    last_purchase_date:    Optional[date] = None

    # ── Category Affinities ───────────────────────────────────────────────────
    # Key = category name, sorted desc by affinity_score
    category_affinities: Dict[str, CategoryAffinity] = Field(default_factory=dict)

    # ── Replenishment Cycles ──────────────────────────────────────────────────
    # Key = product_id or category; patterns with confidence > 0.6
    purchase_cycles: Dict[str, PurchaseCyclePattern] = Field(default_factory=dict)

    # ── Behavioural Signals ───────────────────────────────────────────────────
    behavioral: BehavioralSignals = Field(default_factory=BehavioralSignals)

    # ── Lifestyle / Inferred Tags ─────────────────────────────────────────────
    lifestyle_tags: List[LifestyleTag] = Field(default_factory=list)

    # ── Explicit Preferences (from surveys / onboarding) ─────────────────────
    explicit_preferences: Dict[str, str] = Field(default_factory=dict)
    # e.g. {"mattress_size": "king", "sleep_position": "side",
    #        "dietary": "vegetarian", "shoe_size": "10"}

    # ── Suppression Flags ────────────────────────────────────────────────────
    do_not_recommend_categories: List[str] = Field(default_factory=list)
    unsubscribed_channels:       List[str] = Field(default_factory=list)

    # ── Convenience helpers ───────────────────────────────────────────────────

    def top_categories(self, n: int = 5) -> List[str]:
        return sorted(
            self.category_affinities,
            key=lambda c: self.category_affinities[c].affinity_score,
            reverse=True,
        )[:n]

    def cycles_due(self) -> List[PurchaseCyclePattern]:
        """Return purchase cycles that are due or overdue."""
        return [c for c in self.purchase_cycles.values() if c.is_due_soon or c.days_overdue > 0]

    def has_tag(self, tag: str, min_confidence: float = 0.5) -> bool:
        return any(
            t.tag == tag and t.confidence >= min_confidence
            for t in self.lifestyle_tags
        )

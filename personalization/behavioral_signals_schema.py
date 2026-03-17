"""
Extended Behavioral Signals Schema
====================================
Adds three new signal groups to the User Profile and Product Profile:

  USER SIDE
  ─────────
  UserReviewBehavior      — how the user reviews products (generous? harsh? verbose?)
  UserTransactionReliability  — RTO/cancellation patterns, payment preferences
  UserIntentSignals       — wishlist, cart abandons, failed searches

  PRODUCT SIDE
  ────────────
  ProductReviewIntelligence   — aspect-based sentiment, rating distribution, fake-review risk
  ProductFulfillmentSignals   — RTO rate, cancellation rate, delivery success, delay rate

WHY THESE SIGNALS MATTER
─────────────────────────

Reviews tell you WHY          → qualitative quality signals, use-case discovery
RTO tells you WHAT WENT WRONG → delivery failure, COD risk, fake intent
Cancellations tell you WHEN INTENT BROKE DOWN → price shock, competitor, delay

Together they form a Trust & Quality Signal Layer that feeds:
  • RTO risk prediction before dispatch
  • Cancellation prediction → proactive retention offer
  • Product quality monitoring → suppression triggers
  • Recommendation personalisation → don't recommend high-RTO SKUs to COD users
  • Fake review detection → protect product scores
"""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, Field


# ─────────────────────────────────────────────────────────────────────────────
# Shared enumerations
# ─────────────────────────────────────────────────────────────────────────────

class SentimentPolarity(str, Enum):
    POSITIVE = "positive"
    NEUTRAL  = "neutral"
    NEGATIVE = "negative"


class TrendDir(str, Enum):
    IMPROVING = "improving"
    STABLE    = "stable"
    DECLINING = "declining"


class PaymentMode(str, Enum):
    PREPAID = "prepaid"     # online payment — lowest RTO risk
    COD     = "cod"         # cash on delivery — highest RTO risk
    EMI     = "emi"
    WALLET  = "wallet"
    BNPL    = "bnpl"        # buy now pay later
    MIXED   = "mixed"       # varies by order


class CancelStage(str, Enum):
    PRE_SHIP   = "pre_ship"    # cancelled before dispatch
    IN_TRANSIT = "in_transit"  # cancelled while en route
    DELIVERY   = "delivery"    # refused at door (→ RTO)


# ─────────────────────────────────────────────────────────────────────────────
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#   USER-SIDE SIGNAL GROUPS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ─────────────────────────────────────────────────────────────────────────────

class UserReviewBehavior(BaseModel):
    """
    Characterises HOW a user engages with the review system.

    Key insights:
    • avg_rating_given: Is this user a chronic 1-star giver or always 5-star?
      Critical to normalise product ratings — a 3/5 from a harsh reviewer is
      semantically equivalent to a 4/5 from a generous one.

    • sentiment_tendency: Derived from NLP on their review text, not just the star
      rating. Users often give 4 stars but write a negative review (frustrated
      buyers who don't want to be unfair) or 1 star but positive text (accidental).

    • aspect_focus: What do they care about most?
      "quality", "delivery", "packaging", "value_for_money", "sizing", "durability"
      → use to personalise product description highlights shown to this user.

    • is_influential_reviewer: High helpfulness + many verified reviews
      → Surface their reviews prominently + weight their feedback more in product
      quality scoring.
    """
    # Volume
    total_reviews_written:       int   = 0
    verified_purchase_reviews:   int   = 0   # % of reviews on actual purchases
    review_rate_pct:             float = 0.0  # reviews_written / orders_delivered

    # Rating behaviour
    avg_rating_given:            float = 0.0  # 1-5 scale
    rating_bias:                 float = 0.0  # deviation from population mean (e.g. +0.5 = generous)
    std_rating_given:            float = 0.0  # variance: consistent vs erratic rater

    # Review quality
    avg_review_length_chars:     int   = 0
    avg_helpfulness_votes:       float = 0.0  # "X people found this helpful"
    is_influential_reviewer:     bool  = False  # top decile helpfulness + volume

    # Sentiment from NLP on written reviews
    sentiment_tendency:          SentimentPolarity = SentimentPolarity.NEUTRAL
    positive_review_rate_pct:    float = 0.0
    negative_review_rate_pct:    float = 0.0

    # What aspects do they write about most?
    # e.g. {"quality": 0.6, "delivery": 0.2, "value": 0.2}
    aspect_focus_distribution:   Dict[str, float] = Field(default_factory=dict)

    # Categories reviewed — indicates expertise/authority
    categories_reviewed:         List[str] = Field(default_factory=list)

    # Recency
    last_review_date:            Optional[date] = None
    is_active_reviewer:          bool = False   # reviewed in last 90 days


class UserTransactionReliability(BaseModel):
    """
    Measures the reliability / intent quality of a user's orders.

    RTO (Return to Origin): the order was shipped but returned to the seller.
    Causes: refused delivery, wrong address, customer not available, COD rejection.

    Cancellation: the order was cancelled by the customer before or after shipping.

    Why these matter for personalisation:
    • High RTO users should be offered prepaid incentives or have COD gated.
    • High cancellation users may be price-shopping; show price-match guarantee.
    • Pre-ship cancellers who cancel within 1h → impulsive, need urgency cues.
    • Post-ship cancellers → delivery experience issue, check pincode serviceability.
    """

    # ── RTO signals ───────────────────────────────────────────────────────────
    total_orders_shipped:        int   = 0
    total_rto_orders:            int   = 0
    rto_rate_lifetime:           float = 0.0  # RTO / shipped
    rto_rate_90d:                float = 0.0  # recent — more predictive
    rto_rate_by_payment: Dict[str, float] = Field(
        default_factory=dict
    )  # {"cod": 0.15, "prepaid": 0.02}

    # RTO reasons (from courier + customer reason codes)
    rto_reason_distribution: Dict[str, float] = Field(
        default_factory=dict
    )  # {"not_available": 0.4, "refused_delivery": 0.3, "wrong_address": 0.2, ...}

    # ── Cancellation signals ──────────────────────────────────────────────────
    total_orders_placed:         int   = 0
    total_cancellations:         int   = 0
    cancellation_rate_lifetime:  float = 0.0
    cancellation_rate_90d:       float = 0.0

    pre_ship_cancel_rate:        float = 0.0  # cancelled before dispatch
    in_transit_cancel_rate:      float = 0.0  # cancelled in transit
    delivery_refuse_rate:        float = 0.0  # refused at door → becomes RTO

    avg_cancel_window_hours:     float = 0.0  # how fast they cancel (impulse signal)
    cancel_reason_distribution: Dict[str, float] = Field(
        default_factory=dict
    )  # {"found_cheaper": 0.3, "changed_mind": 0.25, "delivery_delay": 0.2, ...}

    # ── Payment behaviour ─────────────────────────────────────────────────────
    preferred_payment_mode:      PaymentMode = PaymentMode.PREPAID
    cod_usage_rate:              float = 0.0  # % of orders placed as COD
    prepaid_upgrade_rate:        float = 0.0  # % of COD orders converted to prepaid

    # ── Delivery signals ──────────────────────────────────────────────────────
    delivery_success_rate:       float = 1.0  # delivered / attempted
    avg_delivery_accept_days:    float = 0.0  # how many attempts before accept
    pincode_risk_score:          float = 0.0  # 0-1 based on historical pincode RTO rate

    # ── Derived risk flags ────────────────────────────────────────────────────
    is_high_rto_risk:            bool  = False  # rto_rate_90d > threshold
    is_high_cancel_risk:         bool  = False
    is_cod_restricted:           bool  = False  # platform has gated COD for this user
    reliability_score:           float = 1.0   # composite 0-1 (1 = most reliable)

    # ── Positive signals ──────────────────────────────────────────────────────
    # Users who reliably complete orders should be rewarded
    on_time_delivery_accept_rate: float = 1.0  # accepts on first attempt
    is_premium_reliable:          bool  = False  # top decile reliability


class UserIntentSignals(BaseModel):
    """
    Pre-purchase intent signals that reveal consideration stage
    and decision friction — before any order is even placed.

    Wishlist: soft intent (I want this eventually)
    Cart: strong intent (I want this now)
    Cart abandon: strong intent + decision friction (price? doubt?)
    Failed search: unmet demand (we don't have what they want)
    """
    # Wishlist / Save for later
    wishlist_item_count:         int   = 0
    wishlist_categories:         List[str] = Field(default_factory=list)
    wishlist_to_purchase_rate:   float = 0.0  # wishlisted items eventually bought
    avg_wishlist_dwell_days:     float = 0.0  # how long before buying or removing

    # Cart behaviour
    total_cart_adds_30d:         int   = 0
    cart_to_order_rate:          float = 0.0  # % of cart adds that convert
    avg_cart_abandon_value:      float = 0.0  # avg value of abandoned carts
    cart_abandon_reason_signals: Dict[str, float] = Field(
        default_factory=dict
    )  # inferred: {"price_sensitivity": 0.6, "shipping_cost": 0.3, "ooo": 0.1}

    # Search behaviour
    avg_searches_per_session:    float = 0.0
    failed_search_rate:          float = 0.0  # searches with 0 click-throughs
    top_failed_search_terms:     List[str] = Field(default_factory=list)
    search_refinement_depth:     float = 0.0  # avg filters applied before converting

    # Price comparison behaviour
    compare_click_rate:          float = 0.0  # uses price compare feature
    price_alert_active_count:    int   = 0    # set price drop alerts

    # Customer service
    cs_contact_rate_per_order:   float = 0.0  # contacts CS per order
    cs_reason_distribution: Dict[str, float] = Field(default_factory=dict)
    nps_score:                   Optional[int] = None  # -100 to +100
    csat_avg:                    Optional[float] = None  # 1-5


# ─────────────────────────────────────────────────────────────────────────────
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#   PRODUCT-SIDE SIGNAL GROUPS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ─────────────────────────────────────────────────────────────────────────────

class AspectSentimentScore(BaseModel):
    """
    Sentiment score for a single product aspect.
    Derived from NLP on review text (ABSA — Aspect-Based Sentiment Analysis).
    """
    aspect:       str    # "quality", "delivery", "packaging", "value", "sizing", "durability"
    score:        float  # -1.0 (very negative) to +1.0 (very positive)
    mention_rate: float  # % of reviews that mention this aspect
    sample_count: int    = 0
    trend:        TrendDir = TrendDir.STABLE


class ProductReviewIntelligence(BaseModel):
    """
    Derived intelligence from all reviews a product has received.

    Key architectural note: raw review text is processed by the NLP pipeline
    (ABSA model) to extract structured signals. This moves reviews from
    unstructured noise into actionable features for:
      • Ranking: penalise products with poor aspect scores on dimensions
                 the requesting user cares about (from UserReviewBehavior.aspect_focus)
      • Quality monitoring: trigger investigation when scores drop
      • Marketing copy: use top positive aspects in recommendations
      • Suppression: auto-suppress if negative sentiment trend persists

    Fake review detection is critical — inflated scores mislead the ranker.
    """
    # ── Rating distribution ───────────────────────────────────────────────────
    avg_rating:               float = 0.0
    weighted_rating:          float = 0.0  # bayesian smoothed vs category mean
    rating_distribution: Dict[int, int] = Field(
        default_factory=lambda: {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    )  # {star: count}
    review_count:             int   = 0
    verified_review_rate:     float = 0.0  # % verified purchase

    # ── Aspect-based sentiment (the rich structured signal) ───────────────────
    aspect_scores: List[AspectSentimentScore] = Field(default_factory=list)

    # Quick-access top-level summaries
    top_positive_aspects:  List[str] = Field(default_factory=list)   # e.g. ["quality", "value"]
    top_negative_aspects:  List[str] = Field(default_factory=list)   # e.g. ["sizing", "packaging"]
    most_mentioned_use_cases: List[str] = Field(default_factory=list)  # "office use", "gifting"

    # ── Review velocity & trend ───────────────────────────────────────────────
    reviews_30d:              int   = 0
    review_velocity_per_day:  float = 0.0
    rating_trend:             TrendDir = TrendDir.STABLE
    # Rolling 30d avg rating for trend detection
    avg_rating_30d:           float = 0.0
    avg_rating_prev_30d:      float = 0.0

    # ── Fake review detection ─────────────────────────────────────────────────
    fake_review_risk_score:   float = 0.0   # 0 = clean, 1 = likely manipulated
    # Signals feeding fake review model:
    burst_review_flag:        bool  = False  # sudden spike in reviews (bought reviews)
    reviewer_overlap_score:   float = 0.0   # same reviewer pool as known fake farms
    sentiment_rating_mismatch: float = 0.0  # positive text but low rating (or vice versa)
    # Adjusted rating excluding suspected fake reviews
    adjusted_avg_rating:      float = 0.0

    # ── Sentiment by reviewer segment ─────────────────────────────────────────
    # How different user segments rate this product
    rating_by_segment: Dict[str, float] = Field(
        default_factory=dict
    )  # {"frequent_buyer": 4.5, "first_time": 3.8, "price_sensitive": 4.1}

    # ── Suppression triggers ──────────────────────────────────────────────────
    should_suppress_from_reco:  bool  = False
    suppression_reason:         str   = ""   # "high_negative_trend", "fake_reviews", etc.


class ProductFulfillmentSignals(BaseModel):
    """
    How well does this product get delivered and accepted by customers?

    RTO and cancellation rates at the SKU level reveal:
    • Products with misleading images/descriptions → high refusal rate
    • Products with wrong size charts → high return before delivery
    • Products with packaging issues → damage-related cancellations
    • High-value COD items → financial risk (customer defaulting)
    • Long-lead-time items → cancellation before delivery

    These signals are critical for:
      • Listing quality improvement → flag to catalogue team
      • Recommendation filtering → don't push high-RTO items to COD users
      • Pricing decisions → RTO cost is a real P&L line
      • Courier selection → some couriers perform better on specific routes
    """
    total_orders_shipped:          int   = 0
    delivery_success_rate:         float = 1.0  # delivered / attempted
    avg_delivery_days:             float = 0.0
    on_time_delivery_rate:         float = 1.0  # delivered ≤ promised date

    # ── RTO signals ───────────────────────────────────────────────────────────
    rto_rate_overall:              float = 0.0
    rto_rate_30d:                  float = 0.0
    rto_rate_cod:                  float = 0.0   # RTO when paid via COD
    rto_rate_prepaid:              float = 0.0   # should be near 0
    rto_reason_distribution: Dict[str, float] = Field(
        default_factory=dict
    )  # {"refused_delivery": 0.5, "not_available": 0.3, ...}

    # ── Cancellation signals ──────────────────────────────────────────────────
    cancellation_rate_overall:     float = 0.0
    cancellation_rate_30d:         float = 0.0
    pre_ship_cancel_rate:          float = 0.0
    post_ship_cancel_rate:         float = 0.0
    cancel_reason_distribution: Dict[str, float] = Field(
        default_factory=dict
    )  # {"price": 0.4, "delay": 0.3, "found_cheaper": 0.2, "wrong_item": 0.1}

    # ── Variant-level breakdown ───────────────────────────────────────────────
    # Some sizes/colours have much higher RTO than others
    rto_rate_by_variant: Dict[str, float] = Field(
        default_factory=dict
    )  # {"size_XL": 0.12, "size_M": 0.03, "colour_red": 0.08}
    cancellation_by_variant: Dict[str, float] = Field(default_factory=dict)

    # ── Geography ─────────────────────────────────────────────────────────────
    # Top pincodes / cities with high RTO for this product
    high_rto_pincodes:             List[str] = Field(default_factory=list)
    high_rto_states:               List[str] = Field(default_factory=list)

    # ── Business impact ───────────────────────────────────────────────────────
    # Cost of RTO per unit (shipping both ways + restocking)
    rto_cost_per_unit:             float = 0.0
    rto_revenue_at_risk_30d:       float = 0.0

    # ── Derived flags ─────────────────────────────────────────────────────────
    is_high_rto_sku:               bool  = False   # rto_rate > category threshold
    is_high_cancel_sku:            bool  = False
    rto_trend:                     TrendDir = TrendDir.STABLE
    # Root cause inferred
    rto_root_cause:                str   = ""   # "misleading_images", "size_issue", "delay"


# ─────────────────────────────────────────────────────────────────────────────
# Composite enriched containers — these extend the existing profiles
# ─────────────────────────────────────────────────────────────────────────────

class EnrichedUserSignals(BaseModel):
    """
    Drop this into UserProfile as:
        behavioral_signals: EnrichedUserSignals
    """
    review_behavior:            UserReviewBehavior        = Field(default_factory=UserReviewBehavior)
    transaction_reliability:    UserTransactionReliability = Field(default_factory=UserTransactionReliability)
    intent_signals:             UserIntentSignals          = Field(default_factory=UserIntentSignals)

    # ── Cross-signal derived features ─────────────────────────────────────────
    # High cancel + low review rate + COD preference = low-quality intent user
    intent_quality_score:       float = 1.0    # 0-1 composite reliability + intent
    # Segment driven by reliability + payment + NPS
    user_trust_tier:            str   = "standard"  # "premium", "standard", "restricted"

    def compute_intent_quality(self) -> float:
        """
        Composite intent quality score combining reliability, payment,
        and review engagement signals.
        Higher = better quality customer intent.
        """
        reliability  = 1.0 - self.transaction_reliability.rto_rate_90d
        cancel_score = 1.0 - self.transaction_reliability.cancellation_rate_90d
        prepaid_bonus = 0.1 if (
            self.transaction_reliability.preferred_payment_mode == PaymentMode.PREPAID
        ) else 0.0
        review_bonus  = min(self.review_behavior.review_rate_pct * 2, 0.1)
        raw = (reliability * 0.45 + cancel_score * 0.35
               + prepaid_bonus + review_bonus + 0.1)
        return round(min(max(raw, 0.0), 1.0), 4)

    def derive_trust_tier(self) -> str:
        score = self.compute_intent_quality()
        if score >= 0.85:
            return "premium"
        elif score >= 0.60:
            return "standard"
        else:
            return "restricted"


class EnrichedProductSignals(BaseModel):
    """
    Drop this into ProductProfile as:
        enriched_signals: EnrichedProductSignals
    """
    review_intelligence:   ProductReviewIntelligence = Field(default_factory=ProductReviewIntelligence)
    fulfillment_signals:   ProductFulfillmentSignals  = Field(default_factory=ProductFulfillmentSignals)

    # ── Cross-signal composite features ───────────────────────────────────────
    # Overall product health score: quality + fulfillment + trend
    product_health_score:  float = 1.0   # 0-1 (1 = excellent)
    # Recommendation eligibility
    is_reco_eligible:      bool  = True
    ineligibility_reasons: List[str] = Field(default_factory=list)

    def compute_health_score(self) -> float:
        """
        Composite product health score.
        Used as a pre-multiplier in the recommendation ranker.
        """
        review_score = self.review_intelligence.weighted_rating / 5.0
        sentiment    = max(
            1.0 - self.review_intelligence.fake_review_risk_score, 0.5
        )
        delivery_ok  = self.fulfillment_signals.delivery_success_rate
        rto_penalty  = 1.0 - self.fulfillment_signals.rto_rate_30d
        cancel_pen   = 1.0 - self.fulfillment_signals.cancellation_rate_30d

        raw = (review_score   * 0.30
               + sentiment    * 0.20
               + delivery_ok  * 0.20
               + rto_penalty  * 0.15
               + cancel_pen   * 0.15)
        return round(min(max(raw, 0.0), 1.0), 4)

    def check_reco_eligibility(self) -> Tuple[bool, List[str]]:
        reasons = []
        ri = self.review_intelligence
        fs = self.fulfillment_signals

        if ri.fake_review_risk_score > 0.7:
            reasons.append("high_fake_review_risk")
        if ri.rating_trend == TrendDir.DECLINING and ri.avg_rating_30d < 3.0:
            reasons.append("declining_rating_below_threshold")
        if ri.should_suppress_from_reco:
            reasons.append(ri.suppression_reason or "review_suppression_flag")
        if fs.rto_rate_30d > 0.25:
            reasons.append("high_rto_rate")
        if fs.cancellation_rate_30d > 0.30:
            reasons.append("high_cancellation_rate")

        return len(reasons) == 0, reasons

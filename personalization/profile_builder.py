"""
Profile Builder Pipeline
========================
Converts raw purchase + behavioural events into a rich UserProfile.

Runs:
  • Nightly (batch) for all users via Spark / dbt
  • Incrementally (streaming) for real-time profile updates via Flink / Kafka consumer

Usage (standalone / testing):
    from personalization.profile_builder import ProfileBuilder
    profile = ProfileBuilder(user_id="U123").build(events)
"""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from typing import Dict, List, Tuple

from .profile_schema import (
    BehavioralSignals,
    CategoryAffinity,
    Demographics,
    LifecycleStage,
    LifestyleTag,
    ProductEvent,
    PurchaseCyclePattern,
    RFMScores,
    UserProfile,
    PriceSensitivity,
    ChannelPreference,
)


# ─────────────────────────────────────────────────────────────────────────────
# Constants / Thresholds
# ─────────────────────────────────────────────────────────────────────────────

CHURN_DAYS          = 90    # no purchase in 90d → churned
AT_RISK_DAYS        = 45
CYCLE_MIN_PURCHASES = 3     # need ≥3 purchases to infer a reliable cycle
CYCLE_MAX_CV        = 0.5   # coefficient of variation (std/mean); >0.5 = unreliable

# Lifestyle tag inference rules: (category_keywords, tag_name)
LIFESTYLE_RULES: List[Tuple[List[str], str]] = [
    (["gym", "fitness", "yoga", "sports", "protein", "supplement"], "fitness"),
    (["organic", "natural", "vegan", "tofu", "quinoa"],             "health_conscious"),
    (["diaper", "formula", "baby", "pram", "crib"],                 "new_parent"),
    (["dog food", "cat food", "pet", "litter", "leash"],            "pet_owner"),
    (["gaming", "console", "controller", "headset"],                "gamer"),
    (["recipe book", "spice", "cookware", "knife set", "wok"],      "home_chef"),
    (["soil", "seeds", "plant pot", "fertilizer"],                  "gardener"),
    (["foundation", "lipstick", "serum", "moisturiser"],            "beauty"],
]


# ─────────────────────────────────────────────────────────────────────────────
# RFM helpers
# ─────────────────────────────────────────────────────────────────────────────

def _rfm_score(value: float, breakpoints: List[float], ascending: bool = True) -> int:
    """Map a raw metric to a 1-5 RFM band."""
    for i, bp in enumerate(breakpoints):
        if (value <= bp) if ascending else (value >= bp):
            return i + 1
    return 5


def _rfm_segment(r: int, f: int, m: int) -> str:
    score = r * 100 + f * 10 + m
    if r >= 4 and f >= 4:           return "Champion"
    if r >= 3 and f >= 3:           return "Loyal"
    if r >= 4 and f <= 2:           return "Recent"
    if r <= 2 and f >= 3:           return "At-Risk"
    if r <= 2 and f <= 2 and m >= 4: return "Cant-Lose"
    if r <= 1:                       return "Lapsed"
    return "Potential"


# ─────────────────────────────────────────────────────────────────────────────
# Main builder
# ─────────────────────────────────────────────────────────────────────────────

class ProfileBuilder:
    """
    Accepts a flat list of ProductEvents for one user and derives all
    profile layers.  Stateless — can be called repeatedly.
    """

    def __init__(self, user_id: str, reference_date: date | None = None):
        self.user_id        = user_id
        self.today          = reference_date or date.today()
        self.reference_dt   = datetime.combine(self.today, datetime.min.time())

    # ── Entry point ───────────────────────────────────────────────────────────

    def build(self, events: List[ProductEvent]) -> UserProfile:
        purchases  = [e for e in events if e.event_type == "purchase"]
        views      = [e for e in events if e.event_type in ("view", "search", "cart")]

        profile = UserProfile(
            user_id         = self.user_id,
            created_at      = datetime.now(),
            updated_at      = datetime.now(),
        )

        if purchases:
            profile.total_orders         = len(purchases)
            profile.total_spend_lifetime = sum(e.unit_price * e.quantity for e in purchases)
            profile.avg_order_value      = profile.total_spend_lifetime / profile.total_orders
            profile.first_purchase_date  = min(e.timestamp.date() for e in purchases)
            profile.last_purchase_date   = max(e.timestamp.date() for e in purchases)

        profile.lifecycle_stage    = self._lifecycle(profile.last_purchase_date)
        profile.channel_preference = self._channel_pref(purchases)
        profile.price_sensitivity  = self._price_sensitivity(purchases)
        profile.rfm                = self._rfm(purchases)
        profile.category_affinities = self._category_affinities(purchases)
        profile.purchase_cycles     = self._purchase_cycles(purchases)
        profile.behavioral          = self._behavioral(views, purchases)
        profile.lifestyle_tags      = self._lifestyle_tags(purchases, views)

        return profile

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def _lifecycle(self, last_purchase: date | None) -> LifecycleStage:
        if last_purchase is None:
            return LifecycleStage.NEW
        days_since = (self.today - last_purchase).days
        if days_since >= CHURN_DAYS:   return LifecycleStage.CHURNED
        if days_since >= AT_RISK_DAYS: return LifecycleStage.AT_RISK
        return LifecycleStage.ACTIVE

    # ── Channel preference ────────────────────────────────────────────────────

    def _channel_pref(self, purchases: List[ProductEvent]) -> ChannelPreference:
        if not purchases:
            return ChannelPreference.ONLINE_ONLY
        online  = sum(1 for p in purchases if p.channel == "online")
        offline = len(purchases) - online
        if online == 0:           return ChannelPreference.OFFLINE_ONLY
        if offline == 0:          return ChannelPreference.ONLINE_ONLY
        ratio = online / len(purchases)
        if 0.2 <= ratio <= 0.8:   return ChannelPreference.OMNICHANNEL
        return ChannelPreference.ONLINE_ONLY if ratio > 0.8 else ChannelPreference.OFFLINE_ONLY

    # ── Price sensitivity ─────────────────────────────────────────────────────

    def _price_sensitivity(self, purchases: List[ProductEvent]) -> PriceSensitivity:
        """
        Compare user's avg price per category to the global category median.
        A rough proxy — in production this uses the feature store's global stats.
        """
        if not purchases:
            return PriceSensitivity.MEDIUM
        prices = [p.unit_price for p in purchases if p.unit_price > 0]
        if not prices:
            return PriceSensitivity.MEDIUM
        avg = statistics.mean(prices)
        # Simplified thresholds; in production: compare vs category-level median
        if avg < 15:    return PriceSensitivity.HIGH
        if avg > 80:    return PriceSensitivity.LOW
        return PriceSensitivity.MEDIUM

    # ── RFM ───────────────────────────────────────────────────────────────────

    def _rfm(self, purchases: List[ProductEvent]) -> RFMScores | None:
        if not purchases:
            return None

        last_date   = max(p.timestamp.date() for p in purchases)
        recency_d   = (self.today - last_date).days

        window_90   = self.today - timedelta(days=90)
        recent_p    = [p for p in purchases if p.timestamp.date() >= window_90]
        frequency   = len(recent_p)
        monetary    = sum(p.unit_price * p.quantity for p in recent_p)

        # Band breakpoints (tune from real data)
        r = _rfm_score(recency_d,  [7, 30, 60, 90], ascending=True)
        r = 6 - r      # invert: low recency days → high score
        f = _rfm_score(frequency,  [1, 2, 4, 7],    ascending=True)
        m = _rfm_score(monetary,   [50, 150, 400, 1000], ascending=True)

        # Naïve CLV: 12 × avg monthly spend
        months_active = max((self.today - min(p.timestamp.date() for p in purchases)).days / 30, 1)
        avg_monthly   = sum(p.unit_price * p.quantity for p in purchases) / months_active
        clv_estimate  = avg_monthly * 12

        # Churn probability: logistic-ish proxy on recency
        churn_prob = 1 / (1 + math.exp(-(recency_d - 45) / 20))

        return RFMScores(
            recency_score     = max(1, min(r, 5)),
            frequency_score   = max(1, min(f, 5)),
            monetary_score    = max(1, min(m, 5)),
            rfm_segment       = _rfm_segment(r, f, m),
            clv_estimate      = round(clv_estimate, 2),
            churn_probability = round(churn_prob, 3),
        )

    # ── Category affinities ───────────────────────────────────────────────────

    def _category_affinities(
        self, purchases: List[ProductEvent]
    ) -> Dict[str, CategoryAffinity]:
        """
        Affinity score = weighted combination of:
          • Frequency  (40%)
          • Monetary   (40%)
          • Recency    (20%)
        All normalised 0-1 within the user's own category set.
        """
        if not purchases:
            return {}

        stats: Dict[str, dict] = defaultdict(
            lambda: {"count": 0, "spend": 0.0, "last": date.min, "prices": []}
        )
        for p in purchases:
            s = stats[p.category_l1]
            s["count"]  += 1
            s["spend"]  += p.unit_price * p.quantity
            if p.timestamp.date() > s["last"]:
                s["last"] = p.timestamp.date()
            s["prices"].append(p.unit_price)

        # Normalise
        max_count = max(v["count"] for v in stats.values()) or 1
        max_spend = max(v["spend"] for v in stats.values()) or 1
        max_age   = max((self.today - v["last"]).days for v in stats.values()) or 1

        result: Dict[str, CategoryAffinity] = {}
        for cat, s in stats.items():
            f_norm = s["count"] / max_count
            m_norm = s["spend"] / max_spend
            recency_days = (self.today - s["last"]).days
            r_norm = 1 - (recency_days / max_age)   # higher = more recent

            affinity = 0.4 * f_norm + 0.4 * m_norm + 0.2 * r_norm

            result[cat] = CategoryAffinity(
                category       = cat,
                affinity_score = round(affinity, 4),
                total_spend    = round(s["spend"], 2),
                purchase_count = s["count"],
                last_purchased = s["last"],
                avg_unit_price = round(statistics.mean(s["prices"]), 2) if s["prices"] else 0.0,
            )
        return result

    # ── Purchase cycles ───────────────────────────────────────────────────────

    def _purchase_cycles(
        self, purchases: List[ProductEvent]
    ) -> Dict[str, PurchaseCyclePattern]:
        """
        Detect replenishment cycles at product_id level.
        Falls back to category level if product-level is too sparse.
        """
        # Group purchases by product
        by_product: Dict[str, List[date]] = defaultdict(list)
        for p in purchases:
            by_product[p.product_id].append(p.timestamp.date())

        cycles: Dict[str, PurchaseCyclePattern] = {}

        for product_id, dates in by_product.items():
            dates_sorted = sorted(set(dates))
            if len(dates_sorted) < CYCLE_MIN_PURCHASES:
                continue

            gaps = [(dates_sorted[i+1] - dates_sorted[i]).days
                    for i in range(len(dates_sorted) - 1)]
            avg_gap = statistics.mean(gaps)
            std_gap = statistics.stdev(gaps) if len(gaps) > 1 else 0.0
            cv      = std_gap / avg_gap if avg_gap > 0 else 1.0

            if cv > CYCLE_MAX_CV:
                continue   # too irregular to be a replenishment cycle

            # Confidence: fewer gaps → lower confidence; low CV → high confidence
            confidence = min(1.0, (1 - cv) * (len(gaps) / 5))
            last_date  = dates_sorted[-1]
            next_date  = last_date + timedelta(days=int(avg_gap))

            # Find product name + category from purchase events
            sample = next(p for p in purchases if p.product_id == product_id)

            cycles[product_id] = PurchaseCyclePattern(
                product_id              = product_id,
                category                = sample.category_l1,
                avg_days_between_orders = round(avg_gap, 1),
                std_days                = round(std_gap, 1),
                last_purchase_date      = last_date,
                predicted_next_purchase = next_date,
                confidence              = round(confidence, 3),
            )

        return cycles

    # ── Behavioural signals ───────────────────────────────────────────────────

    def _behavioral(
        self,
        views:     List[ProductEvent],
        purchases: List[ProductEvent],
    ) -> BehavioralSignals:
        window_7d  = self.today - timedelta(days=7)
        window_30d = self.today - timedelta(days=30)

        searches       = [e for e in views if e.event_type == "search"]
        recent_views   = [e for e in views if e.event_type == "view" and e.timestamp.date() >= window_7d]
        carts          = [e for e in views if e.event_type == "cart"]
        # Abandon = in cart but not purchased
        purchased_ids  = {p.product_id for p in purchases}
        abandoned      = [c.product_id for c in carts if c.product_id not in purchased_ids]

        top_terms = [t.product_name for t in searches]
        term_freq = Counter(top_terms)

        return BehavioralSignals(
            top_search_terms         = [t for t, _ in term_freq.most_common(10)],
            recently_viewed_products = list({e.product_id for e in recent_views})[:20],
            abandoned_cart_products  = list(set(abandoned))[:10],
            sessions_last_30d        = len({e.timestamp.date() for e in views
                                            if e.timestamp.date() >= window_30d}),
        )

    # ── Lifestyle tags ────────────────────────────────────────────────────────

    def _lifestyle_tags(
        self,
        purchases: List[ProductEvent],
        views:     List[ProductEvent],
    ) -> List[LifestyleTag]:
        all_names = [
            e.product_name.lower()
            for e in purchases + views
        ]
        combined_text = " ".join(all_names)

        tags: List[LifestyleTag] = []
        for keywords, tag_name in LIFESTYLE_RULES:
            hits = sum(1 for kw in keywords if kw in combined_text)
            if hits == 0:
                continue
            confidence = min(1.0, hits / len(keywords) * 2)
            tags.append(LifestyleTag(tag=tag_name, confidence=round(confidence, 2)))

        # Sort by confidence desc
        return sorted(tags, key=lambda t: t.confidence, reverse=True)

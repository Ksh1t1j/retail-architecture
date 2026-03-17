"""
RTO & Cancellation Risk Scorer
================================
Predicts the probability that an order will:
  (a) Be cancelled before delivery
  (b) Result in RTO (Return to Origin) — shipped but refused/undeliverable

WHY THIS MATTERS FOR ARCHITECTURE
───────────────────────────────────
RTO is a massive P&L leak in Indian e-commerce:
  • 2-way shipping cost even if never opened
  • Restocking + condition grading
  • Opportunity cost of locked inventory
  • Fake/fraudulent orders

This scorer is called:
  1. At ORDER PLACEMENT  — to decide COD eligibility & risk tier
  2. AT DISPATCH         — to prioritise courier + packaging upgrade
  3. AT RECOMMENDATION   — to suppress high-RTO products for high-RTO users

ARCHITECTURE NOTE
──────────────────
In production:
  • Trained as an XGBoost / LightGBM binary classifier
  • Features pulled from User Feature Store (online) + Product Feature Store (online)
  • Served via real-time inference endpoint (<50ms SLA)
  • Threshold-based rules on top of model scores

This module provides:
  1. RTO Risk Scorer  — predicts RTO probability for a user × product × order
  2. Cancel Risk Scorer — predicts cancellation probability
  3. COD Gating Logic  — whether to offer/restrict COD
  4. Recommendation Filter — suppress high-risk combos from recommendation feed
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Dict, List, Optional, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# Order context DTO — inputs available at prediction time
# ─────────────────────────────────────────────────────────────────────────────

class PaymentMode(str, Enum):
    PREPAID = "prepaid"
    COD     = "cod"
    EMI     = "emi"
    WALLET  = "wallet"


@dataclass
class OrderContext:
    """Snapshot of an order at placement time — used for risk scoring."""
    order_id:          str
    user_id:           str
    sku_id:            str
    payment_mode:      PaymentMode
    order_value:       float
    pincode:           str
    channel:           str              = "app"  # app / web / store
    is_new_user:       bool             = False
    order_date:        date             = field(default_factory=date.today)
    variant_selected:  Optional[str]   = None   # size, colour, etc.
    promo_applied:     bool             = False  # flash sale / coupon order


@dataclass
class UserRiskFeatures:
    """
    User-side features for RTO/cancel prediction.
    Fetched from User Feature Store (online) at order time.
    """
    rto_rate_90d:              float = 0.0
    cancel_rate_90d:           float = 0.0
    preferred_payment:         str   = "prepaid"
    cod_usage_rate:            float = 0.0
    cod_rto_rate:              float = 0.0
    avg_cancel_window_hours:   float = 24.0
    pincode_rto_rate:          float = 0.0   # historical RTO rate of user's pincode
    account_age_days:          int   = 0
    total_completed_orders:    int   = 0
    reliability_score:         float = 1.0
    is_cod_restricted:         bool  = False
    has_valid_phone:           bool  = True
    nps_score:                 Optional[int] = None


@dataclass
class ProductRiskFeatures:
    """
    Product-side features for RTO/cancel prediction.
    Fetched from Product Feature Store (online) at order time.
    """
    rto_rate_30d:              float = 0.0
    cancel_rate_30d:           float = 0.0
    rto_rate_cod:              float = 0.0
    category:                  str   = ""
    is_high_value:             bool  = False   # price > ₹2000
    avg_review_score:          float = 4.0
    has_size_issue_flag:       bool  = False   # poor size accuracy in reviews
    has_description_mismatch:  bool  = False   # "not as described" in reviews
    variant_rto_rate:          Dict[str, float] = field(default_factory=dict)
    delivery_days_avg:         float = 3.0
    courier_reliability:       float = 1.0     # chosen courier's delivery rate


# ─────────────────────────────────────────────────────────────────────────────
# RTO Risk Score Result
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RTORiskResult:
    order_id:          str
    rto_probability:   float           # 0-1
    risk_tier:         str             # "low", "medium", "high", "very_high"
    top_risk_factors:  List[str]       # interpretable drivers
    cod_recommended:   bool            # should COD be offered?
    cod_deposit:       float           # suggested COD deposit (₹) if applicable
    actions:           List[str]       # recommended interventions
    model_version:     str             = "rule_based_v1"


@dataclass
class CancelRiskResult:
    order_id:          str
    cancel_probability: float          # 0-1
    risk_tier:         str
    cancel_window:     str             # "within_1h", "within_24h", "post_24h"
    top_risk_factors:  List[str]
    retention_offer:   Optional[str]   # coupon / free shipping to prevent cancel


# ─────────────────────────────────────────────────────────────────────────────
# RTO Scorer
# ─────────────────────────────────────────────────────────────────────────────

class RTORiskScorer:
    """
    Rule-based RTO risk scorer (production: replace with LightGBM inference).

    Key insight: RTO has TWO dominant drivers:
      1. USER quality — COD users with high historical RTO
      2. PRODUCT quality — misleading listings, size issues, damaged packaging

    The interaction matters:
      High-RTO user + High-RTO product = very high risk → gate COD entirely.
      Low-RTO user  + High-RTO product = medium risk → flag product quality.
      High-RTO user + Low-RTO product  = medium risk → flag user behaviour.
    """

    # Thresholds
    HIGH_RTO_USER     = 0.15   # >15% user RTO rate → high risk
    HIGH_RTO_PRODUCT  = 0.12   # >12% product RTO rate → high risk
    HIGH_VALUE_CUTOFF = 2000.0 # ₹2000

    # Weights for composite score (in production: learned by model)
    WEIGHTS = dict(
        user_rto_rate_90d   = 0.30,
        product_rto_rate    = 0.20,
        cod_usage           = 0.12,
        pincode_risk        = 0.10,
        is_new_user         = 0.10,
        product_description = 0.08,
        high_value_cod      = 0.07,
        promo_order         = 0.03,
    )

    def score(
        self,
        ctx:    OrderContext,
        user:   UserRiskFeatures,
        product: ProductRiskFeatures,
    ) -> RTORiskResult:

        raw_score, factors = self._compute_raw_score(ctx, user, product)

        # Tier mapping
        if raw_score < 0.08:     tier = "low"
        elif raw_score < 0.18:   tier = "medium"
        elif raw_score < 0.30:   tier = "high"
        else:                    tier = "very_high"

        cod_ok, deposit = self._cod_decision(ctx, user, product, raw_score)
        actions         = self._recommend_actions(tier, ctx, user, product)

        return RTORiskResult(
            order_id         = ctx.order_id,
            rto_probability  = round(raw_score, 4),
            risk_tier        = tier,
            top_risk_factors = factors[:4],
            cod_recommended  = cod_ok,
            cod_deposit      = deposit,
            actions          = actions,
        )

    def _compute_raw_score(
        self,
        ctx:    OrderContext,
        user:   UserRiskFeatures,
        product: ProductRiskFeatures,
    ) -> Tuple[float, List[str]]:
        factors: List[Tuple[str, float]] = []

        # — User-side signals ─────────────────────────────────────────────────
        user_rto = min(user.rto_rate_90d, 1.0) * self.WEIGHTS["user_rto_rate_90d"]
        if user.rto_rate_90d > self.HIGH_RTO_USER:
            factors.append(("user_high_rto_history", user.rto_rate_90d))

        cod_contribution = 0.0
        if ctx.payment_mode == PaymentMode.COD:
            cod_contribution = user.cod_rto_rate * self.WEIGHTS["cod_usage"]
            if user.cod_rto_rate > 0.2:
                factors.append(("cod_high_rto_pattern", user.cod_rto_rate))

        new_user_risk = (0.12 if ctx.is_new_user else 0.0) * (
            self.WEIGHTS["is_new_user"] / 0.12
        )
        if ctx.is_new_user:
            factors.append(("new_user_no_history", 0.12))

        pincode_contribution = user.pincode_rto_rate * self.WEIGHTS["pincode_risk"]
        if user.pincode_rto_rate > 0.15:
            factors.append(("high_rto_pincode", user.pincode_rto_rate))

        # — Product-side signals ───────────────────────────────────────────────
        prod_rto = min(product.rto_rate_30d, 1.0) * self.WEIGHTS["product_rto_rate"]
        if product.rto_rate_30d > self.HIGH_RTO_PRODUCT:
            factors.append(("product_high_rto_rate", product.rto_rate_30d))

        desc_risk = 0.0
        if product.has_description_mismatch:
            desc_risk = 0.08 * self.WEIGHTS["product_description"] / 0.08
            factors.append(("product_description_mismatch", 0.08))
        if product.has_size_issue_flag and ctx.variant_selected:
            variant_rto = product.variant_rto_rate.get(ctx.variant_selected, 0.0)
            if variant_rto > 0.15:
                desc_risk += 0.05
                factors.append((f"variant_{ctx.variant_selected}_size_issue", variant_rto))

        # High value + COD
        high_val_cod = 0.0
        if (ctx.payment_mode == PaymentMode.COD
                and ctx.order_value > self.HIGH_VALUE_CUTOFF):
            high_val_cod = (ctx.order_value / 10000) * self.WEIGHTS["high_value_cod"]
            factors.append(("high_value_cod_order", ctx.order_value))

        # Promo orders have slightly higher RTO (impulse / fake)
        promo_risk = 0.04 * self.WEIGHTS["promo_order"] / 0.04 if ctx.promo_applied else 0.0

        raw = (user_rto + cod_contribution + new_user_risk
               + pincode_contribution + prod_rto + desc_risk
               + high_val_cod + promo_risk)

        # Sort factors by magnitude
        factors.sort(key=lambda x: x[1], reverse=True)
        return min(raw, 1.0), [f"{name} ({val:.1%})" for name, val in factors]

    def _cod_decision(
        self,
        ctx:    OrderContext,
        user:   UserRiskFeatures,
        product: ProductRiskFeatures,
        score:  float,
    ) -> Tuple[bool, float]:
        """
        Returns (offer_cod, deposit_amount).
        deposit_amount > 0 means require partial prepayment to unlock COD.
        """
        if user.is_cod_restricted:
            return False, 0.0

        if ctx.payment_mode != PaymentMode.COD:
            return True, 0.0   # not requesting COD → no issue

        if score >= 0.30:
            return False, 0.0  # block COD entirely
        if score >= 0.18:
            # Require 20% deposit to unlock COD
            deposit = round(ctx.order_value * 0.20, 2)
            return True, deposit
        return True, 0.0

    def _recommend_actions(
        self,
        tier:    str,
        ctx:    OrderContext,
        user:   UserRiskFeatures,
        product: ProductRiskFeatures,
    ) -> List[str]:
        actions = []
        if tier == "very_high":
            actions.append("block_cod")
            actions.append("require_otp_on_delivery")
            actions.append("flag_for_manual_review")
        elif tier == "high":
            actions.append("offer_prepaid_discount_5pct")
            actions.append("require_partial_cod_deposit")
            actions.append("send_delivery_confirmation_sms")
        elif tier == "medium":
            actions.append("send_delivery_reminder_day_before")
            actions.append("offer_prepaid_upgrade_incentive")

        if product.has_description_mismatch:
            actions.append("flag_product_listing_for_review")
        if product.has_size_issue_flag:
            actions.append("show_size_guide_at_checkout")
        if user.pincode_rto_rate > 0.2:
            actions.append("upgrade_to_reliable_courier_partner")

        return actions


# ─────────────────────────────────────────────────────────────────────────────
# Cancellation Risk Scorer
# ─────────────────────────────────────────────────────────────────────────────

class CancellationRiskScorer:
    """
    Predicts order cancellation probability post-placement.
    Distinct from RTO: cancellation happens before or during transit.

    High cancellation risk → trigger retention offer immediately.

    Key drivers:
      • User cancel history (rate, window, reasons)
      • Order characteristics (promo, high value, long delivery)
      • Product signals (price reviews → "found cheaper elsewhere")
    """

    def score(
        self,
        ctx:     OrderContext,
        user:    UserRiskFeatures,
        product: ProductRiskFeatures,
    ) -> CancelRiskResult:

        raw, factors = self._compute(ctx, user, product)

        if raw < 0.07:      tier = "low"
        elif raw < 0.15:    tier = "medium"
        elif raw < 0.25:    tier = "high"
        else:               tier = "very_high"

        window = self._predict_window(user)
        offer  = self._retention_offer(tier, ctx, raw)

        return CancelRiskResult(
            order_id          = ctx.order_id,
            cancel_probability = round(raw, 4),
            risk_tier         = tier,
            cancel_window     = window,
            top_risk_factors  = factors[:3],
            retention_offer   = offer,
        )

    def _compute(
        self,
        ctx:     OrderContext,
        user:    UserRiskFeatures,
        product: ProductRiskFeatures,
    ) -> Tuple[float, List[str]]:
        factors = []
        score   = 0.0

        # User cancel history
        score += user.cancel_rate_90d * 0.35
        if user.cancel_rate_90d > 0.15:
            factors.append(f"user_cancel_rate_{user.cancel_rate_90d:.1%}")

        # Fast cancellers are high risk on any order
        if user.avg_cancel_window_hours < 2:
            score += 0.08
            factors.append("user_cancels_within_2h_pattern")

        # New user with no history
        if ctx.is_new_user and user.total_completed_orders < 2:
            score += 0.06
            factors.append("new_user_no_completed_orders")

        # Promo/flash sale orders have higher cancel (buyer's remorse)
        if ctx.promo_applied:
            score += 0.07
            factors.append("promo_order_impulse_risk")

        # Long delivery time increases cancellation
        if product.delivery_days_avg > 7:
            score += 0.06
            factors.append(f"long_delivery_{product.delivery_days_avg:.0f}d")

        # Product-level cancel rate
        score += product.cancel_rate_30d * 0.25
        if product.cancel_rate_30d > 0.12:
            factors.append(f"product_high_cancel_rate_{product.cancel_rate_30d:.1%}")

        # High value order → more deliberate, higher cancel
        if ctx.order_value > 5000:
            score += 0.04
            factors.append(f"high_value_order_{ctx.order_value:.0f}")

        return min(score, 1.0), factors

    def _predict_window(self, user: UserRiskFeatures) -> str:
        """When is the cancellation most likely to happen?"""
        if user.avg_cancel_window_hours < 1:
            return "within_1h"
        elif user.avg_cancel_window_hours < 24:
            return "within_24h"
        else:
            return "post_24h"

    def _retention_offer(
        self, tier: str, ctx: OrderContext, probability: float
    ) -> Optional[str]:
        if tier == "low":
            return None
        if ctx.order_value > 2000 and tier in ("high", "very_high"):
            return f"instant_discount_5pct_on_next_order"
        if tier == "very_high":
            return "free_express_shipping_upgrade"
        if tier == "high":
            return "order_confirmed_fast_delivery_guarantee_sms"
        return "order_status_push_notification"


# ─────────────────────────────────────────────────────────────────────────────
# Recommendation Filter — cross-entity risk combination
# ─────────────────────────────────────────────────────────────────────────────

class RecommendationRiskFilter:
    """
    Applied in the RANKER step to penalise or suppress product recommendations
    based on the combined user × product RTO/cancel risk.

    Called during the ranking phase with user risk features available
    from the online feature store.

    Output: multiplier (0-1) applied to the ranker score.
    """

    def compute_multiplier(
        self,
        user:    UserRiskFeatures,
        product: ProductRiskFeatures,
        payment_mode: str = "prepaid",
    ) -> Tuple[float, str]:
        """
        Returns (score_multiplier, reason).
        multiplier=1.0 → no penalty
        multiplier=0.0 → fully suppressed (don't show)
        """
        # Hard suppression conditions
        if product.rto_rate_30d > 0.30:
            return 0.0, "product_extreme_rto_rate"

        if user.is_cod_restricted and payment_mode == "cod":
            return 0.0, "cod_restricted_user"

        # Soft penalties
        multiplier = 1.0

        # User reliability penalty
        user_penalty = min(user.rto_rate_90d * 2, 0.4)
        multiplier  -= user_penalty

        # Product RTO penalty
        prod_penalty = min(product.rto_rate_30d * 1.5, 0.3)
        multiplier  -= prod_penalty

        # COD × high-value penalty
        if payment_mode == "cod" and product.rto_rate_cod > 0.2:
            multiplier -= 0.15

        # Size issue penalty (if we know the user's size from past orders)
        if product.has_size_issue_flag:
            multiplier -= 0.10

        reason = (
            f"combined_risk_penalty "
            f"(user_rto={user.rto_rate_90d:.1%}, "
            f"prod_rto={product.rto_rate_30d:.1%})"
        )

        return round(max(multiplier, 0.0), 4), reason

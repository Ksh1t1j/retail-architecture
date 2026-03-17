"""
Product Profile Builder
=======================
Derives the full ProductProfile from:
  • Product Master (SCM)               → static attributes
  • Gold-layer sales fact table         → velocity, revenue
  • Pricing feed                        → current price, margin, elasticity
  • Inventory snapshot                  → stock, DoC, reorder signals
  • Returns data                        → return rate, reasons
  • Review / ratings feed               → quality signals
  • Co-purchase/co-view matrix          → affinity graph
  • Site-level sales breakdown          → site affinity

In production this runs as:
  • Nightly Spark job for all SKUs  (batch profile refresh)
  • Streaming Flink job for price + stock updates  (near-real-time)

Usage (standalone):
    from personalization.product_profile_builder import ProductProfileBuilder
    profile = ProductProfileBuilder(sku_id="INK-001").build(sales_events, meta)
"""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Tuple

from .product_profile_schema import (
    DemandSignals,
    InventoryAttributes,
    ProductAffinityGraph,
    ProductLifecycleStage,
    ProductMasterAttributes,
    ProductProfile,
    PricingAttributes,
    QualitySignals,
    ReplenishmentType,
    SiteAffinityMap,
    TrendDirection,
    VelocityMetrics,
)


# ─────────────────────────────────────────────────────────────────────────────
# Simple sales event DTO (in production: read from Gold-layer Parquet)
# ─────────────────────────────────────────────────────────────────────────────

class SalesEvent:
    __slots__ = ("sku_id", "site_id", "date", "units", "revenue",
                 "price", "cost", "is_return", "return_reason", "channel")

    def __init__(
        self,
        sku_id: str,
        site_id: str,
        txn_date: date,
        units: float,
        revenue: float,
        price: float = 0.0,
        cost: float = 0.0,
        is_return: bool = False,
        return_reason: str = "",
        channel: str = "online",
    ):
        self.sku_id        = sku_id
        self.site_id       = site_id
        self.date          = txn_date
        self.units         = units
        self.revenue       = revenue
        self.price         = price
        self.cost          = cost
        self.is_return     = is_return
        self.return_reason = return_reason
        self.channel       = channel


# ─────────────────────────────────────────────────────────────────────────────
# Main builder
# ─────────────────────────────────────────────────────────────────────────────

class ProductProfileBuilder:
    """Build a full ProductProfile for a single SKU."""

    def __init__(self, sku_id: str, reference_date: date | None = None):
        self.sku_id    = sku_id
        self.today     = reference_date or date.today()

    def build(
        self,
        master:       ProductMasterAttributes,
        sales:        List[SalesEvent],
        reviews:      List[Dict]               = None,      # [{"score": 4.5}, ...]
        co_purchase:  List[Tuple[str, float]]  = None,      # [(pid, score), ...]
        co_view:      List[Tuple[str, float]]  = None,
        substitutes:  List[Tuple[str, float]]  = None,
        complements:  List[Tuple[str, float]]  = None,
        current_inventory: int                 = 0,
        current_price: float                   = 0.0,
        cost_price:    float                   = 0.0,
        lead_time_days: int                    = 7,
    ) -> ProductProfile:

        sales     = sales     or []
        reviews   = reviews   or []
        co_purchase  = co_purchase  or []
        co_view      = co_view      or []
        substitutes  = substitutes  or []
        complements  = complements  or []

        purchases = [s for s in sales if not s.is_return]
        returns   = [s for s in sales if s.is_return]

        velocity  = self._velocity(purchases)
        pricing   = self._pricing(purchases, current_price, cost_price)
        inventory = self._inventory(
            current_inventory, velocity, lead_time_days, returns, purchases
        )
        demand    = self._demand_signals(purchases, master.launch_date)
        quality   = self._quality(reviews, returns, purchases)
        affinity  = ProductAffinityGraph(
            frequently_bought_together = co_purchase,
            frequently_viewed_together = co_view,
            substitutes                = substitutes,
            complements                = complements,
        )
        site_aff  = self._site_affinity(purchases)

        days_in_cat = (
            (self.today - master.launch_date).days
            if master.launch_date else 0
        )
        lifecycle = self._lifecycle(days_in_cat, velocity)

        profile = ProductProfile(
            master          = master,
            lifecycle_stage = lifecycle,
            days_in_catalogue = days_in_cat,
            is_new_arrival  = days_in_cat <= 30,
            is_trending     = velocity.trend_direction == TrendDirection.RISING
                              and velocity.wow_growth > 0.1,
            velocity        = velocity,
            pricing         = pricing,
            inventory       = inventory,
            demand          = demand,
            quality         = quality,
            affinity_graph  = affinity,
            site_affinity   = site_aff,
            is_high_returner  = quality.return_rate_pct > 0.15,
            is_stockout_risk  = inventory.days_of_cover < lead_time_days,
            is_price_sensitive = abs(pricing.price_elasticity) > 1.5,
            is_margin_diluter  = pricing.gross_margin_pct < 0.2,
        )
        return profile

    # ── Velocity ──────────────────────────────────────────────────────────

    def _velocity(self, purchases: List[SalesEvent]) -> VelocityMetrics:
        def _sum_units(days: int) -> float:
            cutoff = self.today - timedelta(days=days)
            return sum(s.units for s in purchases if s.date >= cutoff)

        def _sum_rev(days: int) -> float:
            cutoff = self.today - timedelta(days=days)
            return sum(s.revenue for s in purchases if s.date >= cutoff)

        u7  = _sum_units(7)
        u30 = _sum_units(30)
        u90 = _sum_units(90)
        r30 = _sum_rev(30)

        # Week-over-week growth
        u7_prev = _sum_units(14) - u7   # units in prior 7 days
        wow     = (u7 - u7_prev) / u7_prev if u7_prev > 0 else 0.0

        # Month-over-month growth
        u30_prev = _sum_units(60) - u30
        mom      = (u30 - u30_prev) / u30_prev if u30_prev > 0 else 0.0

        # Trend direction based on consecutive weekly trends
        if wow > 0.05:   trend = TrendDirection.RISING
        elif wow < -0.05: trend = TrendDirection.FALLING
        else:            trend = TrendDirection.STABLE

        # Velocity index: units_30d / avg_daily_sales normalised
        # In production: divide by category-level avg (from feature store)
        avg_daily = u30 / 30 if u30 > 0 else 0
        vel_index = min(avg_daily / 10, 2.0)  # 10 units/day = index 1.0 (placeholder)

        return VelocityMetrics(
            units_sold_7d   = round(u7, 1),
            units_sold_30d  = round(u30, 1),
            units_sold_90d  = round(u90, 1),
            revenue_30d     = round(r30, 2),
            velocity_index  = round(vel_index, 3),
            wow_growth      = round(wow, 4),
            mom_growth      = round(mom, 4),
            trend_direction = trend,
        )

    # ── Pricing ───────────────────────────────────────────────────────────

    def _pricing(
        self,
        purchases:     List[SalesEvent],
        current_price: float,
        cost_price:    float,
    ) -> PricingAttributes:

        prices_30d = [
            s.price for s in purchases
            if s.date >= self.today - timedelta(days=30) and s.price > 0
        ]
        avg_price_30d = statistics.mean(prices_30d) if prices_30d else current_price
        margin = (
            (current_price - cost_price) / current_price
            if current_price > 0 else 0.0
        )

        # Elasticity estimation (simplified OLS proxy using weekly data)
        # In production: use causal inference / A-B price tests from feature store
        elasticity = self._estimate_elasticity(purchases)

        return PricingAttributes(
            current_price         = current_price,
            avg_selling_price_30d = round(avg_price_30d, 2),
            cost_price            = cost_price,
            gross_margin_pct      = round(margin, 4),
            price_elasticity      = round(elasticity, 3),
            promo_lift_factor     = self._promo_lift(purchases),
        )

    def _estimate_elasticity(self, purchases: List[SalesEvent]) -> float:
        """
        Naïve log-log regression of weekly price vs weekly demand.
        Returns elasticity coefficient (negative = normal good).
        In production: replaced by causal price elasticity model
        with proper confound controls.
        """
        # Group by week
        weekly: Dict[int, Tuple[float, float]] = defaultdict(lambda: (0.0, 0.0))
        for s in purchases:
            week = (self.today - s.date).days // 7
            prev = weekly[week]
            weekly[week] = (prev[0] + s.units, prev[1] + s.price * s.units)

        if len(weekly) < 4:
            return -1.0  # not enough data — use category default

        pts = [(u, r / u) for u, r in weekly.values() if u > 0]
        log_q = [math.log(u) for u, _ in pts]
        log_p = [math.log(p) for _, p in pts]

        # OLS slope
        n    = len(log_q)
        mean_p, mean_q = statistics.mean(log_p), statistics.mean(log_q)
        num  = sum((log_p[i] - mean_p) * (log_q[i] - mean_q) for i in range(n))
        den  = sum((log_p[i] - mean_p) ** 2 for i in range(n))
        return num / den if den != 0 else -1.0

    def _promo_lift(self, purchases: List[SalesEvent]) -> float:
        """
        Compare avg weekly units during promotions vs normal weeks.
        Simplified: treats price < 0.85 × rrp as "on promo".
        """
        promo_weeks   = []
        normal_weeks  = []
        by_week: Dict[int, List[SalesEvent]] = defaultdict(list)
        for s in purchases:
            week = (self.today - s.date).days // 7
            by_week[week].append(s)

        for week, events in by_week.items():
            units    = sum(e.units for e in events)
            avg_disc = statistics.mean(e.price for e in events if e.price > 0) if events else 0
            # Rough promo detection: avg price < 80% of max ever seen
            all_prices = [e.price for e in purchases if e.price > 0]
            max_price  = max(all_prices) if all_prices else 1
            if avg_disc < 0.85 * max_price:
                promo_weeks.append(units)
            else:
                normal_weeks.append(units)

        if not promo_weeks or not normal_weeks:
            return 1.0
        avg_promo  = statistics.mean(promo_weeks)
        avg_normal = statistics.mean(normal_weeks)
        return round(avg_promo / avg_normal, 3) if avg_normal > 0 else 1.0

    # ── Inventory ─────────────────────────────────────────────────────────

    def _inventory(
        self,
        current_units: int,
        velocity:      VelocityMetrics,
        lead_time_d:   int,
        returns:       List[SalesEvent],
        purchases:     List[SalesEvent],
    ) -> InventoryAttributes:

        avg_daily = velocity.units_sold_30d / 30 if velocity.units_sold_30d > 0 else 0.1
        doc       = current_units / avg_daily

        # Safety stock = z × std(daily demand) × sqrt(lead_time)
        # z=1.65 for 95% service level
        daily_units = self._daily_units(purchases)
        std_demand  = statistics.stdev(daily_units) if len(daily_units) > 1 else avg_daily * 0.2
        safety_stock = int(1.65 * std_demand * math.sqrt(lead_time_d))
        reorder_pt   = int(avg_daily * lead_time_d + safety_stock)

        # Stockout days: days where stock was 0 (simplified: where daily sales = 0 mid-period)
        stockout_d = sum(1 for u in daily_units[-30:] if u == 0)

        total_demand = velocity.units_sold_30d
        total_fill   = sum(s.units for s in purchases
                           if s.date >= self.today - timedelta(days=30))
        fill_rate    = min(total_fill / total_demand, 1.0) if total_demand > 0 else 1.0

        return InventoryAttributes(
            total_stock_units = current_units,
            days_of_cover     = round(doc, 1),
            reorder_point     = reorder_pt,
            safety_stock      = safety_stock,
            lead_time_days    = lead_time_d,
            fill_rate_pct     = round(fill_rate, 4),
            stockout_days_30d = stockout_d,
            is_in_stock       = current_units > 0,
        )

    def _daily_units(self, purchases: List[SalesEvent]) -> List[float]:
        """Returns a 30-element list of daily units sold."""
        by_day: Dict[date, float] = defaultdict(float)
        for s in purchases:
            if s.date >= self.today - timedelta(days=30):
                by_day[s.date] += s.units
        return [
            by_day.get(self.today - timedelta(days=i), 0.0)
            for i in range(30)
        ]

    # ── Demand signals ────────────────────────────────────────────────────

    def _demand_signals(
        self,
        purchases:   List[SalesEvent],
        launch_date: Optional[date],
    ) -> DemandSignals:

        # Monthly seasonal indices
        monthly: Dict[int, List[float]] = defaultdict(list)
        for s in purchases:
            monthly[s.date.month].append(s.units)

        avg_monthly_total = (
            statistics.mean(sum(v) for v in monthly.values())
            if monthly else 1.0
        )
        seasonal_index = {
            m: round(statistics.mean(vals) / avg_monthly_total, 3)
            if vals else 1.0
            for m, vals in monthly.items()
        }
        # Fill missing months with 1.0
        for m in range(1, 13):
            seasonal_index.setdefault(m, 1.0)

        peak_month = max(seasonal_index, key=seasonal_index.get) if seasonal_index else None
        peak_val   = seasonal_index.get(peak_month, 1.0) if peak_month else 1.0
        is_seasonal = peak_val > 1.4   # peak month is 40%+ above average

        # Long-run trend (slope of weekly units via OLS)
        by_week: Dict[int, float] = defaultdict(float)
        for s in purchases:
            w = (self.today - s.date).days // 7
            by_week[w] += s.units
        weeks = sorted(by_week)
        if len(weeks) >= 4:
            xs = list(range(len(weeks)))
            ys = [by_week[w] for w in weeks]
            mean_x, mean_y = statistics.mean(xs), statistics.mean(ys)
            num = sum((xs[i] - mean_x) * (ys[i] - mean_y) for i in range(len(xs)))
            den = sum((xs[i] - mean_x) ** 2 for i in range(len(xs)))
            trend_slope = num / den if den != 0 else 0.0
        else:
            trend_slope = 0.0

        return DemandSignals(
            seasonal_index   = seasonal_index,
            long_run_trend   = round(trend_slope, 4),
            is_seasonal      = is_seasonal,
            peak_month       = peak_month,
        )

    # ── Quality signals ───────────────────────────────────────────────────

    def _quality(
        self,
        reviews:   List[Dict],
        returns:   List[SalesEvent],
        purchases: List[SalesEvent],
    ) -> QualitySignals:

        avg_review = (
            statistics.mean(r["score"] for r in reviews)
            if reviews else 0.0
        )
        total_sold   = sum(s.units for s in purchases)
        total_returned = sum(r.units for r in returns)
        return_rate  = total_returned / total_sold if total_sold > 0 else 0.0

        reason_counts = Counter(r.return_reason for r in returns if r.return_reason)
        top_reasons   = [r for r, _ in reason_counts.most_common(3)]

        return QualitySignals(
            avg_review_score  = round(avg_review, 2),
            review_count      = len(reviews),
            return_rate_pct   = round(return_rate, 4),
            top_return_reasons = top_reasons,
        )

    # ── Site affinity ─────────────────────────────────────────────────────

    def _site_affinity(self, purchases: List[SalesEvent]) -> SiteAffinityMap:
        by_site: Dict[str, float] = defaultdict(float)
        for s in purchases:
            by_site[s.site_id] += s.units

        total = sum(by_site.values()) or 1
        avg   = total / len(by_site) if by_site else 1

        index = {
            site: round(units / avg, 3)
            for site, units in by_site.items()
        }

        return SiteAffinityMap(
            site_velocity_index = index,
            stocked_sites       = list(by_site),
        )

    # ── Lifecycle classification ───────────────────────────────────────────

    def _lifecycle(
        self,
        days_in_catalogue: int,
        velocity:          VelocityMetrics,
    ) -> ProductLifecycleStage:

        if days_in_catalogue <= 30:
            return ProductLifecycleStage.NEW
        if velocity.trend_direction == TrendDirection.RISING and velocity.wow_growth > 0.05:
            return ProductLifecycleStage.GROWTH
        if velocity.trend_direction == TrendDirection.FALLING and velocity.wow_growth < -0.1:
            return ProductLifecycleStage.DECLINING
        if velocity.units_sold_30d == 0:
            return ProductLifecycleStage.DISCONTINUED
        return ProductLifecycleStage.MATURE

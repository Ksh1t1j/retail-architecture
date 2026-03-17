"""
Product / SKU Profile Schema
=============================
The product profile is the symmetric counterpart to the UserProfile.

Every SKU in the catalogue carries a rich feature profile that describes
WHAT the product IS (static), HOW it performs (dynamic), and HOW it
RELATES to other products and users (relational).

These features feed:
  • Demand Forecasting     — velocity, seasonality, promo lift
  • Pricing Optimization   — elasticity, competitive index, margin
  • Inventory Optimization — days-of-cover, reorder signals, shelf-life
  • Recommendations        — product embedding, affinities, substitutes
  • Assortment Planning    — category contribution, store affinity
  • Personalised Nudge     — product lifecycle, novelty flag
"""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, Field


# ─────────────────────────────────────────────────────────────────────────────
# Enumerations
# ─────────────────────────────────────────────────────────────────────────────

class ProductLifecycleStage(str, Enum):
    NEW        = "new"        # <30 days in catalogue, very little history
    GROWTH     = "growth"     # velocity increasing WoW consistently
    MATURE     = "mature"     # stable high-volume seller
    DECLINING  = "declining"  # velocity dropping for 4+ consecutive weeks
    CLEARANCE  = "clearance"  # margin relief / end-of-line
    SEASONAL   = "seasonal"   # peaks in specific periods, low outside
    DISCONTINUED = "discontinued"


class TrendDirection(str, Enum):
    RISING  = "rising"
    STABLE  = "stable"
    FALLING = "falling"


class ReplenishmentType(str, Enum):
    CONSUMABLE    = "consumable"    # ink, noodles, shampoo
    DURABLE       = "durable"       # TV, mattress, shoes
    FASHION       = "fashion"       # seasonal, size-specific
    PERISHABLE    = "perishable"    # fresh food
    SUBSCRIPTION  = "subscription"  # recurring delivery


# ─────────────────────────────────────────────────────────────────────────────
# Sub-models
# ─────────────────────────────────────────────────────────────────────────────

class ProductMasterAttributes(BaseModel):
    """
    Static attributes from the SCM Product Master.
    One source of truth — updated via CDC when master changes.
    """
    sku_id:           str
    ean_upc:          Optional[str]     = None
    product_name:     str
    brand:            str               = ""
    supplier_id:      str               = ""
    category_l1:      str               # e.g. "Electronics"
    category_l2:      Optional[str]     = None  # "Printing"
    category_l3:      Optional[str]     = None  # "Ink Cartridges"
    launch_date:      Optional[date]    = None
    is_active:        bool              = True
    replenishment_type: ReplenishmentType = ReplenishmentType.DURABLE
    # Physical attributes
    weight_kg:        Optional[float]   = None
    unit_of_measure:  str               = "each"
    pack_size:        int               = 1       # units per pack


class VelocityMetrics(BaseModel):
    """
    How fast the product sells — at different time horizons.
    Computed nightly in the Gold layer.
    """
    units_sold_7d:    float = 0.0
    units_sold_30d:   float = 0.0
    units_sold_90d:   float = 0.0
    revenue_30d:      float = 0.0
    # Normalised velocity (vs category average, 0-1)
    velocity_index:   float = 0.0   # 1.0 = category average; >1 = faster
    # Week-over-week and month-over-month growth
    wow_growth:       float = 0.0   # %  e.g. 0.12 = +12%
    mom_growth:       float = 0.0
    trend_direction:  TrendDirection = TrendDirection.STABLE


class PricingAttributes(BaseModel):
    """
    Current and historical pricing + elasticity signals.
    Updated daily from the pricing engine and competitor feed.
    """
    current_price:        float = 0.0
    rrp:                  float = 0.0    # Recommended Retail Price
    avg_selling_price_30d: float = 0.0
    cost_price:           float = 0.0
    gross_margin_pct:     float = 0.0   # (price - cost) / price

    # Elasticity: % change in demand per 1% price change (negative)
    price_elasticity:     float = -1.0  # -1 = unit elastic
    # Competitive positioning  (0 = cheapest, 1 = most expensive)
    competitive_index:    float = 0.5
    is_on_promotion:      bool  = False
    promo_discount_pct:   float = 0.0
    # Historical promo lift: how much sales spike during promos
    promo_lift_factor:    float = 1.0   # 1.5 = 50% uplift during promo


class InventoryAttributes(BaseModel):
    """
    Current stock positions and replenishment signals.
    Updated near-real-time via the inventory streaming pipeline.
    """
    # Current stock (aggregated across warehouses / stores)
    total_stock_units:    int   = 0
    days_of_cover:        float = 0.0  # stock / avg_daily_sales
    # Replenishment signals
    reorder_point:        int   = 0    # trigger replenishment order
    safety_stock:         int   = 0
    lead_time_days:       int   = 7    # supplier delivery lead time
    # Reliability
    fill_rate_pct:        float = 1.0  # % of demand fulfilled without stockout
    stockout_days_30d:    int   = 0    # days out of stock in last 30d
    is_in_stock:          bool  = True


class DemandSignals(BaseModel):
    """
    Demand-side features used by forecasting models.
    """
    # Seasonality: monthly index (Jan=index_month_1, ... Dec=index_month_12)
    seasonal_index: Dict[int, float] = Field(
        default_factory=lambda: {m: 1.0 for m in range(1, 13)}
    )
    # Trend component (stripped of seasonality)
    long_run_trend:   float = 0.0   # units per day, slope
    is_seasonal:      bool  = False
    peak_month:       Optional[int] = None   # 1-12

    # External correlates (correlation coefficients, abs)
    weather_sensitivity:     float = 0.0   # 0-1
    holiday_sensitivity:     float = 0.0
    event_sensitivity:       float = 0.0   # sports, festivals etc.


class QualitySignals(BaseModel):
    """
    Content quality, customer feedback, and operational quality.
    """
    avg_review_score:   float = 0.0    # 0-5
    review_count:       int   = 0
    return_rate_pct:    float = 0.0    # % of units returned
    # Top return reasons (from structured return data)
    top_return_reasons: List[str] = Field(default_factory=list)
    # Content richness
    image_count:        int   = 0
    description_length: int   = 0     # characters
    has_video:          bool  = False
    # Search / discovery
    search_rank_avg:    float = 0.0   # avg rank when searched
    conversion_rate:    float = 0.0   # views → purchases


class ProductAffinityGraph(BaseModel):
    """
    Relational signals — how this SKU connects to others.
    Derived from co-purchase and co-view analysis.
    """
    # List of (product_id, affinity_score) tuples
    frequently_bought_together: List[Tuple[str, float]] = Field(default_factory=list)
    frequently_viewed_together:  List[Tuple[str, float]] = Field(default_factory=list)
    # Substitutes (similar products, different brand/price)
    substitutes: List[Tuple[str, float]] = Field(default_factory=list)
    # Complements (accessories / add-ons)
    complements: List[Tuple[str, float]] = Field(default_factory=list)
    # Variant group (same product, different size/colour/flavour)
    variant_group_id: Optional[str] = None
    variant_type:     Optional[str] = None   # "size" | "colour" | "flavour"

    # Product embedding vector (from two-tower / item2vec model)
    # Stored as list for JSON serialisability; use numpy for similarity search
    embedding: List[float] = Field(default_factory=list)


class SiteAffinityMap(BaseModel):
    """
    How well this product performs per site/store.
    Used in Assortment Planning.
    """
    # site_id → normalised sales index (1.0 = average)
    site_velocity_index: Dict[str, float] = Field(default_factory=dict)
    # site_id → list of customer_segments that buy this here
    site_segment_affinity: Dict[str, List[str]] = Field(default_factory=dict)
    # Stores currently stocking this SKU
    stocked_sites: List[str] = Field(default_factory=list)


# ─────────────────────────────────────────────────────────────────────────────
# Root Product Profile
# ─────────────────────────────────────────────────────────────────────────────

class ProductProfile(BaseModel):
    """
    Unified product profile — stored in Feature Store + document DB.
    Updated via nightly batch (most features) + streaming (price, stock).
    """
    # ── Core identity (from Product Master) ───────────────────────────────
    master: ProductMasterAttributes

    # ── Lifecycle ─────────────────────────────────────────────────────────
    lifecycle_stage:  ProductLifecycleStage = ProductLifecycleStage.NEW
    days_in_catalogue: int = 0
    is_new_arrival:   bool = False     # launched within last 30 days
    is_trending:      bool = False     # velocity rising + social signals

    # ── Performance metrics ───────────────────────────────────────────────
    velocity:   VelocityMetrics   = Field(default_factory=VelocityMetrics)
    pricing:    PricingAttributes = Field(default_factory=PricingAttributes)
    inventory:  InventoryAttributes = Field(default_factory=InventoryAttributes)
    demand:     DemandSignals     = Field(default_factory=DemandSignals)
    quality:    QualitySignals    = Field(default_factory=QualitySignals)

    # ── Relational graph ──────────────────────────────────────────────────
    affinity_graph: ProductAffinityGraph = Field(default_factory=ProductAffinityGraph)
    site_affinity:  SiteAffinityMap      = Field(default_factory=SiteAffinityMap)

    # ── Derived feature flags ─────────────────────────────────────────────
    is_high_returner:    bool = False   # return_rate > threshold
    is_stockout_risk:    bool = False   # days_of_cover < lead_time
    is_price_sensitive:  bool = False   # |price_elasticity| > 1.5
    is_margin_diluter:   bool = False   # gross_margin_pct < category avg

    # ── Metadata ──────────────────────────────────────────────────────────
    profile_version: int      = 1
    created_at:      datetime = Field(default_factory=datetime.now)
    updated_at:      datetime = Field(default_factory=datetime.now)

    # ── Convenience helpers ───────────────────────────────────────────────
    def seasonal_index_for_month(self, month: int) -> float:
        return self.demand.seasonal_index.get(month, 1.0)

    def is_replenishable(self) -> bool:
        """True if this is a consumable with predictable purchase cycle."""
        return self.master.replenishment_type in (
            ReplenishmentType.CONSUMABLE,
            ReplenishmentType.PERISHABLE,
            ReplenishmentType.SUBSCRIPTION,
        )

    def expected_reorder_days(self) -> Optional[float]:
        """
        Estimated average days between reorders at population level.
        Used to initialise purchase cycle estimates for new users.
        """
        if not self.is_replenishable():
            return None
        daily = self.velocity.units_sold_30d / 30 if self.velocity.units_sold_30d else 0
        if daily == 0:
            return None
        # Population-level: avg pack consumed per household per day
        return self.master.pack_size / daily if daily > 0 else None

    def top_complements(self, n: int = 5) -> List[str]:
        return [pid for pid, _ in sorted(
            self.affinity_graph.complements,
            key=lambda x: x[1], reverse=True
        )[:n]]

    def top_substitutes(self, n: int = 5) -> List[str]:
        return [pid for pid, _ in sorted(
            self.affinity_graph.substitutes,
            key=lambda x: x[1], reverse=True
        )[:n]]

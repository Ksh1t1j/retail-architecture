"""
Category Taxonomy
==================
Domain-specific configuration for each retail category vertical.

Used by:
  ABCClassifier  → per-category segmentation thresholds
  ModelSelector  → per-category model routing rules
  FeatureFactory → per-category feature additions
  EvaluationFramework → per-category metrics and targets

Categories covered:
  electronics, grocery, fresh_produce, dairy, kitchen_durable,
  kitchen_consumable, utilities
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional


# ─────────────────────────────────────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────────────────────────────────────

class ShelfLifeClass(str, Enum):
    PERISHABLE_ULTRA  = "perishable_ultra"   # fresh produce: 2-7 days
    PERISHABLE_SHORT  = "perishable_short"   # dairy: 7-30 days
    SEMI_DURABLE      = "semi_durable"       # grocery, utilities: months
    DURABLE           = "durable"            # electronics, kitchen durable: years


class DemandPattern(str, Enum):
    SMOOTH            = "smooth"             # steady, predictable
    PROMO_DRIVEN      = "promo_driven"       # large lifts on promotion
    LUMPY             = "lumpy"              # sporadic, high variability
    EVENT_DRIVEN      = "event_driven"       # spikes on events/seasons
    WEATHER_DRIVEN    = "weather_driven"     # correlated with weather
    PERISHABLE        = "perishable"         # constrained by shelf life


class OptimizationObjective(str, Enum):
    MINIMIZE_WAPE          = "minimize_wape"          # standard symmetric
    SERVICE_LEVEL          = "service_level"          # hit fill-rate target
    MINIMIZE_COST          = "minimize_cost"          # waste + stockout cost
    BIAS_NEGATIVE          = "bias_negative"          # prefer under-forecast (obsolescence)
    BIAS_POSITIVE          = "bias_positive"          # prefer over-forecast (stockout critical)


# ─────────────────────────────────────────────────────────────────────────────
# ABCConfig (duplicated here to avoid circular import from abc_classifier)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ABCConfig:
    a_revenue_pct:     float = 0.70
    b_revenue_pct:     float = 0.90
    new_item_days:     int   = 30
    dead_item_days:    int   = 90
    cv2_threshold:     float = 0.49
    adi_threshold:     float = 1.33
    min_history_weeks: int   = 8
    reference_weeks:   int   = 52


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation target per category
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EvaluationTarget:
    primary_metric:     str
    primary_target:     float             # e.g. 0.15 = 15% WAPE
    bias_tolerance:     float = 0.03      # ±3% acceptable bias
    service_level_min:  Optional[float]   = None   # for dairy/fresh
    waste_rate_max:     Optional[float]   = None   # for perishables
    note:               str               = ""


# ─────────────────────────────────────────────────────────────────────────────
# Channel config
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ChannelConfig:
    separate_models:    bool = False      # True = train online + offline separately
    channel_as_feature: bool = True       # False only if separate_models=True
    online_peak_day:    str  = "Friday"   # day online demand peaks
    offline_peak_day:   str  = "Saturday" # day in-store demand peaks


# ─────────────────────────────────────────────────────────────────────────────
# Category profile
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CategoryProfile:
    name:                   str
    display_name:           str
    shelf_life_class:       ShelfLifeClass
    demand_patterns:        List[DemandPattern]
    abc_config:             ABCConfig
    optimization_objective: OptimizationObjective
    preferred_models:       Dict[str, str]        # segment → model_id
    extra_features:         List[str]             # additional feature names
    evaluation:             EvaluationTarget
    channel:                ChannelConfig
    replenishment_cycle_days: int                 # typical order-to-shelf cycle
    notes:                  str = ""


# ─────────────────────────────────────────────────────────────────────────────
# Category definitions
# ─────────────────────────────────────────────────────────────────────────────

CATEGORY_PROFILES: Dict[str, CategoryProfile] = {

    # ── Electronics ───────────────────────────────────────────────────────────
    "electronics": CategoryProfile(
        name="electronics",
        display_name="Electronics & Appliances",
        shelf_life_class=ShelfLifeClass.DURABLE,
        demand_patterns=[DemandPattern.LUMPY, DemandPattern.EVENT_DRIVEN],
        abc_config=ABCConfig(
            a_revenue_pct     = 0.60,   # fewer A items in lumpy demand
            dead_item_days    = 120,    # electronics sit longer before truly dead
            min_history_weeks = 12,     # need more history for lumpy series
        ),
        optimization_objective=OptimizationObjective.BIAS_NEGATIVE,
        preferred_models={
            "A_high_value_lumpy": "zinb",        # >$50k revenue, lumpy → ZINB
            "A_lumpy":            "two_part",
            "A_erratic":          "nhits",
            "A_standard":         "lgbm_global",
            "B":                  "tsb",          # B items often erratic
            "C":                  "tsb",
            "D":                  "moving_average",
            "NEW":                "analogue_coldstart",
            "declining":          "tsb",          # end-of-life / clearance
        },
        extra_features=[
            "product_generation",           # gen_1 / gen_2 (lifecycle position)
            "days_since_model_launch",      # product age in catalogue
            "successor_announced_flag",     # newer model announced → demand declines
            "tech_event_proximity",         # days to CES / Apple Event / Prime Day
            "review_velocity_7d",           # rate of new reviews (social buzz proxy)
            "avg_star_rating",              # negative reviews → demand suppression
            "price_drop_flag",              # sudden price cut → demand spike
            "competitor_oos_flag",          # competitor OOS → demand shifts here
            "open_box_return_rate",         # high returns signal dissatisfied demand
        ],
        evaluation=EvaluationTarget(
            primary_metric="wape_by_lifecycle_phase",
            primary_target=0.35,    # 35% WAPE acceptable (lumpy is hard)
            bias_tolerance=0.05,
            note="Report separately for launch / peak / decline phases",
        ),
        channel=ChannelConfig(
            separate_models=True,   # online electronics ≠ offline electronics
            channel_as_feature=False,
            online_peak_day="Friday",
            offline_peak_day="Saturday",
        ),
        replenishment_cycle_days=21,
        notes="Lifecycle decay critical: successor launch causes ~40% demand shift",
    ),

    # ── Grocery (Dry / Ambient) ────────────────────────────────────────────────
    "grocery": CategoryProfile(
        name="grocery",
        display_name="Grocery (Dry & Ambient)",
        shelf_life_class=ShelfLifeClass.SEMI_DURABLE,
        demand_patterns=[DemandPattern.SMOOTH, DemandPattern.PROMO_DRIVEN],
        abc_config=ABCConfig(
            a_revenue_pct     = 0.70,
            dead_item_days    = 90,
            min_history_weeks = 8,
        ),
        optimization_objective=OptimizationObjective.MINIMIZE_WAPE,
        preferred_models={
            "A": "lgbm_global",
            "B": "lgbm_global_weekly",
            "C": "sba",
            "D": "moving_average",
            "NEW": "analogue_coldstart",
            "on_promo": "lgbm_global_with_promo_uplift",
        },
        extra_features=[
            "is_circular_ad",               # featured in weekly printed/digital circular
            "is_endcap_display",            # in-store endcap placement
            "promo_type",                   # BOGO / pct_off / multi_buy / clearance
            "weeks_in_current_promo",       # promo fatigue signal
            "competitor_promo_flag",        # competitor running same-category promo
            "price_gap_to_private_label",   # national brand vs store brand differential
            "days_to_payday",               # distance to 1st/15th (grocery spikes)
            "basket_attachment_rate_7d",    # co-purchase frequency (basket anchor signal)
            "display_facing_count",         # shelf facings (more facings = higher velocity)
        ],
        evaluation=EvaluationTarget(
            primary_metric="wape",
            primary_target=0.15,    # 15% WAPE for A items
            bias_tolerance=0.03,
            note="Report promo weeks separately — promo WAPE target 25%",
        ),
        channel=ChannelConfig(
            separate_models=False,
            channel_as_feature=True,
        ),
        replenishment_cycle_days=3,
        notes="Promo uplift model runs as a multiplicative layer on baseline forecast",
    ),

    # ── Fresh Produce (Green Grocery) ─────────────────────────────────────────
    "fresh_produce": CategoryProfile(
        name="fresh_produce",
        display_name="Fresh Produce (Green Grocery)",
        shelf_life_class=ShelfLifeClass.PERISHABLE_ULTRA,
        demand_patterns=[DemandPattern.WEATHER_DRIVEN, DemandPattern.PERISHABLE],
        abc_config=ABCConfig(
            dead_item_days    = 14,    # 14 days no sale → OOS or seasonal, not dead
            min_history_weeks = 4,     # seasonal crops: accept shorter history
            adi_threshold     = 1.10,  # lower threshold — fresh items must sell daily
            reference_weeks   = 26,    # seasonal: look back only 6 months
        ),
        optimization_objective=OptimizationObjective.MINIMIZE_COST,
        preferred_models={
            "A":      "lgbm_global_asymmetric",  # asymmetric loss: cost(waste) vs cost(OOS)
            "B":      "lgbm_global_asymmetric",
            "C":      "foundation_zero_shot",    # sparse series: let TimesFM handle it
            "D":      "moving_average",          # truly off-season
            "NEW":    "analogue_coldstart",      # new crop variety: use similar crop as analogue
            "weather_event": "lgbm_global_asymmetric",  # re-score on weather alert
        },
        extra_features=[
            "shelf_life_days",              # remaining shelf life of current stock
            "weather_temp_max_3d_avg",      # temperature → spoilage acceleration
            "weather_precipitation",         # rain → fewer in-store shoppers
            "crop_supply_index",            # harvest availability (upstream)
            "days_to_cooking_occasion",     # pre-Thanksgiving, pre-Christmas
            "category_waste_rate_7d",       # recent spoilage rate (feedback signal)
            "substitute_availability",      # if OOS, demand shifts to substitute
            "organic_flag",                 # organic vs conventional (different elasticity)
            "country_of_origin",            # supply chain disruption proxy
            "growing_region",               # regional supply shock indicator
        ],
        evaluation=EvaluationTarget(
            primary_metric="cost_weighted",  # α × waste_units + β × stockout_units
            primary_target=0.05,             # < 5% waste rate target
            waste_rate_max=0.05,
            service_level_min=0.95,
            note="Asymmetric: stockout cost > waste cost. Slight over-forecast intentional.",
        ),
        channel=ChannelConfig(
            separate_models=True,   # dark-store delivery vs physical store very different
            channel_as_feature=False,
            online_peak_day="Sunday",   # meal-prep Sunday ordering
            offline_peak_day="Saturday",
        ),
        replenishment_cycle_days=1,
        notes=(
            "Order qty capped at: min(forecast × safety_buffer, "
            "shelf_life_days × daily_forecast, available_supply × fill_rate)"
        ),
    ),

    # ── Dairy ─────────────────────────────────────────────────────────────────
    "dairy": CategoryProfile(
        name="dairy",
        display_name="Dairy & Chilled",
        shelf_life_class=ShelfLifeClass.PERISHABLE_SHORT,
        demand_patterns=[DemandPattern.SMOOTH, DemandPattern.PERISHABLE],
        abc_config=ABCConfig(
            dead_item_days    = 21,    # dairy cycles fast — 3 weeks no sale = issue
            min_history_weeks = 4,
            reference_weeks   = 26,
        ),
        optimization_objective=OptimizationObjective.SERVICE_LEVEL,
        preferred_models={
            "A":          "lgbm_global",         # staples: milk, curd, butter
            "B":          "lgbm_global_weekly",
            "C":          "sba",                 # seasonal/promo dairy flavours
            "D":          "moving_average",
            "NEW":        "analogue_coldstart",
            "near_expiry":"markdown_demand_model", # trigger markdown + forecast lift
        },
        extra_features=[
            "days_to_expiry_batch",         # days until current batch expires
            "cold_chain_breach_flag",       # temperature exceedance (demand/safety signal)
            "is_private_label_dairy",       # store brand vs national brand
            "morning_delivery_window",      # dairy restocked AM — intra-day patterns
            "weekend_flag",                 # dairy peaks Sat-Sun (family consumption)
            "school_term_flag",             # school milk → term-time demand pattern
            "markdown_active_flag",         # near-expiry markdown → demand lift
            "markdown_discount_pct",        # size of discount drives lift magnitude
        ],
        evaluation=EvaluationTarget(
            primary_metric="service_level",
            primary_target=0.98,     # 98% fill rate minimum for A items
            bias_tolerance=0.05,     # slightly positive bias acceptable (prefer over-stock)
            waste_rate_max=0.04,
            service_level_min=0.98,
            note="Dairy is basket anchor — OOS causes basket abandonment",
        ),
        channel=ChannelConfig(
            separate_models=False,
            channel_as_feature=True,
        ),
        replenishment_cycle_days=2,
        notes="Markdown trigger when days_to_expiry ≤ 3: 10%→25%→50% discount cascade",
    ),

    # ── Kitchen (Durable) ─────────────────────────────────────────────────────
    "kitchen_durable": CategoryProfile(
        name="kitchen_durable",
        display_name="Kitchen (Durable — Cookware, Appliances)",
        shelf_life_class=ShelfLifeClass.DURABLE,
        demand_patterns=[DemandPattern.LUMPY, DemandPattern.EVENT_DRIVEN],
        abc_config=ABCConfig(
            a_revenue_pct     = 0.65,
            dead_item_days    = 120,
            min_history_weeks = 12,
        ),
        optimization_objective=OptimizationObjective.BIAS_NEGATIVE,
        preferred_models={
            "A_high_value": "zinb",
            "A":            "two_part",
            "B":            "tsb",
            "C":            "tsb",
            "D":            "moving_average",
            "NEW":          "analogue_coldstart",
        },
        extra_features=[
            "product_sub_type",             # cookware / appliance / cutlery / storage
            "gifting_season_proximity",     # days to Christmas/Diwali/Mother's Day
            "registry_demand_flag",         # wedding/baby registry demand
            "bundle_flag",                  # part of a set (cookware bundle)
            "gas_cylinder_shortage_flag",   # gas shortage → induction cooktop spike
            "avg_star_rating",              # review quality signal
        ],
        evaluation=EvaluationTarget(
            primary_metric="wape",
            primary_target=0.40,     # lumpy: 40% acceptable
            bias_tolerance=0.05,
            note="Exclude gifting season weeks from baseline WAPE — report separately",
        ),
        channel=ChannelConfig(
            separate_models=False,
            channel_as_feature=True,
        ),
        replenishment_cycle_days=14,
        notes="Gas shortage is a key event signal — drives induction cookware spikes",
    ),

    # ── Kitchen (Consumable) ──────────────────────────────────────────────────
    "kitchen_consumable": CategoryProfile(
        name="kitchen_consumable",
        display_name="Kitchen (Consumable — Cleaning, Foils, Bags)",
        shelf_life_class=ShelfLifeClass.SEMI_DURABLE,
        demand_patterns=[DemandPattern.SMOOTH, DemandPattern.PROMO_DRIVEN],
        abc_config=ABCConfig(
            a_revenue_pct     = 0.70,
            dead_item_days    = 90,
            min_history_weeks = 8,
        ),
        optimization_objective=OptimizationObjective.MINIMIZE_WAPE,
        preferred_models={
            "A":  "lgbm_global",
            "B":  "lgbm_global_weekly",
            "C":  "sba",
            "D":  "moving_average",
            "NEW":"analogue_coldstart",
        },
        extra_features=[
            "is_circular_ad",
            "promo_type",
            "weeks_in_current_promo",
            "bundle_flag",                   # multi-pack / value bundle
            "display_facing_count",
        ],
        evaluation=EvaluationTarget(
            primary_metric="wape",
            primary_target=0.20,
            bias_tolerance=0.03,
        ),
        channel=ChannelConfig(separate_models=False, channel_as_feature=True),
        replenishment_cycle_days=5,
    ),

    # ── Utilities ─────────────────────────────────────────────────────────────
    "utilities": CategoryProfile(
        name="utilities",
        display_name="Utilities (HH Cleaning, Paper Goods)",
        shelf_life_class=ShelfLifeClass.SEMI_DURABLE,
        demand_patterns=[DemandPattern.SMOOTH],
        abc_config=ABCConfig(
            a_revenue_pct     = 0.75,   # more series qualify as stable A
            dead_item_days    = 180,    # slow movers, not truly dead
            min_history_weeks = 8,
            reference_weeks   = 52,
        ),
        optimization_objective=OptimizationObjective.MINIMIZE_WAPE,
        preferred_models={
            "A":  "lgbm_global_weekly",    # weekly granularity sufficient
            "B":  "lgbm_global_weekly",
            "C":  "moving_average",        # stable enough for heuristic
            "D":  "moving_average",
            "NEW":"analogue_coldstart",
        },
        extra_features=[
            "pack_size_units",              # bulk pack → infrequent but large orders
            "pantry_depletion_score",       # days since last bulk purchase (Costco)
            "is_circular_ad",
            "promo_type",
            "private_label_flag",           # own-brand vs national brand
        ],
        evaluation=EvaluationTarget(
            primary_metric="wape",
            primary_target=0.15,
            bias_tolerance=0.02,
            note="Weekly WAPE — daily not meaningful for slow utilities",
        ),
        channel=ChannelConfig(separate_models=False, channel_as_feature=True),
        replenishment_cycle_days=7,
        notes="Costco pantry-loading creates spike-lull pattern; pantry_depletion_score key",
    ),
}


# ─────────────────────────────────────────────────────────────────────────────
# Lookup helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_profile(category: str) -> CategoryProfile:
    """
    Return the CategoryProfile for a given category name.
    Falls back to grocery profile if category is unknown.
    """
    return CATEGORY_PROFILES.get(category.lower(), CATEGORY_PROFILES["grocery"])


def get_abc_config(category: str) -> ABCConfig:
    """Return the ABC segmentation config for a given category."""
    return get_profile(category).abc_config


def get_preferred_model(category: str, segment: str) -> str:
    """Return the preferred model id for a (category, segment) pair."""
    profile = get_profile(category)
    return profile.preferred_models.get(segment, "lgbm_global")


def is_perishable(category: str) -> bool:
    profile = get_profile(category)
    return profile.shelf_life_class in (
        ShelfLifeClass.PERISHABLE_ULTRA,
        ShelfLifeClass.PERISHABLE_SHORT,
    )


def requires_separate_channel_models(category: str) -> bool:
    return get_profile(category).channel.separate_models


def get_extra_features(category: str) -> List[str]:
    return get_profile(category).extra_features


def get_evaluation_target(category: str) -> EvaluationTarget:
    return get_profile(category).evaluation


def list_categories() -> List[str]:
    return list(CATEGORY_PROFILES.keys())


# ─────────────────────────────────────────────────────────────────────────────
# Kitchen sub-category router
# ─────────────────────────────────────────────────────────────────────────────

DURABLE_KITCHEN_PRICE_THRESHOLD = 500   # USD / INR threshold for durable routing

def resolve_kitchen_subcategory(unit_price: float) -> str:
    """
    Kitchen items are split into durable (high-ticket, lumpy demand) and
    consumable (low-ticket, smooth demand) based on unit price.
    """
    if unit_price >= DURABLE_KITCHEN_PRICE_THRESHOLD:
        return "kitchen_durable"
    return "kitchen_consumable"


# ─────────────────────────────────────────────────────────────────────────────
# Category-aware model selection rules
# (to be prepended to ModelSelector.DEFAULT_RULES at higher priority)
# ─────────────────────────────────────────────────────────────────────────────

def build_category_rules() -> list:
    """
    Returns a list of ModelSelectionRule objects (compatible with model_selector.py)
    that encode category-specific routing at higher priority than generic rules.

    Import and prepend to DEFAULT_RULES in ModelSelector:

        from segmentation.category_taxonomy import build_category_rules
        from models.model_selector import ModelSelectionRule, DEFAULT_RULES

        RULES = build_category_rules() + DEFAULT_RULES
        selector = ModelSelector(rules=RULES)
    """
    # Import here to avoid circular imports at module load
    from demand_forecasting.models.model_selector import ModelSelectionRule

    return [
        ModelSelectionRule(
            name="fresh_produce_any",
            priority=5,
            conditions={"category_l1": "fresh_produce"},
            model="lgbm_global",
            reason="Fresh produce — perishable-aware LightGBM (asymmetric loss)",
        ),
        ModelSelectionRule(
            name="dairy_staple_a",
            priority=6,
            conditions={"category_l1": "dairy", "segment": "A"},
            model="lgbm_global",
            reason="Dairy A-item — service-level constrained (fill rate ≥ 98%)",
        ),
        ModelSelectionRule(
            name="electronics_lumpy_highval",
            priority=7,
            conditions={
                "category_l1":         "electronics",
                "total_revenue":       lambda r: r > 50_000,
                "intermittency_class": lambda c: c in ("lumpy", "intermittent"),
            },
            model="zinb",
            reason="Electronics high-value lumpy — ZINB for safety-stock accuracy",
        ),
        ModelSelectionRule(
            name="electronics_eol",
            priority=8,
            conditions={
                "category_l1":    "electronics",
                "lifecycle_stage": lambda s: s in ("declining", "clearance"),
            },
            model="tsb",
            reason="Electronics end-of-life — TSB handles obsolescence correctly",
        ),
        ModelSelectionRule(
            name="kitchen_durable",
            priority=9,
            conditions={
                "category_l1": "kitchen",
                "unit_price":  lambda p: p >= DURABLE_KITCHEN_PRICE_THRESHOLD,
            },
            model="two_part",
            reason="Durable kitchen item — lumpy demand, two-part model",
        ),
        ModelSelectionRule(
            name="utilities_c_heuristic",
            priority=11,
            conditions={"category_l1": "utilities", "segment": "C"},
            model="moving_average",
            reason="Utilities C-item — stable enough for moving average heuristic",
        ),
    ]

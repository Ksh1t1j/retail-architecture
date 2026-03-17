"""
Category Impact Propagation Graph
===================================
Models how an external event ripples through the product category graph.

KEY CONCEPT: An event doesn't just affect ONE category.
Gas scarcity doesn't just boost "Induction Cooktops" — it triggers a
cascade through directly affected, downstream, complementary, and substitute
categories, each with different magnitudes and time lags.

GRAPH STRUCTURE
───────────────
Nodes: Product categories (L1 → L2 → L3)
Edges: Directed propagation relationships with:
  • propagation_type: DOWNSTREAM / COMPLEMENT / SUBSTITUTE / INVERSE
  • multiplier_decay:  how much the demand multiplier attenuates per hop
  • lag_days:          delay before downstream effect kicks in

EXAMPLES
─────────
Gas Scarcity event:
  Induction Cooktop (DIRECT, 2.5×)
    → Induction-compatible Cookware (DOWNSTREAM, 1.8×, lag=2d)
      → Induction Woks & Kadais (DOWNSTREAM, 1.6×, lag=3d)
    → Microwave Ovens (SUBSTITUTE path, 1.6×)
      → Microwave-safe Containers (DOWNSTREAM, 1.4×, lag=2d)
    → Electric Kettles (COMPLEMENT, 1.3×)
  LPG Cylinders (INVERSE, 0.5×)   ← demand suppressed

Diwali event:
  Diyas & Lights (DIRECT, 4.0×)
  Gift Hampers (DIRECT, 5.0×)
  Electronics (DIRECT, 2.0×)       ← gifting season
    → Phone Cases (COMPLEMENT, 1.5×, lag=3d)   ← new phone owners buy accessories
  Cleaning Products (COMPLEMENT, 2.0×, lag=-7d)  ← pre-Diwali cleaning (PRECEDES)
  Sweets & Dry Fruits (DIRECT, 3.0×)

ARCHITECTURE NOTE
──────────────────
The graph is stored in a graph database (Neo4j / Amazon Neptune) in production.
For smaller deployments: a serialised adjacency dict works fine.
The graph is:
  • Static base: defined here (category relationships don't change)
  • Dynamic overlays: event-specific multipliers applied at runtime

The EventImpactResolver class traverses this graph given an event,
and returns a full CategoryImpact list — which is then attached to the ExternalEvent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from .event_schema import (
    CategoryImpact,
    DemandImpact,
    ExternalEvent,
    EventType,
    PropagationType,
    PricingImpact,
)


# ─────────────────────────────────────────────────────────────────────────────
# Graph edge definition
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PropagationEdge:
    """
    A directed edge in the category impact graph.
    source_category → target_category
    """
    source:         str           # category name (L2 preferred)
    target:         str
    prop_type:      PropagationType
    multiplier_decay: float = 0.7  # target multiplier = source multiplier × decay
    lag_days:       int   = 0     # days after source impact before target kicks in
    condition:      str   = ""    # optional: "if source.is_out_of_stock"
    attribute_filter: Optional[Dict[str, str]] = None
    # e.g. {"compatible_with": "induction"} → only induction-compatible cookware


# ─────────────────────────────────────────────────────────────────────────────
# The Category Propagation Graph
# ─────────────────────────────────────────────────────────────────────────────

# Adjacency list: category → list of outgoing edges
# In production: stored in Neo4j, loaded at pipeline start
CATEGORY_GRAPH: Dict[str, List[PropagationEdge]] = {

    # ── COOKING APPLIANCES ────────────────────────────────────────────────────
    "Induction Cooktops": [
        PropagationEdge(
            "Induction Cooktops", "Induction-Compatible Cookware",
            PropagationType.DOWNSTREAM, multiplier_decay=0.75, lag_days=2,
            attribute_filter={"base_type": "flat", "material": "magnetic"},
        ),
        PropagationEdge(
            "Induction Cooktops", "Electric Kettles",
            PropagationType.COMPLEMENT, multiplier_decay=0.45, lag_days=1,
        ),
        PropagationEdge(
            "Induction Cooktops", "Cookbooks & Recipe Books",
            PropagationType.COMPLEMENT, multiplier_decay=0.30, lag_days=5,
        ),
        PropagationEdge(
            "Induction Cooktops", "Kitchen Storage & Shelves",
            PropagationType.COMPLEMENT, multiplier_decay=0.25, lag_days=7,
        ),
    ],
    "Microwave Ovens": [
        PropagationEdge(
            "Microwave Ovens", "Microwave-Safe Containers",
            PropagationType.DOWNSTREAM, multiplier_decay=0.65, lag_days=2,
        ),
        PropagationEdge(
            "Microwave Ovens", "Microwave Cookware",
            PropagationType.DOWNSTREAM, multiplier_decay=0.55, lag_days=3,
        ),
        PropagationEdge(
            "Microwave Ovens", "Microwave Recipe Books",
            PropagationType.COMPLEMENT, multiplier_decay=0.30, lag_days=5,
        ),
    ],
    "LPG Gas Stoves": [
        PropagationEdge(
            "LPG Gas Stoves", "Traditional Cookware",
            PropagationType.INVERSE, multiplier_decay=0.60, lag_days=0,
            condition="event.type == SUPPLY_SHOCK and event.affects LPG",
        ),
    ],
    "Air Fryers": [
        PropagationEdge(
            "Air Fryers", "Air Fryer Accessories",
            PropagationType.DOWNSTREAM, multiplier_decay=0.60, lag_days=2,
        ),
        PropagationEdge(
            "Air Fryers", "Oil Sprayers",
            PropagationType.COMPLEMENT, multiplier_decay=0.40, lag_days=3,
        ),
    ],

    # ── CLIMATE / COOLING ─────────────────────────────────────────────────────
    "Air Conditioners": [
        PropagationEdge(
            "Air Conditioners", "AC Filters & Accessories",
            PropagationType.DOWNSTREAM, multiplier_decay=0.50, lag_days=3,
        ),
        PropagationEdge(
            "Air Conditioners", "Stabilizers",
            PropagationType.COMPLEMENT, multiplier_decay=0.55, lag_days=1,
        ),
        PropagationEdge(
            "Air Conditioners", "Air Coolers",
            PropagationType.SUBSTITUTE, multiplier_decay=0.80, lag_days=0,
        ),
        PropagationEdge(
            "Air Conditioners", "Ceiling Fans",
            PropagationType.SUBSTITUTE, multiplier_decay=0.50, lag_days=0,
        ),
    ],
    "Air Coolers": [
        PropagationEdge(
            "Air Coolers", "Cooler Pads",
            PropagationType.DOWNSTREAM, multiplier_decay=0.70, lag_days=1,
        ),
        PropagationEdge(
            "Air Coolers", "Cooler Water Pumps",
            PropagationType.DOWNSTREAM, multiplier_decay=0.45, lag_days=2,
        ),
    ],

    # ── ELECTRONICS ───────────────────────────────────────────────────────────
    "Televisions": [
        PropagationEdge(
            "Televisions", "TV Stands & Mounts",
            PropagationType.DOWNSTREAM, multiplier_decay=0.50, lag_days=1,
        ),
        PropagationEdge(
            "Televisions", "HDMI Cables",
            PropagationType.DOWNSTREAM, multiplier_decay=0.45, lag_days=1,
        ),
        PropagationEdge(
            "Televisions", "Soundbars",
            PropagationType.COMPLEMENT, multiplier_decay=0.35, lag_days=3,
        ),
        PropagationEdge(
            "Televisions", "OTT Subscriptions",
            PropagationType.COMPLEMENT, multiplier_decay=0.30, lag_days=7,
        ),
    ],
    "Mobile Phones": [
        PropagationEdge(
            "Mobile Phones", "Phone Cases & Covers",
            PropagationType.DOWNSTREAM, multiplier_decay=0.80, lag_days=0,
        ),
        PropagationEdge(
            "Mobile Phones", "Screen Protectors",
            PropagationType.DOWNSTREAM, multiplier_decay=0.70, lag_days=0,
        ),
        PropagationEdge(
            "Mobile Phones", "Chargers & Cables",
            PropagationType.DOWNSTREAM, multiplier_decay=0.55, lag_days=1,
        ),
        PropagationEdge(
            "Mobile Phones", "Earphones & Headphones",
            PropagationType.COMPLEMENT, multiplier_decay=0.40, lag_days=2,
        ),
        PropagationEdge(
            "Mobile Phones", "Power Banks",
            PropagationType.COMPLEMENT, multiplier_decay=0.35, lag_days=3,
        ),
    ],
    "Printers": [
        PropagationEdge(
            "Printers", "Ink Cartridges",
            PropagationType.DOWNSTREAM, multiplier_decay=0.85, lag_days=90,
            # lag = product lifecycle — ink needed ~3 months after printer purchase
        ),
        PropagationEdge(
            "Printers", "Printer Paper",
            PropagationType.DOWNSTREAM, multiplier_decay=0.80, lag_days=1,
        ),
        PropagationEdge(
            "Printers", "USB Cables",
            PropagationType.COMPLEMENT, multiplier_decay=0.40, lag_days=0,
        ),
    ],

    # ── HOME LIGHTING ─────────────────────────────────────────────────────────
    "Diyas & Candles": [
        PropagationEdge(
            "Diyas & Candles", "Rangoli Colors",
            PropagationType.COMPLEMENT, multiplier_decay=0.70, lag_days=0,
        ),
        PropagationEdge(
            "Diyas & Candles", "Decorative Trays",
            PropagationType.COMPLEMENT, multiplier_decay=0.40, lag_days=0,
        ),
    ],
    "String Lights": [
        PropagationEdge(
            "String Lights", "Extension Cords",
            PropagationType.COMPLEMENT, multiplier_decay=0.55, lag_days=0,
        ),
        PropagationEdge(
            "String Lights", "Wall Hooks & Clips",
            PropagationType.COMPLEMENT, multiplier_decay=0.40, lag_days=1,
        ),
    ],

    # ── HEALTH / PANDEMIC ─────────────────────────────────────────────────────
    "Face Masks": [
        PropagationEdge(
            "Face Masks", "Hand Sanitizers",
            PropagationType.COMPLEMENT, multiplier_decay=0.80, lag_days=0,
        ),
        PropagationEdge(
            "Face Masks", "Pulse Oximeters",
            PropagationType.COMPLEMENT, multiplier_decay=0.60, lag_days=1,
        ),
        PropagationEdge(
            "Face Masks", "Immunity Supplements",
            PropagationType.COMPLEMENT, multiplier_decay=0.50, lag_days=2,
        ),
        PropagationEdge(
            "Face Masks", "Air Purifiers",
            PropagationType.COMPLEMENT, multiplier_decay=0.45, lag_days=3,
        ),
    ],

    # ── SPORTS ────────────────────────────────────────────────────────────────
    "Cricket Team Merchandise": [
        PropagationEdge(
            "Cricket Team Merchandise", "Cricket Equipment",
            PropagationType.COMPLEMENT, multiplier_decay=0.55, lag_days=0,
        ),
        PropagationEdge(
            "Cricket Team Merchandise", "Snacks & Beverages",
            PropagationType.COMPLEMENT, multiplier_decay=0.60, lag_days=0,
        ),
    ],
}


# ─────────────────────────────────────────────────────────────────────────────
# Pre-defined event templates (known scenario blueprints)
# ─────────────────────────────────────────────────────────────────────────────

# These are the "seed" direct impacts for known event types.
# The propagation graph extends these automatically.

EVENT_TEMPLATES: Dict[str, Dict] = {

    "GAS_SCARCITY": {
        "event_type":  EventType.SUPPLY_SHOCK,
        "duration":    "medium",
        "direct_impacts": [
            {"category": "Induction Cooktops",   "multiplier": 2.8, "pricing": PricingImpact.SHOULD_HOLD},
            {"category": "Microwave Ovens",       "multiplier": 2.2, "pricing": PricingImpact.SHOULD_HOLD},
            {"category": "Electric Stoves",       "multiplier": 2.0, "pricing": PricingImpact.SHOULD_HOLD},
            {"category": "LPG Cylinders",         "multiplier": 0.3, "pricing": PricingImpact.MUST_HOLD},
        ],
        # Note: SHOULD_HOLD (not CAN_RAISE) — price gouging during utility scarcity
        # is brand-damaging and potentially regulatory non-compliant
    },

    "HEAT_WAVE": {
        "event_type":  EventType.WEATHER,
        "duration":    "short",
        "direct_impacts": [
            {"category": "Air Conditioners",      "multiplier": 3.0, "pricing": PricingImpact.CAN_RAISE,   "max_raise_pct": 8.0},
            {"category": "Air Coolers",           "multiplier": 2.8, "pricing": PricingImpact.CAN_RAISE,   "max_raise_pct": 10.0},
            {"category": "Summer Clothing",       "multiplier": 1.8, "pricing": PricingImpact.SHOULD_HOLD},
            {"category": "Cold Beverages",        "multiplier": 1.6, "pricing": PricingImpact.SHOULD_HOLD},
            {"category": "Sunscreen & SPF",       "multiplier": 2.0, "pricing": PricingImpact.CAN_RAISE,   "max_raise_pct": 5.0},
        ],
    },

    "HEAVY_RAINFALL": {
        "event_type":  EventType.WEATHER,
        "duration":    "short",
        "direct_impacts": [
            {"category": "Umbrellas",             "multiplier": 4.0, "pricing": PricingImpact.SHOULD_HOLD},
            {"category": "Raincoats",             "multiplier": 3.0, "pricing": PricingImpact.SHOULD_HOLD},
            {"category": "Rain Boots",            "multiplier": 2.5, "pricing": PricingImpact.SHOULD_HOLD},
            {"category": "Waterproofing Sprays",  "multiplier": 2.0, "pricing": PricingImpact.SHOULD_HOLD},
            {"category": "Indoor Games & Puzzles","multiplier": 1.5, "pricing": PricingImpact.SHOULD_HOLD},
        ],
    },

    "DIWALI": {
        "event_type":  EventType.FESTIVAL,
        "duration":    "short",
        "is_planned":  True,
        "direct_impacts": [
            {"category": "Home Lighting",         "multiplier": 4.5, "pricing": PricingImpact.SHOULD_HOLD},
            {"category": "Gift Hampers",          "multiplier": 5.0, "pricing": PricingImpact.CAN_RAISE,   "max_raise_pct": 12.0},
            {"category": "Electronics",           "multiplier": 2.1, "pricing": PricingImpact.SHOULD_LOWER}, # festival sale
            {"category": "Sweets & Dry Fruits",   "multiplier": 3.2, "pricing": PricingImpact.SHOULD_HOLD},
            {"category": "Clothing",              "multiplier": 2.8, "pricing": PricingImpact.SHOULD_LOWER},
            {"category": "Cleaning Products",     "multiplier": 2.0, "pricing": PricingImpact.SHOULD_HOLD},
        ],
    },

    "PANDEMIC_HEALTH_ALERT": {
        "event_type":  EventType.HEALTH_ALERT,
        "duration":    "structural",
        "direct_impacts": [
            {"category": "Face Masks",            "multiplier": 8.0, "pricing": PricingImpact.MUST_HOLD},  # regulatory
            {"category": "Hand Sanitizers",       "multiplier": 6.0, "pricing": PricingImpact.MUST_HOLD},
            {"category": "Pulse Oximeters",       "multiplier": 5.0, "pricing": PricingImpact.MUST_HOLD},
            {"category": "Air Purifiers",         "multiplier": 3.0, "pricing": PricingImpact.SHOULD_HOLD},
            {"category": "Home Office Equipment", "multiplier": 2.5, "pricing": PricingImpact.SHOULD_HOLD},
            {"category": "Travel Accessories",    "multiplier": 0.2, "pricing": PricingImpact.SHOULD_LOWER},
        ],
    },

    "VIRAL_SOCIAL_TREND": {
        "event_type":  EventType.SOCIAL_TREND,
        "duration":    "spike",
        "direct_impacts": [],  # populated dynamically from trend detection
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# Event Impact Resolver — traverses the graph
# ─────────────────────────────────────────────────────────────────────────────

class EventImpactResolver:
    """
    Given an external event with seed direct impacts,
    traverses the category graph to compute full propagation.

    Returns a complete list of CategoryImpact objects — one per
    affected category — including downstream / complement / substitute effects.

    In production: runs as a Flink job on the event stream.
    Output written to:
      • Kafka topic (consumed by demand forecasting, pricing, reco)
      • Feature Store (event impact features per category)
    """

    MAX_HOP_DEPTH  = 3      # maximum propagation hops
    MIN_MULTIPLIER = 1.05   # don't propagate if effect < 5% change

    def resolve(
        self,
        event:          ExternalEvent,
        seed_impacts:   List[Tuple[str, float, PricingImpact]],
        # seed = (category_name, demand_multiplier, pricing_impact)
    ) -> List[CategoryImpact]:
        """
        BFS traversal of the category impact graph starting from seed impacts.
        Returns the full propagation including all downstream effects.
        """
        all_impacts: Dict[str, CategoryImpact] = {}
        visited:     Set[str]                  = set()
        # Queue: (category, multiplier, lag_days, hop_depth)
        queue: List[Tuple[str, float, int, int]] = []

        # Seed the queue with direct impacts
        for cat, mult, pricing in seed_impacts:
            max_raise = 0.0
            ci = CategoryImpact(
                category_l1           = cat,
                propagation_type      = PropagationType.DIRECT,
                demand_impact         = self._classify_demand(mult),
                demand_multiplier     = mult,
                demand_multiplier_lower = mult * 0.7,
                demand_multiplier_upper = mult * 1.4,
                pricing_impact        = pricing,
                impact_lag_days       = 0,
                reco_boost_multiplier = self._reco_boost(mult),
            )
            all_impacts[cat] = ci
            queue.append((cat, mult, 0, 0))

        # BFS
        while queue:
            cat, parent_mult, lag, depth = queue.pop(0)
            if cat in visited or depth >= self.MAX_HOP_DEPTH:
                continue
            visited.add(cat)

            for edge in CATEGORY_GRAPH.get(cat, []):
                child_mult = parent_mult * edge.multiplier_decay
                child_lag  = lag + edge.lag_days

                if child_mult < self.MIN_MULTIPLIER and child_mult > 0.95:
                    continue  # negligible effect — skip

                child_impact = CategoryImpact(
                    category_l1           = edge.target,
                    propagation_type      = edge.prop_type,
                    demand_impact         = self._classify_demand(child_mult),
                    demand_multiplier     = round(child_mult, 3),
                    demand_multiplier_lower = round(child_mult * 0.65, 3),
                    demand_multiplier_upper = round(child_mult * 1.35, 3),
                    pricing_impact        = self._inherit_pricing(edge.prop_type),
                    impact_lag_days       = child_lag,
                    attribute_filter      = edge.attribute_filter or {},
                    reco_boost_multiplier = self._reco_boost(child_mult),
                )

                # Use max multiplier if category appears via multiple paths
                if edge.target in all_impacts:
                    existing = all_impacts[edge.target]
                    if child_mult > existing.demand_multiplier:
                        all_impacts[edge.target] = child_impact
                else:
                    all_impacts[edge.target] = child_impact

                queue.append((edge.target, child_mult, child_lag, depth + 1))

        return list(all_impacts.values())

    def _classify_demand(self, multiplier: float) -> DemandImpact:
        if multiplier >= 2.0:  return DemandImpact.SURGE
        if multiplier >= 1.3:  return DemandImpact.MILD_SURGE
        if multiplier <= 0.5:  return DemandImpact.DROP
        if multiplier <= 0.8:  return DemandImpact.MILD_DROP
        return DemandImpact.NONE

    def _reco_boost(self, demand_mult: float) -> float:
        """Translate demand multiplier to recommendation ranker boost."""
        # Logarithmic: 2.5× demand → 1.5× reco boost (don't over-dominate)
        import math
        boost = 1.0 + 0.5 * math.log(max(demand_mult, 0.1), 2)
        return round(max(min(boost, 3.0), 0.1), 3)

    def _inherit_pricing(self, prop_type: PropagationType) -> PricingImpact:
        """
        Downstream and complement categories typically have SHOULD_HOLD pricing.
        Substitute categories CAN_RAISE (captured demand from unavailable primary).
        Inverse categories SHOULD_LOWER (demand dropped — clear inventory).
        """
        return {
            PropagationType.DIRECT:     PricingImpact.SHOULD_HOLD,
            PropagationType.DOWNSTREAM: PricingImpact.SHOULD_HOLD,
            PropagationType.COMPLEMENT: PricingImpact.SHOULD_HOLD,
            PropagationType.SUBSTITUTE: PricingImpact.CAN_RAISE,
            PropagationType.INVERSE:    PricingImpact.SHOULD_LOWER,
        }.get(prop_type, PricingImpact.SHOULD_HOLD)


# ─────────────────────────────────────────────────────────────────────────────
# Example: Gas Scarcity impact trace
# ─────────────────────────────────────────────────────────────────────────────

def build_gas_scarcity_event(event_id: str = "EVT-001") -> ExternalEvent:
    """Build a fully resolved ExternalEvent for a gas scarcity scenario."""
    from .event_schema import ExternalEvent, EventType, EventDuration, GeographyScope

    template   = EVENT_TEMPLATES["GAS_SCARCITY"]
    resolver   = EventImpactResolver()

    seed_impacts = [
        (d["category"], d["multiplier"], d["pricing"])
        for d in template["direct_impacts"]
    ]
    impacts = resolver.resolve(
        event = ExternalEvent(
            event_id   = event_id,
            event_type = EventType.SUPPLY_SHOCK,
            title      = "Gas Scarcity Alert",
            is_planned = False,
        ),
        seed_impacts = seed_impacts,
    )

    return ExternalEvent(
        event_id          = event_id,
        event_type        = EventType.SUPPLY_SHOCK,
        title             = "Gas Scarcity — LPG Supply Disruption",
        description       = (
            "Government reports LPG cylinder availability down 40% "
            "in major metros. Expected to last 4-8 weeks."
        ),
        source            = "news_api",
        is_planned        = False,
        duration_estimate = EventDuration.MEDIUM,
        severity          = 0.8,
        geography         = GeographyScope(
            is_national = False,
            cities      = ["Mumbai", "Delhi", "Bangalore", "Chennai"],
        ),
        category_impacts  = impacts,
    )

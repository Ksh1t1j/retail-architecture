"""
Recommendation Engine
=====================
Four distinct recommendation strategies, all driven by the UserProfile.

Strategy              | Trigger                          | Example
─────────────────────────────────────────────────────────────────────────
1. Replenishment      | Purchase cycle is due/overdue    | Printer ink after 6 months
2. Complementary      | Product purchased → accessories  | Shoes → shoe bag
3. Exploration        | Category affinity → new variant  | Noodle fan → new flavour
4. Conversational     | High-consideration purchase       | Mattress discovery flow

All strategies return List[Recommendation], sorted by score desc.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Optional, Tuple

from .profile_schema import UserProfile, PriceSensitivity


# ─────────────────────────────────────────────────────────────────────────────
# Shared output model
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Recommendation:
    product_id:   str
    product_name: str
    category:     str
    score:        float          # 0-1 relevance score
    strategy:     str            # which engine produced this
    reason:       str            # human-readable nudge copy
    price:        float = 0.0
    image_url:    str   = ""
    metadata:     dict  = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "product_id":   self.product_id,
            "product_name": self.product_name,
            "category":     self.category,
            "score":        round(self.score, 4),
            "strategy":     self.strategy,
            "reason":       self.reason,
            "price":        self.price,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Mock product catalogue (in production: fetched from Gold layer / search index)
# ─────────────────────────────────────────────────────────────────────────────

CATALOGUE: Dict[str, dict] = {
    # Ink / printing
    "INK-001": {"name": "HP 305 Black Ink Cartridge",    "category": "Printing", "price": 12.99, "compatible_with": ["PRN-HP-001"]},
    "INK-002": {"name": "HP 305 Colour Ink Cartridge",   "category": "Printing", "price": 14.99, "compatible_with": ["PRN-HP-001"]},
    "PPR-001": {"name": "A4 Printer Paper 500 Sheets",   "category": "Printing", "price": 7.49,  "compatible_with": []},

    # Shoes & accessories
    "SHB-001": {"name": "Canvas Shoe Bag - Black",       "category": "Footwear Accessories", "price": 9.99,  "pairs_with": ["category:Footwear"]},
    "SHB-002": {"name": "Waterproof Shoe Protector Spray","category": "Footwear Accessories","price": 8.49,  "pairs_with": ["category:Footwear"]},
    "SOC-001": {"name": "Premium Cotton Socks 3-Pack",   "category": "Footwear Accessories", "price": 11.99, "pairs_with": ["category:Footwear"]},

    # Noodles
    "NDL-001": {"name": "Indomie Chicken Noodles",       "category": "Noodles", "price": 1.99, "variant_group": "indomie"},
    "NDL-002": {"name": "Indomie Spicy Rendang Noodles (NEW)", "category": "Noodles", "price": 2.19, "variant_group": "indomie", "is_new": True},
    "NDL-003": {"name": "Indomie Satay Noodles (NEW)",   "category": "Noodles", "price": 2.19, "variant_group": "indomie", "is_new": True},
    "NDL-004": {"name": "Maggi Chicken Noodles",         "category": "Noodles", "price": 1.79, "variant_group": "maggi"},

    # Mattresses
    "MAT-001": {"name": "Ortho Pro Firm Mattress (King)", "category": "Mattresses", "price": 699.0,  "size": "King",  "firmness": "Firm",   "material": "Foam"},
    "MAT-002": {"name": "CloudSleep Medium Mattress (King)","category": "Mattresses","price": 849.0, "size": "King",  "firmness": "Medium", "material": "Memory Foam"},
    "MAT-003": {"name": "Nature Rest Medium-Firm (Queen)","category": "Mattresses", "price": 599.0,  "size": "Queen", "firmness": "Medium-Firm","material": "Latex"},
    "MAT-004": {"name": "BudgetRest Firm Mattress (Double)","category": "Mattresses","price": 299.0, "size": "Double","firmness": "Firm",   "material": "Foam"},
    "MAT-005": {"name": "LuxeSleep Soft Mattress (King)", "category": "Mattresses", "price": 1199.0, "size": "King",  "firmness": "Soft",   "material": "Hybrid"},
}

# Co-purchase graph: product_id → list of frequently bought together product_ids
CO_PURCHASE: Dict[str, List[str]] = {
    "PRN-HP-001": ["INK-001", "INK-002", "PPR-001"],
    "SHO-001":    ["SHB-001", "SHB-002", "SOC-001"],
    "SHO-002":    ["SHB-001", "SOC-001"],
}

# Category → frequently bought together accessories
CATEGORY_ACCESSORIES: Dict[str, List[str]] = {
    "Footwear":  ["SHB-001", "SHB-002", "SOC-001"],
    "Printing":  ["INK-001", "INK-002", "PPR-001"],
}


# ─────────────────────────────────────────────────────────────────────────────
# 1. REPLENISHMENT ENGINE
# ─────────────────────────────────────────────────────────────────────────────

class ReplenishmentEngine:
    """
    Recommends consumables that the user is likely to be running low on,
    based on their detected purchase cycles.

    Logic:
      Score = days_overdue / avg_cycle_length   (capped at 1)
      Boosted by confidence of the cycle detection.
    """

    def recommend(self, profile: UserProfile, top_n: int = 5) -> List[Recommendation]:
        recs: List[Recommendation] = []

        for key, cycle in profile.purchase_cycles.items():
            if not (cycle.is_due_soon or cycle.days_overdue > 0):
                continue

            urgency = min(
                (cycle.days_overdue + cycle.avg_days_between_orders * 0.15)
                / cycle.avg_days_between_orders,
                1.0,
            )
            score = urgency * cycle.confidence

            if cycle.days_overdue > 0:
                reason = (
                    f"You usually reorder {cycle.category} every "
                    f"{int(cycle.avg_days_between_orders)} days — "
                    f"you're {cycle.days_overdue} day(s) overdue!"
                )
            else:
                reason = (
                    f"Based on your purchase history, you typically "
                    f"reorder {cycle.category} around now."
                )

            # Look for catalogue products matching the product_id or category
            for pid, prod in CATALOGUE.items():
                if pid == cycle.product_id or prod["category"] == cycle.category:
                    recs.append(Recommendation(
                        product_id   = pid,
                        product_name = prod["name"],
                        category     = prod["category"],
                        score        = score,
                        strategy     = "replenishment",
                        reason       = reason,
                        price        = prod["price"],
                        metadata     = {"cycle_days": cycle.avg_days_between_orders,
                                        "days_overdue": cycle.days_overdue},
                    ))

        return sorted(recs, key=lambda r: r.score, reverse=True)[:top_n]


# ─────────────────────────────────────────────────────────────────────────────
# 2. COMPLEMENTARY / ACCESSORY ENGINE
# ─────────────────────────────────────────────────────────────────────────────

class ComplementaryEngine:
    """
    Recommends accessories and bundles based on recently purchased products.

    Uses two signals:
      A) Explicit co-purchase graph (product → accessories)
      B) Category-level accessory map (category → accessories)

    Excludes products the user already owns (purchased in last 180 days).
    """

    def recommend(
        self,
        profile:           UserProfile,
        recent_purchase_ids: List[str],
        top_n:             int = 5,
    ) -> List[Recommendation]:

        already_owned = {
            pid for pid in recent_purchase_ids
        }

        candidate_pids: Dict[str, float] = {}   # pid → score

        for purchased_pid in recent_purchase_ids:
            # A) Product-level co-purchase
            for acc_pid in CO_PURCHASE.get(purchased_pid, []):
                if acc_pid not in already_owned:
                    candidate_pids[acc_pid] = candidate_pids.get(acc_pid, 0) + 1.0

            # B) Category-level accessories
            prod_info = CATALOGUE.get(purchased_pid, {})
            cat = prod_info.get("category", "")
            for acc_pid in CATEGORY_ACCESSORIES.get(cat, []):
                if acc_pid not in already_owned:
                    candidate_pids[acc_pid] = candidate_pids.get(acc_pid, 0) + 0.8

        recs: List[Recommendation] = []
        max_score = max(candidate_pids.values(), default=1)

        for pid, raw_score in candidate_pids.items():
            prod = CATALOGUE.get(pid)
            if not prod:
                continue
            # Apply price sensitivity filter
            price = prod.get("price", 0)
            if profile.price_sensitivity == PriceSensitivity.HIGH and price > 50:
                continue

            recs.append(Recommendation(
                product_id   = pid,
                product_name = prod["name"],
                category     = prod["category"],
                score        = raw_score / max_score,
                strategy     = "complementary",
                reason       = (
                    f"Customers who bought the same items also love this — "
                    f"great companion to your recent purchase!"
                ),
                price        = price,
            ))

        return sorted(recs, key=lambda r: r.score, reverse=True)[:top_n]


# ─────────────────────────────────────────────────────────────────────────────
# 3. EXPLORATION / VARIANT ENGINE
# ─────────────────────────────────────────────────────────────────────────────

class ExplorationEngine:
    """
    Recommends new variants, flavours, or alternatives within categories
    the user already loves.

    Strategy:
      • Find top-affinity categories (score > 0.6)
      • Surface products in that category the user has NOT bought
      • Prioritise: (a) new arrivals, (b) high-rated, (c) same brand variant

    Score = affinity_score × novelty_boost × new_product_boost
    """

    def recommend(
        self,
        profile:     UserProfile,
        top_n:       int = 5,
        min_affinity: float = 0.4,
    ) -> List[Recommendation]:

        # Products already purchased
        purchased_cats = {
            cat for cat, aff in profile.category_affinities.items()
            if aff.affinity_score >= min_affinity
        }

        recs: List[Recommendation] = []

        for cat in purchased_cats:
            affinity   = profile.category_affinities[cat].affinity_score
            purchased_in_cat = {
                # In production: real list of bought product_ids
                # Here we infer from cycles to keep example self-contained
                k for k, v in profile.purchase_cycles.items()
                if v.category == cat
            }

            for pid, prod in CATALOGUE.items():
                if prod["category"] != cat:
                    continue
                if pid in purchased_in_cat:
                    continue

                new_boost  = 1.3 if prod.get("is_new") else 1.0
                # Novelty boost (simulate — in prod: 1/log(1+purchase_count_in_catalogue))
                novelty    = 1.0

                score = min(affinity * new_boost * novelty, 1.0)

                reason = (
                    f"Since you love {cat}, you might enjoy this "
                    + ("brand-new arrival — " if prod.get("is_new") else "")
                    + f"{prod['name']}!"
                )

                recs.append(Recommendation(
                    product_id   = pid,
                    product_name = prod["name"],
                    category     = cat,
                    score        = score,
                    strategy     = "exploration",
                    reason       = reason,
                    price        = prod.get("price", 0),
                    metadata     = {"is_new": prod.get("is_new", False)},
                ))

        return sorted(recs, key=lambda r: r.score, reverse=True)[:top_n]


# ─────────────────────────────────────────────────────────────────────────────
# 4. UNIFIED RANKER — blends all three engines
# ─────────────────────────────────────────────────────────────────────────────

class RecommendationRanker:
    """
    Blends outputs from all passive recommendation engines.
    Applies diversity (at most 2 per category) and deduplication.
    """

    STRATEGY_WEIGHTS = {
        "replenishment": 1.0,   # Highest — user literally needs this
        "complementary": 0.85,
        "exploration":   0.70,
    }

    def __init__(self, profile: UserProfile):
        self.profile      = profile
        self.replenish    = ReplenishmentEngine()
        self.complementary = ComplementaryEngine()
        self.exploration  = ExplorationEngine()

    def blend(
        self,
        recent_purchase_ids: List[str] | None = None,
        top_n: int = 10,
    ) -> List[Recommendation]:
        all_recs: List[Recommendation] = []

        all_recs += self.replenish.recommend(self.profile, top_n=top_n)
        all_recs += self.complementary.recommend(
            self.profile,
            recent_purchase_ids or [],
            top_n=top_n,
        )
        all_recs += self.exploration.recommend(self.profile, top_n=top_n)

        # Apply strategy weight
        for r in all_recs:
            r.score *= self.STRATEGY_WEIGHTS.get(r.strategy, 0.5)

        # Deduplicate (keep highest score per product)
        seen: Dict[str, Recommendation] = {}
        for r in all_recs:
            if r.product_id not in seen or r.score > seen[r.product_id].score:
                seen[r.product_id] = r

        # Diversity: max 2 per category
        from collections import Counter
        cat_count: Counter = Counter()
        final: List[Recommendation] = []
        for r in sorted(seen.values(), key=lambda x: x.score, reverse=True):
            if cat_count[r.category] < 2:
                final.append(r)
                cat_count[r.category] += 1
            if len(final) >= top_n:
                break

        return final

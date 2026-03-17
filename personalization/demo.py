"""
End-to-end Demo
===============
Simulates a complete user journey:
  1.  Build a user profile from raw purchase history
  2.  Run all 3 passive recommendation engines (replenishment, complementary, exploration)
  3.  Run the conversational mattress recommender as a simulated dialogue

Run:
    python -m personalization.demo
"""

from __future__ import annotations

import textwrap
from datetime import date, datetime, timedelta

from .profile_builder import ProfileBuilder
from .profile_schema import ProductEvent
from .recommendation_engine import RecommendationRanker
from .conversational_recommender import detect_conversational_intent


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def event(pid, name, cat, etype, days_ago, price=10.0, qty=1, ch="online", cat2=None):
    return ProductEvent(
        product_id  = pid,
        product_name= name,
        category_l1 = cat,
        category_l2 = cat2,
        event_type  = etype,
        unit_price  = price,
        quantity    = qty,
        timestamp   = datetime.now() - timedelta(days=days_ago),
        channel     = ch,
    )


def section(title: str):
    print("\n" + "═" * 60)
    print(f"  {title}")
    print("═" * 60)


def show_recs(recs):
    for i, r in enumerate(recs, 1):
        print(f"\n  #{i}  {r.product_name}  (£{r.price:.2f})")
        print(f"       Strategy : {r.strategy}")
        print(f"       Score    : {r.score:.3f}")
        print(f"       Reason   : {textwrap.fill(r.reason, width=55, subsequent_indent='                ')}")


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic purchase history for user U-42
# ─────────────────────────────────────────────────────────────────────────────

RAW_EVENTS = [
    # ── HP Printer purchased 6 months ago ────────────────────────────────
    event("PRN-HP-001", "HP DeskJet 2720 Printer", "Printing", "purchase", 183, price=69.99),

    # ── Noodles purchased every ~14 days ─────────────────────────────────
    event("NDL-001", "Indomie Chicken Noodles", "Noodles", "purchase", 70,  price=1.99, qty=5),
    event("NDL-001", "Indomie Chicken Noodles", "Noodles", "purchase", 56,  price=1.99, qty=5),
    event("NDL-001", "Indomie Chicken Noodles", "Noodles", "purchase", 42,  price=1.99, qty=5),
    event("NDL-001", "Indomie Chicken Noodles", "Noodles", "purchase", 28,  price=1.99, qty=5),
    event("NDL-001", "Indomie Chicken Noodles", "Noodles", "purchase", 14,  price=1.99, qty=5),

    # ── Running shoes purchased 3 weeks ago ──────────────────────────────
    event("SHO-001", "Nike Air Zoom Pegasus 40", "Footwear", "purchase", 22, price=129.99),

    # ── Browsing mattresses recently (intent signal) ──────────────────────
    event("MAT-001", "Ortho Pro Firm Mattress", "Mattresses", "view", 3,  price=699.0),
    event("MAT-002", "CloudSleep Medium Mattress", "Mattresses", "view", 2, price=849.0),
    event("MAT-003", "Nature Rest Mattress",     "Mattresses", "search", 1, price=599.0),

    # ── Misc grocery / lifestyle ──────────────────────────────────────────
    event("SPI-001", "Mixed Spice Rack Set",     "Cooking",  "purchase", 90, price=24.99),
    event("WOK-001", "Carbon Steel Wok",         "Cooking",  "purchase", 45, price=34.99),
]


# ─────────────────────────────────────────────────────────────────────────────
# Main demo
# ─────────────────────────────────────────────────────────────────────────────

def run():
    print("\n" + "▓" * 60)
    print("  RETAIL PERSONALISATION DEMO — User U-42")
    print("▓" * 60)

    # ── Step 1: Build profile ─────────────────────────────────────────────
    section("STEP 1 — BUILD USER PROFILE")
    builder = ProfileBuilder(user_id="U-42")
    profile = builder.build(RAW_EVENTS)

    print(f"\n  Lifecycle   : {profile.lifecycle_stage.value}")
    print(f"  Channel     : {profile.channel_preference.value}")
    print(f"  Price sens. : {profile.price_sensitivity.value}")
    print(f"  Total orders: {profile.total_orders}")
    print(f"  Lifetime £  : £{profile.total_spend_lifetime:.2f}")

    if profile.rfm:
        print(f"\n  RFM Segment : {profile.rfm.rfm_segment}")
        print(f"  Churn prob  : {profile.rfm.churn_probability:.1%}")
        print(f"  CLV (12m)   : £{profile.rfm.clv_estimate:.2f}")

    print("\n  Top Category Affinities:")
    for cat in profile.top_categories(4):
        aff = profile.category_affinities[cat]
        bar = "█" * int(aff.affinity_score * 20)
        print(f"    {cat:<20} {bar:<20} {aff.affinity_score:.3f}")

    print("\n  Detected Purchase Cycles:")
    for key, cycle in profile.purchase_cycles.items():
        print(f"    {cycle.category:<15} every {cycle.avg_days_between_orders:.0f} days  "
              f"| due: {cycle.predicted_next_purchase}  "
              f"| overdue: {cycle.days_overdue}d")

    print("\n  Lifestyle Tags:")
    for tag in profile.lifestyle_tags:
        print(f"    [{tag.tag}]  confidence={tag.confidence:.0%}")

    # ── Step 2: Passive recommendations ──────────────────────────────────
    section("STEP 2 — BLENDED RECOMMENDATIONS (Passive)")
    ranker = RecommendationRanker(profile)
    recs   = ranker.blend(
        recent_purchase_ids=["PRN-HP-001", "SHO-001"],
        top_n=8,
    )
    show_recs(recs)

    # ── Step 3: Conversational — mattress ─────────────────────────────────
    section("STEP 3 — CONVERSATIONAL RECOMMENDER (Mattress)")

    bot = detect_conversational_intent("I'm thinking of buying a new mattress", profile)
    if bot is None:
        print("No conversational intent detected.")
        return

    # Simulate dialogue
    dialogue = [
        ("bot",  bot.start()),
        ("user", "King"),
        ("bot",  bot.reply("King")),
        ("user", "Side"),
        ("bot",  bot.reply("Side")),
        ("user", "Yes"),          # back pain
        ("bot",  bot.reply("Yes")),
        ("user", "£700-£1000"),
        ("bot",  bot.reply("£700-£1000")),
        ("user", "Memory Foam"),
        ("bot",  bot.reply("Memory Foam")),
    ]

    for role, text in dialogue:
        prefix = "🧑 You  : " if role == "user" else "🤖 Bot  : "
        wrapped = textwrap.fill(
            text, width=70,
            initial_indent    = prefix,
            subsequent_indent = "         ",
        )
        print(f"\n{wrapped}")

    print("\n\n" + "▓" * 60)
    print("  DEMO COMPLETE")
    print("▓" * 60 + "\n")


if __name__ == "__main__":
    run()

"""
Conversational Recommender
==========================
Handles high-consideration, multi-attribute purchases (e.g. Mattresses)
where the user needs to be guided through a discovery dialogue.

Architecture:
  ┌───────────────────────────────────────────────────────┐
  │   User Message                                        │
  │        ↓                                             │
  │   IntentDetector  →  "mattress" intent detected      │
  │        ↓                                             │
  │   ProfilePreFiller  →  pull known attributes         │
  │        ↓                                             │
  │   DialogueManager   →  ask for missing attributes    │
  │        ↓                                             │
  │   ProductMatcher    →  score catalogue & rank        │
  │        ↓                                             │
  │   ResponseGenerator →  natural language response     │
  └───────────────────────────────────────────────────────┘

Design principles:
  • Profile answers ≠ ask again. If we already know the user sleeps on their
    side, we don't re-ask. We just confirm or offer to override.
  • Minimum viable questions — only ask what changes the recommendation.
  • Every answer is saved back to the profile's explicit_preferences.
  • Works as a state machine: each state = one unanswered attribute.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .profile_schema import UserProfile, PriceSensitivity
from .recommendation_engine import CATALOGUE, Recommendation


# ─────────────────────────────────────────────────────────────────────────────
# Dialogue attribute definitions
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DialogueAttribute:
    """One question the chatbot may need to ask."""
    key:         str               # maps to explicit_preferences key
    question:    str               # text to show user
    options:     List[str]         # valid options (empty = free text)
    is_critical: bool = True       # if True, must be answered before recommending


MATTRESS_ATTRIBUTES: List[DialogueAttribute] = [
    DialogueAttribute(
        key      = "mattress_size",
        question = "What bed size do you need? (Single / Double / Queen / King)",
        options  = ["Single", "Double", "Queen", "King"],
        is_critical = True,
    ),
    DialogueAttribute(
        key      = "sleep_position",
        question = "How do you mainly sleep? (Side / Back / Stomach / Combination)",
        options  = ["Side", "Back", "Stomach", "Combination"],
        is_critical = True,
    ),
    DialogueAttribute(
        key      = "back_pain",
        question = "Do you have any back or joint pain we should consider? (Yes / No)",
        options  = ["Yes", "No"],
        is_critical = True,
    ),
    DialogueAttribute(
        key      = "budget_mattress",
        question = "What's your rough budget? (Under £300 / £300-£700 / £700-£1000 / £1000+)",
        options  = ["Under £300", "£300-£700", "£700-£1000", "£1000+"],
        is_critical = True,
    ),
    DialogueAttribute(
        key      = "mattress_material",
        question = "Any material preference? (Memory Foam / Latex / Hybrid / No preference)",
        options  = ["Memory Foam", "Latex", "Hybrid", "No preference"],
        is_critical = False,   # optional — can infer from pain + position
    ),
    DialogueAttribute(
        key      = "temperature",
        question = "Do you tend to sleep hot or cold? (Hot / Cold / Neutral)",
        options  = ["Hot", "Cold", "Neutral"],
        is_critical = False,
    ),
]


# ─────────────────────────────────────────────────────────────────────────────
# Mattress scoring function
# ─────────────────────────────────────────────────────────────────────────────

def _score_mattress(product: dict, prefs: Dict[str, str]) -> Tuple[float, List[str]]:
    """
    Returns (score 0-1, list_of_match_reasons).
    A simple rule-based scorer; in production replaced by an ML ranker
    trained on purchase + satisfaction data.
    """
    score   = 0.0
    reasons = []

    # ── Size match (must match → binary) ─────────────────────────────────
    size_pref = prefs.get("mattress_size", "").strip().title()
    prod_size = product.get("size", "")
    if size_pref and prod_size:
        if prod_size.lower() == size_pref.lower():
            score  += 3.0
            reasons.append(f"✓ Available in {prod_size}")
        else:
            return 0.0, []   # wrong size — disqualify

    # ── Firmness recommendation based on sleep position ──────────────────
    position  = prefs.get("sleep_position", "").lower()
    back_pain = prefs.get("back_pain", "no").lower()
    firmness  = product.get("firmness", "").lower()

    recommended_firmness = _recommend_firmness(position, back_pain)
    if recommended_firmness and recommended_firmness.lower() == firmness:
        score  += 2.5
        reasons.append(f"✓ {product['firmness']} firmness — ideal for {position} sleepers"
                        + (" with back pain" if back_pain == "yes" else ""))
    elif recommended_firmness in firmness or firmness in recommended_firmness:
        score  += 1.5
        reasons.append(f"~ {product['firmness']} firmness — acceptable for your sleep style")

    # ── Budget match ──────────────────────────────────────────────────────
    budget_band = prefs.get("budget_mattress", "")
    price       = product.get("price", 999)
    budget_score, budget_reason = _budget_score(price, budget_band)
    score  += budget_score
    if budget_reason:
        reasons.append(budget_reason)

    # ── Material preference ───────────────────────────────────────────────
    mat_pref    = prefs.get("mattress_material", "no preference").lower()
    prod_mat    = product.get("material", "").lower()
    temperature = prefs.get("temperature", "neutral").lower()

    if mat_pref != "no preference" and mat_pref in prod_mat:
        score  += 1.0
        reasons.append(f"✓ {product['material']} — your preferred material")
    # Hot sleepers: latex/hybrid > foam
    if temperature == "hot" and ("latex" in prod_mat or "hybrid" in prod_mat):
        score  += 0.5
        reasons.append("✓ Good airflow for warm sleepers")

    return score, reasons


def _recommend_firmness(position: str, back_pain: str) -> str:
    if back_pain == "yes":
        return "Medium-Firm" if position in ("side", "combination") else "Firm"
    if position == "side":     return "Medium"
    if position == "back":     return "Medium-Firm"
    if position == "stomach":  return "Firm"
    return "Medium"


def _budget_score(price: float, band: str) -> Tuple[float, str]:
    mapping = {
        "under £300": (0, 300),
        "£300-£700":  (300, 700),
        "£700-£1000": (700, 1000),
        "£1000+":     (1000, 99999),
    }
    for label, (lo, hi) in mapping.items():
        if band.lower() == label:
            if lo <= price <= hi:
                return 2.0, f"✓ Within your £{lo:,.0f}–£{hi:,.0f} budget"
            elif price < lo:
                return 1.0, f"~ Under budget — great value at £{price:,.0f}"
            else:
                return 0.0, f"✗ Over your stated budget (£{price:,.0f})"
    return 1.0, ""   # no budget stated


# ─────────────────────────────────────────────────────────────────────────────
# Dialogue Manager
# ─────────────────────────────────────────────────────────────────────────────

class DialogueState:
    """Mutable conversation state for one session."""

    def __init__(self, profile: UserProfile, product_category: str):
        self.profile            = profile
        self.product_category   = product_category
        # Copy explicit prefs from profile as starting point
        self.collected_prefs: Dict[str, str] = dict(profile.explicit_preferences)
        self.conversation_log: List[Dict]    = []
        self.is_complete        = False
        self.final_recommendations: List[Recommendation] = []

    def record(self, role: str, text: str):
        self.conversation_log.append({"role": role, "text": text})


class MattressConversationalRecommender:
    """
    State-machine chatbot that guides users to the right mattress.

    Usage:
        session = MattressConversationalRecommender(profile)
        response = session.start()                    # greeting + first question
        response = session.reply("King")              # user answers
        response = session.reply("Side")
        ...
        # When all critical attributes collected → returns recommendations
    """

    def __init__(self, profile: UserProfile):
        self.profile  = profile
        self.state    = DialogueState(profile, "Mattresses")
        self._attrs   = MATTRESS_ATTRIBUTES
        self._queue: List[DialogueAttribute] = []   # attributes still to ask

    # ── Start conversation ────────────────────────────────────────────────────

    def start(self) -> str:
        self._build_queue()

        greeting = self._personalised_greeting()
        self.state.record("bot", greeting)

        if not self._queue:
            # Profile already has everything → go straight to recommendations
            return greeting + "\n\n" + self._generate_recommendations()

        first_q = self._next_question()
        self.state.record("bot", first_q)
        return greeting + "\n\n" + first_q

    # ── Handle user reply ─────────────────────────────────────────────────────

    def reply(self, user_input: str) -> str:
        self.state.record("user", user_input)

        if self.state.is_complete:
            return "We've already found your recommendations! Scroll up to see them. 😊"

        # Which attribute was just answered?
        if self._queue:
            current_attr = self._queue[0]
            parsed = self._parse_answer(user_input, current_attr)

            if parsed is None:
                # Invalid answer — re-ask
                clarify = (
                    f"Sorry, I didn't catch that! Please choose one of: "
                    f"{', '.join(current_attr.options)}."
                )
                self.state.record("bot", clarify)
                return clarify

            # Save answer
            self.state.collected_prefs[current_attr.key] = parsed
            self.profile.explicit_preferences[current_attr.key] = parsed
            self._queue.pop(0)

        # Are there more questions?
        if self._queue:
            ack = self._acknowledgement(user_input)
            next_q = self._next_question()
            response = ack + " " + next_q
            self.state.record("bot", response)
            return response

        # All done → recommend
        self.state.is_complete = True
        final = self._generate_recommendations()
        self.state.record("bot", final)
        return final

    # ── Internals ─────────────────────────────────────────────────────────────

    def _build_queue(self):
        """Build the queue of attributes that are NOT yet in the profile."""
        known = self.state.collected_prefs
        for attr in self._attrs:
            if attr.key not in known or not known[attr.key]:
                self._queue.append(attr)

    def _next_question(self) -> str:
        if not self._queue:
            return ""
        attr = self._queue[0]

        # Pre-fill hint from existing profile (e.g. size from bed frame purchase)
        hint = self._profile_hint(attr.key)
        q    = attr.question
        if hint:
            q += f"\n  (Your profile suggests: **{hint}** — confirm or tell me different)"
        if attr.options:
            q += f"\n  Options: {' | '.join(attr.options)}"
        return q

    def _profile_hint(self, key: str) -> Optional[str]:
        """
        Infer a hint from indirect profile signals.
        E.g. if user bought a King-size bed frame → suggest King mattress.
        """
        hints = {
            "mattress_size":    self._infer_bed_size(),
            "back_pain":        "Yes" if self.profile.has_tag("chronic_pain") else None,
            "budget_mattress":  self._infer_budget_band(),
        }
        return hints.get(key)

    def _infer_bed_size(self) -> Optional[str]:
        # In production: look at past purchases of bed frames
        # Here: use explicit_preferences if partially filled
        return self.profile.explicit_preferences.get("bed_size")

    def _infer_budget_band(self) -> Optional[str]:
        ps = self.profile.price_sensitivity
        from .profile_schema import PriceSensitivity
        mapping = {
            PriceSensitivity.HIGH:   "Under £300",
            PriceSensitivity.MEDIUM: "£300-£700",
            PriceSensitivity.LOW:    "£700-£1000",
        }
        return mapping.get(ps)

    def _parse_answer(self, user_input: str, attr: DialogueAttribute) -> Optional[str]:
        """Fuzzy-match user input against valid options."""
        ui = user_input.strip().lower()
        if not attr.options:
            return user_input.strip()   # free-text attribute
        for opt in attr.options:
            if opt.lower() in ui or ui in opt.lower():
                return opt
        return None

    def _personalised_greeting(self) -> str:
        already_answered = [
            k for k in ["mattress_size", "sleep_position"]
            if k in self.state.collected_prefs
        ]
        if already_answered:
            known_str = " and ".join(
                f"{k.replace('_', ' ')}: **{self.state.collected_prefs[k]}**"
                for k in already_answered
            )
            return (
                f"Hi! I see from your profile that {known_str}. "
                f"Let me ask a few quick questions so I can find your perfect mattress 🛏️"
            )
        return (
            "Hi! I'd love to help you find the perfect mattress 🛏️ "
            "I'll ask just a few quick questions to narrow it down. "
            "Most people need less than a minute!"
        )

    def _acknowledgement(self, user_input: str) -> str:
        phrases = [
            "Got it!", "Perfect!", "Great choice!", "Noted!",
            "Thanks for that!", "Understood!",
        ]
        # Use hash of input to keep it deterministic
        return phrases[hash(user_input) % len(phrases)]

    def _generate_recommendations(self) -> str:
        prefs = self.state.collected_prefs

        scored: List[Tuple[float, dict, str, List[str]]] = []
        for pid, prod in CATALOGUE.items():
            if prod["category"] != "Mattresses":
                continue
            score, reasons = _score_mattress(prod, prefs)
            if score > 0:
                scored.append((score, prod, pid, reasons))

        scored.sort(key=lambda x: x[0], reverse=True)

        if not scored:
            return (
                "I'm sorry, I couldn't find a mattress matching all your criteria in our "
                "current catalogue. Let me connect you with a sleep specialist!"
            )

        lines = [
            "🎉 Here are my top mattress recommendations for you:\n",
            "─" * 50,
        ]
        for rank, (score, prod, pid, reasons) in enumerate(scored[:3], 1):
            lines.append(f"\n#{rank}  **{prod['name']}**")
            lines.append(f"     💰 £{prod['price']:,.2f}  |  {prod['material']}  |  {prod['firmness']}")
            for r in reasons:
                lines.append(f"     {r}")

        # Personalised closing nudge
        if prefs.get("back_pain", "").lower() == "yes":
            lines.append(
                "\n💡 Since you mentioned back pain, our top pick is specially designed "
                "for spinal alignment. We also recommend our free in-store trial!"
            )
        elif prefs.get("sleep_position", "").lower() == "side":
            lines.append(
                "\n💡 Side sleepers often love a medium mattress for shoulder & hip relief."
            )

        lines.append("\n\nWould you like to add any of these to your cart, or shall I "
                     "filter by a different preference?")

        # Save recs to state
        self.state.final_recommendations = [
            Recommendation(
                product_id   = pid,
                product_name = prod["name"],
                category     = "Mattresses",
                score        = score,
                strategy     = "conversational",
                reason       = "; ".join(reasons),
                price        = prod["price"],
            )
            for score, prod, pid, reasons in scored[:3]
        ]

        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Intent detector (entry point for any high-consideration category)
# ─────────────────────────────────────────────────────────────────────────────

CONVERSATIONAL_TRIGGERS = {
    "mattress":    MattressConversationalRecommender,
    "bed":         MattressConversationalRecommender,
    # Future: "laptop": LaptopConversationalRecommender, etc.
}


def detect_conversational_intent(
    user_message: str,
    profile: UserProfile,
) -> Optional[MattressConversationalRecommender]:
    """
    If the user's message contains a high-consideration product keyword,
    return the appropriate conversational recommender initialised with
    the user's profile (pre-filled with known attributes).
    """
    msg = user_message.lower()
    for keyword, cls in CONVERSATIONAL_TRIGGERS.items():
        if keyword in msg:
            return cls(profile)
    return None

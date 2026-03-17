"""
EventDetector — maps news/weather signals to demand multipliers per product category.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Category-signal map
# ---------------------------------------------------------------------------
CATEGORY_SIGNAL_MAP: Dict[str, Dict] = {
    r"gas|lpg|fuel|cylind": {
        "event_type": "SUPPLY_SHOCK",
        "affected": {
            "Kitchen Appliances": 2.5,
            "Housewares": 1.8,
            "Small Appliances": 2.0,
        },
        "duration_days": 60,
        "pricing": "HOLD",
    },
    r"heat|hot|summer|temperature": {
        "event_type": "WEATHER",
        "affected": {
            "Bed Bath Table": 1.4,
            "Sports Leisure": 1.3,
        },
        "duration_days": 14,
        "pricing": "CAN_RAISE",
    },
    r"rain|flood|storm": {
        "event_type": "WEATHER",
        "affected": {
            "Luggage Accessories": 1.8,
            "Garden Tools": 0.6,
        },
        "duration_days": 7,
        "pricing": "HOLD",
    },
    r"christmas|natal|holiday|festiv": {
        "event_type": "FESTIVAL",
        "affected": {
            "Toys": 3.0,
            "Electronics": 2.0,
            "Perfumery": 2.5,
            "Gift": 4.0,
        },
        "duration_days": 30,
        "pricing": "HOLD",
    },
    r"black friday|sale|discount|promo": {
        "event_type": "COMPETITOR",
        "affected": {
            "Electronics": 2.5,
            "Computers": 2.0,
            "Watches Gifts": 2.0,
        },
        "duration_days": 5,
        "pricing": "LOWER",
    },
}

# Weather thresholds
HEAT_WAVE_TEMP_C: float = 35.0
HEAT_WAVE_MIN_DAYS: int = 3
HEAVY_RAIN_MM: float = 50.0


class EventDetector:
    """
    Detects events from news articles or weather data and maps them to
    per-category demand multipliers.
    """

    def __init__(self) -> None:
        self._signal_map = CATEGORY_SIGNAL_MAP

    # ------------------------------------------------------------------
    # Detect from articles
    # ------------------------------------------------------------------

    def detect_from_articles(self, articles: List[Dict]) -> List[Dict]:
        """
        Scan article titles for keywords and return detected events.

        Parameters
        ----------
        articles : List[Dict]
            Each dict must have at least a 'title' key.

        Returns
        -------
        List[Dict]
            Each dict: event_type, pattern, confidence, affected, pricing, duration_days.
        """
        detected: List[Dict] = []
        for pattern, signal in self._signal_map.items():
            matches = []
            for article in articles:
                title = article.get("title", "")
                body = article.get("body", "")
                combined = f"{title} {body}".lower()
                if re.search(pattern, combined, re.IGNORECASE):
                    matches.append(article)

            if matches:
                confidence = min(len(matches) / max(len(articles), 1), 1.0)
                detected.append(
                    {
                        "event_type": signal["event_type"],
                        "pattern": pattern,
                        "confidence": round(confidence, 3),
                        "affected": signal["affected"],
                        "pricing": signal["pricing"],
                        "duration_days": signal["duration_days"],
                        "matched_articles": [m.get("title", "") for m in matches[:3]],
                    }
                )

        return detected

    # ------------------------------------------------------------------
    # Detect from weather
    # ------------------------------------------------------------------

    def detect_from_weather(self, weather_df: pd.DataFrame) -> List[Dict]:
        """
        Detect heat waves or heavy rain from a weather DataFrame.

        Parameters
        ----------
        weather_df : pd.DataFrame
            Must have columns: date, max_temp, precipitation.

        Returns
        -------
        List[Dict]
            Detected weather events with affected categories and multipliers.
        """
        if weather_df.empty:
            return []

        detected: List[Dict] = []

        # Heat wave: max_temp > 35 for 3+ consecutive days
        hot_days = weather_df["max_temp"] > HEAT_WAVE_TEMP_C
        heat_streak = _longest_streak(hot_days)
        if heat_streak >= HEAT_WAVE_MIN_DAYS:
            detected.append(
                {
                    "event_type": "WEATHER",
                    "sub_type": "HEAT_WAVE",
                    "confidence": min(heat_streak / 7, 1.0),
                    "affected": CATEGORY_SIGNAL_MAP[r"heat|hot|summer|temperature"]["affected"],
                    "pricing": "CAN_RAISE",
                    "duration_days": 14,
                    "description": f"Heat wave detected: {heat_streak} consecutive hot days (>{HEAT_WAVE_TEMP_C}°C).",
                }
            )

        # Heavy rain: any day with precipitation > 50 mm
        heavy_rain_days = (weather_df["precipitation"] > HEAVY_RAIN_MM).sum()
        if heavy_rain_days > 0:
            detected.append(
                {
                    "event_type": "WEATHER",
                    "sub_type": "HEAVY_RAIN",
                    "confidence": min(heavy_rain_days / 7, 1.0),
                    "affected": CATEGORY_SIGNAL_MAP[r"rain|flood|storm"]["affected"],
                    "pricing": "HOLD",
                    "duration_days": 7,
                    "description": f"Heavy rain detected: {heavy_rain_days} day(s) with precipitation >{HEAVY_RAIN_MM}mm.",
                }
            )

        return detected

    # ------------------------------------------------------------------
    # Compute multipliers
    # ------------------------------------------------------------------

    def compute_demand_multipliers(
        self,
        detected_events: List[Dict],
        product_categories: List[str],
    ) -> Dict[str, float]:
        """
        Aggregate demand multipliers across all detected events for the
        given product categories.

        When multiple events affect the same category, multipliers are
        compounded (multiplied together), capped at 5.0.

        Parameters
        ----------
        detected_events : List[Dict]
            Output of detect_from_articles() / detect_from_weather().
        product_categories : List[str]
            List of category names present in the catalogue.

        Returns
        -------
        Dict[str, float]
            {category_name: multiplier}  — only categories with multiplier != 1.0
            are included.  Unaffected categories default to 1.0.
        """
        multipliers: Dict[str, float] = {}

        for event in detected_events:
            confidence = event.get("confidence", 1.0)
            affected = event.get("affected", {})
            for cat, raw_mult in affected.items():
                # Check if this category (or a close match) exists
                matched = _fuzzy_match_category(cat, product_categories)
                for m_cat in matched:
                    # Scale multiplier by confidence
                    effective = 1.0 + (raw_mult - 1.0) * confidence
                    existing = multipliers.get(m_cat, 1.0)
                    multipliers[m_cat] = min(existing * effective, 5.0)

        return multipliers

    # ------------------------------------------------------------------
    # Convenience: describe active events for UI
    # ------------------------------------------------------------------

    def summarise_events(self, detected_events: List[Dict]) -> pd.DataFrame:
        """Return a tidy DataFrame for display in Streamlit."""
        rows = []
        for ev in detected_events:
            for cat, mult in ev.get("affected", {}).items():
                rows.append(
                    {
                        "Event Type": ev.get("event_type", ""),
                        "Category": cat,
                        "Demand Multiplier": round(mult, 2),
                        "Price Action": ev.get("pricing", "HOLD"),
                        "Duration (days)": ev.get("duration_days", 0),
                        "Confidence": round(ev.get("confidence", 1.0), 2),
                    }
                )
        if not rows:
            return pd.DataFrame(
                columns=["Event Type", "Category", "Demand Multiplier",
                         "Price Action", "Duration (days)", "Confidence"]
            )
        return pd.DataFrame(rows).sort_values("Demand Multiplier", ascending=False)


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _longest_streak(bool_series: pd.Series) -> int:
    """Return the length of the longest run of True values."""
    max_streak = 0
    current = 0
    for v in bool_series:
        if v:
            current += 1
            max_streak = max(max_streak, current)
        else:
            current = 0
    return max_streak


def _fuzzy_match_category(target: str, categories: List[str]) -> List[str]:
    """
    Case-insensitive substring match between a signal category name and
    the actual product category names in the data.
    """
    target_lower = target.lower().replace(" ", "_")
    matched = []
    for cat in categories:
        cat_lower = str(cat).lower().replace(" ", "_")
        if target_lower in cat_lower or cat_lower in target_lower:
            matched.append(cat)
    # Fallback: return the target itself so UI still shows it
    if not matched and target:
        matched = [target]
    return matched

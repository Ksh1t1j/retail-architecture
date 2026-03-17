"""
Holiday & Event Calendar
========================
Generates rich holiday features for any date range.
Covers Indian national + regional holidays, commercial events,
and supports state-level differentiation.

Why holidays deserve special treatment:
  • They are KNOWN IN ADVANCE — the only truly free future feature.
  • Pre-holiday demand spike (typically T-7 to T-1) is often larger
    than the holiday day itself.
  • Post-holiday suppression (T+1 to T+3) needs to be modelled too.
  • Regional holidays have 10× the impact in their region and near-zero
    impact elsewhere — use site_state to pick the right tier.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# Holiday Definitions
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Holiday:
    name:        str
    tier:        int          # 1 (weak) → 5 (Diwali-level)
    holiday_type: str         # NATIONAL / REGIONAL / COMMERCIAL / RELIGIOUS
    states:      List[str]    # [] = nationwide; ["KL", "TN"] = regional
    pre_window:  int  = 7     # days before with elevated demand
    post_window: int  = 2     # days after with suppressed demand
    pre_multiplier:  float = 1.0   # relative demand lift in pre-window
    post_multiplier: float = 0.85  # relative demand suppression post-window
    # Category-specific multipliers (empty = applies to all)
    category_multipliers: Dict[str, float] = None

    def __post_init__(self):
        self.category_multipliers = self.category_multipliers or {}


# National Indian holidays (dates computed dynamically for lunar ones)
FIXED_HOLIDAYS: List[Tuple[str, int, str]] = [
    # (month, day, name)
    (1,  26, "Republic Day"),
    (8,  15, "Independence Day"),
    (10, 2,  "Gandhi Jayanti"),
    (12, 25, "Christmas"),
    (1,  1,  "New Year"),
    (2,  14, "Valentine's Day"),       # commercial
    (5,  12, "Mother's Day"),          # approx (2nd Sunday May)
    (11, 11, "Singles Day / 11.11"),   # commercial
]

# Approximate dates for major floating holidays (simplified for prototype)
# In production: use a proper lunisolar calendar library (e.g. hijri, ephem)
FLOATING_HOLIDAYS_2023: Dict[str, date] = {
    "Diwali":           date(2023, 11, 12),
    "Holi":             date(2023, 3,  8),
    "Eid ul-Fitr":      date(2023, 4,  22),
    "Eid ul-Adha":      date(2023, 6,  29),
    "Durga Puja":       date(2023, 10, 22),
    "Navratri Start":   date(2023, 10, 15),
    "Dussehra":         date(2023, 10, 24),
    "Raksha Bandhan":   date(2023, 8,  30),
    "Ganesh Chaturthi": date(2023, 9,  19),
    "Onam":             date(2023, 8,  29),
    "Pongal":           date(2023, 1,  15),
    "Ugadi":            date(2023, 3,  22),
    "Baisakhi":         date(2023, 4,  14),
    "Guru Nanak Jayanti": date(2023, 11, 27),
}

FLOATING_HOLIDAYS_2024: Dict[str, date] = {
    "Diwali":           date(2024, 11, 1),
    "Holi":             date(2024, 3,  25),
    "Eid ul-Fitr":      date(2024, 4,  10),
    "Eid ul-Adha":      date(2024, 6,  17),
    "Durga Puja":       date(2024, 10, 12),
    "Navratri Start":   date(2024, 10, 3),
    "Dussehra":         date(2024, 10, 12),
    "Raksha Bandhan":   date(2024, 8,  19),
    "Ganesh Chaturthi": date(2024, 9,  7),
    "Onam":             date(2024, 9,  15),
    "Pongal":           date(2024, 1,  15),
    "Ugadi":            date(2024, 4,  9),
    "Baisakhi":         date(2024, 4,  14),
    "Guru Nanak Jayanti": date(2024, 11, 15),
}

HOLIDAY_METADATA: Dict[str, Holiday] = {
    "Diwali": Holiday(
        name="Diwali", tier=5, holiday_type="RELIGIOUS", states=[],
        pre_window=21, post_window=3, pre_multiplier=1.0, post_multiplier=0.80,
        category_multipliers={
            "electronics": 3.5, "clothing": 3.0, "jewellery": 4.0,
            "home_decor": 3.5, "sweets": 5.0, "gifting": 4.5,
            "lights_diyas": 8.0, "cleaning": 2.5,
        },
    ),
    "Holi": Holiday(
        name="Holi", tier=4, holiday_type="RELIGIOUS", states=[],
        pre_window=7, post_window=1, pre_multiplier=1.0,
        category_multipliers={
            "colours": 10.0, "clothing": 2.0, "beverages": 2.5,
        },
    ),
    "Eid ul-Fitr": Holiday(
        name="Eid ul-Fitr", tier=4, holiday_type="RELIGIOUS", states=[],
        pre_window=14, post_window=2,
        category_multipliers={
            "clothing": 4.0, "sweets": 3.5, "perfumery": 3.0, "gifting": 2.5,
        },
    ),
    "Durga Puja": Holiday(
        name="Durga Puja", tier=5, holiday_type="RELIGIOUS",
        states=["WB", "OR", "AS"],  # Tier-5 in West Bengal, Odisha, Assam
        pre_window=14, post_window=2,
        category_multipliers={"clothing": 5.0, "sweets": 4.0, "jewellery": 3.5},
    ),
    "Onam": Holiday(
        name="Onam", tier=5, holiday_type="CULTURAL",
        states=["KL"],   # Tier-5 only in Kerala
        pre_window=10, post_window=2,
        category_multipliers={"clothing": 4.5, "electronics": 3.0, "food": 3.0},
    ),
    "Pongal": Holiday(
        name="Pongal", tier=4, holiday_type="CULTURAL",
        states=["TN", "AP", "TS"],
        pre_window=7, post_window=1,
        category_multipliers={"clothing": 3.5, "food": 4.0, "kitchen": 2.5},
    ),
    "Christmas": Holiday(
        name="Christmas", tier=3, holiday_type="RELIGIOUS", states=[],
        pre_window=21, post_window=3,
        category_multipliers={"toys": 3.5, "gifting": 3.0, "clothing": 2.0},
    ),
    "Raksha Bandhan": Holiday(
        name="Raksha Bandhan", tier=3, holiday_type="RELIGIOUS", states=[],
        pre_window=7, post_window=1,
        category_multipliers={"sweets": 3.0, "gifting": 3.5, "clothing": 2.0},
    ),
    "Valentine's Day": Holiday(
        name="Valentine's Day", tier=2, holiday_type="COMMERCIAL", states=[],
        pre_window=7, post_window=0,
        category_multipliers={"flowers": 5.0, "chocolates": 3.0, "jewellery": 2.5},
    ),
    "Black Friday": Holiday(   # not Indian but increasingly relevant for online retail
        name="Black Friday", tier=3, holiday_type="COMMERCIAL", states=[],
        pre_window=3, post_window=1,
        category_multipliers={"electronics": 3.0, "clothing": 2.5, "appliances": 2.5},
    ),
    "Navratri Start": Holiday(
        name="Navratri", tier=3, holiday_type="RELIGIOUS", states=[],
        pre_window=3, post_window=1,
        category_multipliers={"clothing": 3.0, "footwear": 2.5},
    ),
}

# State-tier overrides: for regional holidays, override tier by state
STATE_HOLIDAY_TIER: Dict[Tuple[str, str], int] = {
    ("Durga Puja",  "WB"): 5,
    ("Durga Puja",  "OR"): 4,
    ("Onam",        "KL"): 5,
    ("Pongal",      "TN"): 5,
    ("Pongal",      "AP"): 4,
    ("Baisakhi",    "PB"): 5,
    ("Ugadi",       "KA"): 4,
    ("Ganesh Chaturthi", "MH"): 5,
}


# ─────────────────────────────────────────────────────────────────────────────
# Calendar Builder
# ─────────────────────────────────────────────────────────────────────────────

class HolidayCalendar:
    """
    Generates a date-indexed DataFrame of holiday features
    for a given date range and optional site state.

    Usage:
        cal = HolidayCalendar()
        features = cal.build(
            start_date="2023-01-01",
            end_date="2024-12-31",
            site_state="MH",    # Maharashtra
        )
    """

    FLOATING_BY_YEAR: Dict[int, Dict[str, date]] = {
        2023: FLOATING_HOLIDAYS_2023,
        2024: FLOATING_HOLIDAYS_2024,
    }

    def __init__(self):
        self._cache: Dict[Tuple, pd.DataFrame] = {}

    def build(
        self,
        start_date: str | date,
        end_date:   str | date,
        site_state: str = "",
    ) -> pd.DataFrame:
        """
        Returns a DataFrame indexed by date with columns:
          holiday_name, holiday_tier, holiday_type,
          days_to_next_holiday, days_since_last_holiday,
          pre_holiday_flag_7d, pre_holiday_flag_3d, pre_holiday_flag_1d,
          post_holiday_flag_1d, post_holiday_flag_3d,
          is_long_weekend, holiday_weight,
          is_payday (1st, 15th, last day of month)
        Plus per-major-holiday distance columns:
          days_to_diwali, days_to_holi, days_to_eid, ...
        """
        key = (str(start_date), str(end_date), site_state)
        if key in self._cache:
            return self._cache[key]

        dr    = pd.date_range(start_date, end_date, freq="D")
        frame = pd.DataFrame({"date": dr})

        all_holidays = self._collect_holidays(dr, site_state)

        frame = self._add_nearest_holiday_features(frame, all_holidays)
        frame = self._add_per_holiday_distances(frame, all_holidays)
        frame = self._add_calendar_features(frame)
        frame = self._add_pre_post_flags(frame, all_holidays)

        frame = frame.set_index("date")
        self._cache[key] = frame
        return frame

    # ── Internal ──────────────────────────────────────────────────────────────

    def _collect_holidays(
        self,
        date_range: pd.DatetimeIndex,
        site_state: str,
    ) -> Dict[date, Tuple[str, int]]:
        """Returns {date: (holiday_name, tier)} for all dates in range."""
        out: Dict[date, Tuple[str, int]] = {}

        years = set(dt.year for dt in date_range)

        for year in years:
            # Fixed holidays
            for month, day, name in FIXED_HOLIDAYS:
                try:
                    d = date(year, month, day)
                    tier = HOLIDAY_METADATA.get(name, Holiday(
                        name=name, tier=1, holiday_type="NATIONAL", states=[]
                    )).tier
                    out[d] = (name, tier)
                except ValueError:
                    pass

            # Floating holidays
            year_data = self.FLOATING_BY_YEAR.get(year, {})
            for name, d in year_data.items():
                meta = HOLIDAY_METADATA.get(name)
                if meta is None:
                    tier = 3
                else:
                    # Apply state-level override
                    tier = STATE_HOLIDAY_TIER.get((name, site_state), meta.tier)
                    # If holiday is regional and this state is not in states list,
                    # reduce tier significantly
                    if meta.states and site_state not in meta.states:
                        tier = max(1, tier - 3)

                out[d] = (name, tier)

        return out

    def _add_nearest_holiday_features(
        self,
        frame: pd.DataFrame,
        holidays: Dict[date, Tuple[str, int]],
    ) -> pd.DataFrame:
        hol_dates = sorted(holidays)
        hol_ts    = pd.to_datetime(hol_dates)

        def days_to_next(d: pd.Timestamp) -> int:
            future = hol_ts[hol_ts >= d]
            return int((future.min() - d).days) if len(future) else 365

        def days_since_last(d: pd.Timestamp) -> int:
            past = hol_ts[hol_ts <= d]
            return int((d - past.max()).days) if len(past) else 365

        frame["days_to_next_holiday"]   = frame["date"].apply(days_to_next)
        frame["days_since_last_holiday"] = frame["date"].apply(days_since_last)

        # Tier of nearest holiday (in either direction)
        def nearest_tier(d: pd.Timestamp) -> int:
            close = {abs((pd.Timestamp(h) - d).days): holidays[h][1]
                     for h in holidays}
            return close[min(close)] if close else 0

        def nearest_name(d: pd.Timestamp) -> str:
            close = {abs((pd.Timestamp(h) - d).days): holidays[h][0]
                     for h in holidays}
            return close[min(close)] if close else ""

        frame["holiday_tier"] = frame["date"].apply(nearest_tier)
        frame["holiday_name"] = frame["date"].apply(nearest_name)
        # Weight = tier × decay based on distance
        frame["holiday_weight"] = (
            frame["holiday_tier"]
            * np.exp(-0.1 * frame[["days_to_next_holiday",
                                    "days_since_last_holiday"]].min(axis=1))
        ).round(3)
        return frame

    def _add_per_holiday_distances(
        self,
        frame: pd.DataFrame,
        holidays: Dict[date, Tuple[str, int]],
    ) -> pd.DataFrame:
        """Add days_to_<major_holiday> columns clipped to [-30, 365]."""
        major = ["Diwali", "Holi", "Eid ul-Fitr", "Durga Puja",
                 "Christmas", "Onam", "Raksha Bandhan"]

        # Collect the closest occurrence of each major holiday
        by_name: Dict[str, List[date]] = {}
        for d, (name, _) in holidays.items():
            by_name.setdefault(name, []).append(d)

        for hname in major:
            col = "days_to_" + hname.lower().replace(" ", "_").replace("-", "_")
            if hname not in by_name:
                frame[col] = 365
                continue
            hol_ts = pd.to_datetime(sorted(by_name[hname]))

            def days_to(d: pd.Timestamp, _ts=hol_ts) -> int:
                future = _ts[_ts >= d]
                return int((future.min() - d).days) if len(future) else 365

            frame[col] = frame["date"].apply(days_to).clip(upper=365)

        return frame

    def _add_pre_post_flags(
        self,
        frame: pd.DataFrame,
        holidays: Dict[date, Tuple[str, int]],
    ) -> pd.DataFrame:
        hol_ts = pd.to_datetime(sorted(holidays))

        def pre_flag(d: pd.Timestamp, window: int) -> bool:
            future = hol_ts[hol_ts > d]
            return bool(len(future) and (future.min() - d).days <= window)

        def post_flag(d: pd.Timestamp, window: int) -> bool:
            past = hol_ts[hol_ts < d]
            return bool(len(past) and (d - past.max()).days <= window)

        frame["pre_holiday_flag_7d"] = frame["date"].apply(pre_flag, window=7)
        frame["pre_holiday_flag_3d"] = frame["date"].apply(pre_flag, window=3)
        frame["pre_holiday_flag_1d"] = frame["date"].apply(pre_flag, window=1)
        frame["post_holiday_flag_1d"] = frame["date"].apply(post_flag, window=1)
        frame["post_holiday_flag_3d"] = frame["date"].apply(post_flag, window=3)

        for col in ["pre_holiday_flag_7d", "pre_holiday_flag_3d",
                    "pre_holiday_flag_1d", "post_holiday_flag_1d",
                    "post_holiday_flag_3d"]:
            frame[col] = frame[col].astype(int)

        return frame

    def _add_calendar_features(self, frame: pd.DataFrame) -> pd.DataFrame:
        d = frame["date"]
        frame["day_of_week"]    = d.dt.dayofweek       # 0=Mon
        frame["day_of_month"]   = d.dt.day
        frame["week_of_year"]   = d.dt.isocalendar().week.astype(int)
        frame["month"]          = d.dt.month
        frame["quarter"]        = d.dt.quarter
        frame["is_weekend"]     = (d.dt.dayofweek >= 5).astype(int)
        frame["is_month_start"] = (d.dt.day == 1).astype(int)
        frame["is_month_end"]   = (d.dt.day == d.dt.days_in_month).astype(int)
        # Payday effect: 1st, 15th, last day of month
        frame["is_payday"] = (
            (d.dt.day == 1) | (d.dt.day == 15) | (d.dt.day == d.dt.days_in_month)
        ).astype(int)
        # Long weekend: holiday adjacent to weekend
        frame["is_long_weekend"] = (
            frame["is_weekend"] &
            ((frame["days_to_next_holiday"] <= 2) |
             (frame["days_since_last_holiday"] <= 2))
        ).astype(int)
        return frame

    def get_category_multiplier(
        self,
        event_date: date,
        category:   str,
        site_state: str = "",
    ) -> float:
        """
        Returns the demand multiplier for a given category on a given date,
        including pre/post holiday effects.
        """
        ref_dt = pd.Timestamp(event_date)
        holidays = self._collect_holidays(
            pd.date_range(event_date - timedelta(days=30),
                          event_date + timedelta(days=30)),
            site_state,
        )
        for hdate, (hname, tier) in holidays.items():
            meta = HOLIDAY_METADATA.get(hname)
            if meta is None:
                continue
            days_diff = (event_date - hdate).days  # negative = before holiday
            if -meta.pre_window <= days_diff <= meta.post_window:
                cat_mult = meta.category_multipliers.get(category, 1.0)
                if days_diff < 0:   # pre-window
                    return cat_mult
                elif days_diff == 0:
                    return cat_mult
                else:               # post-window
                    return meta.post_multiplier
        return 1.0

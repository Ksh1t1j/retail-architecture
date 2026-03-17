"""
ABC/D Velocity Segmentation
=============================
Classifies every (site × article) series into A/B/C/D/NEW segments
BEFORE any modelling is attempted.

Segment → Model strategy mapping:
  A  → Global LightGBM (daily), full feature set
  B  → Global LightGBM (weekly), reduced features
  C  → Intermittent models (Croston / SBA / IMAPA)
  D  → Heuristics only (12-week moving average)
  NEW→ Attribute-based cold-start analogy
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ABCConfig:
    # Revenue thresholds (cumulative % of total revenue)
    a_revenue_pct: float = 0.70   # top X% of revenue → A
    b_revenue_pct: float = 0.90   # next band → B; remainder → C
    # Activity thresholds
    new_item_days: int   = 30     # fewer catalogue days → NEW
    dead_item_days: int  = 90     # no sale in this many days → D
    # Intermittency threshold (Coefficient of Variation of inter-demand intervals)
    # CV² > 0.49 → intermittent (Syntetos-Boylan classification)
    cv2_threshold: float = 0.49
    # Average demand per period below this → potentially intermittent
    adi_threshold: float = 1.33   # Average Demand Interval threshold
    # Minimum weeks of history to classify as B/C (otherwise NEW or D)
    min_history_weeks: int = 8
    reference_weeks: int   = 52   # look-back window for classification


class ABCClassifier:
    """
    Segments (site × article) pairs into A/B/C/D/NEW buckets.

    Input DataFrame must have columns:
        site_id, article_id, date, units_sold,
        launch_date (or days_in_catalogue), revenue (units × price)

    Output: same df + columns:
        segment (A/B/C/D/NEW), intermittency_class,
        adi, cv2, revenue_rank_pct, classification_reason
    """

    def __init__(self, cfg: ABCConfig | None = None):
        self.cfg = cfg or ABCConfig()

    # ── Public API ────────────────────────────────────────────────────────────

    def fit_transform(
        self,
        sales_df: pd.DataFrame,
        reference_date: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """
        Classify all series.

        Parameters
        ----------
        sales_df : pd.DataFrame
            Daily (site_id, article_id, date, units_sold, revenue)
        reference_date : Timestamp, optional
            Treat as "today". Defaults to max(date) in sales_df.

        Returns
        -------
        pd.DataFrame
            One row per (site_id, article_id) with classification columns.
        """
        ref = reference_date or sales_df["date"].max()
        cutoff = ref - pd.Timedelta(weeks=self.cfg.reference_weeks)

        # Filter to classification window
        window = sales_df[sales_df["date"] >= cutoff].copy()

        # ── Step 1: Aggregate to (site × article) level ───────────────────────
        summary = (
            window.groupby(["site_id", "article_id"])
            .agg(
                total_units   = ("units_sold", "sum"),
                total_revenue = ("revenue",    "sum"),
                sale_days     = ("units_sold", lambda x: (x > 0).sum()),
                total_days    = ("date",       "count"),
                last_sale_date= ("date",       lambda x: x[x > 0].max()
                                 if (x > 0).any() else pd.NaT),
            )
            .reset_index()
        )

        # Days since last sale
        summary["days_since_last_sale"] = (
            ref - summary["last_sale_date"]
        ).dt.days.fillna(self.cfg.dead_item_days + 1).astype(int)

        # Demand fill rate (% of days with a sale)
        summary["demand_fill_rate"] = (
            summary["sale_days"] / summary["total_days"].clip(lower=1)
        )

        # ── Step 2: Intermittency classification (Syntetos-Boylan 2005) ──────
        adi_cv = self._compute_adi_cv(window)
        summary = summary.merge(adi_cv, on=["site_id", "article_id"], how="left")

        # ── Step 3: Revenue ranking ───────────────────────────────────────────
        total_rev = summary["total_revenue"].sum() or 1.0
        summary   = summary.sort_values("total_revenue", ascending=False)
        summary["rev_cumsum_pct"] = summary["total_revenue"].cumsum() / total_rev
        summary["revenue_rank_pct"] = np.arange(1, len(summary) + 1) / len(summary)

        # ── Step 4: Assign segments ───────────────────────────────────────────
        segments, reasons = [], []
        for _, row in summary.iterrows():
            seg, reason = self._classify_row(row, ref)
            segments.append(seg)
            reasons.append(reason)

        summary["segment"]                = segments
        summary["classification_reason"]  = reasons
        summary["classified_at"]          = ref

        return summary.reset_index(drop=True)

    # ── Private helpers ───────────────────────────────────────────────────────

    def _compute_adi_cv(self, window: pd.DataFrame) -> pd.DataFrame:
        """
        Compute Average Demand Interval (ADI) and Coefficient of Variation²
        (CV²) for each (site, article) — Syntetos-Boylan intermittency metrics.

        ADI = avg interval between non-zero demand periods
        CV² = variance(demand_size) / mean(demand_size)²
        """
        results = []
        for (site_id, article_id), grp in window.groupby(["site_id", "article_id"]):
            series = grp.set_index("date")["units_sold"].sort_index()
            nonzero = series[series > 0]

            if len(nonzero) < 2:
                adi, cv2 = np.nan, np.nan
            else:
                # ADI: average number of periods between demand occurrences
                demand_indices = np.where(series.values > 0)[0]
                intervals = np.diff(demand_indices)
                adi = float(np.mean(intervals))

                # CV²: squared coefficient of variation of demand sizes
                mean_d = nonzero.mean()
                std_d  = nonzero.std(ddof=1)
                cv2    = (std_d / mean_d) ** 2 if mean_d > 0 else np.nan

            results.append({
                "site_id":    site_id,
                "article_id": article_id,
                "adi":        adi,
                "cv2":        cv2,
                "intermittency_class": self._sb_class(adi, cv2),
            })

        return pd.DataFrame(results)

    def _sb_class(self, adi: float, cv2: float) -> str:
        """
        Syntetos-Boylan demand classification:
          Smooth     : ADI < 1.33, CV² < 0.49
          Erratic    : ADI < 1.33, CV² ≥ 0.49
          Intermittent: ADI ≥ 1.33, CV² < 0.49
          Lumpy      : ADI ≥ 1.33, CV² ≥ 0.49
        """
        if np.isnan(adi) or np.isnan(cv2):
            return "unknown"
        adi_high = adi >= self.cfg.adi_threshold
        cv2_high = cv2 >= self.cfg.cv2_threshold
        if   not adi_high and not cv2_high: return "smooth"
        elif not adi_high and     cv2_high: return "erratic"
        elif     adi_high and not cv2_high: return "intermittent"
        else:                               return "lumpy"

    def _classify_row(self, row: pd.Series, ref: pd.Timestamp) -> Tuple[str, str]:
        cfg = self.cfg

        # NEW: insufficient history
        if row.get("total_days", 0) < cfg.min_history_weeks * 7:
            return "NEW", "< min_history_weeks of data"

        # D: dead (no recent sale)
        if row["days_since_last_sale"] >= cfg.dead_item_days:
            return "D", f"no sale in {cfg.dead_item_days}d"

        # C: intermittent/lumpy demand (use Croston/SBA)
        ic = row.get("intermittency_class", "unknown")
        if ic in ("intermittent", "lumpy"):
            return "C", f"intermittent demand ({ic}), ADI={row.get('adi', np.nan):.1f}"

        # C: very low fill rate even if not classified as intermittent
        if row["demand_fill_rate"] < 0.20:
            return "C", f"demand fill rate {row['demand_fill_rate']:.1%} < 20%"

        # A/B: based on revenue contribution
        if row["rev_cumsum_pct"] <= cfg.a_revenue_pct:
            return "A", f"top {cfg.a_revenue_pct*100:.0f}% revenue"
        if row["rev_cumsum_pct"] <= cfg.b_revenue_pct:
            return "B", f"{cfg.a_revenue_pct*100:.0f}-{cfg.b_revenue_pct*100:.0f}% revenue"

        # Remaining smooth/erratic series → C
        return "C", "tail revenue, smooth/erratic demand"

    # ── Reporting ─────────────────────────────────────────────────────────────

    def summary_report(self, classified: pd.DataFrame) -> pd.DataFrame:
        """Print and return a summary of segment distribution."""
        rpt = (
            classified.groupby("segment")
            .agg(
                n_series      = ("site_id",       "count"),
                total_revenue = ("total_revenue", "sum"),
                total_units   = ("total_units",   "sum"),
                avg_fill_rate = ("demand_fill_rate", "mean"),
            )
            .assign(
                revenue_pct = lambda d: d["total_revenue"] / d["total_revenue"].sum(),
            )
            .sort_values("revenue_pct", ascending=False)
        )
        print("\n" + "=" * 65)
        print("  ABC/D SEGMENTATION SUMMARY")
        print("=" * 65)
        print(rpt.to_string())
        print("=" * 65 + "\n")
        return rpt

    def transition_report(
        self,
        prev: pd.DataFrame,
        curr: pd.DataFrame,
    ) -> pd.DataFrame:
        """Show how series moved between segments between two runs."""
        merged = prev.merge(
            curr,
            on=["site_id", "article_id"],
            suffixes=("_prev", "_curr"),
        )
        pivot = pd.crosstab(
            merged["segment_prev"],
            merged["segment_curr"],
            margins=True,
        )
        print("\nSegment Transitions (prev → curr):")
        print(pivot.to_string())
        return pivot

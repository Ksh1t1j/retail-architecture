"""
UserProfileBuilder — builds a rich per-customer feature profile from master_df.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _VADER_AVAILABLE = True
except ImportError:
    _VADER_AVAILABLE = False

try:
    from ..config import CHURN_DAYS
except ImportError:
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from config import CHURN_DAYS


class UserProfileBuilder:
    """
    Builds one row per customer_unique_id with RFM, churn, category
    affinities, payment behaviour, cancellation metrics, review behaviour,
    reliability score, CLV estimate, and segment label.

    Parameters
    ----------
    master_df : pd.DataFrame
        Wide DataFrame produced by OlistDataLoader.build_master_df().
    reference_date : pd.Timestamp, optional
        Snapshot date for recency calculations.  Defaults to max purchase date.
    """

    SEGMENT_RULES = {
        "Champion": (4, 5, 4, 5, 4, 5),   # (r_low, r_high, f_low, f_high, m_low, m_high)
        "Loyal": (3, 5, 3, 5, 3, 5),
        "At Risk": (1, 2, 3, 5, 3, 5),
        "Lost": (1, 2, 1, 2, 1, 2),
        "New": (4, 5, 1, 1, 1, 5),
    }

    def __init__(
        self,
        master_df: pd.DataFrame,
        reference_date: Optional[pd.Timestamp] = None,
    ) -> None:
        self.df = master_df.copy()
        self.reference_date = reference_date or self.df["order_purchase_timestamp"].max()
        self._analyzer = SentimentIntensityAnalyzer() if _VADER_AVAILABLE else None

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def build_all_profiles(self) -> pd.DataFrame:
        """Return one row per customer_unique_id with all feature columns."""
        rfm = self._build_rfm()
        churn = self._build_churn(rfm)
        categories = self._build_category_affinity()
        payment = self._build_payment_features()
        reliability = self._build_reliability()
        review_beh = self._build_review_behaviour()

        # Merge all on customer_unique_id
        profile = (
            rfm
            .merge(churn, on="customer_unique_id", how="left")
            .merge(categories, on="customer_unique_id", how="left")
            .merge(payment, on="customer_unique_id", how="left")
            .merge(reliability, on="customer_unique_id", how="left")
            .merge(review_beh, on="customer_unique_id", how="left")
        )

        profile = self._add_clv(profile)
        profile = self._add_segment(profile)
        profile = self._add_composite_reliability(profile)

        print(f"[UserProfileBuilder] Built profiles for {len(profile):,} customers.")
        return profile

    # ------------------------------------------------------------------
    # RFM
    # ------------------------------------------------------------------

    def _build_rfm(self) -> pd.DataFrame:
        grp = (
            self.df.groupby("customer_unique_id")
            .agg(
                last_order_date=("order_purchase_timestamp", "max"),
                frequency=("order_id", "nunique"),
                monetary_value=("price", "sum"),
            )
            .reset_index()
        )
        grp["recency_days"] = (
            self.reference_date - grp["last_order_date"]
        ).dt.days.clip(lower=0)

        # Quintile scoring (1=worst, 5=best)
        grp["r_score"] = pd.qcut(
            grp["recency_days"].rank(method="first", ascending=False),
            q=5, labels=[1, 2, 3, 4, 5]
        ).astype(int)
        grp["f_score"] = pd.qcut(
            grp["frequency"].rank(method="first"), q=5, labels=[1, 2, 3, 4, 5]
        ).astype(int)
        grp["m_score"] = pd.qcut(
            grp["monetary_value"].rank(method="first"), q=5, labels=[1, 2, 3, 4, 5]
        ).astype(int)
        grp["rfm_score"] = grp["r_score"] + grp["f_score"] + grp["m_score"]
        return grp

    # ------------------------------------------------------------------
    # Churn
    # ------------------------------------------------------------------

    def _build_churn(self, rfm: pd.DataFrame) -> pd.DataFrame:
        churn = rfm[["customer_unique_id", "recency_days"]].copy()
        churn = churn.rename(columns={"recency_days": "days_since_last_order"})
        churn["is_churned"] = churn["days_since_last_order"] > CHURN_DAYS
        churn["churn_probability_simple"] = np.clip(
            churn["days_since_last_order"] / (CHURN_DAYS * 2), 0, 1
        )
        return churn

    # ------------------------------------------------------------------
    # Category affinity
    # ------------------------------------------------------------------

    def _build_category_affinity(self) -> pd.DataFrame:
        cat_counts = (
            self.df.groupby(["customer_unique_id", "product_category_name_english"])
            ["order_id"].count()
            .reset_index()
            .rename(columns={"order_id": "count"})
        )
        # Top categories per customer
        top_cats = (
            cat_counts.sort_values("count", ascending=False)
            .groupby("customer_unique_id")
            .head(3)
            .groupby("customer_unique_id")["product_category_name_english"]
            .apply(list)
            .reset_index()
            .rename(columns={"product_category_name_english": "top_categories"})
        )
        # Pad to 3 slots
        top_cats["top_category_1"] = top_cats["top_categories"].apply(
            lambda x: x[0] if len(x) > 0 else None
        )
        top_cats["top_category_2"] = top_cats["top_categories"].apply(
            lambda x: x[1] if len(x) > 1 else None
        )
        top_cats["top_category_3"] = top_cats["top_categories"].apply(
            lambda x: x[2] if len(x) > 2 else None
        )
        top_cats = top_cats.drop(columns=["top_categories"])

        # Diversity = number of unique categories purchased
        diversity = (
            cat_counts.groupby("customer_unique_id")["product_category_name_english"]
            .nunique()
            .reset_index()
            .rename(columns={"product_category_name_english": "category_diversity"})
        )
        return top_cats.merge(diversity, on="customer_unique_id", how="left")

    # ------------------------------------------------------------------
    # Payment
    # ------------------------------------------------------------------

    def _build_payment_features(self) -> pd.DataFrame:
        sub = self.df.dropna(subset=["payment_type"]).copy()
        pay = (
            sub.groupby("customer_unique_id")
            .agg(
                preferred_payment=(
                    "payment_type",
                    lambda s: s.mode().iloc[0] if len(s) > 0 else "unknown",
                ),
                boleto_count=("payment_type", lambda s: (s == "boleto").sum()),
                total_payments=("payment_type", "count"),
            )
            .reset_index()
        )
        pay["boleto_rate"] = pay["boleto_count"] / pay["total_payments"].clip(lower=1)
        return pay[["customer_unique_id", "preferred_payment", "boleto_rate"]]

    # ------------------------------------------------------------------
    # Reliability (cancel rate, late delivery)
    # ------------------------------------------------------------------

    def _build_reliability(self) -> pd.DataFrame:
        sub = self.df.copy()
        rel = (
            sub.groupby("customer_unique_id")
            .agg(
                total_orders=("order_id", "nunique"),
                canceled_orders=(
                    "order_id",
                    lambda s: sub.loc[s.index, "is_canceled"].sum()
                    if "is_canceled" in sub.columns
                    else 0,
                ),
                late_deliveries=(
                    "order_id",
                    lambda s: sub.loc[s.index, "is_late_delivery"].sum()
                    if "is_late_delivery" in sub.columns
                    else 0,
                ),
            )
            .reset_index()
        )
        rel["cancel_rate"] = rel["canceled_orders"] / rel["total_orders"].clip(lower=1)
        rel["late_delivery_rate"] = rel["late_deliveries"] / rel["total_orders"].clip(lower=1)
        return rel[["customer_unique_id", "cancel_rate", "late_delivery_rate"]]

    # ------------------------------------------------------------------
    # Review behaviour
    # ------------------------------------------------------------------

    def _build_review_behaviour(self) -> pd.DataFrame:
        sub = self.df.copy()

        # Orders with at least one review
        rev_sub = sub.dropna(subset=["review_score"])

        agg = (
            rev_sub.groupby("customer_unique_id")
            .agg(
                avg_review_score_given=("review_score", "mean"),
                review_count_given=("review_score", "count"),
            )
            .reset_index()
        )

        total_orders = (
            sub.groupby("customer_unique_id")["order_id"]
            .nunique()
            .reset_index()
            .rename(columns={"order_id": "total_orders_rv"})
        )
        agg = agg.merge(total_orders, on="customer_unique_id", how="left")
        agg["review_rate"] = agg["review_count_given"] / agg["total_orders_rv"].clip(lower=1)

        # VADER on review comments
        if self._analyzer is not None:
            comment_sentiments = (
                sub.dropna(subset=["review_comment_message"])
                .groupby("customer_unique_id")["review_comment_message"]
                .apply(self._avg_sentiment)
                .reset_index()
                .rename(columns={"review_comment_message": "review_sentiment_mean"})
            )
            agg = agg.merge(comment_sentiments, on="customer_unique_id", how="left")
        else:
            agg["review_sentiment_mean"] = np.nan

        return agg[
            [
                "customer_unique_id",
                "avg_review_score_given",
                "review_rate",
                "review_sentiment_mean",
            ]
        ]

    # ------------------------------------------------------------------
    # CLV
    # ------------------------------------------------------------------

    def _add_clv(self, profile: pd.DataFrame) -> pd.DataFrame:
        churn_p = profile.get("churn_probability_simple", pd.Series(0, index=profile.index))
        profile["clv_estimate"] = (
            profile["monetary_value"]
            * profile["frequency"]
            * (1 - churn_p.fillna(0))
        )
        return profile

    # ------------------------------------------------------------------
    # Segment
    # ------------------------------------------------------------------

    def _add_segment(self, profile: pd.DataFrame) -> pd.DataFrame:
        def _assign(row: pd.Series) -> str:
            r = row.get("r_score", 3)
            f = row.get("f_score", 3)
            m = row.get("m_score", 3)
            if r >= 4 and f >= 4 and m >= 4:
                return "Champion"
            if r >= 3 and f >= 3 and m >= 3:
                return "Loyal"
            if r <= 2 and f >= 3:
                return "At Risk"
            if r <= 2 and f <= 2:
                return "Lost"
            if f == 1:
                return "New"
            return "Others"

        profile["segment"] = profile.apply(_assign, axis=1)
        return profile

    # ------------------------------------------------------------------
    # Composite reliability score
    # ------------------------------------------------------------------

    def _add_composite_reliability(self, profile: pd.DataFrame) -> pd.DataFrame:
        cancel = 1 - profile.get("cancel_rate", 0).fillna(0)
        late = 1 - profile.get("late_delivery_rate", 0).fillna(0)
        review = (profile.get("avg_review_score_given", 3).fillna(3) - 1) / 4  # normalise 1-5 → 0-1
        boleto = 1 - profile.get("boleto_rate", 0).fillna(0)

        profile["reliability_score"] = (
            0.35 * cancel + 0.25 * late + 0.25 * review + 0.15 * boleto
        ).clip(0, 1)
        return profile

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _avg_sentiment(self, texts: pd.Series) -> float:
        scores = []
        for text in texts:
            if pd.isna(text) or str(text).strip() == "":
                continue
            scores.append(self._analyzer.polarity_scores(str(text))["compound"])
        return float(np.mean(scores)) if scores else np.nan

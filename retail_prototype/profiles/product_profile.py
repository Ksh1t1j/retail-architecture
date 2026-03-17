"""
ProductProfileBuilder — builds a rich per-product feature profile from master_df.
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


class ProductProfileBuilder:
    """
    Builds one row per product_id with sales, velocity, quality, lifecycle,
    price elasticity, cancellation, fulfillment, content quality, and
    co-purchased SKUs.

    Parameters
    ----------
    master_df : pd.DataFrame
        Wide DataFrame produced by OlistDataLoader.build_master_df().
    reference_date : pd.Timestamp, optional
        Snapshot date for velocity calculations.  Defaults to max purchase date.
    """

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
        """Return one row per product_id."""
        sales = self._build_sales()
        velocity = self._build_velocity()
        quality = self._build_quality()
        fulfillment = self._build_fulfillment()
        content = self._build_content()
        cancel = self._build_cancellation()
        elasticity = self._build_price_elasticity()
        copurchased = self._build_copurchased()

        profile = (
            sales
            .merge(velocity, on="product_id", how="left")
            .merge(quality, on="product_id", how="left")
            .merge(fulfillment, on="product_id", how="left")
            .merge(content, on="product_id", how="left")
            .merge(cancel, on="product_id", how="left")
            .merge(elasticity, on="product_id", how="left")
            .merge(copurchased, on="product_id", how="left")
        )

        profile = self._add_lifecycle(profile)
        print(f"[ProductProfileBuilder] Built profiles for {len(profile):,} products.")
        return profile

    # ------------------------------------------------------------------
    # Sales
    # ------------------------------------------------------------------

    def _build_sales(self) -> pd.DataFrame:
        grp = (
            self.df.groupby("product_id")
            .agg(
                total_units_sold=("order_id", "count"),
                revenue_total=("price", "sum"),
                avg_price=("price", "mean"),
                avg_freight=("freight_value", "mean"),
                product_category_name_english=(
                    "product_category_name_english", "first"
                ),
                first_sale_date=("order_purchase_timestamp", "min"),
            )
            .reset_index()
        )
        grp["days_in_catalogue"] = (
            self.reference_date - grp["first_sale_date"]
        ).dt.days.clip(lower=1)
        return grp

    # ------------------------------------------------------------------
    # Velocity (7 / 30 / 90 day windows)
    # ------------------------------------------------------------------

    def _build_velocity(self) -> pd.DataFrame:
        df = self.df.copy()
        windows = {"7d": 7, "30d": 30, "90d": 90}
        result = df.groupby("product_id")["product_id"].count().rename("_tmp").reset_index()
        result = result[["product_id"]]
        for label, days in windows.items():
            cutoff = self.reference_date - pd.Timedelta(days=days)
            sub = (
                df[df["order_purchase_timestamp"] >= cutoff]
                .groupby("product_id")["order_id"]
                .count()
                .reset_index()
                .rename(columns={"order_id": f"units_{label}"})
            )
            result = result.merge(sub, on="product_id", how="left")
        result = result.fillna(0)
        return result

    # ------------------------------------------------------------------
    # Quality (review + VADER sentiment + return proxy)
    # ------------------------------------------------------------------

    def _build_quality(self) -> pd.DataFrame:
        rev = self.df.dropna(subset=["review_score"]).copy()
        grp = (
            rev.groupby("product_id")
            .agg(
                avg_review_score=("review_score", "mean"),
                review_count=("review_score", "count"),
                return_proxy_rate=(
                    "review_score",
                    lambda s: (s <= 2).sum() / len(s) if len(s) > 0 else np.nan,
                ),
            )
            .reset_index()
        )

        # VADER on review comments
        if self._analyzer is not None:
            comment_sent = (
                self.df.dropna(subset=["review_comment_message"])
                .groupby("product_id")["review_comment_message"]
                .apply(self._avg_sentiment)
                .reset_index()
                .rename(columns={"review_comment_message": "review_sentiment_mean"})
            )
            grp = grp.merge(comment_sent, on="product_id", how="left")
        else:
            grp["review_sentiment_mean"] = np.nan

        return grp

    # ------------------------------------------------------------------
    # Fulfillment
    # ------------------------------------------------------------------

    def _build_fulfillment(self) -> pd.DataFrame:
        sub = self.df.dropna(subset=["order_delivered_customer_date"]).copy()
        grp = (
            sub.groupby("product_id")
            .agg(
                on_time_delivery_rate=(
                    "is_late_delivery",
                    lambda s: 1 - s.mean() if len(s) > 0 else np.nan,
                ),
                avg_delivery_days=("actual_delivery_days", "mean"),
            )
            .reset_index()
        )
        return grp

    # ------------------------------------------------------------------
    # Content quality
    # ------------------------------------------------------------------

    def _build_content(self) -> pd.DataFrame:
        cols = ["product_id"]
        if "product_description_lenght" in self.df.columns:
            cols.append("product_description_lenght")
        if "product_photos_qty" in self.df.columns:
            cols.append("product_photos_qty")

        sub = self.df[cols].drop_duplicates("product_id")
        rename_map = {
            "product_description_lenght": "description_length_proxy",
            "product_photos_qty": "photo_count",
        }
        sub = sub.rename(columns={k: v for k, v in rename_map.items() if k in sub.columns})
        return sub

    # ------------------------------------------------------------------
    # Cancellation
    # ------------------------------------------------------------------

    def _build_cancellation(self) -> pd.DataFrame:
        grp = (
            self.df.groupby("product_id")
            .agg(
                total_orders_cancel=("order_id", "count"),
                canceled_orders=(
                    "is_canceled",
                    "sum",
                ),
            )
            .reset_index()
        )
        grp["cancel_rate_product"] = (
            grp["canceled_orders"] / grp["total_orders_cancel"].clip(lower=1)
        )
        return grp[["product_id", "cancel_rate_product"]]

    # ------------------------------------------------------------------
    # Price elasticity (weekly price vs demand correlation)
    # ------------------------------------------------------------------

    def _build_price_elasticity(self) -> pd.DataFrame:
        df = self.df.copy()
        df["week"] = df["order_purchase_timestamp"].dt.to_period("W")
        weekly = (
            df.groupby(["product_id", "week"])
            .agg(units=("order_id", "count"), avg_price=("price", "mean"))
            .reset_index()
        )

        def _elasticity(sub: pd.DataFrame) -> float:
            if len(sub) < 3:
                return np.nan
            corr = sub["avg_price"].corr(sub["units"])
            return float(corr) if not np.isnan(corr) else np.nan

        elast = (
            weekly.groupby("product_id")
            .apply(_elasticity)
            .reset_index()
            .rename(columns={0: "price_elasticity_proxy"})
        )
        return elast

    # ------------------------------------------------------------------
    # Co-purchased SKUs
    # ------------------------------------------------------------------

    def _build_copurchased(self) -> pd.DataFrame:
        # Products bought by the same customer_unique_id
        customer_products = (
            self.df.groupby("customer_unique_id")["product_id"]
            .apply(list)
            .reset_index()
        )

        from collections import Counter
        co_count: dict = {}
        for _, row in customer_products.iterrows():
            prods = list(set(row["product_id"]))  # unique per customer
            for i, p1 in enumerate(prods):
                for p2 in prods[i + 1 :]:
                    pair = tuple(sorted([p1, p2]))
                    co_count[pair] = co_count.get(pair, 0) + 1

        # Build per-product top-5
        from collections import defaultdict
        product_co: dict = defaultdict(list)
        for (p1, p2), cnt in co_count.items():
            product_co[p1].append((p2, cnt))
            product_co[p2].append((p1, cnt))

        records = []
        for pid, pairs in product_co.items():
            top5 = sorted(pairs, key=lambda x: x[1], reverse=True)[:5]
            records.append(
                {
                    "product_id": pid,
                    "co_purchased_skus": [p for p, _ in top5],
                }
            )
        co_df = pd.DataFrame(records)
        return co_df

    # ------------------------------------------------------------------
    # Lifecycle stage
    # ------------------------------------------------------------------

    def _add_lifecycle(self, profile: pd.DataFrame) -> pd.DataFrame:
        def _stage(row: pd.Series) -> str:
            days = row.get("days_in_catalogue", 0) or 0
            u7 = row.get("units_7d", 0) or 0
            u30 = row.get("units_30d", 0) or 0
            u90 = row.get("units_90d", 0) or 0

            if days <= 30:
                return "NEW"
            # Compare recent vs older velocity
            rate_recent = u7 * (30 / 7) if u7 else 0  # annualise to 30d
            rate_mid = u30
            if rate_recent > rate_mid * 1.2:
                return "GROWTH"
            if rate_recent < rate_mid * 0.5 or (u90 > 0 and u7 == 0):
                return "DECLINING"
            return "MATURE"

        profile["lifecycle_stage"] = profile.apply(_stage, axis=1)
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

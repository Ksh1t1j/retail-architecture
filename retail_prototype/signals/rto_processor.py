"""
RTOCancelProcessor — per-customer and per-product reliability features.

Note: Olist uses "canceled" (not "cancelled") for order_status.
Late delivery is inferred when order_delivered_customer_date > order_estimated_delivery_date.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

try:
    from ..config import HIGH_CANCEL_THRESHOLD, HIGH_RTO_THRESHOLD
except ImportError:
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from config import HIGH_CANCEL_THRESHOLD, HIGH_RTO_THRESHOLD


class RTOCancelProcessor:
    """
    Computes reliability DataFrames for both users and products,
    plus a helper to featurise a single order for risk scoring.
    """

    def process(
        self, master_df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Parameters
        ----------
        master_df : pd.DataFrame
            Wide DataFrame from OlistDataLoader.build_master_df().

        Returns
        -------
        user_reliability_df, product_reliability_df
        """
        user_rel = self._build_user_reliability(master_df)
        product_rel = self._build_product_reliability(master_df)
        return user_rel, product_rel

    # ------------------------------------------------------------------
    # User reliability
    # ------------------------------------------------------------------

    def _build_user_reliability(self, df: pd.DataFrame) -> pd.DataFrame:
        grp = (
            df.groupby("customer_unique_id")
            .agg(
                total_orders=("order_id", "nunique"),
                canceled_orders=("is_canceled", "sum"),
                late_deliveries=("is_late_delivery", "sum"),
                boleto_orders=(
                    "payment_type",
                    lambda s: (s == "boleto").sum(),
                ),
            )
            .reset_index()
        )

        grp["cancel_rate"] = grp["canceled_orders"] / grp["total_orders"].clip(lower=1)
        grp["late_delivery_rate"] = grp["late_deliveries"] / grp["total_orders"].clip(lower=1)
        grp["boleto_rate"] = grp["boleto_orders"] / grp["total_orders"].clip(lower=1)

        # Composite reliability: lower cancel/late/boleto → higher score
        grp["reliability_score"] = (
            (1 - grp["cancel_rate"]) * 0.4
            + (1 - grp["late_delivery_rate"]) * 0.35
            + (1 - grp["boleto_rate"]) * 0.25
        ).clip(0, 1)

        grp["is_high_risk_user"] = (
            (grp["cancel_rate"] > HIGH_CANCEL_THRESHOLD)
            | (grp["late_delivery_rate"] > HIGH_RTO_THRESHOLD)
        )

        return grp[
            [
                "customer_unique_id",
                "cancel_rate",
                "late_delivery_rate",
                "boleto_rate",
                "reliability_score",
                "is_high_risk_user",
            ]
        ]

    # ------------------------------------------------------------------
    # Product reliability
    # ------------------------------------------------------------------

    def _build_product_reliability(self, df: pd.DataFrame) -> pd.DataFrame:
        grp = (
            df.groupby("product_id")
            .agg(
                total_orders=("order_id", "count"),
                canceled_orders=("is_canceled", "sum"),
                late_orders=("is_late_delivery", "sum"),
                low_score_orders=(
                    "review_score",
                    lambda s: (s <= 2).sum() if s.notna().any() else 0,
                ),
            )
            .reset_index()
        )

        grp["cancel_rate_product"] = grp["canceled_orders"] / grp["total_orders"].clip(lower=1)
        grp["on_time_rate"] = 1 - (grp["late_orders"] / grp["total_orders"].clip(lower=1))
        grp["low_score_rate"] = grp["low_score_orders"] / grp["total_orders"].clip(lower=1)

        # Proxy: review_score <= 2 used as return/RTO indicator
        grp["return_proxy_rate"] = grp["low_score_rate"]

        return grp[
            [
                "product_id",
                "cancel_rate_product",
                "on_time_rate",
                "low_score_rate",
                "return_proxy_rate",
            ]
        ]

    # ------------------------------------------------------------------
    # Single-order risk features
    # ------------------------------------------------------------------

    def compute_order_risk_features(self, row: Dict) -> Dict:
        """
        Compute risk features for a single order (as a dict).

        Suitable for real-time scoring before passing to CancellationRiskScorer.

        Parameters
        ----------
        row : dict
            Must contain keys: payment_type, price, freight_value,
            product_category_name_english, customer_state, order_month,
            order_dayofweek.

        Returns
        -------
        dict
            Feature dict ready for model.predict().
        """
        price = float(row.get("price", 0) or 0)
        freight = float(row.get("freight_value", 0) or 0)
        freight_ratio = freight / max(price, 1e-6)

        payment_type = str(row.get("payment_type", "credit_card"))
        is_boleto = int(payment_type == "boleto")
        is_voucher = int(payment_type == "voucher")
        is_debit = int(payment_type == "debit_card")

        features = {
            "price": price,
            "freight_value": freight,
            "freight_ratio": freight_ratio,
            "is_boleto": is_boleto,
            "is_voucher": is_voucher,
            "is_debit": is_debit,
            "order_month": int(row.get("order_month", 1) or 1),
            "order_dayofweek": int(row.get("order_dayofweek", 0) or 0),
        }
        return features

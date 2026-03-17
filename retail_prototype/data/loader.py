"""
OlistDataLoader — loads and joins all Olist CSV files into a master DataFrame.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

# Support both package-relative and direct execution
try:
    from ..config import DATA_DIR, OLIST_FILES
except ImportError:
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from config import DATA_DIR, OLIST_FILES


class OlistDataLoader:
    """
    Loads raw Olist CSV files and assembles a wide master DataFrame.

    Parameters
    ----------
    data_dir : str | Path, optional
        Directory containing the raw CSVs.  Defaults to config.DATA_DIR.
    """

    DATE_COLS = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]

    def __init__(self, data_dir: Optional[str | Path] = None) -> None:
        self.data_dir = Path(data_dir) if data_dir else DATA_DIR
        self._frames: Dict[str, pd.DataFrame] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_all(self) -> Dict[str, pd.DataFrame]:
        """Load every Olist CSV file and return a dict keyed by dataset name."""
        missing = [
            name
            for name, fname in OLIST_FILES.items()
            if not (self.data_dir / fname).exists()
        ]
        if missing:
            print(
                f"[OlistDataLoader] Missing files: {missing}. "
                "Run download_from_kaggle() first."
            )
            self.download_from_kaggle()

        frames: Dict[str, pd.DataFrame] = {}
        for name, fname in OLIST_FILES.items():
            fpath = self.data_dir / fname
            if not fpath.exists():
                print(f"[OlistDataLoader] WARNING: {fpath} still missing – skipping.")
                continue
            try:
                df = pd.read_csv(fpath, encoding="utf-8")
                frames[name] = df
                print(f"[OlistDataLoader] Loaded {name}: {df.shape}")
            except Exception as exc:
                print(f"[OlistDataLoader] ERROR loading {fpath}: {exc}")

        self._frames = frames
        return frames

    def build_master_df(self) -> pd.DataFrame:
        """
        Join all Olist tables into one wide DataFrame.

        Returns
        -------
        pd.DataFrame
            One row per (order_id × product_id).  Key columns:
            order_id, customer_unique_id, product_id,
            product_category_name_english, review_score,
            review_comment_message, payment_type, price,
            freight_value, order_status, order_purchase_timestamp,
            order_delivered_customer_date,
            order_estimated_delivery_date, customer_state.
        """
        if not self._frames:
            self.load_all()

        frames = self._frames

        # ------------------------------------------------------------------
        # 1. Orders
        # ------------------------------------------------------------------
        orders = frames["orders"].copy()
        for col in self.DATE_COLS:
            if col in orders.columns:
                orders[col] = pd.to_datetime(orders[col], errors="coerce")

        # ------------------------------------------------------------------
        # 2. Order items
        # ------------------------------------------------------------------
        items = frames["order_items"].copy()

        # ------------------------------------------------------------------
        # 3. Customers  (many customer_id → one customer_unique_id)
        # ------------------------------------------------------------------
        customers = frames["customers"][
            ["customer_id", "customer_unique_id", "customer_city",
             "customer_state", "customer_zip_code_prefix"]
        ].copy()

        # ------------------------------------------------------------------
        # 4. Products + category translation
        # ------------------------------------------------------------------
        products = frames["products"].copy()
        if "category_translation" in frames:
            cat_trans = frames["category_translation"].rename(
                columns={
                    "product_category_name": "product_category_name",
                    "product_category_name_english": "product_category_name_english",
                }
            )
            products = products.merge(cat_trans, on="product_category_name", how="left")
        else:
            products["product_category_name_english"] = products[
                "product_category_name"
            ]

        product_cols = [
            "product_id",
            "product_category_name",
            "product_category_name_english",
            "product_name_lenght",
            "product_description_lenght",
            "product_photos_qty",
            "product_weight_g",
            "product_length_cm",
            "product_height_cm",
            "product_width_cm",
        ]
        product_cols = [c for c in product_cols if c in products.columns]
        products = products[product_cols]

        # ------------------------------------------------------------------
        # 5. Reviews  (keep one review per order — highest score if dupes)
        # ------------------------------------------------------------------
        if "reviews" in frames:
            reviews = (
                frames["reviews"]
                .sort_values("review_score", ascending=False)
                .drop_duplicates(subset=["order_id"])
                [["order_id", "review_score", "review_comment_message"]]
                .copy()
            )
        else:
            reviews = pd.DataFrame(
                columns=["order_id", "review_score", "review_comment_message"]
            )

        # ------------------------------------------------------------------
        # 6. Payments  (aggregate to order level — take mode of payment_type)
        # ------------------------------------------------------------------
        if "payments" in frames:
            payments = frames["payments"].copy()
            # aggregate: sum payment_value, mode of payment_type
            pay_agg = payments.groupby("order_id").agg(
                payment_value=("payment_value", "sum"),
                payment_type=("payment_type", lambda s: s.mode().iloc[0] if len(s) > 0 else "unknown"),
            ).reset_index()
        else:
            pay_agg = pd.DataFrame(
                columns=["order_id", "payment_value", "payment_type"]
            )

        # ------------------------------------------------------------------
        # 7. Join everything
        # ------------------------------------------------------------------
        master = (
            items
            .merge(orders, on="order_id", how="left")
            .merge(customers, on="customer_id", how="left")
            .merge(products, on="product_id", how="left")
            .merge(reviews, on="order_id", how="left")
            .merge(pay_agg, on="order_id", how="left")
        )

        # ------------------------------------------------------------------
        # 8. Derived columns
        # ------------------------------------------------------------------
        master["freight_ratio"] = master["freight_value"] / (
            master["price"].replace(0, pd.NA)
        )
        master["total_order_value"] = master["price"] + master["freight_value"]

        # Delivery delay (positive = late)
        master["delivery_delay_days"] = (
            master["order_delivered_customer_date"]
            - master["order_estimated_delivery_date"]
        ).dt.days

        master["is_late_delivery"] = master["delivery_delay_days"] > 0
        master["is_canceled"] = master["order_status"] == "canceled"

        # Actual delivery time in days
        master["actual_delivery_days"] = (
            master["order_delivered_customer_date"]
            - master["order_purchase_timestamp"]
        ).dt.days

        # Fill missing English category names
        if "product_category_name_english" not in master.columns:
            master["product_category_name_english"] = master.get(
                "product_category_name", "unknown"
            )
        master["product_category_name_english"] = (
            master["product_category_name_english"].fillna("unknown")
        )

        print(
            f"[OlistDataLoader] Master DataFrame: {master.shape[0]:,} rows, "
            f"{master.shape[1]} columns"
        )
        return master

    def download_from_kaggle(self) -> None:
        """Use kaggle CLI to download the Olist dataset if CSVs are missing."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        print("[OlistDataLoader] Downloading Olist dataset from Kaggle…")
        try:
            subprocess.run(
                [
                    "kaggle", "datasets", "download",
                    "-d", "olistbr/brazilian-ecommerce",
                    "-p", str(self.data_dir),
                    "--unzip",
                ],
                check=True,
            )
            print("[OlistDataLoader] Download complete.")
        except FileNotFoundError:
            print(
                "[OlistDataLoader] 'kaggle' CLI not found. "
                "Install it with: pip install kaggle\n"
                "Then configure ~/.kaggle/kaggle.json with your API credentials."
            )
        except subprocess.CalledProcessError as exc:
            print(f"[OlistDataLoader] Kaggle download failed: {exc}")

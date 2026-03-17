"""
Configuration for the Retail ML Prototype.
All paths, API endpoints, and thresholds are centralised here.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).parent
DATA_DIR: Path = BASE_DIR / "data" / "raw"
PROCESSED_DIR: Path = BASE_DIR / "data" / "processed"
MODELS_DIR: Path = BASE_DIR / "models" / "saved"

# Ensure directories exist at import time
for _d in (DATA_DIR, PROCESSED_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# External APIs
# ---------------------------------------------------------------------------
GDELT_API: str = "https://api.gdeltproject.org/api/v2/doc/doc"
OPEN_METEO_API: str = "https://api.open-meteo.com/v1/forecast"
NEWSAPI_BASE: str = "https://newsapi.org/v2/everything"
NEWSAPI_KEY: str = os.getenv("NEWSAPI_KEY", "")

# ---------------------------------------------------------------------------
# Geography
# ---------------------------------------------------------------------------
SAO_PAULO_LAT: float = -23.5505
SAO_PAULO_LON: float = -46.6333

# ---------------------------------------------------------------------------
# Business thresholds
# ---------------------------------------------------------------------------
HIGH_RTO_THRESHOLD: float = 0.15       # cancel / total orders ratio
HIGH_CANCEL_THRESHOLD: float = 0.20    # order-level cancellation rate
MIN_MARGIN_PCT: float = 0.12           # minimum acceptable margin
CHURN_DAYS: int = 180                  # days without order → churned
LATE_DELIVERY_EXTRA_DAYS: int = 2      # grace period before flagging late

# ---------------------------------------------------------------------------
# Model hyper-parameters
# ---------------------------------------------------------------------------
ALS_FACTORS: int = 50
ALS_ITERATIONS: int = 20
ALS_REGULARIZATION: float = 0.01
LGBM_N_ESTIMATORS: int = 300
LGBM_LEARNING_RATE: float = 0.05
LGBM_NUM_LEAVES: int = 31
TRAIN_SPLIT_RATIO: float = 0.80        # first 80% of dates for training

# Hybrid recommender weighting
CF_WEIGHT: float = 0.70
CONTENT_WEIGHT: float = 0.30

# ---------------------------------------------------------------------------
# Category → event keyword mapping
# ---------------------------------------------------------------------------
CATEGORY_EVENT_MAP: Dict[str, str] = {
    "kitchen_appliances": "SUPPLY_SHOCK",
    "housewares": "SUPPLY_SHOCK",
    "small_appliances": "SUPPLY_SHOCK",
    "bed_bath_table": "WEATHER",
    "sports_leisure": "WEATHER",
    "luggage_accessories": "WEATHER",
    "garden_tools": "WEATHER",
    "toys": "FESTIVAL",
    "electronics": "FESTIVAL",
    "perfumery": "FESTIVAL",
    "computers": "COMPETITOR",
    "watches_gifts": "COMPETITOR",
}

# ---------------------------------------------------------------------------
# Olist CSV file names (relative to DATA_DIR)
# ---------------------------------------------------------------------------
OLIST_FILES: Dict[str, str] = {
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "products": "olist_products_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

# ---------------------------------------------------------------------------
# Dataclass wrapper (for IDE type-checking convenience)
# ---------------------------------------------------------------------------
@dataclass
class Config:
    data_dir: Path = field(default_factory=lambda: DATA_DIR)
    processed_dir: Path = field(default_factory=lambda: PROCESSED_DIR)
    models_dir: Path = field(default_factory=lambda: MODELS_DIR)
    gdelt_api: str = GDELT_API
    open_meteo_api: str = OPEN_METEO_API
    newsapi_key: str = NEWSAPI_KEY
    sao_paulo_lat: float = SAO_PAULO_LAT
    sao_paulo_lon: float = SAO_PAULO_LON
    high_rto_threshold: float = HIGH_RTO_THRESHOLD
    high_cancel_threshold: float = HIGH_CANCEL_THRESHOLD
    min_margin_pct: float = MIN_MARGIN_PCT
    churn_days: int = CHURN_DAYS
    category_event_map: Dict[str, str] = field(default_factory=lambda: CATEGORY_EVENT_MAP)


# Default singleton
cfg = Config()

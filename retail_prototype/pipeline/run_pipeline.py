"""
RunPipeline — end-to-end orchestration for the Olist retail ML prototype.

Usage (from retail_prototype/ directory):
    python -m pipeline.run_pipeline --data-dir data/raw

Or import and call programmatically:
    from pipeline.run_pipeline import RunPipeline
    results = RunPipeline().run("data/raw")
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd

# Support both package and direct execution
try:
    from ..data.loader import OlistDataLoader
    from ..models.demand_forecaster import DemandForecaster
    from ..models.recommender import HybridRecommender
    from ..models.rto_scorer import CancellationRiskScorer
    from ..profiles.product_profile import ProductProfileBuilder
    from ..profiles.user_profile import UserProfileBuilder
    from ..signals.review_processor import ReviewProcessor
    from ..signals.rto_processor import RTOCancelProcessor
    from ..config import MODELS_DIR, PROCESSED_DIR
except ImportError:
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from data.loader import OlistDataLoader
    from models.demand_forecaster import DemandForecaster
    from models.recommender import HybridRecommender
    from models.rto_scorer import CancellationRiskScorer
    from profiles.product_profile import ProductProfileBuilder
    from profiles.user_profile import UserProfileBuilder
    from signals.review_processor import ReviewProcessor
    from signals.rto_processor import RTOCancelProcessor
    from config import MODELS_DIR, PROCESSED_DIR


class RunPipeline:
    """
    Orchestrates the full retail ML pipeline:
    1. Load data
    2. Build profiles
    3. Process signals
    4. Train models
    5. Save artefacts
    """

    def run(self, data_dir: str | Path = "data/raw") -> Dict[str, Any]:
        t0 = time.time()
        print("=" * 60)
        print("  Retail ML Pipeline — Start")
        print("=" * 60)

        # ------------------------------------------------------------------
        # 1. Load data
        # ------------------------------------------------------------------
        print("\n[1/5] Loading data …")
        loader = OlistDataLoader(data_dir)
        master_df = loader.build_master_df()

        # ------------------------------------------------------------------
        # 2. Build profiles
        # ------------------------------------------------------------------
        print("\n[2/5] Building user and product profiles …")
        user_profiles = UserProfileBuilder(master_df).build_all_profiles()
        product_profiles = ProductProfileBuilder(master_df).build_all_profiles()

        # ------------------------------------------------------------------
        # 3. Process signals
        # ------------------------------------------------------------------
        print("\n[3/5] Processing signals …")
        review_df = ReviewProcessor().process_reviews(master_df)
        user_reliability, product_reliability = RTOCancelProcessor().process(master_df)

        # ------------------------------------------------------------------
        # 4. Train models
        # ------------------------------------------------------------------
        print("\n[4/5] Training models …")

        forecaster = DemandForecaster()
        forecaster.train(master_df)

        recommender = HybridRecommender()
        recommender.train(master_df, product_profiles)

        rto_scorer = CancellationRiskScorer()
        rto_scorer.train(master_df)

        # ------------------------------------------------------------------
        # 5. Save artefacts
        # ------------------------------------------------------------------
        print("\n[5/5] Saving artefacts …")
        self._save_artifacts(
            user_profiles=user_profiles,
            product_profiles=product_profiles,
            user_reliability=user_reliability,
            product_reliability=product_reliability,
            forecaster=forecaster,
            recommender=recommender,
            rto_scorer=rto_scorer,
        )

        elapsed = time.time() - t0
        print(f"\n{'=' * 60}")
        print(f"  Pipeline complete in {elapsed:.1f}s")
        print(f"{'=' * 60}\n")

        return {
            "user_profiles": user_profiles,
            "product_profiles": product_profiles,
            "user_reliability": user_reliability,
            "product_reliability": product_reliability,
            "forecaster": forecaster,
            "recommender": recommender,
            "rto_scorer": rto_scorer,
        }

    # ------------------------------------------------------------------
    # Save helpers
    # ------------------------------------------------------------------

    def _save_artifacts(
        self,
        user_profiles: pd.DataFrame,
        product_profiles: pd.DataFrame,
        user_reliability: pd.DataFrame,
        product_reliability: pd.DataFrame,
        forecaster: DemandForecaster,
        recommender: HybridRecommender,
        rto_scorer: CancellationRiskScorer,
    ) -> None:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

        # DataFrames as parquet for fast reload
        user_profiles.to_parquet(PROCESSED_DIR / "user_profiles.parquet", index=False)
        product_profiles.to_parquet(PROCESSED_DIR / "product_profiles.parquet", index=False)
        user_reliability.to_parquet(PROCESSED_DIR / "user_reliability.parquet", index=False)
        product_reliability.to_parquet(PROCESSED_DIR / "product_reliability.parquet", index=False)

        print(f"  Saved DataFrames to {PROCESSED_DIR}")

        forecaster.save()
        recommender.save()
        rto_scorer.save()


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Olist retail ML pipeline end-to-end."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/raw",
        help="Directory containing raw Olist CSV files (default: data/raw).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    RunPipeline().run(data_dir=args.data_dir)

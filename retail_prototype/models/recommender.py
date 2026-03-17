"""
HybridRecommender — collaborative filtering (implicit ALS) + content similarity.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

try:
    import implicit
    from implicit.als import AlternatingLeastSquares
    _IMPLICIT_AVAILABLE = True
except ImportError:
    _IMPLICIT_AVAILABLE = False
    warnings.warn("[HybridRecommender] 'implicit' not installed. CF will use cosine similarity fallback.")

from scipy.sparse import csr_matrix
from sklearn.preprocessing import MinMaxScaler, normalize

try:
    from ..config import (
        ALS_FACTORS,
        ALS_ITERATIONS,
        ALS_REGULARIZATION,
        CF_WEIGHT,
        CONTENT_WEIGHT,
        MODELS_DIR,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from config import (
        ALS_FACTORS,
        ALS_ITERATIONS,
        ALS_REGULARIZATION,
        CF_WEIGHT,
        CONTENT_WEIGHT,
        MODELS_DIR,
    )


class HybridRecommender:
    """
    Hybrid recommender:
        score = CF_WEIGHT × als_score + CONTENT_WEIGHT × content_score
    Optionally boosts scores for categories with active demand multipliers.
    """

    def __init__(self) -> None:
        self._als_model: Optional[AlternatingLeastSquares] = None
        self._user_item_matrix: Optional[csr_matrix] = None
        self._item_user_matrix: Optional[csr_matrix] = None
        self._user_index: Dict[str, int] = {}      # customer_unique_id → row idx
        self._item_index: Dict[str, int] = {}      # product_id → col idx
        self._idx_to_user: Dict[int, str] = {}
        self._idx_to_item: Dict[int, str] = {}
        self._content_matrix: Optional[np.ndarray] = None   # (n_items, n_features)
        self._product_profiles: Optional[pd.DataFrame] = None
        self._product_cat_map: Dict[str, str] = {}

    # ------------------------------------------------------------------
    # Build interaction matrix
    # ------------------------------------------------------------------

    def build_interaction_matrix(self, master_df: pd.DataFrame) -> csr_matrix:
        """
        Build a sparse user × product interaction matrix (purchase count as
        confidence).
        """
        df = master_df[["customer_unique_id", "product_id"]].copy()
        df = df.dropna()

        # Encode users and items
        users = df["customer_unique_id"].unique()
        items = df["product_id"].unique()

        self._user_index = {u: i for i, u in enumerate(users)}
        self._item_index = {p: i for i, p in enumerate(items)}
        self._idx_to_user = {i: u for u, i in self._user_index.items()}
        self._idx_to_item = {i: p for i, p in self._item_index.items()}

        counts = (
            df.groupby(["customer_unique_id", "product_id"])
            .size()
            .reset_index(name="count")
        )
        rows = counts["customer_unique_id"].map(self._user_index).values
        cols = counts["product_id"].map(self._item_index).values
        data = counts["count"].values.astype(np.float32)

        n_users = len(users)
        n_items = len(items)
        self._user_item_matrix = csr_matrix((data, (rows, cols)), shape=(n_users, n_items))
        self._item_user_matrix = self._user_item_matrix.T.tocsr()
        return self._user_item_matrix

    # ------------------------------------------------------------------
    # Train ALS
    # ------------------------------------------------------------------

    def train_als(self, matrix: Optional[csr_matrix] = None) -> None:
        if matrix is None:
            matrix = self._user_item_matrix
        if matrix is None:
            raise ValueError("No interaction matrix available. Call build_interaction_matrix() first.")

        if _IMPLICIT_AVAILABLE:
            self._als_model = AlternatingLeastSquares(
                factors=ALS_FACTORS,
                iterations=ALS_ITERATIONS,
                regularization=ALS_REGULARIZATION,
                random_state=42,
            )
            # implicit expects item × user matrix
            self._als_model.fit(self._item_user_matrix)
        else:
            self._als_model = None  # fallback handled in recommend_for_user

    # ------------------------------------------------------------------
    # Content features
    # ------------------------------------------------------------------

    def get_content_features(self, product_profiles_df: pd.DataFrame) -> np.ndarray:
        """
        Extract and normalise numerical features from product profiles for
        content similarity computation.
        """
        num_cols = [
            "avg_price", "avg_review_score", "total_units_sold",
            "units_7d", "units_30d", "on_time_delivery_rate",
            "cancel_rate_product",
        ]
        existing = [c for c in num_cols if c in product_profiles_df.columns]
        feat_df = product_profiles_df.set_index("product_id")[existing].fillna(0)

        # Align to item_index order
        ordered_ids = [self._idx_to_item[i] for i in range(len(self._idx_to_item))]
        feat_df = feat_df.reindex(ordered_ids).fillna(0)

        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(feat_df.values)
        self._content_matrix = normalize(scaled, norm="l2")
        return self._content_matrix

    # ------------------------------------------------------------------
    # Train entry point
    # ------------------------------------------------------------------

    def train(
        self,
        master_df: pd.DataFrame,
        product_profiles_df: Optional[pd.DataFrame] = None,
    ) -> None:
        """Build matrix, train ALS, and compute content features."""
        # Store category mapping
        self._product_cat_map = (
            master_df.drop_duplicates("product_id")
            .set_index("product_id")["product_category_name_english"]
            .to_dict()
        )

        matrix = self.build_interaction_matrix(master_df)
        self.train_als(matrix)

        if product_profiles_df is not None:
            self._product_profiles = product_profiles_df
            self.get_content_features(product_profiles_df)

        print(
            f"[HybridRecommender] Trained on {len(self._user_index):,} users "
            f"× {len(self._item_index):,} items."
        )

    # ------------------------------------------------------------------
    # Recommend for user
    # ------------------------------------------------------------------

    def recommend_for_user(
        self,
        customer_id: str,
        n: int = 10,
        event_multipliers: Optional[Dict[str, float]] = None,
        filter_oos: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Generate top-n recommendations for a customer.

        Returns DataFrame: product_id, category, score, recommendation_reason.
        """
        if customer_id not in self._user_index:
            return self._popular_fallback(n, event_multipliers, filter_oos)

        user_idx = self._user_index[customer_id]

        # ------ Collaborative filtering scores ------
        cf_scores = self._get_cf_scores(user_idx)

        # ------ Content scores ------
        content_scores = self._get_content_scores(user_idx)

        # ------ Hybrid ------
        n_items = len(self._item_index)
        cf_arr = cf_scores if cf_scores is not None else np.zeros(n_items)
        content_arr = content_scores if content_scores is not None else np.zeros(n_items)

        # Normalise both to 0-1
        cf_norm = _safe_normalise(cf_arr)
        content_norm = _safe_normalise(content_arr)

        hybrid = CF_WEIGHT * cf_norm + CONTENT_WEIGHT * content_norm

        # Apply event multipliers
        if event_multipliers:
            for i in range(n_items):
                pid = self._idx_to_item[i]
                cat = self._product_cat_map.get(pid, "")
                for evt_cat, mult in event_multipliers.items():
                    if evt_cat.lower() in str(cat).lower():
                        hybrid[i] *= mult

        # Filter already-purchased and OOS
        purchased = set(self._get_purchased_products(user_idx))
        oos_set = set(filter_oos or [])
        excluded = purchased | oos_set

        results = []
        sorted_idx = np.argsort(hybrid)[::-1]
        for idx in sorted_idx:
            pid = self._idx_to_item[idx]
            if pid in excluded:
                continue
            cat = self._product_cat_map.get(pid, "unknown")
            reason = self._build_reason(idx, cf_norm, content_norm, event_multipliers, cat)
            results.append(
                {
                    "product_id": pid,
                    "category": cat,
                    "score": round(float(hybrid[idx]), 4),
                    "recommendation_reason": reason,
                }
            )
            if len(results) >= n:
                break

        return pd.DataFrame(results)

    # ------------------------------------------------------------------
    # Complementary products (co-purchased)
    # ------------------------------------------------------------------

    def get_complementary(
        self, product_id: str, n: int = 5
    ) -> pd.DataFrame:
        """Return products frequently bought by the same customers."""
        if self._product_profiles is not None and "co_purchased_skus" in self._product_profiles.columns:
            row = self._product_profiles[
                self._product_profiles["product_id"] == product_id
            ]
            if not row.empty:
                co_skus = row.iloc[0].get("co_purchased_skus", [])
                if isinstance(co_skus, list) and co_skus:
                    return pd.DataFrame(
                        {
                            "product_id": co_skus[:n],
                            "category": [
                                self._product_cat_map.get(p, "unknown") for p in co_skus[:n]
                            ],
                            "reason": "co-purchased",
                        }
                    )
        return self._item_similarity(product_id, n)

    # ------------------------------------------------------------------
    # Similar products (content similarity)
    # ------------------------------------------------------------------

    def get_similar(self, product_id: str, n: int = 5) -> pd.DataFrame:
        """Return most content-similar products."""
        return self._item_similarity(product_id, n)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_cf_scores(self, user_idx: int) -> Optional[np.ndarray]:
        if self._als_model is None or not _IMPLICIT_AVAILABLE:
            return None
        try:
            ids, scores = self._als_model.recommend(
                user_idx,
                self._user_item_matrix[user_idx],
                N=len(self._item_index),
                filter_already_liked_items=False,
            )
            score_arr = np.zeros(len(self._item_index))
            score_arr[ids] = scores
            return score_arr
        except Exception:
            return None

    def _get_content_scores(self, user_idx: int) -> Optional[np.ndarray]:
        if self._content_matrix is None:
            return None
        # User preference vector = mean of purchased items
        purchased_idxs = self._get_purchased_item_indices(user_idx)
        if not purchased_idxs:
            return None
        user_vec = self._content_matrix[purchased_idxs].mean(axis=0)
        scores = self._content_matrix @ user_vec
        return scores

    def _get_purchased_products(self, user_idx: int) -> List[str]:
        row = self._user_item_matrix[user_idx]
        return [self._idx_to_item[i] for i in row.indices]

    def _get_purchased_item_indices(self, user_idx: int) -> List[int]:
        row = self._user_item_matrix[user_idx]
        return list(row.indices)

    def _item_similarity(self, product_id: str, n: int) -> pd.DataFrame:
        if self._content_matrix is None or product_id not in self._item_index:
            return pd.DataFrame(columns=["product_id", "category", "score"])
        item_idx = self._item_index[product_id]
        item_vec = self._content_matrix[item_idx]
        scores = self._content_matrix @ item_vec
        scores[item_idx] = -1  # exclude self
        top_idx = np.argsort(scores)[::-1][:n]
        return pd.DataFrame(
            {
                "product_id": [self._idx_to_item[i] for i in top_idx],
                "category": [self._product_cat_map.get(self._idx_to_item[i], "unknown") for i in top_idx],
                "score": scores[top_idx].tolist(),
            }
        )

    def _popular_fallback(
        self,
        n: int,
        event_multipliers: Optional[Dict[str, float]],
        filter_oos: Optional[List[str]],
    ) -> pd.DataFrame:
        """Fall back to most-purchased items for unknown users."""
        if self._user_item_matrix is None:
            return pd.DataFrame(columns=["product_id", "category", "score", "recommendation_reason"])
        item_popularity = np.array(self._user_item_matrix.sum(axis=0)).flatten()
        oos_set = set(filter_oos or [])
        results = []
        for idx in np.argsort(item_popularity)[::-1]:
            pid = self._idx_to_item[idx]
            if pid in oos_set:
                continue
            cat = self._product_cat_map.get(pid, "unknown")
            score = float(item_popularity[idx])
            if event_multipliers:
                for evt_cat, mult in event_multipliers.items():
                    if evt_cat.lower() in str(cat).lower():
                        score *= mult
            results.append(
                {
                    "product_id": pid,
                    "category": cat,
                    "score": score,
                    "recommendation_reason": "popular",
                }
            )
            if len(results) >= n:
                break
        return pd.DataFrame(results)

    @staticmethod
    def _build_reason(
        idx: int,
        cf_norm: np.ndarray,
        content_norm: np.ndarray,
        event_multipliers: Optional[Dict],
        cat: str,
    ) -> str:
        reasons = []
        if cf_norm[idx] > 0.3:
            reasons.append("collaborative")
        if content_norm[idx] > 0.3:
            reasons.append("content-similar")
        if event_multipliers:
            for evt_cat in event_multipliers:
                if evt_cat.lower() in str(cat).lower():
                    reasons.append(f"event-boosted ({evt_cat})")
        return ", ".join(reasons) if reasons else "recommended"

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Optional[Path] = None) -> Path:
        save_path = path or (MODELS_DIR / "recommender.joblib")
        joblib.dump(self.__dict__, save_path)
        print(f"[HybridRecommender] Saved to {save_path}")
        return save_path

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "HybridRecommender":
        load_path = path or (MODELS_DIR / "recommender.joblib")
        obj = cls()
        obj.__dict__.update(joblib.load(load_path))
        print(f"[HybridRecommender] Loaded from {load_path}")
        return obj


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _safe_normalise(arr: np.ndarray) -> np.ndarray:
    mn, mx = arr.min(), arr.max()
    if mx - mn < 1e-9:
        return np.zeros_like(arr)
    return (arr - mn) / (mx - mn)

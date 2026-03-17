"""
CancellationRiskScorer — binary classifier predicting order cancellation probability.

Uses order_status == 'canceled' as the positive class.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

try:
    from ..config import HIGH_CANCEL_THRESHOLD, MODELS_DIR
except ImportError:
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from config import HIGH_CANCEL_THRESHOLD, MODELS_DIR


class CancellationRiskScorer:
    """
    Trains a gradient boosting classifier to predict order cancellation.

    Attributes available after training:
        _model  — sklearn GradientBoostingClassifier
        _encoders — dict of LabelEncoders per categorical feature
        _feature_cols — list of feature column names
    """

    RISK_TIERS = {
        "LOW": (0.0, 0.10),
        "MEDIUM": (0.10, 0.25),
        "HIGH": (0.25, 1.01),
    }

    ACTIONS_BY_TIER = {
        "LOW": ["Proceed normally"],
        "MEDIUM": [
            "Send order confirmation SMS",
            "Flag for fulfillment priority",
        ],
        "HIGH": [
            "Require payment confirmation",
            "Add to watchlist",
            "Consider pre-cancellation outreach",
        ],
    }

    def __init__(self) -> None:
        self._model: Optional[GradientBoostingClassifier] = None
        self._encoders: Dict[str, LabelEncoder] = {}
        self._feature_cols: List[str] = []
        self._test_X: Optional[pd.DataFrame] = None
        self._test_y: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Feature preparation
    # ------------------------------------------------------------------

    def prepare_features(self, master_df: pd.DataFrame) -> pd.DataFrame:
        """
        Build feature matrix from master_df.

        Features: payment_type_encoded, price, freight_value,
        product_category_encoded, customer_state_encoded,
        freight_ratio, order_month, order_dayofweek.
        Target: is_canceled.
        """
        df = master_df.copy()

        # Target
        df["is_canceled"] = (df["order_status"] == "canceled").astype(int)

        # Categorical encodings
        for col in ["payment_type", "product_category_name_english", "customer_state"]:
            enc_col = f"{col}_encoded"
            if col not in df.columns:
                df[col] = "unknown"
            df[col] = df[col].fillna("unknown").astype(str)
            enc = LabelEncoder()
            df[enc_col] = enc.fit_transform(df[col])
            self._encoders[col] = enc

        # Numeric features
        df["price"] = df["price"].fillna(0).astype(float)
        df["freight_value"] = df["freight_value"].fillna(0).astype(float)
        df["freight_ratio"] = df["freight_value"] / df["price"].clip(lower=1e-6)
        df["order_month"] = df["order_purchase_timestamp"].dt.month.fillna(1).astype(int)
        df["order_dayofweek"] = df["order_purchase_timestamp"].dt.dayofweek.fillna(0).astype(int)

        self._feature_cols = [
            "payment_type_encoded",
            "price",
            "freight_value",
            "product_category_name_english_encoded",
            "customer_state_encoded",
            "freight_ratio",
            "order_month",
            "order_dayofweek",
        ]

        return df[self._feature_cols + ["is_canceled"]].dropna()

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, master_df: pd.DataFrame) -> None:
        """Train on 80% of data, hold out 20% for evaluation."""
        features_df = self.prepare_features(master_df)

        X = features_df[self._feature_cols].values
        y = features_df["is_canceled"].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )

        self._model = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=4,
            subsample=0.8,
            random_state=42,
        )
        self._model.fit(X_train, y_train)
        self._test_X = pd.DataFrame(X_test, columns=self._feature_cols)
        self._test_y = y_test

        metrics = self.evaluate()
        print(
            f"[CancellationRiskScorer] Trained. "
            f"Precision={metrics['precision']:.3f}, "
            f"Recall={metrics['recall']:.3f}, "
            f"AUC-ROC={metrics['auc_roc']:.3f}"
        )

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def score_order(self, features: Dict) -> Dict:
        """
        Score a single order.

        Parameters
        ----------
        features : dict
            Keys matching self._feature_cols (raw, before encoding).
            Accepts: payment_type, price, freight_value,
            product_category_name_english, customer_state,
            order_month, order_dayofweek.

        Returns
        -------
        dict
            cancel_prob (float), risk_tier (str), actions (List[str]).
        """
        if self._model is None:
            raise RuntimeError("Model not trained. Call train() first.")

        row: Dict = {}
        for col in ["payment_type", "product_category_name_english", "customer_state"]:
            enc_col = f"{col}_encoded"
            raw_val = str(features.get(col, "unknown"))
            enc = self._encoders.get(col)
            if enc is not None:
                try:
                    row[enc_col] = int(enc.transform([raw_val])[0])
                except ValueError:
                    # Unseen category → use 0
                    row[enc_col] = 0
            else:
                row[enc_col] = 0

        price = float(features.get("price", 0) or 0)
        freight = float(features.get("freight_value", 0) or 0)
        row["price"] = price
        row["freight_value"] = freight
        row["freight_ratio"] = freight / max(price, 1e-6)
        row["order_month"] = int(features.get("order_month", 1) or 1)
        row["order_dayofweek"] = int(features.get("order_dayofweek", 0) or 0)

        X = pd.DataFrame([row])[self._feature_cols].fillna(0)
        cancel_prob = float(self._model.predict_proba(X)[0, 1])

        tier = "LOW"
        for t, (lo, hi) in self.RISK_TIERS.items():
            if lo <= cancel_prob < hi:
                tier = t
                break

        return {
            "cancel_prob": round(cancel_prob, 4),
            "risk_tier": tier,
            "actions": self.ACTIONS_BY_TIER[tier],
        }

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self) -> Dict[str, float]:
        """Return precision, recall, AUC-ROC on the test set."""
        if self._model is None or self._test_X is None:
            return {"precision": np.nan, "recall": np.nan, "auc_roc": np.nan}

        preds = self._model.predict(self._test_X.values)
        proba = self._model.predict_proba(self._test_X.values)[:, 1]
        y = self._test_y

        try:
            auc = float(roc_auc_score(y, proba))
        except ValueError:
            auc = np.nan

        return {
            "precision": float(precision_score(y, preds, zero_division=0)),
            "recall": float(recall_score(y, preds, zero_division=0)),
            "auc_roc": auc,
        }

    # ------------------------------------------------------------------
    # Feature importance
    # ------------------------------------------------------------------

    def get_feature_importance(self) -> pd.DataFrame:
        if self._model is None:
            raise RuntimeError("Model not trained.")
        importances = self._model.feature_importances_
        return (
            pd.DataFrame(
                {"feature": self._feature_cols, "importance": importances}
            )
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Optional[Path] = None) -> Path:
        save_path = path or (MODELS_DIR / "rto_scorer.joblib")
        joblib.dump(
            {
                "model": self._model,
                "encoders": self._encoders,
                "feature_cols": self._feature_cols,
            },
            save_path,
        )
        print(f"[CancellationRiskScorer] Saved to {save_path}")
        return save_path

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "CancellationRiskScorer":
        load_path = path or (MODELS_DIR / "rto_scorer.joblib")
        data = joblib.load(load_path)
        obj = cls()
        obj._model = data["model"]
        obj._encoders = data["encoders"]
        obj._feature_cols = data["feature_cols"]
        print(f"[CancellationRiskScorer] Loaded from {load_path}")
        return obj

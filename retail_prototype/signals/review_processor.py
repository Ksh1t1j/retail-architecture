"""
ReviewProcessor — VADER sentiment + aspect scoring on Olist review comments.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _VADER_AVAILABLE = True
except ImportError:
    _VADER_AVAILABLE = False
    print("[ReviewProcessor] WARNING: vaderSentiment not installed. Sentiment will be NaN.")


# ---------------------------------------------------------------------------
# Aspect keywords (Portuguese + English)
# ---------------------------------------------------------------------------
class AspectKeywords:
    quality: List[str] = [
        "qualidade", "ótimo", "excelente", "péssimo", "ruim", "horrível",
        "quality", "great", "excellent", "bad", "terrible", "good", "poor",
        "fragil", "durável", "resistente", "quebrou", "defeito",
    ]
    delivery: List[str] = [
        "entrega", "prazo", "rápido", "atrasou", "demorou", "chegou",
        "delivery", "fast", "late", "delayed", "arrived", "shipping",
        "frete", "transportadora", "correios",
    ]
    value: List[str] = [
        "preço", "valor", "caro", "barato", "custo", "benefício",
        "price", "expensive", "cheap", "worth", "value", "overpriced",
        "justo", "cobrado", "paguei",
    ]


def _keyword_score(text: str, keywords: List[str]) -> float:
    """Count keyword hits and return a normalised 0–1 score."""
    if not text or pd.isna(text):
        return 0.0
    text_lower = text.lower()
    hits = sum(1 for kw in keywords if kw in text_lower)
    return min(hits / max(len(keywords) * 0.2, 1), 1.0)


class ReviewProcessor:
    """
    Adds sentiment and aspect scores to a review DataFrame.

    Parameters
    ----------
    min_compound : float
        VADER compound threshold below which a review is flagged as a complaint.
    """

    COMPLAINT_THRESHOLD: float = -0.3

    def __init__(self, complaint_threshold: float = COMPLAINT_THRESHOLD) -> None:
        self.complaint_threshold = complaint_threshold
        self._analyzer = SentimentIntensityAnalyzer() if _VADER_AVAILABLE else None

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def process_reviews(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Enrich a DataFrame that contains review_comment_message and review_score
        with sentiment + aspect columns.

        Parameters
        ----------
        df : pd.DataFrame
            Can be either the raw reviews DataFrame or master_df (must have
            the review_comment_message column).

        Returns
        -------
        pd.DataFrame
            Same rows with additional columns:
            compound_score, sentiment_label, aspect_quality_score,
            aspect_delivery_score, aspect_value_score, has_complaint.
        """
        out = df.copy()
        texts = out.get("review_comment_message", pd.Series(dtype=str))

        if self._analyzer is not None:
            compound_scores = texts.apply(self._vader_compound)
        else:
            compound_scores = pd.Series(np.nan, index=out.index)

        out["compound_score"] = compound_scores
        out["sentiment_label"] = compound_scores.apply(self._label)
        out["aspect_quality_score"] = texts.apply(
            lambda t: _keyword_score(t, AspectKeywords.quality)
        )
        out["aspect_delivery_score"] = texts.apply(
            lambda t: _keyword_score(t, AspectKeywords.delivery)
        )
        out["aspect_value_score"] = texts.apply(
            lambda t: _keyword_score(t, AspectKeywords.value)
        )
        out["has_complaint"] = compound_scores < self.complaint_threshold

        return out

    # ------------------------------------------------------------------
    # Per-review aggregation helpers
    # ------------------------------------------------------------------

    def aggregate_by_product(self, processed_df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate processed reviews to product level."""
        return (
            processed_df.groupby("product_id")
            .agg(
                avg_compound=("compound_score", "mean"),
                complaint_rate=("has_complaint", "mean"),
                avg_quality_score=("aspect_quality_score", "mean"),
                avg_delivery_score=("aspect_delivery_score", "mean"),
                avg_value_score=("aspect_value_score", "mean"),
                review_count=("compound_score", "count"),
            )
            .reset_index()
        )

    def aggregate_by_customer(self, processed_df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate processed reviews to customer_unique_id level."""
        return (
            processed_df.groupby("customer_unique_id")
            .agg(
                avg_compound=("compound_score", "mean"),
                complaint_rate=("has_complaint", "mean"),
            )
            .reset_index()
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _vader_compound(self, text: str) -> float:
        if pd.isna(text) or str(text).strip() == "":
            return np.nan
        return self._analyzer.polarity_scores(str(text))["compound"]

    @staticmethod
    def _label(score: float) -> str:
        if pd.isna(score):
            return "neutral"
        if score >= 0.05:
            return "positive"
        if score <= -0.05:
            return "negative"
        return "neutral"

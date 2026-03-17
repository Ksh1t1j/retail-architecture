"""
NLP Review Processing Pipeline
================================
Transforms raw review text → structured ProductReviewIntelligence.

Pipeline stages:
  1. Ingestion    — stream raw reviews from Kafka / batch from Gold layer
  2. Preprocessing— clean, language-detect, de-duplicate
  3. ABSA         — Aspect-Based Sentiment Analysis (per-aspect scores)
  4. Use-case extraction — what is the reviewer using it for?
  5. Fake detection — burst analysis + reviewer graph + text signals
  6. Aggregation  — roll up into ProductReviewIntelligence per SKU
  7. Trend        — compare 30d rolling window vs prior 30d
  8. Write        — push to Feature Store (offline) + cache (online)

In production:
  • ABSA model: fine-tuned RoBERTa / DeBERTa on retail review data
    (or Llama/Mistral for zero-shot on less common categories)
  • Runs as Spark Structured Streaming job (one record per review)
  • Aggregation runs nightly as Spark batch job
  • Fake detection uses a separate gradient-boosted classifier

This module provides a *rule-based + keyword fallback* version that works
without a GPU and illustrates the logic clearly.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Tuple

from .behavioral_signals_schema import (
    AspectSentimentScore,
    ProductFulfillmentSignals,
    ProductReviewIntelligence,
    TrendDir,
)


# ─────────────────────────────────────────────────────────────────────────────
# Aspect Lexicon
# For each aspect: positive and negative keyword sets.
# In production: replaced by a fine-tuned ABSA model (SetFit / DeBERTa).
# ─────────────────────────────────────────────────────────────────────────────

ASPECT_LEXICON: Dict[str, Dict[str, List[str]]] = {
    "quality": {
        "positive": [
            "sturdy", "durable", "solid", "well made", "premium", "excellent quality",
            "great quality", "good quality", "high quality", "well built", "robust",
            "long lasting", "exactly as described", "original",
        ],
        "negative": [
            "cheap", "flimsy", "broke", "cracked", "defective", "poor quality",
            "bad quality", "not as described", "fake", "duplicate", "low quality",
            "fell apart", "broken", "damaged", "not original",
        ],
    },
    "delivery": {
        "positive": [
            "fast delivery", "quick delivery", "on time", "delivered early",
            "speedy", "arrived quickly", "prompt delivery", "within 2 days",
            "same day", "next day",
        ],
        "negative": [
            "late delivery", "delayed", "took too long", "never arrived",
            "wrong address", "missing", "not delivered", "late", "slow delivery",
            "delivered late",
        ],
    },
    "packaging": {
        "positive": [
            "well packed", "good packaging", "nicely packed", "secure packaging",
            "bubble wrap", "safe packaging", "intact", "no damage",
        ],
        "negative": [
            "damaged packaging", "torn box", "open box", "tampered", "broken seal",
            "poorly packed", "no packaging", "crushed", "dented box",
        ],
    },
    "value": {
        "positive": [
            "value for money", "worth it", "great deal", "affordable", "cheap price",
            "good price", "competitive price", "best price", "worth the price",
            "reasonable", "cost effective",
        ],
        "negative": [
            "overpriced", "expensive", "not worth", "waste of money", "too costly",
            "not value for money", "price is high", "cheaper elsewhere",
        ],
    },
    "sizing": {
        "positive": [
            "true to size", "fits perfectly", "right size", "as expected",
            "good fit", "accurate size",
        ],
        "negative": [
            "too small", "too large", "wrong size", "size issue", "didn't fit",
            "runs small", "runs large", "size chart wrong", "size mismatch",
        ],
    },
    "durability": {
        "positive": [
            "lasts long", "durable", "sturdy", "tough", "strong", "resilient",
        ],
        "negative": [
            "broke after", "stopped working", "fell apart", "not durable",
            "peeled off", "faded", "worn out quickly",
        ],
    },
    "authenticity": {
        "positive": [
            "original", "genuine", "authentic", "sealed", "brand new", "real product",
        ],
        "negative": [
            "fake", "duplicate", "counterfeit", "not original", "used product",
            "second hand", "refurbished", "copy",
        ],
    },
}

USE_CASE_PATTERNS: Dict[str, List[str]] = {
    "gifting":      ["gift", "gifted", "birthday", "anniversary", "present"],
    "office_use":   ["office", "work", "professional", "meeting", "business"],
    "home_use":     ["home", "house", "kitchen", "bedroom", "living room"],
    "kids":         ["kid", "child", "toddler", "baby", "son", "daughter"],
    "outdoor":      ["outdoor", "travel", "trip", "hiking", "camping"],
    "daily_use":    ["daily", "everyday", "regular use", "routine"],
    "replacement":  ["replacing", "replaced", "old one broke", "second one"],
}


# ─────────────────────────────────────────────────────────────────────────────
# Raw review DTO (read from Gold layer or Kafka)
# ─────────────────────────────────────────────────────────────────────────────

class RawReview:
    __slots__ = (
        "review_id", "sku_id", "user_id", "rating", "title",
        "body", "review_date", "is_verified_purchase", "helpful_votes",
        "variant_purchased",
    )

    def __init__(
        self,
        review_id:           str,
        sku_id:              str,
        user_id:             str,
        rating:              int,
        body:                str,
        review_date:         date,
        title:               str              = "",
        is_verified_purchase: bool            = True,
        helpful_votes:       int              = 0,
        variant_purchased:   Optional[str]   = None,
    ):
        self.review_id            = review_id
        self.sku_id               = sku_id
        self.user_id              = user_id
        self.rating               = rating
        self.title                = title
        self.body                 = body
        self.review_date          = review_date
        self.is_verified_purchase = is_verified_purchase
        self.helpful_votes        = helpful_votes
        self.variant_purchased    = variant_purchased


# ─────────────────────────────────────────────────────────────────────────────
# Per-review processing (Stage 2-4)
# ─────────────────────────────────────────────────────────────────────────────

class ReviewProcessor:
    """
    Processes a single review into structured signals.
    In production: wraps an ABSA model inference call.
    Here: rule-based keyword matching (same interface, swappable backend).
    """

    def process(self, review: RawReview) -> Dict:
        text = self._clean(review.title + " " + review.body)
        return {
            "review_id":       review.review_id,
            "sku_id":          review.sku_id,
            "user_id":         review.user_id,
            "rating":          review.rating,
            "review_date":     review.review_date,
            "is_verified":     review.is_verified_purchase,
            "helpful_votes":   review.helpful_votes,
            "variant":         review.variant_purchased,
            "aspect_sentiments": self._score_aspects(text, review.rating),
            "use_cases":       self._extract_use_cases(text),
            "text_length":     len(text),
            "sentiment_rating_mismatch": self._detect_mismatch(text, review.rating),
        }

    def _clean(self, text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"[^\w\s]", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text

    def _score_aspects(
        self, text: str, star_rating: int
    ) -> Dict[str, float]:
        """
        Returns aspect → sentiment score (-1 to +1) for aspects mentioned.
        Only includes aspects actually detected in the text.

        Scoring logic (rule-based):
          pos_hits - neg_hits, normalised to [-1, +1]
          Star rating used as a prior when text is ambiguous (0 hits).
        """
        star_prior = (star_rating - 3) / 2.0   # maps 1→-1, 3→0, 5→+1
        results = {}
        for aspect, lexicon in ASPECT_LEXICON.items():
            pos_hits = sum(1 for kw in lexicon["positive"] if kw in text)
            neg_hits = sum(1 for kw in lexicon["negative"] if kw in text)
            if pos_hits == 0 and neg_hits == 0:
                continue  # aspect not mentioned — do not include
            total = pos_hits + neg_hits
            raw_score = (pos_hits - neg_hits) / total
            # Blend with star prior (30% weight) when text is weak signal
            blended = 0.7 * raw_score + 0.3 * star_prior
            results[aspect] = round(blended, 3)
        return results

    def _extract_use_cases(self, text: str) -> List[str]:
        found = []
        for use_case, keywords in USE_CASE_PATTERNS.items():
            if any(kw in text for kw in keywords):
                found.append(use_case)
        return found

    def _detect_mismatch(self, text: str, rating: int) -> float:
        """
        Detects sentiment-rating mismatch (a fake review signal).
        e.g. rating=1 but text is overwhelmingly positive → mismatch.
        """
        pos_count = sum(
            1 for lexicon in ASPECT_LEXICON.values()
            for kw in lexicon["positive"] if kw in text
        )
        neg_count = sum(
            1 for lexicon in ASPECT_LEXICON.values()
            for kw in lexicon["negative"] if kw in text
        )
        if pos_count + neg_count == 0:
            return 0.0

        text_sentiment = (pos_count - neg_count) / (pos_count + neg_count)
        # rating normalised: 1→-1, 5→+1
        star_sentiment = (rating - 3) / 2.0
        # mismatch = absolute difference between text and star sentiment
        return round(abs(text_sentiment - star_sentiment), 3)


# ─────────────────────────────────────────────────────────────────────────────
# Fake review detector (Stage 5)
# ─────────────────────────────────────────────────────────────────────────────

class FakeReviewDetector:
    """
    Assigns a fake_review_risk_score to a set of reviews for one SKU.
    Combines:
      1. Burst detection    — sudden spike in review volume
      2. Reviewer clustering — same reviewer_ids pattern in known fake farms
      3. Text signal        — sentiment-rating mismatch
      4. Verified rate      — low verified purchase rate
    """

    def score(
        self,
        processed_reviews:  List[Dict],
        known_fake_user_ids: List[str] = None,
    ) -> Dict:
        known_fake_user_ids = set(known_fake_user_ids or [])

        if len(processed_reviews) < 5:
            return dict(
                fake_review_risk_score=0.0,
                burst_review_flag=False,
                reviewer_overlap_score=0.0,
                sentiment_rating_mismatch=0.0,
            )

        # 1. Burst: reviews per day — flag if max single day > 3× avg
        daily_counts: Dict[date, int] = Counter(
            r["review_date"] for r in processed_reviews
        )
        avg_daily = statistics.mean(daily_counts.values())
        max_daily = max(daily_counts.values())
        burst_flag = max_daily > max(3 * avg_daily, 5)

        # 2. Reviewer overlap with known fake farms
        reviewer_ids = {r["user_id"] for r in processed_reviews}
        overlap = (
            len(reviewer_ids & known_fake_user_ids) / len(reviewer_ids)
            if known_fake_user_ids else 0.0
        )

        # 3. Average sentiment-rating mismatch
        mismatches = [r["sentiment_rating_mismatch"] for r in processed_reviews]
        avg_mismatch = statistics.mean(mismatches) if mismatches else 0.0

        # 4. Verified purchase rate
        verified_rate = (
            sum(1 for r in processed_reviews if r["is_verified"])
            / len(processed_reviews)
        )
        unverified_penalty = max(0.0, 0.5 - verified_rate)  # 0 if >50% verified

        # Composite score
        score = (
            (0.5 if burst_flag else 0.0)
            + overlap * 0.3
            + avg_mismatch * 0.15
            + unverified_penalty * 0.05
        )

        return dict(
            fake_review_risk_score=round(min(score, 1.0), 4),
            burst_review_flag=burst_flag,
            reviewer_overlap_score=round(overlap, 4),
            sentiment_rating_mismatch=round(avg_mismatch, 4),
        )


# ─────────────────────────────────────────────────────────────────────────────
# Aggregator (Stage 6-7)
# Rolls up per-review processed dicts into ProductReviewIntelligence
# ─────────────────────────────────────────────────────────────────────────────

class ReviewAggregator:
    """
    Aggregates a list of processed review dicts (one per review)
    into a single ProductReviewIntelligence object.

    In production: this runs as a nightly Spark aggregation job.
    The per-review processing runs in streaming.
    """

    def aggregate(
        self,
        processed:           List[Dict],
        reference_date:      date    = None,
        known_fake_user_ids: List[str] = None,
    ) -> ProductReviewIntelligence:

        today = reference_date or date.today()
        if not processed:
            return ProductReviewIntelligence()

        # ── Rating distribution ────────────────────────────────────────────────
        ratings = [r["rating"] for r in processed]
        dist: Dict[int, int] = Counter(ratings)
        for s in range(1, 6):
            dist.setdefault(s, 0)
        avg_rating = statistics.mean(ratings)

        # Bayesian smoothed rating (Wilson-like; uses category prior m=3.5)
        m, prior = 20, 3.5
        n = len(ratings)
        weighted = (n * avg_rating + m * prior) / (n + m)

        verified_count = sum(1 for r in processed if r["is_verified"])
        verified_rate  = verified_count / n

        # ── 30d window ────────────────────────────────────────────────────────
        cutoff_30d   = today - timedelta(days=30)
        cutoff_60d   = today - timedelta(days=60)
        recent_30    = [r for r in processed if r["review_date"] >= cutoff_30d]
        prior_30     = [r for r in processed
                        if cutoff_60d <= r["review_date"] < cutoff_30d]
        reviews_30d  = len(recent_30)
        avg_30d = statistics.mean(r["rating"] for r in recent_30) if recent_30 else avg_rating
        avg_prev = statistics.mean(r["rating"] for r in prior_30) if prior_30 else avg_rating

        # Review velocity
        date_range = max((today - min(r["review_date"] for r in processed)).days, 1)
        velocity   = n / date_range

        # ── Aspect aggregation ─────────────────────────────────────────────────
        aspect_scores_list = self._aggregate_aspects(processed, n)

        # ── Use-case extraction ────────────────────────────────────────────────
        all_use_cases = [uc for r in processed for uc in r.get("use_cases", [])]
        top_use_cases = [uc for uc, _ in Counter(all_use_cases).most_common(3)]

        # ── Fake review detection ──────────────────────────────────────────────
        detector    = FakeReviewDetector()
        fake_result = detector.score(processed, known_fake_user_ids)

        # Adjusted rating: exclude suspected fake reviews
        adjusted = self._adjusted_rating(processed, fake_result["burst_review_flag"])

        # ── Trend ─────────────────────────────────────────────────────────────
        if avg_30d > avg_prev + 0.1:
            trend = TrendDir.IMPROVING
        elif avg_30d < avg_prev - 0.1:
            trend = TrendDir.DECLINING
        else:
            trend = TrendDir.STABLE

        # ── Top aspects ───────────────────────────────────────────────────────
        sorted_aspects = sorted(aspect_scores_list, key=lambda a: a.score)
        positive_aspects = [a.aspect for a in reversed(sorted_aspects) if a.score > 0.2][:3]
        negative_aspects = [a.aspect for a in sorted_aspects if a.score < -0.2][:3]

        # ── Suppression check ─────────────────────────────────────────────────
        suppress = False
        suppress_reason = ""
        if fake_result["fake_review_risk_score"] > 0.7:
            suppress, suppress_reason = True, "high_fake_review_risk"
        elif trend == TrendDir.DECLINING and avg_30d < 3.0:
            suppress, suppress_reason = True, "declining_rating_below_threshold"

        return ProductReviewIntelligence(
            avg_rating                = round(avg_rating, 3),
            weighted_rating           = round(weighted, 3),
            rating_distribution       = dict(dist),
            review_count              = n,
            verified_review_rate      = round(verified_rate, 4),
            aspect_scores             = aspect_scores_list,
            top_positive_aspects      = positive_aspects,
            top_negative_aspects      = negative_aspects,
            most_mentioned_use_cases  = top_use_cases,
            reviews_30d               = reviews_30d,
            review_velocity_per_day   = round(velocity, 4),
            rating_trend              = trend,
            avg_rating_30d            = round(avg_30d, 3),
            avg_rating_prev_30d       = round(avg_prev, 3),
            fake_review_risk_score    = fake_result["fake_review_risk_score"],
            burst_review_flag         = fake_result["burst_review_flag"],
            reviewer_overlap_score    = fake_result["reviewer_overlap_score"],
            sentiment_rating_mismatch = fake_result["sentiment_rating_mismatch"],
            adjusted_avg_rating       = round(adjusted, 3),
            should_suppress_from_reco = suppress,
            suppression_reason        = suppress_reason,
        )

    def _aggregate_aspects(
        self, processed: List[Dict], total_reviews: int
    ) -> List[AspectSentimentScore]:
        """
        For each aspect that appeared in at least 3% of reviews,
        compute the mean sentiment score and mention rate.
        """
        aspect_data: Dict[str, List[float]] = defaultdict(list)
        for r in processed:
            for aspect, score in r.get("aspect_sentiments", {}).items():
                aspect_data[aspect].append(score)

        results = []
        for aspect, scores in aspect_data.items():
            mention_rate = len(scores) / total_reviews
            if mention_rate < 0.03:  # skip rarely mentioned aspects
                continue
            avg_score = statistics.mean(scores)
            results.append(AspectSentimentScore(
                aspect       = aspect,
                score        = round(avg_score, 3),
                mention_rate = round(mention_rate, 4),
                sample_count = len(scores),
            ))
        return sorted(results, key=lambda a: a.score, reverse=True)

    def _adjusted_rating(self, processed: List[Dict], burst_flag: bool) -> float:
        """
        If a review burst is detected, exclude the burst-day reviews
        and re-compute the average rating.
        """
        if not burst_flag:
            ratings = [r["rating"] for r in processed]
            return statistics.mean(ratings) if ratings else 0.0

        # Identify burst day(s)
        daily: Dict[date, List] = defaultdict(list)
        for r in processed:
            daily[r["review_date"]].append(r)
        all_days = list(daily.values())
        avg_count = statistics.mean(len(d) for d in all_days)

        non_burst = [
            r for d, reviews in daily.items()
            for r in reviews if len(reviews) <= 3 * avg_count
        ]
        if not non_burst:
            return statistics.mean(r["rating"] for r in processed)
        return statistics.mean(r["rating"] for r in non_burst)


# ─────────────────────────────────────────────────────────────────────────────
# User Review Behavior Builder
# Computes UserReviewBehavior from the reviews written BY a user
# ─────────────────────────────────────────────────────────────────────────────

class UserReviewBehaviorBuilder:
    """
    Given all reviews a user has written (across all SKUs),
    builds the UserReviewBehavior feature group.

    Cross-references against total orders to compute review rate.
    """

    def build(
        self,
        reviews_written:   List[RawReview],
        total_orders:      int = 1,
        reference_date:    date = None,
    ):
        """Returns a dict matching UserReviewBehavior fields."""
        from .behavioral_signals_schema import (
            SentimentPolarity, UserReviewBehavior
        )

        today   = reference_date or date.today()
        proc    = ReviewProcessor()
        results = [proc.process(r) for r in reviews_written]

        n = len(results)
        if n == 0:
            return UserReviewBehavior()

        ratings   = [r["rating"] for r in results]
        avg_given = statistics.mean(ratings)
        # Population average = 4.1 (typical retail platform)
        bias      = round(avg_given - 4.1, 3)
        std_given = statistics.stdev(ratings) if n > 1 else 0.0

        lengths    = [r["text_length"] for r in results]
        avg_length = int(statistics.mean(lengths))

        helpful = sum(r["helpful_votes"] for r in results if isinstance(r["helpful_votes"], int))
        avg_helpful = helpful / n

        verified_count = sum(1 for r in results if r["is_verified"])

        # Sentiment tendency from ratings
        pos_reviews = sum(1 for r in ratings if r >= 4)
        neg_reviews = sum(1 for r in ratings if r <= 2)
        pos_rate    = pos_reviews / n
        neg_rate    = neg_reviews / n

        if pos_rate > 0.7:
            sentiment = SentimentPolarity.POSITIVE
        elif neg_rate > 0.4:
            sentiment = SentimentPolarity.NEGATIVE
        else:
            sentiment = SentimentPolarity.NEUTRAL

        # Aspect focus distribution
        all_aspects: List[str] = []
        for r in results:
            all_aspects.extend(r.get("aspect_sentiments", {}).keys())
        aspect_counts = Counter(all_aspects)
        total_aspects = sum(aspect_counts.values()) or 1
        aspect_focus  = {a: round(c / total_aspects, 3) for a, c in aspect_counts.most_common(5)}

        # Categories reviewed
        # (in production: join review SKU → product master → category)
        categories = []  # populated externally via join

        last_review_date = max(
            (r.review_date for r in reviews_written), default=None
        )
        is_active = (
            (today - last_review_date).days <= 90
            if last_review_date else False
        )

        return UserReviewBehavior(
            total_reviews_written     = n,
            verified_purchase_reviews = verified_count,
            review_rate_pct           = round(n / max(total_orders, 1), 4),
            avg_rating_given          = round(avg_given, 3),
            rating_bias               = bias,
            std_rating_given          = round(std_given, 3),
            avg_review_length_chars   = avg_length,
            avg_helpfulness_votes     = round(avg_helpful, 2),
            is_influential_reviewer   = avg_helpful > 5 and n > 10,
            sentiment_tendency        = sentiment,
            positive_review_rate_pct  = round(pos_rate, 4),
            negative_review_rate_pct  = round(neg_rate, 4),
            aspect_focus_distribution = aspect_focus,
            categories_reviewed       = categories,
            last_review_date          = last_review_date,
            is_active_reviewer        = is_active,
        )

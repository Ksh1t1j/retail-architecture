# Signals Architecture: Reviews, RTO & Cancellations

## The Core Insight

> Standard retail systems track **what** was bought and **when**.
> Reviews, RTOs and cancellations reveal **why things go wrong** — both on the
> product side and the user side. They are the richest qualitative and
> behavioral signals available without running expensive surveys.

```
Signal Source     → What it reveals                → Where it feeds
─────────────────────────────────────────────────────────────────────────────
Review TEXT      → Product quality (per-aspect)    → Product Profile
                 → User preferences & expertise    → User Profile
                 → Use cases ("gifting", "office") → Recommendation context
                 → Fake listings (manipulation)    → Ranker suppression

Review RATING    → User rating bias (harsh/generous) → Rating normalisation
                 → Product score trend              → Quality monitoring

RTO event        → User delivery reliability       → User trust tier
                 → COD risk per user               → Payment gating
                 → Product listing accuracy        → Catalogue quality flag
                 → Pincode serviceability          → Courier routing

Cancellation     → User intent quality             → Reliability score
                 → Price sensitivity               → Retention offer trigger
                 → Delivery time sensitivity       → Lead-time optimisation
                 → Product-level abandon rate      → Pricing / description fix

Cart Abandon     → Decision friction point         → Push notification timing
                 → Price threshold                 → Personalised price alert

Failed Search    → Catalogue gaps                  → Assortment planning
                 → Demand not met                  → New product sourcing
```

---

## Extended Data Flow

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

① NEW DATA SOURCES (additions to existing architecture)

  ┌─────────────────────┐  ┌─────────────────────┐  ┌──────────────────────┐
  │   REVIEW EVENTS     │  │   ORDER LIFECYCLE    │  │  INTENT SIGNALS      │
  │                     │  │   EVENTS             │  │                      │
  │ • Review submit     │  │ • Order placed       │  │ • Wishlist add/remove│
  │ • Rating change     │  │ • Order confirmed    │  │ • Cart add/remove    │
  │ • Helpful vote      │  │ • Dispatched         │  │ • Cart abandon       │
  │ • Review reported   │  │ • Out for delivery   │  │ • Search query       │
  │                     │  │ • Delivered ✓        │  │ • Search abandon     │
  │ Schema:             │  │ • Cancel (pre-ship)  │  │ • Price alert set    │
  │  review_id, sku_id  │  │ • Cancel (in-transit)│  │ • Wishlist → order   │
  │  user_id, rating    │  │ • RTO initiated      │  │ • Compare click      │
  │  text, timestamp    │  │ • RTO completed      │  │ • CS ticket raised   │
  │  is_verified        │  │ • Return requested   │  │                      │
  └─────────────────────┘  └─────────────────────┘  └──────────────────────┘
          │                          │                         │
          └──────────────────────────┼─────────────────────────┘
                                     │
                            Kafka Event Bus
                       (one topic per event type)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

② NLP PROCESSING PIPELINE (reviews)

  Raw Review Text
       │
       ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │                    NLP PIPELINE (Spark Structured Streaming)            │
  │                                                                         │
  │  Stage 1: Preprocessing                                                 │
  │    • Language detection (filter non-English / transliterate)            │
  │    • Deduplication (same user, same product, within 24h)               │
  │    • Spam filter (generic reviews, pure emoji)                         │
  │                                                                         │
  │  Stage 2: ABSA — Aspect-Based Sentiment Analysis                        │
  │    • Model: fine-tuned DeBERTa / SetFit (in production)                │
  │    • Rule-based fallback (this codebase)                               │
  │    • Aspects: quality · delivery · packaging · value                   │
  │               sizing · durability · authenticity                       │
  │    • Output: {aspect: score(-1 to +1), mention_rate}                   │
  │                                                                         │
  │  Stage 3: Use-Case Extraction                                           │
  │    • NER + keyword matching                                            │
  │    • Tags: gifting · kids · office · travel · daily_use                │
  │    • Feeds: Recommendation context ("show as gift idea")               │
  │                                                                         │
  │  Stage 4: Fake Review Detection                                         │
  │    • Burst analysis (daily review count spike)                         │
  │    • Reviewer graph overlap (known farm clusters)                      │
  │    • Sentiment-rating mismatch (text says positive, rating=1)          │
  │    • Unverified purchase rate                                           │
  │    • Output: fake_risk_score (0-1)                                     │
  │                                                                         │
  │  Stage 5: Aggregation (nightly batch)                                   │
  │    • Per-SKU: rating distribution, aspect scores, trend                │
  │    • Per-User: rating bias, sentiment tendency, aspect focus            │
  └─────────────────────────────────────────────────────────────────────────┘
       │                              │
       ▼                              ▼
  Product Feature Store         User Feature Store
  (ProductReviewIntelligence)   (UserReviewBehavior)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

③ RTO & CANCELLATION PIPELINE

  Order Lifecycle Events (Kafka)
       │
       ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │             ORDER RELIABILITY PIPELINE (Flink / Spark Streaming)        │
  │                                                                         │
  │  Per-event:                                                             │
  │    • Classify event: place / confirm / dispatch / deliver / cancel / RTO│
  │    • Attach reason code (from IVR / courier / customer input)          │
  │    • Compute cancel stage: pre-ship / in-transit / delivery             │
  │    • Compute cancel window: hours since placement                       │
  │                                                                         │
  │  Nightly aggregation per USER:                                          │
  │    • RTO rate (lifetime + 90d rolling)                                  │
  │    • RTO rate by payment mode                                           │
  │    • Cancellation rate (lifetime + 90d)                                 │
  │    • Pre-ship vs post-ship cancel rate                                  │
  │    • Cancel window distribution                                         │
  │    • Cancel reason distribution                                         │
  │    • Reliability score composite                                        │
  │    → Update UserTransactionReliability in User Feature Store            │
  │                                                                         │
  │  Nightly aggregation per PRODUCT:                                       │
  │    • RTO rate (overall + COD + prepaid + by variant)                   │
  │    • Cancellation rate (overall + by reason)                            │
  │    • High-RTO pincodes                                                  │
  │    • RTO cost per unit                                                  │
  │    • Trend (improving / stable / declining)                             │
  │    → Update ProductFulfillmentSignals in Product Feature Store          │
  └─────────────────────────────────────────────────────────────────────────┘

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

④ REAL-TIME RISK SCORING (at order placement)

  Customer places order
       │
       ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │                    RISK SCORING SERVICE (<50ms SLA)                     │
  │                                                                         │
  │  1. Fetch user features  → User Feature Store (online/Redis)            │
  │  2. Fetch product features → Product Feature Store (online/Redis)       │
  │  3. RTO Risk Scorer:                                                    │
  │       User RTO rate × Product RTO rate × COD flag × Pincode risk       │
  │       → rto_probability, risk_tier, actions                            │
  │  4. Cancel Risk Scorer:                                                 │
  │       User cancel rate × Promo flag × Delivery time × Order value      │
  │       → cancel_probability, retention_offer                            │
  │  5. COD Gating:                                                         │
  │       If risk_tier=very_high → block COD                               │
  │       If risk_tier=high → require 20% deposit to unlock COD            │
  │       If risk_tier=medium → offer prepaid discount                     │
  └─────────────────────────────────────────────────────────────────────────┘
       │
       ├── COD decision → checkout API
       ├── Retention offer → CRM / push notification
       └── Risk score → OMS (Order Management System) for priority routing

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

⑤ HOW THESE SIGNALS CHANGE RECOMMENDATIONS

  Recommendation Request
       │
       ▼
  Two-Tower Retrieval → Top-K candidates
       │
       ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │             ENRICHED RANKER (LightGBM + Rules)                         │
  │                                                                         │
  │  Standard features (as before):                                         │
  │    • two-tower score · user affinity · product velocity · context      │
  │                                                                         │
  │  NEW: Review intelligence features                                      │
  │    • product.weighted_rating (Bayesian smoothed)                        │
  │    • product.aspect_score["quality"] × user.aspect_focus["quality"]    │
  │      (personalised quality weight: if user cares about quality,        │
  │       penalise products with poor quality aspect score heavily)        │
  │    • product.top_negative_aspects overlaps user.pain_points?           │
  │    • product.adjusted_rating (fake-review corrected)                   │
  │    • product.rating_trend == DECLINING → penalty                       │
  │                                                                         │
  │  NEW: Fulfillment risk multiplier                                       │
  │    • user.rto_rate_90d × product.rto_rate_30d → multiplier 0-1        │
  │    • If multiplier < 0.3 → suppress from feed                         │
  │    • If user.preferred_payment == COD AND product.rto_rate_cod > 0.2  │
  │      → strong penalty (protect P&L)                                    │
  │    • product.has_size_issue AND user.past_size_complaints → penalise   │
  │                                                                         │
  │  NEW: Hard filters                                                      │
  │    • product.should_suppress_from_reco == True → remove                │
  │    • product.fake_review_risk_score > 0.7 → remove                    │
  │    • product.rto_rate_30d > 0.30 → remove                             │
  └─────────────────────────────────────────────────────────────────────────┘
       │
       ▼
  Final Ranked, Filtered, Personalised Recommendations
```

---

## Extended User Profile — Full Feature Map

```
USER PROFILE
├── Master (demographics, location)
├── Purchase History (orders, categories, spend)
├── Lifecycle (RFM, CLV, churn probability)
├── Category Affinities (purchase + browse)
├── Purchase Cycle Patterns (per category)
├── Explicit Preferences (size, brand, dietary)
│
├── [NEW] UserReviewBehavior
│   ├── review_rate_pct           — how often do they review?
│   ├── avg_rating_given          — are they generous or harsh?
│   ├── rating_bias               — delta from population mean
│   ├── sentiment_tendency        — POSITIVE / NEUTRAL / NEGATIVE
│   ├── aspect_focus_distribution — what do they care about?
│   │     {"quality": 0.6, "value": 0.3, "delivery": 0.1}
│   │     → Used to weight product aspects in recommendation ranking
│   └── is_influential_reviewer   — high helpfulness, many reviews
│
├── [NEW] UserTransactionReliability
│   ├── rto_rate_90d              — recent RTO rate
│   ├── cancellation_rate_90d     — recent cancel rate
│   ├── preferred_payment_mode    — PREPAID / COD / EMI
│   ├── cod_rto_rate              — RTO rate specifically on COD orders
│   ├── avg_cancel_window_hours   — how quickly they cancel
│   ├── cancel_reason_distribution — WHY do they cancel?
│   ├── pincode_rto_rate          — their delivery area reliability
│   ├── reliability_score         — composite 0-1
│   ├── is_high_rto_risk          — flag for checkout gating
│   └── is_cod_restricted         — platform-level COD block
│
└── [NEW] UserIntentSignals
    ├── wishlist_to_purchase_rate  — how often wishlist converts
    ├── cart_to_order_rate         — checkout conversion rate
    ├── avg_cart_abandon_value     — price of items they abandon
    ├── failed_search_rate         — unmet demand indicator
    ├── top_failed_search_terms    — catalogue gap signals
    └── nps_score / csat_avg       — satisfaction sentiment
```

---

## Extended Product Profile — Full Feature Map

```
PRODUCT PROFILE
├── Master Attributes (SKU, category, brand, replenishment type)
├── Velocity & Trend (units sold 7/30/90d, WoW growth)
├── Lifecycle Stage (NEW → GROWTH → MATURE → DECLINING → CLEARANCE)
├── Pricing Intelligence (elasticity, margin, promo lift)
├── Inventory & Supply (DoC, safety stock, reorder point)
├── Demand Signals (seasonal index, trend slope)
├── Affinity Graph (complements, substitutes, co-purchase)
├── Site Affinity (per-store velocity index)
│
├── [NEW] ProductReviewIntelligence
│   ├── avg_rating / weighted_rating (Bayesian smoothed)
│   ├── rating_distribution          {1:10, 2:5, 3:20, 4:80, 5:200}
│   ├── aspect_scores                [AspectSentimentScore per aspect]
│   │     quality:    +0.82   → strong positive signal
│   │     delivery:   +0.45   → moderate positive
│   │     sizing:     -0.31   → negative → warn size-sensitive users
│   │     value:      +0.60
│   ├── top_positive_aspects         ["quality", "value"]
│   ├── top_negative_aspects         ["sizing", "packaging"]
│   ├── most_mentioned_use_cases     ["gifting", "office_use"]
│   ├── review_velocity_per_day      — trend signal
│   ├── rating_trend                 IMPROVING / STABLE / DECLINING
│   ├── fake_review_risk_score       — manipulation detector
│   ├── adjusted_avg_rating          — fake-corrected score
│   └── should_suppress_from_reco   — auto-suppression flag
│
└── [NEW] ProductFulfillmentSignals
    ├── rto_rate_overall / rto_rate_30d
    ├── rto_rate_cod                 — COD-specific RTO rate
    ├── rto_rate_by_variant          {"size_XL": 0.15, "size_M": 0.02}
    ├── rto_reason_distribution      {"refused_delivery": 0.5, ...}
    ├── cancellation_rate_30d
    ├── pre_ship_cancel_rate         — cancel before dispatch
    ├── cancel_reason_distribution   {"price": 0.4, "delay": 0.3}
    ├── delivery_success_rate
    ├── on_time_delivery_rate
    ├── high_rto_pincodes            — geography of failure
    ├── rto_cost_per_unit            — P&L impact
    ├── rto_root_cause               — "misleading_images" | "size_issue"
    ├── is_high_rto_sku              — flag for reco filtering
    └── rto_trend                    IMPROVING / STABLE / DECLINING
```

---

## Personalisation Logic Enabled by These Signals

### Scenario 1: Size-sensitive user + sizing problem product
```
User:    aspect_focus["sizing"] = 0.7  (cares a lot about fit)
         past_negative_reviews mention "size_issue"

Product: aspect_scores["sizing"].score = -0.4  (poor sizing reviews)
         has_size_issue_flag = True

Ranker:  Apply 0.5× penalty to this product for this user
         Show size guide prominence even if product shown
         Consider recommending the variant with lower RTO rate
```

### Scenario 2: COD user + high-value electronics
```
User:    preferred_payment = COD, cod_rto_rate = 0.18
         rto_rate_90d = 0.12, reliability_score = 0.72

Product: rto_rate_cod = 0.22, price = ₹8,000

At checkout:
  → RTORiskScorer → risk_tier = "high"
  → Offer: "Pay ₹1,600 advance to confirm COD"
  → Alternative: "Pay online → get ₹400 cashback"

In recommendation feed:
  → RecommendationRiskFilter → multiplier = 0.55
  → Product ranked lower for this user
  → Cheaper alternative surfaced first
```

### Scenario 3: Declining rating product
```
Product: avg_rating_30d = 2.8 (vs avg_prev_30d = 4.1)
         rating_trend = DECLINING
         top_negative_aspects = ["quality", "authenticity"]
         fake_review_risk_score = 0.2 (not fake — real quality decline)

Actions:
  → should_suppress_from_reco = True
  → Alert sent to Catalogue team → investigate supplier
  → Flag to Pricing team → consider clearance
  → Remove from personalised recommendation feeds
  → Still visible in search (with visible low rating)
```

### Scenario 4: High-cancel user + promo order
```
User:    cancellation_rate_90d = 0.28
         avg_cancel_window_hours = 1.2 (cancels very fast)

Context: promo_applied = True (flash sale)
         order_value = ₹3,500

CancelRiskScorer → cancel_probability = 0.42, tier = "very_high"
         cancel_window = "within_1h"

Actions:
  → Immediate (within 5 min of order): send "Order confirmed!" + fast delivery guarantee
  → Retention offer: "Free gift with this order if not cancelled"
  → OMS: fast-track to dispatch within 2h (reduce cancel window)
  → Tag user as "impulse_buyer" → future promos show countdown timer
```

---

## New ML Use Cases Enabled

| Use Case | Input Signals | Model | Output |
|---|---|---|---|
| **RTO Prediction** | User reliability features + product RTO rate + payment mode | XGBoost binary classifier | Pre-dispatch RTO probability |
| **COD Risk Scoring** | RTO prediction + order value + pincode | Threshold on RTO model | COD allowed / deposit amount |
| **Cancellation Prediction** | User cancel patterns + delivery time + order value | XGBoost | Cancel probability + retention offer |
| **Fake Review Detection** | Review burst + text mismatch + reviewer graph | Isolation Forest + GBM | Fake risk score per SKU |
| **Aspect-Based Quality Monitoring** | Review text stream | DeBERTa ABSA | Per-aspect sentiment trend alerts |
| **Listing Quality Score** | RTO reasons + cancel reasons + review text | Rule engine + classifier | "Misleading listing" flag → catalogue action |
| **User Trust Tier Classification** | RTO + cancel + payment + NPS | Rule-based scoring | premium / standard / restricted |

---

## Observability & Monitoring

```
Monitor continuously:
  • RTO rate per SKU — alert if 7d rolling > 2× baseline
  • Cancel rate per SKU — alert if spike > 3× baseline
  • Product aspect sentiment — alert on DECLINING trend
  • Fake review burst — alert on same-day spike
  • RTO rate per pincode — alert for courier partner issues
  • COD restriction false positive rate — user appeals
  • Recommendation suppression rate — are we hiding too much?
```

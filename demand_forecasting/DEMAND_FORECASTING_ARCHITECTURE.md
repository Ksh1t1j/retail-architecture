# Demand Forecasting Architecture — 10M+ Site × Article Combinations

## The Scale Problem First

At 10M site-article combinations, the naive approach of training one model per series
is **computationally impossible**:

```
10,000,000 series
× 3 minutes training time each
= 57 years of compute

Even at 10 seconds each = 3.2 years
```

The architecture must be fundamentally different from small-scale forecasting.

---

## Step 0: Know Your Data Before Anything Else

```
10M combinations ≠ 10M active series

Reality breakdown (typical retail):
  ┌───────────────────────────────────────────────────────────┐
  │  Total site-article combinations:           10,000,000    │
  │  Active (any sale in last 90 days):       ~ 3,000,000    │
  │  Regular demand (≥1 sale/week):           ~ 1,200,000    │
  │  Intermittent (sparse, many zeros):       ~ 1,800,000    │
  │  New items (< 30 days in catalogue):      ~   200,000    │
  │  Slow / Dead (no sale in 90+ days):       ~ 6,800,000    │
  └───────────────────────────────────────────────────────────┘

You need a different forecasting strategy per segment.
Training on ALL 10M as if they are equal is the #1 mistake.
```

---

## Full Architecture

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
① HIERARCHY DEFINITION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

PRODUCT HIERARCHY                    SITE HIERARCHY
┌──────────────────────┐             ┌──────────────────────┐
│  Division (L0)       │             │  National (L0)       │
│  └── Category (L1)   │             │  └── Region (L1)     │
│      └── Sub-Cat(L2) │             │      └── State (L2)  │
│          └── Brand   │             │          └── City    │
│              └── SKU │             │              └── Site│
└──────────────────────┘             └──────────────────────┘

Cross: (SKU × Site) = bottom-level series (the 10M)
Why hierarchy matters:
  • Aggregated series are more stable — easier to forecast accurately
  • Reconciliation ensures: sum(site forecasts) = national forecast
  • Top-level signals (news, macro) propagate down
  • Bottom-level signals (stockout, local event) propagate up

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
② ABC/D SEGMENTATION — The Most Important Step
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Classify every site-article pair BEFORE choosing a forecast model:

  ┌─────┬────────────────────┬─────────────────┬───────────────────────────┐
  │ Seg │ Criteria           │ % of volume     │ Model Strategy            │
  ├─────┼────────────────────┼─────────────────┼───────────────────────────┤
  │  A  │ Top 10% revenue    │ ~65% of revenue │ Global LightGBM / TFT     │
  │     │ Sold every week    │                 │ Daily granularity          │
  │     │ Low intermittency  │                 │ Full feature set           │
  ├─────┼────────────────────┼─────────────────┼───────────────────────────┤
  │  B  │ Next 20% revenue   │ ~25% of revenue │ Global LightGBM           │
  │     │ Sold most weeks    │                 │ Weekly granularity         │
  │     │ Some zeros         │                 │ Reduced feature set        │
  ├─────┼────────────────────┼─────────────────┼───────────────────────────┤
  │  C  │ Next 30% revenue   │ ~9% of revenue  │ Croston / SBA / IMAPA     │
  │     │ Intermittent       │                 │ Separate demand size +     │
  │     │ Many zero days     │                 │ demand interval models     │
  ├─────┼────────────────────┼─────────────────┼───────────────────────────┤
  │  D  │ Bottom 40%         │ ~1% of revenue  │ Simple heuristics:        │
  │     │ Near-zero activity │                 │ 12-week moving average     │
  │     │ No sale in 90d     │                 │ or category-level ratio    │
  └─────┴────────────────────┴─────────────────┴───────────────────────────┘

  NEW  │ <30 days in cat     │                 │ Attribute-based cold-start │
       │ No history          │                 │ + category-level analogy   │

RESULT:
  A items (~1.2M):  sophisticated models, full signals
  B items (~1.8M):  global model, weekly
  C items (~2.7M):  intermittent models
  D items (~4.3M):  heuristics only (barely worth training a model)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
③ FEATURE FACTORY — Signals Going Into Every Model
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Features are PRE-COMPUTED in the Feature Store and joined at train/predict time.
Never compute inside the model training loop.

┌──────────────────────────────────────────────────────────────────────┐
│                         FEATURE GROUPS                               │
│                                                                      │
│  LAGGED SALES (core, always)                                         │
│  lag_1, lag_7, lag_14, lag_28 (day before, week before, etc.)       │
│  rolling_mean_7, rolling_mean_28, rolling_mean_84                   │
│  rolling_std_7, rolling_std_28                                       │
│  ewm_alpha_0.3 (exponentially weighted mean)                        │
│                                                                      │
│  CALENDAR (deterministic, always known in future)                    │
│  day_of_week (0-6), day_of_month, week_of_year, month              │
│  is_weekend, days_to_payday (1st, 15th, 30th of month)             │
│  fiscal_week, fiscal_quarter                                         │
│                                                                      │
│  HOLIDAY SIGNALS (known in advance, great for future features)      │
│  days_to_next_holiday, days_since_last_holiday                      │
│  holiday_type: NATIONAL / STATE / REGIONAL / RELIGIOUS              │
│  pre_holiday_window: T-7, T-3, T-1 flags                           │
│  post_holiday_window: T+1, T+3 flags                                │
│  is_holiday_adjacent: weekend + holiday sandwich                     │
│  holiday_weight: 1.0=weak, 3.0=major (Diwali=5.0)                  │
│                                                                      │
│  PRICE & PROMO (always include — major demand driver)               │
│  current_price, price_vs_avg_30d, price_vs_category_avg            │
│  is_on_promo, promo_discount_pct, days_in_promo                    │
│  competitor_price_index (if available)                              │
│                                                                      │
│  PRODUCT ATTRIBUTES (static, from product profile)                  │
│  category_l1_encoded, category_l2_encoded                          │
│  brand_encoded, lifecycle_stage_encoded                             │
│  replenishment_type_encoded (consumable vs durable)                │
│  avg_review_score, review_count_log                                 │
│                                                                      │
│  SITE ATTRIBUTES (static, from site master)                         │
│  site_type (flagship/express/dark-store), city_tier (1/2/3)        │
│  store_size_sqft, store_cluster (behaviour-based cluster)           │
│  region_encoded, state_encoded                                      │
│                                                                      │
│  INVENTORY SIGNALS (critical — stockout distorts demand signal)     │
│  days_of_cover, is_in_stock, stockout_flag_lag7                    │
│  NOTE: if is_in_stock=False, actual demand > observed demand        │
│  → Use censored demand correction                                   │
│                                                                      │
│  EXTERNAL SIGNALS (the novel layer)                                  │
│  weather_max_temp, weather_precipitation                            │
│  weather_anomaly_score (vs 5yr avg for that date)                  │
│  event_demand_multiplier (from EventDetector pipeline)              │
│  event_type_encoded (SUPPLY_SHOCK/WEATHER/FESTIVAL/COMPETITOR)      │
│  event_duration_remaining_days                                      │
│  news_sentiment_category (category-level, from NLP pipeline)       │
│  social_trend_score (trending score for this category)             │
│                                                                      │
│  CROSS-SERIES SIGNALS (hierarchy signals)                           │
│  category_total_7d (total sales for this category × region)        │
│  site_total_7d (total site sales — captures store traffic)          │
│  national_category_trend (national category index)                  │
└──────────────────────────────────────────────────────────────────────┘

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
④ MODEL ARCHITECTURE PER SEGMENT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

A ITEMS — Global LightGBM (primary) + TFT (optional, for P10/P90)
─────────────────────────────────────────────────────────────────────
Why ONE model for ALL A-item series?
  • Cross-series learning: model learns "Diwali lifts category X by 3x"
    from thousands of series simultaneously — far more data than any
    single series provides
  • Feature interactions learned globally: "electronics in Tier-1 city
    on weekend before salary day" = very specific pattern, captured globally
  • Training: one distributed job (Spark + LightGBM or GPU LightGBM)
  • Inference: one batch scoring job on 1.2M rows → minutes, not hours

Architecture:
  Input:  (series_id, date, lag_features, calendar, external) flattened row
  Target: units_sold (log-transform for skewed distributions)
  Model:  LightGBM with 2,000 trees, num_leaves=127, early stopping
  Output: point forecast + optional quantile regression for P10/P90

Key trick — series identity without one-hot explosion:
  Use embeddings: category (128-dim), site (64-dim), brand (32-dim)
  LightGBM doesn't support embeddings natively → use target-encoded
  means (category avg demand, site avg demand) as proxy

B ITEMS — Global LightGBM (weekly)
─────────────────────────────────────────────────────────────────────
Same architecture, aggregated to weekly to fill zeros.
Separate model trained only on B-item data.
Disaggregate weekly → daily using day-of-week distribution learned
from A items in the same category.

C ITEMS — Intermittent Demand Models
─────────────────────────────────────────────────────────────────────
Croston: separate AR(1) models for demand SIZE and demand INTERVAL
  • d̂(t) = α × d(t-last) + (1-α) × d̂(t-last)   [size model]
  • p̂(t) = α × p(t-last) + (1-α) × p̂(t-last)   [interval model]
  • forecast = d̂ / p̂

SBA (Syntetos-Boylan): bias-corrected Croston (preferred)
  • forecast = (1 - α/2) × (d̂ / p̂)

IMAPA: uses multiple aggregation levels (day/week/month) simultaneously
  → most accurate for intermittent, computationally heavier

Run Croston/SBA vectorised across ALL C items simultaneously using numpy
  → no loop, 1.8M series processed in minutes

D ITEMS — Heuristics
─────────────────────────────────────────────────────────────────────
  12-week moving average (or 0 if no sale in 90 days)
  No ML needed. No training cost. Revisit classification quarterly.

NEW ITEMS — Attribute-Based Cold-Start
─────────────────────────────────────────────────────────────────────
  1. Find k most similar products by attribute embedding (brand, category,
     price tier, content similarity)
  2. Scale their historical demand by:
     new_forecast = analogue_demand × (new_item_price / analogue_price)^elasticity
  3. After 4 weeks of data: transition to C-item model
  After 12 weeks: re-classify as A/B/C based on observed velocity

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
⑤ EXTERNAL SIGNAL PIPELINE — News, Events, Weather
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

This is the KEY differentiator for sudden demand shifts.

Signal Flow:
─────────────────────────────────────────────────────────────────────

  [News APIs]        [Weather APIs]     [Festival Calendar]  [Competitor Feed]
      │                   │                    │                    │
      ▼                   ▼                    ▼                    ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │             SIGNAL INGESTION (Kafka + Streaming)                │
  │  Near-real-time: news events, weather updates                   │
  │  Batch: holiday calendar (pre-computed annually)               │
  └─────────────────────────────────┬───────────────────────────────┘
                                    │
  ┌─────────────────────────────────▼───────────────────────────────┐
  │              EVENT DETECTION & CLASSIFICATION (NLP)             │
  │                                                                 │
  │  For news articles:                                             │
  │  1. NER: extract entities (product categories, locations)      │
  │  2. Classify: SUPPLY_SHOCK / WEATHER / FESTIVAL /             │
  │               COMPETITOR / HEALTH / ECONOMIC / REGULATORY      │
  │  3. Sentiment: positive vs negative demand impact              │
  │  4. Confidence: 0-1 score for signal strength                  │
  │  5. Duration: estimated effect duration (days)                 │
  └─────────────────────────────────┬───────────────────────────────┘
                                    │
  ┌─────────────────────────────────▼───────────────────────────────┐
  │              IMPACT PROPAGATION GRAPH                           │
  │                                                                 │
  │  Event → Direct categories → Level-1 downstream → Level-2     │
  │                                                                 │
  │  Example: "Gas cylinder shortage" (SUPPLY_SHOCK)               │
  │                                                                 │
  │  Direct (multiplier ×2.5, Day 0-3):                           │
  │    Induction cooktops, Microwave ovens, Electric stoves        │
  │                                                                 │
  │  Level-1 downstream (×1.8, Day 1-7):                          │
  │    Induction-compatible cookware (flat-base pans)              │
  │    Microwave-safe containers                                    │
  │    Electric kettles                                             │
  │                                                                 │
  │  Level-2 downstream (×1.3, Day 3-14):                         │
  │    Microwave recipe books                                       │
  │    Kitchen reorganisation products                             │
  │    Induction cooking accessories                               │
  │                                                                 │
  │  Substitution suppression (×0.6):                              │
  │    Gas stoves, Gas cookware (demand suppressed — no gas)       │
  │                                                                 │
  │  The graph is maintained as a weighted directed graph:         │
  │  Node = product_category, Edge = (type, multiplier, decay_days)│
  └─────────────────────────────────┬───────────────────────────────┘
                                    │
  ┌─────────────────────────────────▼───────────────────────────────┐
  │              MULTIPLIER COMPUTATION                             │
  │                                                                 │
  │  For each affected (category × site_region):                   │
  │                                                                 │
  │  base_multiplier  = event_impact × confidence_score           │
  │  location_weight  = is_event_local ? 1.5 : 1.0               │
  │  decay_factor     = exp(-λ × days_since_event)                │
  │  final_multiplier = base × location_weight × decay_factor     │
  │                                                                 │
  │  Multiple events: multipliers are MULTIPLIED (not added)       │
  │  "Gas shortage" (×2.5) + "Diwali" (×1.8) = ×4.5 for          │
  │  electric appliances (a festival where people upgrade kitchen) │
  └─────────────────────────────────┬───────────────────────────────┘
                                    │
                    Written to FEATURE STORE (online + offline)
                    → consumed by model at training AND inference

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
⑥ HOLIDAY ENGINEERING — The Most Reliable External Signal
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Holidays are known in ADVANCE — the only truly "free" future feature.
They deserve rich feature engineering:

Holiday Taxonomy:
  Tier 5 (Major national): Diwali, Eid, Christmas, Holi, Independence Day
  Tier 4 (Significant):    Durga Puja, Navratri, Ganesh Chaturthi, Raksha Bandhan
  Tier 3 (Regional):       Onam, Pongal, Baisakhi, Ugadi, Bihu
  Tier 2 (Commercial):     Valentine's Day, Mother's Day, Back-to-School
  Tier 1 (Weak):           Bank holidays, minor observances

Features per holiday:
  ┌─────────────────────────────────────────────────────────────────┐
  │  days_to_diwali (if ≤30, else 365)                             │
  │  days_to_eid, days_to_christmas, days_to_holi, ...            │
  │  holiday_tier_active (1-5, 0 if none within 14d)              │
  │  pre_holiday_7d, pre_holiday_3d, pre_holiday_1d (binary)      │
  │  day_of_holiday (binary)                                       │
  │  post_holiday_1d, post_holiday_3d (binary — post-holiday dip)  │
  │  is_long_weekend (holiday adjacent to weekend)                │
  │  days_in_long_weekend (1,2,3)                                  │
  │  holiday_type_encoded                                          │
  └─────────────────────────────────────────────────────────────────┘

State-level differentiation:
  Onam is Tier 5 in Kerala, Tier 1 everywhere else
  → holiday_tier is computed per (site_state × holiday)
  → requires a (state × holiday) lookup matrix

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
⑦ STOCKOUT CORRECTION — The Hidden Demand Distortion
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

This is chronically under-addressed and causes systematic under-forecasting.

Problem: when a product is out of stock, observed_sales = 0
But true_demand > 0. If you train on observed_sales, you learn
"this product doesn't sell on Tuesdays" when really it was OOS.

Solutions (in order of sophistication):
  1. SIMPLE: Flag OOS days and exclude from training
             demand_to_train = sales WHERE stockout_flag = False

  2. BETTER: Censor-correct using fill rate
             demand_to_train = sales / fill_rate WHERE OOS

  3. BEST: Tobit model (censored regression)
           Demand = max(0, true_demand - ε) with Gaussian error
           Only feasible for A items with significant OOS history

  Practical approach:
  → Include is_in_stock and days_of_cover as model features
  → Multiply forecast by fill_rate where OOS predicted
  → Flag OOS-corrected forecasts separately in output

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
⑧ HIERARCHICAL RECONCILIATION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Without reconciliation:
  sum(all site forecasts for SKU-X) ≠ national forecast for SKU-X
  → Buying team and logistics team use inconsistent numbers

MinTrace Reconciliation (Wickramasuriya et al.):
  1. Forecast at ALL levels simultaneously
  2. Stack into matrix: ŷ = (bottom, mid, top)
  3. Apply: ỹ = S(S'WS)⁻¹S'Wŷ
     where S = summing matrix, W = diagonal of forecast variances
  4. Result: ALL levels are arithmetically consistent

Practical shortcut for 10M scale:
  Top-down proportional disaggregation works well enough:
  site_forecast(sku) = national_forecast(sku) × site_share_of_national
  where site_share is smoothed over last 12 weeks

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
⑨ EVALUATION FRAMEWORK — How to Know Your Forecast is Good
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Never use MAPE as your primary metric (undefined when actual = 0, biased).

Recommended metric suite:
  ┌──────────────────────────────────────────────────────────────────┐
  │  WAPE (Weighted Absolute Percentage Error) — PRIMARY             │
  │  WAPE = Σ|actual - forecast| / Σ actual                        │
  │  Interpretation: "we are X% off in aggregate"                  │
  │  Better than MAPE: not distorted by near-zero actuals          │
  │                                                                 │
  │  BIAS (signed error)                                           │
  │  Bias = Σ(forecast - actual) / Σ actual                       │
  │  +ve = over-forecast (excess inventory)                        │
  │  -ve = under-forecast (stockouts)                              │
  │  Target: -3% to +3%                                            │
  │                                                                 │
  │  FA (Forecast Accuracy) — easier to report to business         │
  │  FA = 1 - WAPE                                                 │
  │  Target: 70%+ for A items, 50%+ for B, best-effort for C      │
  │                                                                 │
  │  CRPS (for probabilistic forecasts) — captures P10/P90 quality │
  │  Good for evaluation of uncertainty intervals                  │
  │                                                                 │
  │  Segment separately:                                           │
  │  Report WAPE and Bias per: A/B/C segment, category, region    │
  │  Never aggregate — masking by large-volume A items             │
  └──────────────────────────────────────────────────────────────────┘

Walk-forward Backtesting:
  Train on Weeks 1-52, test on Weeks 53-56
  Slide forward, retrain on 1-56, test 57-60
  Repeat 6 times → stable estimate of out-of-sample performance
  → NEVER evaluate on the same period you trained on

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
⑩ INFRASTRUCTURE FOR 10M SCALE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  ┌──────────────────────────────────────────────────────────────────┐
  │  Data                                                           │
  │  Delta Lake / Iceberg partitioned by (date, category, region)  │
  │  Polars for in-memory feature engineering (5-10× faster than   │
  │  pandas for this scale)                                         │
  │  Spark for distributed joins + aggregations                    │
  │                                                                 │
  │  Training                                                       │
  │  LightGBM on Spark (SynapseML) for A/B global models          │
  │  OR: sample 20% of series, train, apply globally               │
  │  Distributed Croston via Ray for C items                       │
  │  GPU LightGBM (CUDA) if available — 10-50× speedup            │
  │                                                                 │
  │  Inference (Batch — nightly)                                    │
  │  Spark batch scoring: 10M rows in 20-40 minutes                │
  │  Partitioned writes back to Delta Lake                         │
  │  Output: (site_id, sku_id, date, P10, P50, P90, segment)      │
  │                                                                 │
  │  Inference (Real-time — for event-driven overrides)            │
  │  On external event detected: re-score only affected            │
  │  categories × sites (typically 10K-100K series, not 10M)      │
  │  FastAPI endpoint + Redis cache for recent forecasts           │
  │                                                                 │
  │  Retraining cadence                                            │
  │  A items: weekly (rolling window)                              │
  │  B items: bi-weekly                                             │
  │  C/D items: monthly                                            │
  │  Event-triggered: re-score immediately, re-train next cycle   │
  └──────────────────────────────────────────────────────────────────┘

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
⑪ MODERN FOUNDATION MODEL ALTERNATIVE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

For C/D items and cold-start, consider:

  TimesFM (Google, 2024):
    Pre-trained on 100B time-series tokens
    Zero-shot forecasting — no fine-tuning needed
    Strong on sparse series
    Open source: github.com/google-research/timesfm

  Chronos (Amazon, 2024):
    LLM-style model for time series
    Handles intermittent demand naturally
    Pre-trained on M4, M5, Wikipedia, etc.
    Open source: github.com/amazon-science/chronos-forecasting

  Practical hybrid approach:
    A items → Global LightGBM (interpretable, fast, accurate)
    B items → Global LightGBM (weekly)
    C items → Chronos / TimesFM (pre-trained, no fitting needed)
    D items → Moving average heuristic
    New items → TimesFM zero-shot

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
⑫ DECISION TREE: WHICH APPROACH FOR YOU
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  Q: Is your data in a data warehouse with 2+ years of history?
    YES → proceed
    NO  → fix data pipeline first (garbage in = garbage out)

  Q: Have you corrected for stockout-censored demand?
    YES → proceed
    NO  → Fix this FIRST. It's the biggest accuracy killer.

  Q: What is your primary use case?
    Replenishment (inventory) → optimize for Bias (-3% to +3%)
    Promotions planning      → optimize for WAPE on promo weeks
    New store planning       → attribute-based analogues + top-down

  Q: What are your latency requirements?
    Nightly batch OK         → LightGBM global model
    Intra-day updates        → streaming feature updates + cached model
    Real-time (sub-second)   → pre-computed forecasts in Redis

  Q: Can you invest in MLOps infrastructure?
    YES → full pipeline, weekly retraining, drift monitoring
    NO  → monthly batch, simple model, manual event overrides

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

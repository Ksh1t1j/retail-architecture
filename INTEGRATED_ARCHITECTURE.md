# Integrated Retail Architecture: Dual-Profile + Matching Layer

## The Core Insight

> Most retail architectures store product data and customer data in separate silos.
> The competitive advantage comes from **connecting them** — matching the right product
> profile to the right user profile, at the right moment, in the right context.

This document describes the full integrated architecture when **both** User Profiles
and Product/SKU Profiles are first-class entities in the system.

---

## Full Architecture — Integrated View

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

 ① DATA SOURCES
 ┌────────────────────────────────────────────────────────────────────────────┐
 │  CUSTOMER SIDE                       PRODUCT SIDE                         │
 │  ┌──────────┐ ┌──────────┐          ┌──────────┐ ┌──────────┐            │
 │  │ Customer │ │ Address  │          │ Product  │ │  Site    │            │
 │  │ Master   │ │ Master   │          │ Master   │ │ Master   │            │
 │  └──────────┘ └──────────┘          └──────────┘ └──────────┘            │
 │  ┌──────────┐ ┌──────────┐          ┌──────────┐ ┌──────────┐            │
 │  │ App      │ │ Store    │          │ Inventory│ │ Supplier │            │
 │  │ Events / │ │ POS Data │          │ Feeds    │ │ / Pricing│            │
 │  │Clickstream│ │          │         │          │ │ Feeds    │            │
 │  └──────────┘ └──────────┘          └──────────┘ └──────────┘            │
 │                         TRANSACTIONS / ORDERS                             │
 │               (the JOIN table that connects customer ↔ product)           │
 └────────────────────────────────────────────────────────────────────────────┘
                                     │
 ② INGESTION (Batch + Streaming + CDC + Schema Registry)
                                     │
 ③ DATA LAKE — MEDALLION
 ┌─────────────────────────────────────────────────────────────────────────── ┐
 │  Bronze (Raw)  ──▶  Silver (Curated)  ──▶  Gold (Domain-Ready)            │
 │                                                                            │
 │  Gold entities:                                                            │
 │  • dim_product  (conformed product master + attributes)                   │
 │  • dim_customer (conformed customer master)                                │
 │  • dim_site     (store / warehouse / DC master)                           │
 │  • fct_orders   (transaction fact — bridges customer ↔ product ↔ site)   │
 │  • fct_inventory_snapshot  (daily stock positions per SKU × site)         │
 │  • fct_page_events         (clickstream / app sessions)                   │
 │  • fct_reviews             (product reviews and ratings)                  │
 └────────────────────────────────────────────────────────────────────────────┘
                                     │
 ④ DATA WAREHOUSE (dbt + Snowflake / BigQuery / Databricks SQL)
                                     │
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

 ⑤ DUAL FEATURE STORE — The Heart of the Architecture

 ┌─────────────────────────────────┐  ┌────────────────────────────────────┐
 │      USER FEATURE STORE         │  │     PRODUCT / SKU FEATURE STORE    │
 │                                 │  │                                    │
 │  OFFLINE (S3 + Parquet)         │  │  OFFLINE (S3 + Parquet)            │
 │  • RFM scores                   │  │  • Velocity (7/30/90d)             │
 │  • Category affinities          │  │  • Price elasticity                │
 │  • Purchase cycle patterns      │  │  • Seasonal indices (12 months)    │
 │  • Lifestyle tags               │  │  • Lifecycle stage                 │
 │  • Price sensitivity tier       │  │  • Return rate + reasons           │
 │  • CLV estimate                 │  │  • Promo lift factor               │
 │  • Churn probability            │  │  • Inventory / DoC                 │
 │  • Behavioural features         │  │  • Affinity graph (co-purchase)    │
 │  • Explicit preferences         │  │  • Site affinity index             │
 │                                 │  │  • Product embedding vector        │
 │  ONLINE (Redis / DynamoDB)      │  │                                    │
 │  • Session-level signals        │  │  ONLINE (Redis / DynamoDB)         │
 │  • Live cart value              │  │  • Real-time stock level           │
 │  • Click recency / frequency    │  │  • Live price / discount flag      │
 │  • Last 3 viewed products       │  │  • Trending score (last 1h)        │
 │                                 │  │  • Flash sale active flag          │
 │  Feature Registry:              │  │                                    │
 │  Feast / Hopsworks — versioning,│  │  Feature Registry:                 │
 │  lineage, discovery, reuse      │  │  same registry, product namespace  │
 └─────────────────────────────────┘  └────────────────────────────────────┘
              │                                       │
              └─────────────────┬─────────────────────┘
                                │
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

 ⑥ PROFILE BUILDING PIPELINES

 ┌─────────────────────────────────────────────────────────────────────────── ┐
 │                                                                            │
 │  User Profile Builder              Product Profile Builder                 │
 │  ┌───────────────────────────────┐ ┌──────────────────────────────────┐   │
 │  │ Input: fct_orders,            │ │ Input: fct_orders,               │   │
 │  │        fct_page_events,       │ │        fct_inventory_snapshot,   │   │
 │  │        dim_customer           │ │        pricing_feed,             │   │
 │  │                               │ │        fct_reviews,              │   │
 │  │ Computes:                     │ │        dim_product               │   │
 │  │  • RFM, lifecycle, churn     │ │                                  │   │
 │  │  • Category affinities       │ │ Computes:                        │   │
 │  │  • Purchase cycles           │ │  • Velocity & trend              │   │
 │  │  • Lifestyle tag inference   │ │  • Price elasticity              │   │
 │  │  • Behavioural signals       │ │  • Seasonal index                │   │
 │  │                               │ │  • Lifecycle stage               │   │
 │  │ Schedule: Nightly batch +    │ │  • Safety stock / reorder pt     │   │
 │  │           Streaming delta    │ │  • Return rate / quality         │   │
 │  └───────────────────────────────┘ │  • Site affinity                │   │
 │                                    │                                  │   │
 │                                    │ Schedule: Nightly batch +        │   │
 │                                    │           Real-time (price/stock)│   │
 │                                    └──────────────────────────────────┘   │
 └────────────────────────────────────────────────────────────────────────────┘
                                │
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

 ⑦ MATCHING / INTERACTION LAYER  ◀─── THE KEY ARCHITECTURAL ADDITION

 ┌─────────────────────────────────────────────────────────────────────────── ┐
 │                                                                            │
 │   USER PROFILE                          PRODUCT PROFILE                   │
 │   (user embedding)          ×           (product embedding)               │
 │        │                                       │                          │
 │        └─────────────────┬─────────────────────┘                          │
 │                          │                                                │
 │              ┌───────────▼────────────┐                                   │
 │              │    TWO-TOWER MODEL     │                                   │
 │              │   (Neural Retrieval)   │                                   │
 │              │                        │                                   │
 │              │  User Tower            │  Item Tower                      │
 │              │  • Demographics        │  • Category / brand              │
 │              │  • RFM features        │  • Velocity / lifecycle          │
 │              │  • Category affinity   │  • Price tier                    │
 │              │  • Behavioural signals │  • Quality signals               │
 │              │  • Price sensitivity   │  • Affinity graph                │
 │              │            ↓           │         ↓                        │
 │              │     user_vector(128d)  │  item_vector(128d)               │
 │              │            └──── dot product ────┘                         │
 │              │                Relevance Score                             │
 │              └───────────────────────┬────────────────────────────────── ┘│
 │                                      │                                    │
 │              ┌───────────────────────▼───────────────────────────────────┐│
 │              │              RANKING LAYER (LightGBM / XGBoost)           ││
 │              │  Features: two-tower score + context signals               ││
 │              │  Context:  time of day, channel, session depth, stock      ││
 │              │  Outputs:  final ranked list of products                   ││
 │              └───────────────────────┬───────────────────────────────────┘│
 └──────────────────────────────────────┼────────────────────────────────────┘
                                        │
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

 ⑧ USE CASES — Which Profile Powers Which Use Case

 ┌─────────────────────┬─────────────────┬───────────────────┬───────────────┐
 │  USE CASE           │ USER PROFILE    │ PRODUCT PROFILE   │ MATCH LAYER   │
 ├─────────────────────┼─────────────────┼───────────────────┼───────────────┤
 │ Demand Forecasting  │ ✗               │ ✅ Primary         │ ✗             │
 │                     │                 │ Velocity, season,  │               │
 │                     │                 │ elasticity, promo  │               │
 ├─────────────────────┼─────────────────┼───────────────────┼───────────────┤
 │ Personalized Reco   │ ✅ Primary       │ ✅ Primary         │ ✅ Two-tower   │
 │                     │ Affinity, RFM   │ Lifecycle, stock   │ + Ranker      │
 ├─────────────────────┼─────────────────┼───────────────────┼───────────────┤
 │ Replenishment       │ ✅ Cycle pattern │ ✅ Expected cycle  │ Threshold     │
 │ Nudge               │ Last purchase   │ Replenish type     │ comparison    │
 ├─────────────────────┼─────────────────┼───────────────────┼───────────────┤
 │ Customer Churn      │ ✅ Primary       │ ✗                 │ ✗             │
 │                     │ RFM, lifecycle  │                   │               │
 ├─────────────────────┼─────────────────┼───────────────────┼───────────────┤
 │ Pricing Optim.      │ ✅ Sensitivity   │ ✅ Primary         │ Segment ×     │
 │                     │ tier, CLV band  │ Elasticity, margin │ Product       │
 ├─────────────────────┼─────────────────┼───────────────────┼───────────────┤
 │ Inventory Optim.    │ ✗               │ ✅ Primary         │ ✗             │
 │                     │                 │ DoC, safety stock  │               │
 ├─────────────────────┼─────────────────┼───────────────────┼───────────────┤
 │ Assortment Planning │ ✅ Segment mix   │ ✅ Site affinity   │ Segment ×     │
 │                     │ per store       │ index, lifecycle   │ Site × SKU    │
 ├─────────────────────┼─────────────────┼───────────────────┼───────────────┤
 │ Complementary Reco  │ ✅ Affordability │ ✅ Affinity graph  │ Filter +      │
 │                     │ (price sens.)   │ Complements list   │ Rank          │
 ├─────────────────────┼─────────────────┼───────────────────┼───────────────┤
 │ Conversational Reco │ ✅ Explicit prefs│ ✅ Attributes      │ Rule-based    │
 │                     │ size, pain, etc │ size, firmness etc │ scoring       │
 ├─────────────────────┼─────────────────┼───────────────────┼───────────────┤
 │ Fraud Detection     │ ✅ Spend pattern │ ✅ High-risk cats  │ Anomaly score │
 └─────────────────────┴─────────────────┴───────────────────┴───────────────┘

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

 ⑨ SERVING & INTEGRATION LAYER

 ┌────────────────────────────────────────────────────────────────────────────┐
 │  API Gateway (REST / gRPC)                                                 │
 │  ┌────────────────────────────────────────────────────────────────────┐   │
 │  │  GET /recommend?user_id=U42&context=homepage&limit=10              │   │
 │  │    → User Feature Store (online)  +  Product Feature Store (online) │  │
 │  │    → Two-tower retrieval  →  Ranker  →  Filtered list              │   │
 │  │                                                                    │   │
 │  │  GET /recommend?user_id=U42&context=pdp&anchor_sku=SHO-001         │   │
 │  │    → Complementary engine (product affinity graph)                 │   │
 │  │    → Price sensitivity filter from user profile                    │   │
 │  │    → Ranked accessories                                            │   │
 │  │                                                                    │   │
 │  │  POST /conversation?user_id=U42                                    │   │
 │  │    → Dialogue manager (product profile attributes as constraints)  │   │
 │  └────────────────────────────────────────────────────────────────────┘   │
 │  Event Bus (Kafka)  →  CDP / CRM  →  Push / Email / Store Tablet          │
 │  BI Dashboards  →  Product performance, user cohort analytics             │
 └────────────────────────────────────────────────────────────────────────────┘

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

---

## Product / SKU Profile — Layer-by-Layer

### Why Product Profiling Matters

Without a product profile, recommendations are **user-centric but product-blind**:
- You know User A loves running shoes — but you don't know which shoe is currently
  trending, which is out of stock, which has a 30% return rate, or which is about
  to go on clearance.
- A good recommendation = right user × right product × right context.

### The 7 Layers of a Product Profile

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                         PRODUCT PROFILE                                      │
│                                                                              │
│  ① MASTER ATTRIBUTES (from SCM Product Master)                              │
│     SKU ID · EAN · Brand · Category hierarchy (L1/L2/L3)                   │
│     Supplier · Pack size · Unit of measure · Launch date                    │
│     Replenishment type: CONSUMABLE / DURABLE / FASHION / PERISHABLE         │
│                                                                              │
│  ② VELOCITY & TREND                                                          │
│     Units sold: 7d / 30d / 90d · Revenue 30d                                │
│     Velocity index (vs category avg) · WoW growth · MoM growth              │
│     Trend direction: RISING / STABLE / FALLING                               │
│                                                                              │
│  ③ LIFECYCLE STAGE                                                           │
│     NEW → GROWTH → MATURE → DECLINING → CLEARANCE                           │
│     is_new_arrival (≤30 days) · is_trending · is_discontinued                │
│                                                                              │
│  ④ PRICING INTELLIGENCE                                                      │
│     Current price · RRP · Avg selling price 30d · Cost price                │
│     Gross margin % · Price elasticity (log-log OLS or causal model)         │
│     Competitive index · Promo lift factor · Is on promotion                  │
│                                                                              │
│  ⑤ INVENTORY & SUPPLY                                                        │
│     Total stock · Days of cover (DoC) · Reorder point                       │
│     Safety stock (z × σ × √lead_time) · Lead time days                      │
│     Fill rate % · Stockout days (last 30d) · Is stockout risk               │
│                                                                              │
│  ⑥ DEMAND SIGNALS (for Forecasting)                                          │
│     Seasonal index per month (Jan–Dec, relative to annual avg)              │
│     Long-run trend slope · Weather sensitivity · Holiday sensitivity         │
│     is_seasonal · peak_month                                                 │
│                                                                              │
│  ⑦ QUALITY & CONTENT                                                         │
│     Avg review score · Review count · Return rate %                         │
│     Top return reasons · Image count · Description length                   │
│     Conversion rate (views → purchases) · Avg search rank                   │
│                                                                              │
│  ⑧ AFFINITY GRAPH (Relational)                                               │
│     frequently_bought_together: [(pid, score), ...]                          │
│     frequently_viewed_together: [(pid, score), ...]                          │
│     substitutes:                [(pid, score), ...]                          │
│     complements:                [(pid, score), ...]                          │
│     variant_group:              same product, diff size/colour/flavour       │
│     product_embedding:          128-dim vector (two-tower / item2vec)        │
│                                                                              │
│  ⑨ SITE AFFINITY                                                             │
│     Per-store velocity index · Segment affinity per store                   │
│     Which stores stock this SKU                                              │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## The Matching Layer — How User × Product Connect

```
                USER PROFILE                   PRODUCT PROFILE
                    │                               │
          ┌─────────┘                               └──────────┐
          │                                                    │
          ▼                                                    ▼
   ┌────────────────┐                           ┌─────────────────────┐
   │   User Tower   │                           │    Item Tower        │
   │                │                           │                     │
   │ • RFM (3 feats)│                           │ • Category (embed)  │
   │ • Cat affinity │                           │ • Velocity index    │
   │ • Price sens.  │                           │ • Lifecycle stage   │
   │ • Lifecycle    │                           │ • Review score      │
   │ • Behavioural  │                           │ • Price tier        │
   │ • Demographics │                           │ • Margin band       │
   │        ↓       │                           │        ↓            │
   │  user_vec[128] │                           │  item_vec[128]      │
   └───────┬────────┘                           └──────────┬──────────┘
           │                                               │
           └────────────────────┬──────────────────────────┘
                                │
                     dot_product(u, v) → ANN retrieval
                     (FAISS / Pinecone / Weaviate)
                                │
                    Top-K candidate products
                                │
                    ┌───────────▼────────────────────┐
                    │      RANKER (LightGBM)          │
                    │                                 │
                    │  Cross-feature inputs:          │
                    │  • two-tower score              │
                    │  • user.price_sensitivity       │
                    │       × product.price_tier      │
                    │  • user.category_affinity       │
                    │       × product.lifecycle       │
                    │  • product.is_in_stock          │
                    │  • product.stockout_risk        │
                    │  • context (time, channel)      │
                    │  • business rules (margins)     │
                    │                                 │
                    └────────────────────────────────┘
                                │
                      Final Ranked Recommendations
```

---

## Product Lifecycle × Recommendation Strategy

```
Product Lifecycle Stage → What recommendation action to take

NEW          → Feature prominently in "New Arrivals" + Exploration engine
               Weight boost for users with high category affinity

GROWTH       → Highlight "Trending Now" · Cross-sell aggressively
               Complementary reco into bundles

MATURE       → Replenishment nudge (for consumables)
               Substitute risk — block if better variant launched

DECLINING    → Suppressed in standard reco feed
               Surface in "Last Chance" / bundle deals
               Input to Pricing Optimisation (clearance logic)

CLEARANCE    → Price-sensitive users see it first
               Never recommended to Premium / Low-churn users
               (avoid anchoring them on low price)

SEASONAL     → Proactively surface 3-4 weeks before peak month
               Suppressed outside seasonal window
               Pair with seasonal demand forecast output
```

---

## Replenishment Type × User Cycle Logic

```
product.replenishment_type × user.purchase_cycle

CONSUMABLE   (ink, shampoo, noodles)
  → Product has a population-level expected cycle
  → Compared against user's observed cycle
  → More accurate: personalised prediction

DURABLE      (TV, mattress, shoes)
  → No cycle (typically bought once)
  → Trigger: warranty expiry / category re-entry signal
  → Input to Conversational recommender on re-engagement

FASHION      (clothes, seasonal items)
  → Seasonal trigger + new collection launch
  → Size / colour affinity from past purchases

PERISHABLE   (fresh food)
  → Very short cycle (weekly)
  → High urgency — drive to add to weekly basket

SUBSCRIPTION → Pre-enrolled, send stock-out risk alert
```

---

## Key Design Rules for Product Profiling

1. **Never recommend an out-of-stock product.** `product.inventory.is_in_stock` is
   a hard filter in the ranker — checked from the online feature store in real time.

2. **Suppress declining / high-return products** from standard recommendation feeds.
   Route them to clearance-specific surfaces only.

3. **Price sensitivity cross-filter.**
   `user.price_sensitivity == HIGH` → filter out products where
   `product.pricing.current_price > user.category_avg_price × 1.2`.

4. **New product cold-start.** A new SKU has no co-purchase history.
   Use category embeddings + content-based similarity to its category neighbours
   until enough interaction data accumulates (typically 30d / 100 purchases).

5. **Affinity graph is directional for pricing.**
   Complement direction: shoes → shoe bag (upsell from low-margin to accessory).
   Substitute direction: use to retain customer if anchor SKU is out-of-stock.

6. **Seasonal index drives proactive nudge timing.**
   `current_month_index > 1.4 AND days_to_peak_month <= 21` → trigger seasonal
   recommendations proactively, before demand spike.

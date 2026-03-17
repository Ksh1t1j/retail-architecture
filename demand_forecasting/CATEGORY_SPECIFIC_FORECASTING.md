# Category-Specific Forecasting — Walmart / Costco / Amazon Scale

## Why Category Matters

The existing ABC/D segmentation and model selector treat all series symmetrically.
That breaks down when the same "D item" label applies to:
- A dead electronics SKU (genuinely obsolete — use heuristic and prepare clearance)
- A seasonal dairy flavour (returns in 3 months — suppress "dead" classification)
- A fresh produce line (zero sales = likely stockout or seasonal, not dead)

Category domain knowledge must flow into: segmentation thresholds, model choice,
feature engineering, and — crucially — the **optimization objective**.

---

## Category Taxonomy

```
┌─────────────────────────────────────────────────────────────────────────────┐
│  CATEGORY         DEMAND PHYSICS          SHELF LIFE   REPLEN CYCLE  KEY    │
│                                                                       RISK   │
├─────────────────────────────────────────────────────────────────────────────┤
│  Electronics      Lumpy, event-driven     ∞ (durable)  Weeks-months  Under- │
│                   Lifecycle decay          │            Long lead time stock  │
│                   Review-sentiment driven  │                           +obsolete│
├─────────────────────────────────────────────────────────────────────────────┤
│  Grocery (Dry)    High freq, promo-driven  6-24 months  Days-weeks    Over-  │
│                   Price elastic            │            High velocity  stock  │
│                   Day-of-week pattern      │                           (COGS) │
├─────────────────────────────────────────────────────────────────────────────┤
│  Green Grocery    Weather-driven           2-7 days     Daily-3 days  Waste  │
│  (Fresh Produce)  Supply-side shocks       PERISHABLE   Short         +stock │
│                   Harvest seasonality      │            out combined          │
├─────────────────────────────────────────────────────────────────────────────┤
│  Dairy            Expiry-constrained       7-30 days    Daily-weekly  Waste  │
│                   Steady baseline + promo  PERISHABLE   Short         +food  │
│                   Cold chain dependent     │                           safety │
├─────────────────────────────────────────────────────────────────────────────┤
│  Kitchen Items    Bimodal: durable +       ∞ / 1-2 yrs  Weekly-month  Slow  │
│                   consumable               Mixed        Mixed          moving │
│                   Gift-season spikes       │                           stock  │
├─────────────────────────────────────────────────────────────────────────────┤
│  Utilities        Steady state             1-3 years    Monthly       Dead   │
│  (HH cleaning,   Low volatility           Semi-dur.    Low urgency    stock  │
│  paper goods)    Mild promo lift           │                                 │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## How Each Category Changes the Architecture

### 1. Electronics

**Demand pattern:** High-value, low-frequency, lumpy. ADI ≥ 1.33 for many SKUs.
One product launch or social media moment shifts demand by 5-10×.

**Segmentation override:**
- A newly launched flagship phone is `NEW` by history rule, but should get
  a hot-start model (use manufacturer ramp curve + social trend signals).
- A SKU with 0 sales for 45 days could be out-of-stock, not dead — check
  inventory before classifying `D`.

**Model routing adjustments:**
```
Electronics A-items, high revenue (>$100k)  → ZINB (lumpy probabilistic)
Electronics A-items, standard               → Two-part model
Electronics B-items                         → TSB (handles spikes cleanly)
Electronics new launches (<60 days)         → Analogue cold-start
Electronics end-of-life / successor launch  → TSB with declining alpha
```

**Additional features:**
```
product_generation          : gen_1 / gen_2 / gen_3 (lifecycle position)
days_since_model_launch     : product age in catalogue
successor_announced_flag    : 1 if newer model announced (causes decline)
tech_event_proximity        : days to/from Apple Event, CES, Amazon Prime Day
review_velocity_7d          : rate of new reviews (proxy for social buzz)
avg_star_rating             : negative reviews → demand suppression
price_drop_flag             : sudden price cut → demand spike signal
competitor_oos_flag         : competitor OOS → demand shift to this SKU
```

**Evaluation target:**
- Bias must be slightly negative (prefer under-forecast) because
  obsolescence risk > stockout risk for high-ticket electronics.
- Track forecast accuracy separately for launch / peak / decline phases.

---

### 2. Grocery (Dry / Ambient)

**Demand pattern:** High frequency, smooth to erratic, strongly promo-driven.
Day-of-week and pay-period patterns dominate. Price is the primary lever.

**Segmentation note:**
- Nearly all Grocery A/B items are "smooth" — intermittency is rare.
- Promo weeks need separate evaluation (exclude from baseline WAPE).
- "New" groceries (own-brand launches) behave like analogue cold-starts.

**Model routing:**
```
Grocery A-items             → Global LightGBM (daily), promo features required
Grocery B-items             → Global LightGBM (weekly)
Grocery on active promo     → Promo-uplift model on top of baseline
Grocery new SKU             → Category-analogue cold-start
```

**Additional features:**
```
is_circular_ad              : featured in weekly printed / digital circular
is_endcap_display           : physical in-store endcap placement (Walmart/Costco)
promo_type                  : BOGO / % off / multi-buy / clearance
weeks_in_current_promo      : promo fatigue — demand declines in week 3+
competitor_promo_flag       : competitor running same category promo
price_gap_to_private_label  : national brand vs store brand price differential
days_to_payday              : distance to 1st / 15th (grocery spikes on payday)
basket_attachment_rate_7d   : how often this item appears with other items
```

**Promo Uplift Model (separate layer on top of base forecast):**
```
uplift_factor = f(promo_type, discount_pct, category, weeks_in_promo,
                  is_circular_ad, is_endcap, historical_promo_lift)

Where historical_promo_lift is computed as:
  mean(sales_in_promo_weeks) / mean(sales_in_matched_non_promo_weeks)

Apply multiplicatively:
  promo_forecast = base_forecast × uplift_factor
```

---

### 3. Green Grocery (Fresh Produce)

**This is the hardest forecasting problem in retail.** Two competing risks:
- Stockout: fresh produce out of stock → lost sale + customer dissatisfaction
- Waste: over-ordered produce goes bad → direct P&L write-off (spoilage cost)

**The objective function changes:**
```
Standard retail:  minimize WAPE (symmetric)
Fresh produce:    minimize (α × waste_units + β × stockout_units)
                  where typically β > α (stockout worse than small waste)
                  → intentional slight over-forecast bias for fresh
```

**Demand pattern:** Weather is the #1 driver after season. Harvest supply shocks
create sudden stockouts. Demand spikes pre-holiday cooking occasions.

**Segmentation overrides:**
- Never classify fresh produce as `D` — zero sales means OOS or end-of-season.
- Minimum order quantity (MOQ) is set by supply side, not demand model alone.
- Shelf life cap: you cannot order more than (shelf_life_days × daily_demand).

**Model routing:**
```
Fresh produce (all segments)    → Perishable-aware Global LightGBM
                                  (custom loss: asymmetric cost function)
Fresh produce, weather event    → Re-score immediately (streaming path)
Fresh produce new variety       → Analogue crop (same crop family, last year)
```

**Additional features:**
```
shelf_life_days                 : remaining shelf life of current stock
weather_temp_max_3d_avg         : temperature → accelerated spoilage + demand shift
weather_precipitation           : rain → fewer shoppers in physical stores
crop_supply_index               : harvest availability (upstream supply signal)
days_to_cooking_occasion        : pre-Thanksgiving, pre-Christmas cooking
category_waste_rate_7d          : recent spoilage rate (supply-side feedback)
substitute_availability         : if primary OOS, demand shifts to substitute
```

**Order quantity model (downstream of forecast):**
```
order_qty = min(
    forecast_demand × (1 + safety_buffer),     # demand-driven
    shelf_life_days × forecast_daily_demand,   # shelf-life cap
    available_supply × fill_rate_estimate      # supply-side cap
)
```

---

### 4. Dairy

**Similar to fresh produce but with tighter constraints:**
- Shorter shelf life (7-30 days vs 2-7 for fresh)
- Cold chain dependency: ordering decisions trigger cold-chain logistics
- Food safety regulatory requirements: no sale within N days of expiry
- High service level requirement (dairy is a basket anchor — customers leave
  if milk is OOS)

**Segmentation override:**
- Dairy A-items (milk, curd, cheese) should have minimum service level ≥ 98%.
  Over-forecast bias is preferred — waste cost < lost basket cost.
- Promotional dairy (seasonal flavours, limited editions) behave erratically.

**Model routing:**
```
Dairy staples (milk, curd)      → Global LightGBM, service-level constrained
                                  (output is order quantity, not just forecast)
Dairy seasonal / promo          → Two-part model (demand probability + size)
Dairy near-expiry               → Markdown trigger (pricing optimization)
```

**Additional features:**
```
days_to_expiry_batch            : days until current batch expires
cold_chain_breach_flag          : temperature exceedance event
is_private_label_dairy          : store brand vs national brand (different elasticity)
morning_delivery_window         : dairy is restocked AM; forecast horizon is intra-day
weekend_flag                    : dairy demand peaks Sat-Sun (family consumption)
```

**Markdown / Clearance Integration:**
```
When days_to_expiry ≤ 3:
  → Trigger automated markdown (10% → 25% → 50% discount)
  → Forecast "markdown demand lift" using price elasticity
  → Goal: sell before expiry, recover partial margin
```

---

### 5. Kitchen Items

**Two distinct sub-populations that need separate treatment:**

```
Durable kitchen (pots, pans, appliances, knives):
  → Similar to Electronics: lumpy, event-driven (weddings, housewarming),
    gift seasons (Christmas, Diwali), high average ticket
  → Model: Two-part / TSB / ZINB for high-value items

Consumable kitchen (cleaning supplies, foils, bags, sponges):
  → Similar to Dry Grocery: smooth, high frequency, promo-sensitive
  → Model: Global LightGBM
```

**Routing rule addition:**
```python
if category == "kitchen" and unit_price > 500:   # durable threshold
    → route as electronics-style (lumpy models)
elif category == "kitchen" and unit_price <= 500: # consumable threshold
    → route as grocery-style (global LightGBM)
```

**Additional features:**
```
product_sub_type                : durable / consumable
gifting_season_proximity        : days to Christmas/Diwali/Mother's Day
registry_demand_flag            : wedding/baby registry demand uplift
bundle_flag                     : part of a bundle (cookware set, etc.)
```

---

### 6. Utilities (Household Cleaning, Paper Goods)

**Demand pattern:** Most predictable category. Stable, low volatility.
Bulk-buying at Costco creates "pantry-loading" demand spikes then lulls.

**Model routing:**
```
Utilities A/B items             → Global LightGBM (weekly granularity sufficient)
Utilities C items               → 12-week moving average (accurate enough)
Utilities at Costco (bulk)      → Adjust for pack-size demand (cases, not units)
```

**Costco-specific pattern:**
```
Costco members buy in bulk → demand spikes → 6-8 week lull → next bulk purchase
Feature: days_since_last_customer_purchase (at customer segment level)
         → pantry_depletion_score (proxy for repurchase probability)
```

---

## Channel Split: Online vs Offline

Hybrid retailer (physical stores + Amazon-style website) means demand patterns
diverge by channel. The same SKU has different:
- Day-of-week patterns (online peaks Friday; offline peaks Saturday)
- Event sensitivity (online spikes on flash sales; offline on in-store events)
- Return rates (online returns ~2× offline for electronics, clothing)
- Lead-time sensitivity (online: next-day delivery changes demand timing)

**Architectural decision: separate models per channel or channel as a feature?**

```
Option A — Channel as feature (simpler):
  Add channel_type = ONLINE / OFFLINE to feature set.
  Pros: shared learning, one model, simpler ops.
  Cons: may not capture different seasonality patterns.
  When to use: majority of SKUs, grocery, dairy, utilities.

Option B — Separate models per channel (more accurate):
  Train model_online and model_offline separately.
  Pros: captures channel-specific patterns cleanly.
  Cons: doubles training and inference jobs; harder reconciliation.
  When to use: Electronics (very different online/offline demand),
               Fresh produce (online grocery vs in-store).
```

**Recommended split:**
```
Online-only SKUs        → online model only (obvious)
Offline-only SKUs       → offline model only
Electronics             → separate online / offline models
Grocery/Dairy           → channel as feature (shared model)
Fresh Produce           → separate (dark-store delivery vs physical)
```

**Channel reconciliation:**
```
Total brand forecast = online_forecast + offline_forecast
Buying team works at total level; channel ops work at channel level.
MinTrace reconciliation (same as site-level) keeps them consistent.
```

---

## Modified ABCConfig per Category

The `ABCConfig` thresholds in `segmentation/abc_classifier.py` need
category-specific overrides:

```python
CATEGORY_ABC_OVERRIDES = {
    "electronics": ABCConfig(
        a_revenue_pct   = 0.60,   # electronics are more lumpy, fewer A items
        dead_item_days  = 120,    # electronics sit longer before considered dead
        min_history_weeks = 12,   # need more history for lumpy series
    ),
    "fresh_produce": ABCConfig(
        dead_item_days  = 14,     # 14 days no sale = likely seasonal/OOS (short)
        min_history_weeks = 4,    # seasonal crops, accept shorter history
        adi_threshold   = 1.1,    # fresh items: lower ADI threshold before intermittent
    ),
    "dairy": ABCConfig(
        dead_item_days  = 21,     # dairy products cycle faster
        min_history_weeks = 4,
    ),
    "grocery": ABCConfig(
        a_revenue_pct   = 0.70,   # standard
        dead_item_days  = 90,
    ),
    "utilities": ABCConfig(
        a_revenue_pct   = 0.75,   # utilities: more series qualify as A (stable)
        dead_item_days  = 180,    # slow movers, but not dead
    ),
}
```

---

## Category-Aware Model Selection Rules (additions to DEFAULT_RULES)

These rules are prepended at higher priority than the generic rules:

```python
CATEGORY_RULES = [

    # Fresh produce — always perishable-aware model
    ModelSelectionRule(
        name="fresh_produce_any", priority=5,
        conditions={"category_l1": "fresh_produce"},
        model="lgbm_global",          # use asymmetric loss variant
        reason="Fresh produce — perishable-aware LightGBM (asymmetric loss)",
    ),

    # Dairy staples — high service level
    ModelSelectionRule(
        name="dairy_staple_a", priority=6,
        conditions={"category_l1": "dairy", "segment": "A"},
        model="lgbm_global",
        reason="Dairy A-item — service-level constrained LightGBM",
    ),

    # Electronics, high-value lumpy — ZINB for safety stock accuracy
    ModelSelectionRule(
        name="electronics_lumpy_highval", priority=7,
        conditions={
            "category_l1": "electronics",
            "total_revenue": lambda r: r > 50_000,
            "intermittency_class": lambda c: c in ("lumpy", "intermittent"),
        },
        model="zinb",
        reason="Electronics high-value lumpy — ZINB for safety stock",
    ),

    # Electronics, end-of-life
    ModelSelectionRule(
        name="electronics_eol", priority=8,
        conditions={
            "category_l1": "electronics",
            "lifecycle_stage": lambda s: s in ("declining", "clearance"),
        },
        model="tsb",
        reason="Electronics end-of-life — TSB handles obsolescence",
    ),

    # Kitchen durable (high ticket) — electronics-style routing
    ModelSelectionRule(
        name="kitchen_durable", priority=9,
        conditions={
            "category_l1": "kitchen",
            "unit_price": lambda p: p > 500,
        },
        model="two_part",
        reason="Durable kitchen — lumpy demand, two-part model",
    ),
]
```

---

## Evaluation Framework by Category

Never report a single WAPE number across all categories — it is dominated by
high-volume grocery and hides poor performance in other verticals.

| Category | Primary Metric | Target | Secondary | Note |
|----------|---------------|--------|-----------|------|
| Electronics | WAPE by lifecycle phase | A: <30%, B: <40% | Bias: ±5% | Separate launch/peak/decline |
| Grocery | WAPE + Promo WAPE | A: <15%, Promo: <25% | Bias: ±3% | Report promo weeks separately |
| Fresh Produce | Waste units + Stockout units | Waste <5%, Stockout <2% | CRPS | Asymmetric metric |
| Dairy | Service Level (fill rate) | >98% A-items | Waste % | Bias slightly positive OK |
| Kitchen (durable) | WAPE | <40% | Bias ±5% | Event weeks excluded |
| Kitchen (consumable) | WAPE | <20% | Bias ±3% | Like grocery |
| Utilities | WAPE | <15% | Bias ±2% | Weekly granularity |
| All channels | Online WAPE vs Offline WAPE | Tracked separately | — | Never blended |

---

## Summary: What Changes Vs. Generic Architecture

```
Component               Generic Approach        Category-Aware Addition
─────────────────────────────────────────────────────────────────────────
ABCConfig               One threshold set       Per-category overrides
Model routing           Segment only            Segment × Category × Price tier
Features                Core lag/calendar set   Category-specific features added
Loss function           RMSE / quantile         Asymmetric for perishables
Optimization objective  Minimize WAPE           Minimize cost(waste + stockout)
Dead item threshold     90 days fixed           14d fresh, 120d electronics
Evaluation              Single WAPE             Per-category metric suite
Channel handling        Single model            Channel split for Electronics/Fresh
Markdown integration    None                    Expiry-triggered pricing for dairy/fresh
```

# External Signals & Feedback Loop Architecture

## The Unified Signal Picture

Everything connects. Every signal — whether it's a 1-star review, a refused
delivery, or a news headline about gas scarcity — flows through the same
architecture and impacts demand, pricing, inventory, and recommendations.

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                    THE FULL SIGNAL UNIVERSE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    INTERNAL SIGNALS                      EXTERNAL SIGNALS
    (from our own operations)             (from the world)
    ─────────────────────                 ────────────────────────────────

    Reviews & Ratings                     News & Supply Events
    • Aspect-based sentiment              • Gas scarcity → induction surge
    • Review velocity                     • Port strike → import delay
    • Fake review risk                    • Government policy → category ban

    RTO & Cancellations                   Weather
    • RTO rate per user / SKU             • Heat wave → AC/cooler surge
    • Cancel rate & window                • Rain → umbrella/raincoat surge
    • Payment mode risk                   • Cold snap → heater/winter wear

    App Signals                           Festivals (planned)
    • Cart abandons                       • Diwali → lights, gifts, electronics
    • Wishlist signals                    • Holi → colors, water guns
    • Failed searches                     • Eid → clothing, perfumes
    • Session depth                       • IPL → TVs, snacks, merchandise

    Order Fulfillment                     Social Trends (sudden)
    • Delivery success rate               • Viral recipe → ingredient surge
    • On-time delivery rate               • Influencer product → brand spike
    • Courier reliability                 • Meme commerce → novelty surge

                                          Economic Signals
                                          • Fuel price hike → travel drop
                                          • Inflation → premiumisation stall
                                          • Rate cut → big-ticket surge

                                          Competitor Signals
                                          • Rival sale → price match needed
                                          • Rival OOS → capture their demand
                                          • New competitor launch → defend share

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                    WHERE SIGNALS FLOW (4 DOWNSTREAM SYSTEMS)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  ┌────────────────────────────────────────────────────────────────────────┐
  │ SIGNAL SOURCE                                                         │
  │ (Internal or External)                                                │
  └──────────────────────────────────┬───────────────────────────────────┘
                                     │
          ┌──────────────────────────▼──────────────────────────┐
          │           SIGNAL PROCESSING LAYER                   │
          │                                                     │
          │  Internal:  Review NLP pipeline                     │
          │             RTO/Cancel aggregator                   │
          │             Internal demand corrector               │
          │                                                     │
          │  External:  Event detector (NLP on news feed)       │
          │             Category impact resolver (graph BFS)    │
          │             Festival calendar loader                 │
          └─────────────────────────────────────────────────────┘
                    │               │               │
          ┌─────────▼──────┐  ┌────▼──────┐  ┌────▼──────────────┐
          │  DEMAND         │  │  PRICING  │  │  RECOMMENDATIONS   │
          │  FORECASTING    │  │  ENGINE   │  │  RANKER            │
          │                 │  │           │  │                    │
          │  • Corrected    │  │  • Event  │  │  • Boost multiplier│
          │    true demand  │  │    pricing│  │    per SKU         │
          │  • Event        │  │  • RTO    │  │  • Propagation     │
          │    covariates   │  │    margin │  │    path boosts     │
          │  • Multiplier   │  │  • Review │  │  • Suppression     │
          │    overrides    │  │    quality│  │  • Conversational  │
          └─────────────────┘  └───────────┘  └────────────────────┘
                    │               │               │
          ┌─────────▼───────────────▼───────────────▼──────────────┐
          │                  INVENTORY & OMS                        │
          │  • Safety stock uplift during events                    │
          │  • Accelerated reorder on demand surge                  │
          │  • Suppress high-RTO SKUs from OMS priority            │
          └────────────────────────────────────────────────────────┘

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

---

## Internal Signals → Demand & Pricing Feedback Loops

### Loop 1: Reviews → Demand Correction → Pricing

```
Review text (ABSA pipeline)
    │
    ▼
Aspect scores per SKU (quality, value, sizing, delivery)
    │
    ├── Rating trend DECLINING? ──────────────────────────────────────────┐
    │     Forward demand multiplier applied: 0.70-0.90×                  │
    │     Base forecast suppressed → less inventory ordered              │
    │     Pricing: -8% markdown to clear stock                           │
    │                                                                    │
    └── Rating trend IMPROVING? ───────────────────────────────────────┐ │
          Forward demand multiplier: 1.10-1.30×                       │ │
          Pricing: +3% quality premium can be applied                 │ │
          Reco: boost multiplier +20% in ranker                       ▼ ▼
                                                               Feature Store
                                                               demand_covariate
                                                               review_adj_multiplier
```

### Loop 2: RTO → True Demand → Pricing

```
Gross orders placed: 1,000/day
    │
    × (1 - cancellation_rate = 0.18)  → 820 "real intent" orders
    │
    × (1 - rto_rate × 0.5 = 0.10)    → 738 "truly delivered" orders
    │
    = TRUE DEMAND: 738 units/day
    (vs apparent 1,000 — 26% inflation in the raw signal!)
    │
    ├── Base demand forecast sees 738 (not 1,000) → more accurate
    │
    └── RTO cost per unit: 0.12 × 2 × ₹80 = ₹19.2 hidden cost
          → Effective margin reduced from 22% to 17%
          → Pricing engine: raise price by ₹19.2 to restore margin
             (unless event constraint says MUST_HOLD)
```

### Loop 3: Cancellation Pattern → Demand Signal Quality

```
Cancellation reasons:
  40% "Found cheaper elsewhere"     → competitive price event
  30% "Changed mind"                → impulse segment, demand was soft
  20% "Delivery too long"           → fulfilment issue, not demand issue
  10% "Wrong item"                  → listing quality / UX issue

Each reason routes to a different corrective action:
  "Found cheaper"  → Competitor price monitoring → pricing response
  "Changed mind"   → Filter demand signal: remove impulse cancels from forecast
  "Delivery long"  → OMS: SLA improvement needed; courier switch
  "Wrong item"     → Catalogue team: fix listing description / images
```

---

## External Events → Full Impact Chain

### Example: Gas Scarcity Event

```
SIGNAL DETECTION
  News API: "LPG cylinder availability down 40% in metros"
  Confidence: 0.85 (multiple sources confirm)
  Event type: SUPPLY_SHOCK
  Duration estimate: MEDIUM (4-8 weeks)
  Geography: Mumbai, Delhi, Bangalore, Chennai
       │
       ▼
CATEGORY IMPACT GRAPH (BFS traversal)

  DIRECT IMPACTS (lag=0 days):
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Induction Cooktops    │ SURGE 2.8×  │ SHOULD_HOLD (no gouging)    │
  │ Microwave Ovens       │ SURGE 2.2×  │ SHOULD_HOLD                 │
  │ Electric Stoves       │ SURGE 2.0×  │ SHOULD_HOLD                 │
  │ LPG Cylinders         │ DROP  0.3×  │ MUST_HOLD (essential goods) │
  └─────────────────────────────────────────────────────────────────────┘
       │
       ▼ (decay: 0.75, lag: 2 days)
  DOWNSTREAM LEVEL 1:
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Induction-Compatible Cookware  │ SURGE 2.1×  │ lag: 2 days         │
  │   (attribute filter: flat base, magnetic material)                 │
  │ Microwave-Safe Containers      │ SURGE 1.65× │ lag: 2 days         │
  │ Electric Kettles               │ MILD 1.26×  │ lag: 1 day          │
  └─────────────────────────────────────────────────────────────────────┘
       │
       ▼ (decay: 0.70, lag: +3 days)
  DOWNSTREAM LEVEL 2:
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Induction Woks & Kadais         │ SURGE 1.47× │ lag: 5 days        │
  │ Microwave Cookware              │ MILD  1.15× │ lag: 5 days        │
  │ Cookbooks (Induction Recipes)   │ MILD  1.10× │ lag: 7 days        │
  │ Kitchen Shelves & Storage       │ MILD  1.05× │ lag: 9 days        │
  └─────────────────────────────────────────────────────────────────────┘
       │
       ▼
  DEMAND FORECASTING:
    Induction Cooktops forecast:  base=50 units/day → event adj=140 units/day
    Safety stock uplift:          +630 units (7 days of extra demand)
    Reorder trigger:              IMMEDIATE → alert procurement
       │
       ▼
  PRICING:
    Constraint: SHOULD_HOLD (supply shock → ethical hold)
    Result: No price raise even though demand 2.8×
    (Raising price during gas crisis would be brand-damaging + regulatory risk)
       │
       ▼
  RECOMMENDATIONS:
    User opens app → "Gas shortage in your city"
    Category page for Cooking: Induction cooktops boosted to top
    PDP for Gas Stove: "Customers also viewed: Induction Cooktop"
                        + complementary cookware recommendations
    Email campaign: "Beat the gas shortage — switch to induction"
    Push notification to gas stove owners: "Stock up on induction alternatives"
```

### Example: Diwali (Planned Festival)

```
SIGNAL DETECTION
  Festival calendar: Diwali confirmed Oct 20
  Current date: Oct 3  → 17 days lead time
  Confidence: 1.0 (planned event)
       │
       ▼
TIMELINE-BASED STAGING (planned events use advance schedule):

  Day -21 to -14:  Pre-Diwali cleaning demand
    Cleaning Products: 2.0×, Home Organisation: 1.5×

  Day -14 to -7:   Decoration and lighting procurement
    String Lights: 4.5×, Diyas: 4.0×, Rangoli: 3.5×

  Day -7 to -3:    Gift shopping peak
    Gift Hampers: 5.0×, Electronics: 2.1×, Clothing: 2.8×
    Sweets & Dry Fruits: 3.2×

  Day -3 to 0:     Last-mile rush
    Express delivery slots priced up, push notifications
    Price: SHOULD_LOWER for electronics (festival sale drives loyalty)
         : CAN_RAISE for Gift Hampers (inelastic demand + gifting occasion)

  Day +1 to +5:    Post-festival tail
    All categories return to baseline + 10% over ~5 days
       │
       ▼
INVENTORY PLANNING (17 days out — enough time to restock):
  Procurement alert: "Diwali in 17 days"
  Induction lights: order 4.5× normal quantity (seasonal)
  Gift Hampers: source from 3 suppliers (demand peak + diversity)
  Electronics: negotiate festival pricing with OEM partners
       │
       ▼
RECOMMENDATIONS (personalised by user profile):
  High-CLV user:        Premium gift hampers + electronics
  Budget user:          Value sweets + affordable lights
  Home owner:           Lights, decor, cleaning products
  Corporate buyer:      Bulk gift hamper catalogue
  Gift sender (inferred from past Diwali purchase): "Sending gifts this Diwali?"
```

### Example: Viral Social Trend (Sudden)

```
SIGNAL DETECTION
  Twitter/Instagram API: Sudden spike in "air fryer pasta" queries
  Google Trends: "air fryer" search volume +340% in 6 hours
  Source confidence: 0.75 (social signal, not confirmed news)
  Duration estimate: SPIKE (1-3 days, may extend to SHORT)
       │
       ▼
IMMEDIATE RESPONSE (<15 minutes from detection):

  Direct impact: Air Fryers → SURGE 2.5×
  Downstream:
    Air Fryer Accessories → 1.5×
    Oil Sprayers → 1.1×
    Pasta (dry) → 1.8×   ← cross-category: food + appliance
    Parmesan Cheese → 1.4× ← recipe ingredient

  Recommendation response:
    Homepage banner: "Trending: Air Fryer Pasta"
    Air Fryer search ranking: boost all variants
    Content push: "Air Fryer recipe collection"
    Email (to users who own an air fryer): "New trending recipe!"
    Email (to users who don't): "Why everyone's talking about Air Fryers"

  Pricing:
    SHOULD_HOLD — social trend is volatile, price raise risks brand backlash

  Inventory:
    Flag to warehouse: check air fryer stock → potential reorder in 4h window
    Confidence low → don't over-commit procurement; monitor 6h before order
```

---

## The Propagation Graph — Why It's an Architecture, Not a Lookup Table

A simple "event → category" lookup table would miss:

```
Gas Scarcity
  → A lookup says: boost Induction Cooktops
  → The graph reveals:
       Induction Cooktops
         → Induction cookware (attribute filter: flat base, magnetic)
            → Induction woks, kadais, pressure cookers
         → Electric kettles (complement)
         → Cookbooks (complement, lag 5d)
         → Kitchen shelving (complement, lag 7d)
       Microwave Ovens (substitute path)
         → Microwave containers (downstream)
         → Microwave recipe books
       Traditional cookware (INVERSE — demand DROPS)
       Gas Stoves (INVERSE — demand DROPS, MUST_HOLD price)

A lookup table gives you 1 category.
The graph gives you 12+ categories with accurate multipliers, lags, and constraints.
```

The graph is:
- **Static base**: category relationship edges (defined in `category_impact_graph.py`)
- **Dynamic overlay**: event-specific multipliers applied at runtime
- **Persisted in**: Neo4j (production) or adjacency dict (small deployment)
- **Traversal**: BFS with depth limit=3 and minimum multiplier threshold

---

## Unified Demand Signal Composition

```
FINAL DEMAND = BASE_FORECAST × INTERNAL_CORRECTIONS × EXTERNAL_MULTIPLIER

Where:
  BASE_FORECAST        = LightGBM / DeepAR model output (historical + seasonal)

  INTERNAL_CORRECTIONS = (1 - cancel_rate)           ← true net demand
                       × (1 - rto_rate × 0.5)        ← delivery success
                       × review_sentiment_multiplier  ← quality signal
                       × fake_review_dampener         ← manipulation guard

  EXTERNAL_MULTIPLIER  = event_1_multiplier
                       × event_2_multiplier           ← multiple events compose
                       × social_trend_multiplier

  Example (Induction Cooktop during Gas Scarcity):
    Base: 50 units/day
    Internal corrections: × 0.92 (8% cancel + RTO correction) = 46 units
    External multiplier:  × 2.8  (gas scarcity event)         = 129 units
    Final forecast:       129 units/day
    Extra safety stock:   129 × 7 = 903 units buffer
```

---

## Pricing Decision Matrix — All Signals Together

```
┌────────────────────────────┬─────────────────┬──────────────────────────────┐
│ SIGNAL CONDITION           │ PRICING ACTION  │ ETHICAL CONSTRAINT           │
├────────────────────────────┼─────────────────┼──────────────────────────────┤
│ Supply shock (SUPPLY_SHOCK)│ SHOULD_HOLD     │ No raise — brand + regulatory│
│ Health alert               │ MUST_HOLD       │ Hard block — never raise     │
│ Heat wave (WEATHER, AC)    │ CAN_RAISE ≤8%   │ Soft cap — monitor backlash  │
│ Festival (non-essential)   │ SHOULD_LOWER    │ Drive volume, build loyalty  │
│ Festival (gift items)      │ CAN_RAISE ≤12%  │ Inelastic gifting demand     │
│ Social trend / viral       │ SHOULD_HOLD     │ Volatile — don't anchor high │
│ Competitor sale            │ SHOULD_LOWER    │ Price match + margin floor   │
│ Competitor OOS             │ CAN_RAISE ≤10%  │ Capture demand, soft cap     │
│ Declining reviews          │ SHOULD_LOWER -8%│ Clear + protect brand        │
│ Improving reviews (4.3+)   │ CAN_RAISE +3%   │ Quality premium justified    │
│ High RTO margin squeeze    │ CAN_RAISE ₹X    │ Cover logistics cost only    │
│ High cancel rate           │ SHOULD_HOLD     │ Investigate first            │
└────────────────────────────┴─────────────────┴──────────────────────────────┘

HARD RULE: Any raise >15% requires human approval before applying.
HARD RULE: MUST_HOLD cannot be overridden by any automated logic.
```

---

## Recommendation Changes During Events

```
STANDARD RANKER SCORE
  = two_tower_score × product_health × user_affinity × context_signals

EVENT-ENHANCED RANKER SCORE
  = two_tower_score
  × product_health
  × user_affinity
  × context_signals
  × event_boost_multiplier    ← NEW: from ExternalEvent.category_impacts
  × propagation_path_weight   ← NEW: direct(1.0) > downstream(0.75) > complement(0.5)

Event-specific recommendation surfaces:
  • Trending banner: top event-boosted categories
  • "Beat the [event]" landing page
  • Cross-sell overlay: "Customers switching from X are buying Y"
  • Proactive push (if user has relevant product or is in affected city)
  • Email campaign segmented by: owns triggering product / in affected city / relevant affinity
```

---

## External Signal Ingestion Pipeline

```
Signal Sources → Kafka → Processor → ExternalEvent → Downstream

┌──────────────────────┐    ┌────────────────────────────────────────────────┐
│  NEWS APIs           │    │  EVENT DETECTION & CLASSIFICATION              │
│  • NewsAPI.org       │───▶│  • NLP: zero-shot classification               │
│  • GDELT             │    │    (event_type: SUPPLY_SHOCK / WEATHER / ...)  │
│  • Reuters RSS       │    │  • NER: which categories are named?            │
│  • PIB (Govt India)  │    │  • Severity scoring: 0-1                       │
└──────────────────────┘    │  • Duration estimation                         │
                            │  • Geography extraction                         │
┌──────────────────────┐    │  • Confidence: single source < multi-source    │
│  WEATHER APIS        │───▶│                                                │
│  • OpenWeatherMap    │    └─────────────────────┬──────────────────────────┘
│  • AccuWeather       │                          │
│  • IMD (India Met)   │                          ▼
└──────────────────────┘    ┌────────────────────────────────────────────────┐
                            │  IMPACT RESOLVER                               │
┌──────────────────────┐    │  • Map to EVENT_TEMPLATE (if known type)       │
│  SOCIAL APIS         │───▶│  • Override with NLP-extracted categories      │
│  • Twitter/X trends  │    │  • Run BFS on CATEGORY_GRAPH                   │
│  • Google Trends API │    │  • Produce full CategoryImpact list            │
│  • Instagram tags    │    └─────────────────────┬──────────────────────────┘
└──────────────────────┘                          │
                                                  ▼ Kafka: external_events topic
┌──────────────────────┐    ┌────────────────────────────────────────────────┐
│  FESTIVAL CALENDAR   │───▶│  CONSUMERS (all listen to external_events)     │
│  • Static YAML/DB    │    │  • Demand Forecasting pipeline                 │
│  • Lunar calendar    │    │  • Pricing Engine                              │
│    recalculation     │    │  • Recommendation Ranker                       │
│  • Sports schedule   │    │  • Inventory / OMS                             │
└──────────────────────┘    │  • Procurement alerting                        │
                            └────────────────────────────────────────────────┘
┌──────────────────────┐
│  COMPETITOR FEEDS    │
│  • Price scraping    │
│  • OOS monitoring    │
│  • Offer tracking    │
└──────────────────────┘
```

---

## Monitoring & Feedback

```
Monitor continuously:
  • Event detection latency (news publish → event in Kafka < 5 min)
  • Impact multiplier accuracy (predicted surge vs actual sales lift)
  • Pricing constraint compliance (MUST_HOLD events — zero price changes)
  • Reco boost click-through rate during events (did boosts drive engagement?)
  • Inventory adequacy during event (stockout rate on event-boosted SKUs)
  • Post-event demand normalisation (how fast does it return to baseline?)

Retrospective (after each event):
  • Actual demand lift vs predicted multiplier → calibrate graph edge weights
  • Revenue captured vs missed (stockout during surge = missed revenue)
  • Price raise approval rate (human reviewers: how often approved?)
  • Propagation accuracy: did downstream categories lift as predicted?

This feedback loop improves the category propagation graph edge weights
and the event template multipliers over time.
```

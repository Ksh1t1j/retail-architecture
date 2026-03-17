# User Profile & Personalised Recommendation Architecture

## The Core Idea

A user profile is a **living entity** — not a static record. It is built
incrementally from every interaction a customer has with your business
(purchases, searches, clicks, returns) and powers every downstream
personalisation use case.

---

## What Is a User Profile Made Of?

```
┌──────────────────────────────────────────────────────────────────┐
│                        USER PROFILE                              │
│                                                                  │
│  ┌──────────────┐  ┌───────────────────────────────────────────┐│
│  │  IDENTITY    │  │           BEHAVIOURAL SIGNALS             ││
│  │              │  │  • Top search terms (last 30d)            ││
│  │  user_id     │  │  • Recently viewed products (last 7d)     ││
│  │  channel     │  │  • Abandoned cart items                   ││
│  │  lifecycle   │  │  • Sessions per month                     ││
│  │  (Active /   │  └───────────────────────────────────────────┘│
│  │  At-Risk /   │                                               │
│  │  Churned)    │  ┌───────────────────────────────────────────┐│
│  └──────────────┘  │           PURCHASE CYCLES                 ││
│                    │  Category → avg days between orders       ││
│  ┌──────────────┐  │  "Noodles every 14 days"                  ││
│  │ DEMOGRAPHICS │  │  "Ink cartridge every ~180 days"          ││
│  │              │  └───────────────────────────────────────────┘│
│  │  Age band    │                                               │
│  │  Location    │  ┌───────────────────────────────────────────┐│
│  │  Household   │  │         CATEGORY AFFINITIES               ││
│  │  Life-events │  │  Cooking    ████████░░  0.82              ││
│  │  (new parent,│  │  Footwear   ██████░░░░  0.61              ││
│  │   pet owner) │  │  Noodles    █████████░  0.90              ││
│  └──────────────┘  └───────────────────────────────────────────┘│
│                                                                  │
│  ┌────────────────────────┐  ┌────────────────────────────────┐ │
│  │   RFM SCORES           │  │   INFERRED ATTRIBUTES          │ │
│  │                        │  │                                │ │
│  │  Recency  ████░  4/5   │  │  price_sensitivity: medium     │ │
│  │  Frequency ███░  3/5   │  │  lifestyle: [home_chef,        │ │
│  │  Monetary ████░  4/5   │  │             fitness]           │ │
│  │  Segment: Loyal        │  │  has_pet: false                │ │
│  │  CLV(12m): £420        │  │  has_infant: false             │ │
│  │  Churn prob: 12%       │  └────────────────────────────────┘ │
│  └────────────────────────┘                                      │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────────┐│
│  │  EXPLICIT PREFERENCES (collected via dialogue / surveys)     ││
│  │  mattress_size: "King"   sleep_position: "Side"             ││
│  │  back_pain: "Yes"        shoe_size: "10"                    ││
│  └──────────────────────────────────────────────────────────────┘│
└──────────────────────────────────────────────────────────────────┘
```

---

## How the Profile Is Built

```
Raw Events (purchases, views, searches, cart events)
          │
          ▼
  ProfileBuilder Pipeline
  ┌──────────────────────────────────────────────────────────────┐
  │                                                              │
  │  1. Lifecycle Stage   → days since last purchase             │
  │  2. Channel Pref      → online vs offline ratio              │
  │  3. Price Sensitivity → avg unit price vs category median    │
  │  4. RFM Scores        → recency / frequency / monetary       │
  │  5. Category Affinities → frequency × monetary × recency     │
  │  6. Purchase Cycles   → min 3 orders + low variance (CV<0.5) │
  │  7. Behavioural       → search terms, cart abandons, sessions│
  │  8. Lifestyle Tags    → keyword matching on product names     │
  │                                                              │
  └──────────────────────────────────────────────────────────────┘
          │
          ▼
  UserProfile (stored in Feature Store / Document DB)
```

### Purchase Cycle Detection

The cycle is only inferred if:
- The user has bought the product **≥3 times**
- The **coefficient of variation** (std ÷ mean gap) is **< 0.5** (regular pattern)
- Example: gaps of [13, 15, 14, 14] → avg=14d, CV=0.04 → reliable cycle ✓
- Example: gaps of [5, 30, 12, 45] → avg=23d, CV=0.77 → too irregular ✗

---

## Four Recommendation Strategies

```
                        USER PROFILE
                             │
          ┌──────────────────┼──────────────────┐
          │                  │                  │
          ▼                  ▼                  ▼
  ┌───────────────┐  ┌───────────────┐  ┌───────────────┐
  │ REPLENISHMENT │  │ COMPLEMENTARY │  │  EXPLORATION  │
  │               │  │               │  │               │
  │ Cycle due?    │  │ Just bought   │  │ Category      │
  │ → remind      │  │ shoes?        │  │ affinity >0.4?│
  │               │  │ → shoe bag    │  │ → new variant │
  └───────────────┘  └───────────────┘  └───────────────┘
          │                  │                  │
          └──────────────────┼──────────────────┘
                             │
                    UNIFIED RANKER
                    (weight + diversity + dedup)
                             │
                    Top-N Recommendations
```

### Strategy 1: Replenishment
**"Your ink cartridge might be running low"**

```
Signal: purchase_cycle.days_overdue > 0 or is_due_soon == True

Score  = (days_overdue / avg_cycle_length) × cycle_confidence

Delivery:
  • Push notification
  • "You usually reorder every 14 days — it's been 16"
  • Pre-filled quantity = usual order quantity
```

### Strategy 2: Complementary
**"Customers who bought these shoes also love this shoe bag"**

```
Two signals:
  A) Co-purchase graph (product_id → [accessory_ids])  — precise
  B) Category accessory map (category → [accessory_ids]) — broader

Filtering:
  • Exclude already-owned (purchased < 180 days ago)
  • Apply price sensitivity filter (HIGH sens → skip items > £50)
```

### Strategy 3: Exploration / Variant
**"Since you love Indomie noodles, try the new Spicy Rendang flavour!"**

```
Signal: category_affinity_score > 0.4

Score = affinity_score × new_product_boost (1.3 if is_new) × novelty

Ideal for:
  • FMCG (new flavours, scents, pack sizes)
  • Fashion (new colourways in a brand the user buys)
  • Electronics accessories
```

### Strategy 4: Conversational (High-Consideration Purchases)
**"Let me help you find the right mattress"**

```
Trigger: User message contains ["mattress", "bed", "laptop", "sofa", ...]

Flow:
  Profile → Pre-fill known attributes
  │           (e.g. mattress size from bed frame purchase history)
  │
  └── DialogueManager → Ask only MISSING critical attributes
        │
        └── ProductMatcher → Score catalogue against collected prefs
              │
              └── ResponseGenerator → Ranked results + personalised nudge
```

#### Mattress Dialogue State Machine

```
  START
    │
    ├── size known? ──── No ──▶ "What bed size do you need?"
    │        Yes ↓
    ├── sleep_pos known? No ──▶ "How do you mainly sleep?"
    │        Yes ↓
    ├── back_pain known? No ──▶ "Any back or joint pain?"
    │        Yes ↓
    ├── budget known? ─── No ──▶ "What's your rough budget?"
    │        Yes ↓
    └── SCORE & RANK → Present top 3 with match reasons
```

#### Scoring for Mattress

| Attribute       | Points | Rule |
|-----------------|--------|------|
| Size match      | 3.0    | Binary — wrong size = disqualified |
| Firmness match  | 2.5    | Based on sleep position + back pain |
| Budget fit      | 2.0    | Within stated band |
| Material pref   | 1.0    | Exact match |
| Temperature     | 0.5    | Hot sleeper → latex/hybrid bonus |

**Firmness recommendation logic:**

| Sleep Position | No Pain     | With Pain   |
|---------------|-------------|-------------|
| Side           | Medium      | Medium-Firm |
| Back           | Medium-Firm | Firm        |
| Stomach        | Firm        | Firm        |
| Combination    | Medium      | Medium-Firm |

---

## Profile Update Strategy

| Event Type | Update Trigger | Fields Updated |
|------------|----------------|----------------|
| Purchase | Real-time (streaming) | purchase_cycles, category_affinities, RFM |
| Search / View | Near-real-time (5 min) | behavioral.top_search_terms, recently_viewed |
| Return | Nightly batch | Adjust affinity score downward |
| Dialogue answer | Immediately | explicit_preferences |
| Inactivity | Nightly | lifecycle_stage (ACTIVE → AT_RISK → CHURNED) |

---

## Recommendation Delivery Channels

```
Recommendation Engine Output
         │
    ┌────┴────────────────────────────────────────────────┐
    │         │              │               │            │
    ▼         ▼              ▼               ▼            ▼
  Push     In-App         Email        Homepage       Store
  Notif    (next visit)   (weekly)     Widget         Staff
                                                      Tablet
  "Your    "You might     "Based on    "Picked        "Customer
  ink is   also need      your order   for you"       profile
  low!"    this"          history..."                 brief"
```

---

## Key Design Rules

1. **Don't re-ask what you know.** If the profile has `sleep_position: Side`, confirm it, don't ask again. Saves time and feels smarter.

2. **Cycle confidence gate.** Only surface replenishment recommendations if cycle confidence > 0.6. A spurious recommendation destroys trust.

3. **Price sensitivity filter.** Always apply the user's price sensitivity tier to avoid recommending £1200 mattresses to a budget shopper.

4. **Dialogue saves to profile.** Every answer in the mattress conversation is persisted as an `explicit_preference`. Next time the user browses mattresses, we skip those questions.

5. **Diversity in blended output.** Maximum 2 recommendations per category in a single delivery — prevents the feed from looking like a single-category catalogue.

6. **Suppression lists.** Respect `do_not_recommend_categories` (e.g. user is vegetarian → suppress meat products) and `unsubscribed_channels`.

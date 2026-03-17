# Advanced Demand Forecasting — Model Selection by Demand Pattern

## The Core Problem

Every retail forecasting system makes one critical mistake:
**using the same model for all demand patterns.**

A Diwali-driven electronics series and a slow-moving spare part have nothing
in common statistically. Applying LightGBM to both will either overfit the
sparse series or underfit the volatile one.

---

## The Syntetos-Boylan Demand Classification Matrix

The industry standard for routing series to the right model family.
Compute **ADI** (Average Demand Interval) and **CV²** (squared Coefficient of
Variation of non-zero demand sizes) for every series:

```
                         CV² < 0.49              CV² ≥ 0.49
                   ┌──────────────────────┬──────────────────────┐
    ADI < 1.33     │       SMOOTH         │       ERRATIC        │
  (frequent demand)│  Regular occurrence  │  Regular occurrence  │
                   │  Stable size         │  Highly variable size│
                   ├──────────────────────┼──────────────────────┤
    ADI ≥ 1.33     │    INTERMITTENT      │        LUMPY         │
  (infrequent dem.)│  Sporadic occurrence │  Sporadic + variable │
                   │  Stable size         │  High-volume spikes  │
                   └──────────────────────┴──────────────────────┘

ADI = avg periods between non-zero demand  (high = infrequent)
CV² = (std of demand sizes / mean of demand sizes)²  (high = erratic)
```

**In a 10M site-article portfolio, typical split:**
```
Smooth        ~15%   (1.5M series)  — regular sellers, stable
Erratic       ~10%   (1.0M series)  — regular sellers, volatile
Intermittent  ~25%   (2.5M series)  — sporadic, predictable size
Lumpy         ~20%   (2.0M series)  — the hardest pattern
Dead/New      ~30%   (3.0M series)  — no model or cold-start
```

---

## Complete Model Selection Matrix

```
┌───────────────┬──────────────────────────────────────────────────────────────┐
│ DEMAND TYPE   │  RECOMMENDED MODEL STACK (in priority order)                 │
├───────────────┼──────────────────────────────────────────────────────────────┤
│               │  Primary:  Global LightGBM (what we built)                  │
│  SMOOTH       │  Better:   N-HiTS / N-BEATS (neural, no feature engineering) │
│  (A items)    │  Best:     Temporal Fusion Transformer (TFT) for A items     │
│               │            with rich covariates (events, price, holidays)    │
│               │  Probabilistic: Quantile LightGBM / DeepAR (P10/P50/P90)   │
├───────────────┼──────────────────────────────────────────────────────────────┤
│               │  Problem: Standard models mis-estimate variance              │
│  ERRATIC      │  Primary:  LightGBM with Huber/Quantile loss (robust to spikes)│
│  (B items)    │  Better:   TFT with attention (learns which periods are noisy)│
│               │  Better:   ETS with multiplicative error component           │
│               │  Probabilistic: DeepAR (learns full distribution)            │
│               │  Spike handling: IQR/MAD outlier correction before fitting   │
├───────────────┼──────────────────────────────────────────────────────────────┤
│               │  Problem: Croston assumes stationary demand rate              │
│  INTERMITTENT │  Primary:  TSB (Teunter-Syntetos-Boylan) — tracks demand     │
│  (C items)    │            probability, handles obsolescence                  │
│               │  Better:   ADIDA (aggregation-based — same as IMAPA idea)    │
│               │  Probabilistic: Zero-Inflated Poisson (ZIP)                  │
│               │  Modern:   Chronos / TimesFM (foundation models, zero-shot)  │
├───────────────┼──────────────────────────────────────────────────────────────┤
│               │  THE HARDEST PATTERN. Needs two separate questions:          │
│  LUMPY        │  Q1: Will demand occur? → Binary classifier                  │
│  (C items,    │  Q2: How much when it does? → Conditional regression         │
│   high spikes)│                                                              │
│               │  Primary:  Two-Part Model (LightGBM occurrence +             │
│               │            LightGBM size, conditional on occurrence > 0)     │
│               │  Better:   Zero-Inflated Negative Binomial (ZINB)            │
│               │            Handles overdispersion naturally                  │
│               │  Better:   TSB + safety stock inflation (practical approach) │
│               │  Modern:   Chronos (handles lumpy natively via LLM-style     │
│               │            pattern matching on tokens)                        │
├───────────────┼──────────────────────────────────────────────────────────────┤
│               │  Not a model problem — it's a data problem                   │
│  HIGH-VOLUME  │  Step 1: Identify spikes (IQR method, 3-sigma, or           │
│  SPIKES       │          STL decomposition remainder component)               │
│  (any type)   │  Step 2: Classify: REAL spike (promo, event, bulk order)     │
│               │          vs NOISE (data error, one-time anomaly)             │
│               │  Step 3a REAL: include spike + event covariate in model      │
│               │  Step 3b NOISE: winsorise/replace before training            │
│               │  Model: Quantile regression or DeepAR (naturally robust)     │
├───────────────┼──────────────────────────────────────────────────────────────┤
│  NEW ITEMS    │  No history → Foundation models (zero-shot)                  │
│  (cold-start) │  Chronos / TimesFM: pre-trained on billions of data points   │
│               │  Fallback: Attribute-based analogy (k-NN on product features)│
│               │  Transition: after 4w → C-item model, after 12w → re-classify│
├───────────────┼──────────────────────────────────────────────────────────────┤
│  DEAD / D     │  12-week moving average or 0                                 │
│               │  No ML. Revisit quarterly.                                   │
└───────────────┴──────────────────────────────────────────────────────────────┘
```

---

## Model Deep-Dives

### 1. TSB — Teunter-Syntetos-Boylan (2011)

**Why better than Croston for intermittent/lumpy:**

Croston tracks the *interval* between demands. If an item transitions from
intermittent to dead (obsolescence), Croston's interval keeps growing but
never reaches zero — it will always predict *some* demand eventually.

TSB instead tracks the *probability* of demand in each period. When an item
becomes obsolete, p(t) → 0 and the forecast correctly collapses to zero.

```
TSB Update Rules:
  If demand occurs at period t:
    p̂(t) = αp × 1 + (1-αp) × p̂(t-1)   [demand probability moves UP]
    q̂(t) = αq × d(t) + (1-αq) × q̂(t-1) [demand size updated]

  If NO demand at period t:
    p̂(t) = αp × 0 + (1-αp) × p̂(t-1)   [demand probability DECAYS]
    q̂(t) = q̂(t-1)                        [demand size unchanged]

  Forecast = p̂(t) × q̂(t)

vs Croston:
  If NO demand: p̂(t) = p̂(t-1)  [interval unchanged — no decay!]
  → Croston NEVER learns obsolescence
```

**When to use TSB over Croston:**
- Products with seasonal demand (long off-season zeroes)
- Products in decline or clearance phase
- Fashion/seasonal items
- Any series where you suspect eventual discontinuation

---

### 2. Two-Part Model — Best for Lumpy + Spikes

**Why:**
Lumpy demand mixes two fundamentally different statistical questions.
A single model tries to estimate both simultaneously — and does neither well.

```
Stage 1: OCCURRENCE MODEL
  Input:  all periods (including zeros)
  Target: binary (1 = demand occurred, 0 = no demand)
  Model:  LightGBM classifier
  Features: same as global model but often simpler
  Output: P(demand > 0 | features)

Stage 2: SIZE MODEL (conditional)
  Input:  ONLY periods where demand > 0
  Target: log(demand_size)
  Model:  LightGBM regressor
  Features: same feature set
  Output: E(demand_size | demand > 0, features)

Final Forecast:
  E(demand) = P(demand > 0) × E(demand_size | demand > 0)

Uncertainty (quantiles):
  P10: low_occurrence_prob × low_size_quantile
  P90: high_occurrence_prob × high_size_quantile
```

**When to use:**
- CV² > 0.49 AND ADI > 1.33 (lumpy quadrant)
- High-value items with rare bulk orders (spare parts, FMCG packs)
- B2B within B2C retail (wholesale orders mixed with retail)

---

### 3. Zero-Inflated Negative Binomial (ZINB)

**Why Poisson isn't enough:**

Poisson assumes mean = variance. In lumpy retail demand:
- Mean = 2 units/period
- Variance = 50 units/period  (overdispersed — variance >> mean)

NegBin handles overdispersion with a dispersion parameter r.
Zero-Inflation adds a structural zero mass on top.

```
ZINB Distribution:
  P(Y = 0) = π + (1-π) × (r/(r+μ))^r
  P(Y = k > 0) = (1-π) × NegBin(k; r, μ)

  where:
    π = zero-inflation probability (structural zeros)
    μ = expected demand conditional on occurring
    r = dispersion (smaller = more overdispersed)

Interpretation:
  π accounts for "this store truly has zero demand for this SKU"
  NegBin(μ, r) accounts for the lumpy demand when it does occur
```

**Practical advantage:** Single model, principled uncertainty,
correct prediction intervals even for rare events.

---

### 4. N-BEATS / N-HiTS — Neural Basis Expansion

**The best "pure" neural approach for smooth and erratic series.**

```
N-BEATS Architecture (Oreshkin et al., 2019 — won M4 competition):
  Input: window of past observations (no hand-crafted features!)
  Stack of fully-connected blocks, each learning:
    • Trend component (basis: polynomial)
    • Seasonality component (basis: Fourier series)
    • Residual passed forward

  Key properties:
    ✓ Interpretable: separate trend + seasonality
    ✓ No feature engineering (learns from raw history)
    ✓ State-of-the-art on M4, Tourism, Electricity datasets
    ✗ No covariate support (can't directly use holiday flags)
    ✗ Needs sufficient history (at least 2× the forecast horizon)

N-HiTS (Challu et al., 2022):
  Extension of N-BEATS:
    ✓ Multi-rate sampling (focuses on different frequencies)
    ✓ Better for LONG horizons (30-90 day forecasts)
    ✓ Lower computational cost than TFT
    ✓ Handles 20× longer series than N-BEATS efficiently
```

**Use for:** Smooth A items where you have 2+ years of history but
feature engineering is costly (automated pipeline without domain signals).

---

### 5. Temporal Fusion Transformer (TFT)

**Best model for A items with rich features (holiday, event, price).**

```
TFT Architecture (Lim et al., 2019 — Google Brain):

  Input processing:
    • Static covariates (category, site, brand) → entity embeddings
    • Known future inputs (holidays, promo calendar) → processed separately
    • Observed past inputs (sales, price, weather)

  Architecture:
    Gated Residual Networks → Variable Selection Network
    → LSTM encoder-decoder → Multi-head attention → Point + Quantile output

  Key properties:
    ✓ Handles KNOWN future inputs (holiday calendar) natively
    ✓ Multi-horizon: one model, all forecast steps
    ✓ Interpretable: attention shows which past periods matter
    ✓ Quantile output: P10/P50/P90 simultaneously
    ✓ Best on Traffic, Electricity, Weather benchmarks
    ✗ Computationally heavy (GPU strongly recommended)
    ✗ Needs 500+ data points per series for best results
    ✗ Hyperparameter sensitive
```

**Use for:** Top 1,000-5,000 A items (strategic SKUs) where accuracy
is critical and compute budget allows GPU training.

---

### 6. DeepAR — Probabilistic Global Model

**Amazon's production forecaster. Best for P10/P50/P90 at scale.**

```
DeepAR (Salinas et al., 2020):
  Autoregressive RNN that models the DISTRIBUTION of future demand,
  not just the point forecast.

  Key innovation: learns a shared RNN across all series simultaneously,
  then samples from the learned distribution to generate quantiles.

  Output: full predictive distribution → sample P10/P50/P90
  Handles: zero-inflated demand via mixture distributions

  Properties:
    ✓ Probabilistic by design
    ✓ Global model (cross-series learning like LightGBM)
    ✓ Handles cold-start via static feature embeddings
    ✓ Available in AWS SageMaker as managed service
    ✗ RNN — slower training than transformer-based models
    ✗ Harder to interpret than LightGBM
    ✗ Needs GPU for large-scale training
```

---

### 7. Chronos + TimesFM — Foundation Models (Zero-Shot)

**The game-changer for cold-start and C/D items.**

```
Chronos (Amazon Science, 2024):
  • Pre-trained on 100B time-series tokens from diverse datasets
  • Based on T5 transformer architecture (language model for time series)
  • Zero-shot: no fine-tuning needed for new series
  • Installation: pip install chronos-forecasting

  Strengths:
    ✓ Excellent on intermittent/lumpy (learned from millions of sparse series)
    ✓ Cold-start: works on day 1 with no history
    ✓ Uncertainty quantification via sampling
    ✗ Slower than LightGBM (transformer inference)
    ✗ Ignores covariates (works on raw history only)

TimesFM (Google Research, 2024):
  • 200M parameter decoder-only foundation model
  • Pre-trained on Google's internal time series + public datasets
  • Patch-based tokenisation (like Vision Transformers for images)
  • Installation: pip install timesfm

  Strengths:
    ✓ State-of-the-art zero-shot performance (beats statistical models)
    ✓ Fast inference (non-autoregressive for long horizons)
    ✓ Fine-tuneable on proprietary data
    ✗ Point forecast only (no uncertainty by default)
    ✗ Requires ~2GB GPU memory
```

**Practical use in 10M scale architecture:**
```
Foundation models are NOT replacements for LightGBM on A items.
They are the SOLUTION for:
  • C/D items where Croston has insufficient history
  • NEW items on day 1 (before any sales data)
  • Items transitioning between segments (reclassification lag)

Cost-benefit:
  A items (1.2M):  LightGBM          → fastest, most accurate, interpretable
  C items (2.7M):  Chronos/TimesFM   → zero-shot, no training needed
  NEW items:       Chronos            → works immediately
```

---

## Spike Detection & Handling

Before any model sees the data, spikes must be classified:

```
Step 1: Detect spikes
  Method 1 — IQR: spike if sales > Q3 + 3×IQR
  Method 2 — STL: spike if |remainder| > 3 × σ(remainder)
  Method 3 — Seasonal IQR: compute within same week-of-year

Step 2: Classify spikes
  REAL spike indicators:
    • Aligned with known event (promo flag, holiday, competitor event)
    • Consistent across sites (national phenomenon)
    • Inventory sufficient (not an OOS anomaly)
  → ACTION: Keep in training, add event covariate

  NOISE indicators:
    • Isolated single day, single site
    • No corresponding event
    • Inventory was 0 (data error)
    • Price error (negative or 10× normal)
  → ACTION: Replace with rolling median before training

Step 3: Model choice for remaining spike risk
  Quantile regression   → P50 robust to remaining spikes
  Huber loss LightGBM   → less sensitive than MSE
  DeepAR                → distribution-level robustness
```

---

## Complete Model Stack Recommendation

```
SERIES CLASSIFICATION
        │
        ▼
┌───────────────────────────────────────────────────────────────────┐
│  Smooth + A revenue  → TFT (top 5K) + LightGBM Global (rest)     │
│  Smooth + B revenue  → LightGBM Global (weekly)                   │
│  Erratic + A/B       → LightGBM (Huber loss) + DeepAR (proba.)   │
│  Intermittent (C)    → TSB (primary) + ZIP (probabilistic)        │
│  Lumpy (C)           → Two-Part Model + ZINB (probabilistic)      │
│  New items           → Chronos zero-shot + category analogy       │
│  Dead (D)            → Moving average / zero                      │
└───────────────────────────────────────────────────────────────────┘
        │
        ▼
ENSEMBLE / BLEND (optional, for top A items)
  Weighted blend: 0.5×LightGBM + 0.3×TFT + 0.2×N-HiTS
  Weight by recent validation WAPE per series (adaptive weights)
        │
        ▼
HIERARCHICAL RECONCILIATION
  MinTrace across (SKU × Site → Category × Region → National)
        │
        ▼
OUTPUT: P10 / P50 / P90 per (site × article × day)
```

---

## Library Reference

```python
# Statistical models
pip install statsmodels              # ETS, ARIMA, SARIMAX
pip install sktime                   # TSB, Croston, SBA, IMAPA

# Neural models (Nixtla — best unified interface)
pip install neuralforecast           # N-BEATS, N-HiTS, TFT, DeepAR, LSTM,
                                     # PatchTST, TimesNet, iTransformer

# Foundation models
pip install chronos-forecasting      # Amazon Chronos (T5-based)
pip install timesfm                  # Google TimesFM (PatchTST-based)

# Hierarchical reconciliation
pip install hierarchicalforecast     # MinTrace, Bottom-up, Top-down (Nixtla)

# Probabilistic
pip install pymc                     # Bayesian time series
pip install statsforecast            # Nixtla statistical models at scale
                                     # (vectorised ETS, ARIMA, Croston, TSB)
```

---

## Why `neuralforecast` + `statsforecast` Are the Right Libraries

Both from **Nixtla** — the team that runs the M5 competition benchmarks.

```
statsforecast:   statistical models (ETS, ARIMA, Croston, TSB, ADIDA)
                 → vectorised, 100× faster than statsmodels
                 → same API as neuralforecast

neuralforecast:  neural models (N-BEATS, N-HiTS, TFT, DeepAR, NHITS)
                 → unified training loop
                 → built-in CV, quantile output, GPU support

Both:
  → StatsForecast("AutoModel") selects best per series automatically
  → Ray integration for distributed training
  → Same data format: long DataFrame (unique_id, ds, y)
```

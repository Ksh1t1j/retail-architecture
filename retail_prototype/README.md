# Retail ML Prototype — Olist Brazilian E-Commerce

A working end-to-end retail machine learning prototype built on the
[Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).

## What is included

| Module | Description |
|--------|-------------|
| `data/loader.py` | CSV ingestion + wide master DataFrame join |
| `profiles/user_profile.py` | RFM, churn, CLV, segment, review behaviour |
| `profiles/product_profile.py` | Velocity, lifecycle, price elasticity, co-purchase |
| `signals/review_processor.py` | VADER sentiment + aspect scoring (delivery/quality/value) |
| `signals/rto_processor.py` | Cancellation & late-delivery reliability features |
| `signals/external/news_fetcher.py` | GDELT, Open-Meteo, NewsAPI wrappers |
| `signals/external/event_detector.py` | Keyword→event mapping + demand multipliers |
| `models/demand_forecaster.py` | LightGBM daily demand forecasting + 30-day horizon |
| `models/recommender.py` | Hybrid ALS (implicit) + content-similarity recommender |
| `models/rto_scorer.py` | GradientBoosting cancellation risk scorer |
| `pipeline/run_pipeline.py` | End-to-end orchestration + artefact persistence |
| `demo/streamlit_app.py` | 4-tab Streamlit UI |

---

## 1. Setup

```bash
cd D:/PythonProjects/retail-architecture/retail_prototype
pip install -r requirements.txt
```

Requires Python 3.9+. We recommend a virtual environment:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 2. Download the Olist dataset

You need a [Kaggle account](https://www.kaggle.com/) and an API key placed at
`~/.kaggle/kaggle.json`.

```bash
kaggle datasets download -d olistbr/brazilian-ecommerce -p data/raw --unzip
```

The following files should now be present in `data/raw/`:

```
olist_orders_dataset.csv
olist_order_items_dataset.csv
olist_customers_dataset.csv
olist_products_dataset.csv
olist_order_reviews_dataset.csv
olist_order_payments_dataset.csv
product_category_name_translation.csv
```

---

## 3. Run the pipeline

From the `retail_prototype/` directory:

```bash
python -m pipeline.run_pipeline --data-dir data/raw
```

This will:
1. Load and join all CSVs into a master DataFrame
2. Build user and product profiles
3. Process review sentiment and reliability signals
4. Train the demand forecaster, hybrid recommender, and cancellation scorer
5. Save all artefacts under `data/processed/` and `models/saved/`

Estimated run time on the full Olist dataset: ~5–10 minutes depending on hardware.

---

## 4. Launch the Streamlit demo

```bash
streamlit run demo/streamlit_app.py
```

Open http://localhost:8501 in your browser.

### Tab 1 — User Profile Explorer
Select any of 100 sampled customers to see:
- RFM scores, segment, CLV estimate
- Purchase history chart
- Top personalised recommendations
- Hypothetical order cancellation risk

### Tab 2 — Product Profile Explorer
Browse by category, then by product:
- 7/30/90-day velocity chart
- VADER sentiment gauge
- Similar + complementary products
- 30-day demand forecast chart

### Tab 3 — External Event Simulator
Type a headline such as *"Black Friday sale on electronics"* or
*"Heavy rain forecast for São Paulo"*, click **Detect Impact** and see:
- Detected event type and affected categories
- Demand multiplier table and chart
- Before/after recommendation comparison for a sample user
- Forecast with vs without event effect

Click **Fetch Latest GDELT News** to pull real news and run detection on live articles.

### Tab 4 — Live Signals Dashboard
- Fetches live GDELT articles for Brazil retail keywords
- Displays 7-day São Paulo weather forecast (temperature + precipitation)
- Shows currently detected events and their category multipliers
- Optional auto-refresh every 5 minutes

---

## 5. Optional — NewsAPI integration

Set the `NEWSAPI_KEY` environment variable to get enhanced news coverage:

```bash
export NEWSAPI_KEY=your_key_here        # Linux / macOS
set NEWSAPI_KEY=your_key_here           # Windows CMD
$env:NEWSAPI_KEY="your_key_here"        # Windows PowerShell
```

Or create a `.env` file in the `retail_prototype/` directory:

```
NEWSAPI_KEY=your_key_here
```

---

## Project layout

```
retail_prototype/
├── config.py                  # Centralised config (paths, thresholds, API URLs)
├── requirements.txt
├── README.md
├── data/
│   ├── loader.py              # OlistDataLoader
│   ├── raw/                   # Raw CSVs (gitignored)
│   └── processed/             # Parquet artefacts (generated)
├── profiles/
│   ├── user_profile.py
│   └── product_profile.py
├── signals/
│   ├── review_processor.py
│   ├── rto_processor.py
│   └── external/
│       ├── news_fetcher.py
│       └── event_detector.py
├── models/
│   ├── demand_forecaster.py
│   ├── recommender.py
│   ├── rto_scorer.py
│   └── saved/                 # Joblib model files (generated)
├── pipeline/
│   └── run_pipeline.py
└── demo/
    └── streamlit_app.py
```

---

## Key design decisions

- **customer_id vs customer_unique_id** — Olist issues a new `customer_id` per order. All profile logic uses `customer_unique_id` so the same physical customer is treated as one entity.
- **RTO proxy** — Olist has no explicit return data. `review_score <= 2` and `order_status == 'canceled'` are used as proxies.
- **Point-in-time correctness** — Lag and rolling features are computed with `.shift(1)` to avoid future leakage in training.
- **Cold-start** — The recommender falls back to global popularity for users not seen in training.
- **Graceful degradation** — All external API calls (GDELT, Open-Meteo, NewsAPI) return empty structures on failure so the app never crashes due to network issues.

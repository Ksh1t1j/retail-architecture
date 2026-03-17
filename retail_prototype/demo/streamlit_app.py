"""
Streamlit demo app for the Olist Retail ML Prototype.

Tabs:
  1. User Profile Explorer
  2. Product Profile Explorer
  3. External Event Simulator
  4. Live Signals Dashboard

Launch:
    streamlit run demo/streamlit_app.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# Ensure package root is on path for direct execution
_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

# ---------------------------------------------------------------------------
# Imports with graceful fallbacks
# ---------------------------------------------------------------------------
try:
    from data.loader import OlistDataLoader
    from models.demand_forecaster import DemandForecaster
    from models.recommender import HybridRecommender
    from models.rto_scorer import CancellationRiskScorer
    from profiles.product_profile import ProductProfileBuilder
    from profiles.user_profile import UserProfileBuilder
    from signals.external.event_detector import EventDetector
    from signals.external.news_fetcher import ExternalSignalFetcher
    from signals.review_processor import ReviewProcessor
    from signals.rto_processor import RTOCancelProcessor
    from config import MODELS_DIR, PROCESSED_DIR, DATA_DIR
except ImportError as e:
    st.error(f"Import error: {e}\nMake sure you run: streamlit run demo/streamlit_app.py from the retail_prototype/ directory.")
    st.stop()

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Retail ML Prototype — Olist",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Cached loaders — only run once per session
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading master data…")
def load_master():
    loader = OlistDataLoader(DATA_DIR)
    return loader.build_master_df()


@st.cache_resource(show_spinner="Building user profiles…")
def load_user_profiles(master_df):
    ppath = PROCESSED_DIR / "user_profiles.parquet"
    if ppath.exists():
        return pd.read_parquet(ppath)
    return UserProfileBuilder(master_df).build_all_profiles()


@st.cache_resource(show_spinner="Building product profiles…")
def load_product_profiles(master_df):
    ppath = PROCESSED_DIR / "product_profiles.parquet"
    if ppath.exists():
        return pd.read_parquet(ppath)
    return ProductProfileBuilder(master_df).build_all_profiles()


@st.cache_resource(show_spinner="Loading demand forecaster…")
def load_forecaster(master_df):
    fpath = MODELS_DIR / "demand_forecaster.joblib"
    if fpath.exists():
        return DemandForecaster.load(fpath)
    fc = DemandForecaster()
    fc.train(master_df)
    return fc


@st.cache_resource(show_spinner="Loading recommender…")
def load_recommender(master_df, product_profiles):
    rpath = MODELS_DIR / "recommender.joblib"
    if rpath.exists():
        return HybridRecommender.load(rpath)
    rec = HybridRecommender()
    rec.train(master_df, product_profiles)
    return rec


@st.cache_resource(show_spinner="Loading cancellation scorer…")
def load_rto_scorer(master_df):
    spath = MODELS_DIR / "rto_scorer.joblib"
    if spath.exists():
        return CancellationRiskScorer.load(spath)
    scorer = CancellationRiskScorer()
    scorer.train(master_df)
    return scorer


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    st.title("Retail ML Prototype — Olist Brazilian E-Commerce")

    # --- Check data availability ---
    if not DATA_DIR.exists() or not any(DATA_DIR.glob("*.csv")):
        st.warning(
            "No data found in `data/raw/`. Please download the Olist dataset:\n\n"
            "```\nkaggle datasets download -d olistbr/brazilian-ecommerce "
            "-p data/raw --unzip\n```"
        )
        st.stop()

    # Load everything
    with st.spinner("Initialising models (first run may take a minute)…"):
        master_df = load_master()
        user_profiles = load_user_profiles(master_df)
        product_profiles = load_product_profiles(master_df)
        forecaster = load_forecaster(master_df)
        recommender = load_recommender(master_df, product_profiles)
        rto_scorer = load_rto_scorer(master_df)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "👤 User Profile Explorer",
            "📦 Product Profile Explorer",
            "🌍 External Event Simulator",
            "📡 Live Signals Dashboard",
        ]
    )

    # =====================================================================
    # TAB 1 — User Profile Explorer
    # =====================================================================
    with tab1:
        _tab_user_profile(master_df, user_profiles, recommender, rto_scorer)

    # =====================================================================
    # TAB 2 — Product Profile Explorer
    # =====================================================================
    with tab2:
        _tab_product_profile(master_df, product_profiles, forecaster, recommender)

    # =====================================================================
    # TAB 3 — External Event Simulator
    # =====================================================================
    with tab3:
        _tab_event_simulator(master_df, product_profiles, forecaster, recommender)

    # =====================================================================
    # TAB 4 — Live Signals Dashboard
    # =====================================================================
    with tab4:
        _tab_live_signals(product_profiles)


# ---------------------------------------------------------------------------
# TAB 1: User Profile Explorer
# ---------------------------------------------------------------------------

def _tab_user_profile(master_df, user_profiles, recommender, rto_scorer):
    st.header("User Profile Explorer")

    sample_ids = user_profiles["customer_unique_id"].dropna().sample(
        min(100, len(user_profiles)), random_state=42
    ).tolist()

    selected_id = st.sidebar.selectbox(
        "Select Customer ID", options=sample_ids, key="user_select"
    )

    profile = user_profiles[user_profiles["customer_unique_id"] == selected_id]
    if profile.empty:
        st.warning("No profile found for this customer.")
        return
    p = profile.iloc[0]

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Segment", p.get("segment", "—"))
        st.metric("RFM Score", p.get("rfm_score", "—"))
        st.metric("Frequency", int(p.get("frequency", 0) or 0))
    with col2:
        st.metric("Recency (days)", int(p.get("recency_days", 0) or 0))
        st.metric("Monetary Value (R$)", f"{float(p.get('monetary_value', 0) or 0):,.2f}")
        st.metric("CLV Estimate", f"{float(p.get('clv_estimate', 0) or 0):,.2f}")
    with col3:
        st.metric("Reliability Score", f"{float(p.get('reliability_score', 0) or 0):.2f}")
        st.metric("Churn Risk", "Yes" if p.get("is_churned") else "No")
        st.metric("Preferred Payment", p.get("preferred_payment", "—"))

    st.subheader("Category Affinity")
    top_cats = [
        p.get("top_category_1"), p.get("top_category_2"), p.get("top_category_3")
    ]
    top_cats = [c for c in top_cats if c and not pd.isna(c)]
    if top_cats:
        st.write(", ".join(top_cats))
    else:
        st.write("No category data available.")

    st.subheader("Purchase History")
    cust_orders = master_df[master_df["customer_unique_id"] == selected_id].copy()
    if not cust_orders.empty:
        hist = (
            cust_orders.groupby(
                cust_orders["order_purchase_timestamp"].dt.to_period("M")
            )["price"].sum()
            .reset_index()
        )
        hist["order_purchase_timestamp"] = hist["order_purchase_timestamp"].astype(str)
        fig = px.bar(
            hist,
            x="order_purchase_timestamp",
            y="price",
            labels={"order_purchase_timestamp": "Month", "price": "Revenue (R$)"},
            title="Monthly Spend",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Review Behaviour")
    rcol1, rcol2 = st.columns(2)
    rcol1.metric("Avg Review Score Given", f"{float(p.get('avg_review_score_given', 0) or 0):.2f}")
    rcol2.metric("Sentiment (VADER)", f"{float(p.get('review_sentiment_mean', 0) or 0):.3f}")

    st.subheader("Top 10 Recommendations")
    recs = recommender.recommend_for_user(selected_id, n=10)
    if not recs.empty:
        st.dataframe(recs, use_container_width=True)
    else:
        st.info("No recommendations generated (customer may be new or in cold-start).")

    st.subheader("Cancellation Risk — Hypothetical New Order")
    with st.expander("Configure hypothetical order"):
        hyp_price = st.number_input("Price (R$)", min_value=1.0, value=100.0, step=10.0)
        hyp_freight = st.number_input("Freight (R$)", min_value=0.0, value=15.0, step=5.0)
        hyp_payment = st.selectbox(
            "Payment Type", ["credit_card", "boleto", "debit_card", "voucher"]
        )
        hyp_category = st.text_input("Category", value="housewares")
        hyp_state = st.text_input("Customer State", value="SP")

    risk = rto_scorer.score_order(
        {
            "price": hyp_price,
            "freight_value": hyp_freight,
            "payment_type": hyp_payment,
            "product_category_name_english": hyp_category,
            "customer_state": hyp_state,
            "order_month": pd.Timestamp.now().month,
            "order_dayofweek": pd.Timestamp.now().dayofweek,
        }
    )
    tier_colors = {"LOW": "green", "MEDIUM": "orange", "HIGH": "red"}
    st.markdown(
        f"**Cancel Probability:** {risk['cancel_prob']:.1%}  |  "
        f"**Risk Tier:** :{tier_colors.get(risk['risk_tier'], 'gray')}[{risk['risk_tier']}]"
    )
    st.write("**Recommended Actions:**")
    for action in risk["actions"]:
        st.write(f"- {action}")


# ---------------------------------------------------------------------------
# TAB 2: Product Profile Explorer
# ---------------------------------------------------------------------------

def _tab_product_profile(master_df, product_profiles, forecaster, recommender):
    st.header("Product Profile Explorer")

    categories = sorted(
        product_profiles["product_category_name_english"].dropna().unique()
    )
    selected_cat = st.selectbox("Select Category", options=categories, key="prod_cat")

    cat_products = product_profiles[
        product_profiles["product_category_name_english"] == selected_cat
    ]["product_id"].tolist()

    selected_pid = st.selectbox(
        "Select Product", options=cat_products, key="prod_id"
    )

    prod = product_profiles[product_profiles["product_id"] == selected_pid]
    if prod.empty:
        st.warning("Product not found.")
        return
    p = prod.iloc[0]

    col1, col2, col3 = st.columns(3)
    col1.metric("Avg Price (R$)", f"{float(p.get('avg_price', 0) or 0):.2f}")
    col2.metric("Total Units Sold", int(p.get("total_units_sold", 0) or 0))
    col3.metric("Revenue Total (R$)", f"{float(p.get('revenue_total', 0) or 0):,.2f}")

    col4, col5, col6 = st.columns(3)
    col4.metric("Avg Review Score", f"{float(p.get('avg_review_score', 0) or 0):.2f}")
    col5.metric("Lifecycle Stage", p.get("lifecycle_stage", "—"))
    col6.metric("Days in Catalogue", int(p.get("days_in_catalogue", 0) or 0))

    st.subheader("Sales Velocity")
    vel_data = {
        "Window": ["7-day", "30-day", "90-day"],
        "Units": [
            int(p.get("units_7d", 0) or 0),
            int(p.get("units_30d", 0) or 0),
            int(p.get("units_90d", 0) or 0),
        ],
    }
    fig_vel = px.bar(
        vel_data, x="Window", y="Units", title="Velocity by Window",
        color="Window", color_discrete_sequence=px.colors.qualitative.Pastel,
    )
    st.plotly_chart(fig_vel, use_container_width=True)

    st.subheader("Review Sentiment (VADER)")
    sentiment = float(p.get("review_sentiment_mean", 0) or 0)
    fig_gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=sentiment,
            title={"text": "Compound Sentiment"},
            gauge={
                "axis": {"range": [-1, 1]},
                "bar": {"color": "darkblue"},
                "steps": [
                    {"range": [-1, -0.05], "color": "red"},
                    {"range": [-0.05, 0.05], "color": "gray"},
                    {"range": [0.05, 1], "color": "green"},
                ],
            },
        )
    )
    st.plotly_chart(fig_gauge, use_container_width=True)

    col7, col8 = st.columns(2)
    col7.metric("On-Time Delivery Rate", f"{float(p.get('on_time_delivery_rate', 0) or 0):.1%}")
    col8.metric("Cancel Rate", f"{float(p.get('cancel_rate_product', 0) or 0):.1%}")

    st.subheader("Similar Products")
    similar = recommender.get_similar(selected_pid, n=5)
    if not similar.empty:
        st.dataframe(similar, use_container_width=True)

    st.subheader("Complementary Products (Co-purchased)")
    comp = recommender.get_complementary(selected_pid, n=5)
    if not comp.empty:
        st.dataframe(comp, use_container_width=True)

    st.subheader("30-Day Demand Forecast")
    try:
        forecast_df = forecaster.predict(selected_pid, n_days=30)
        fig_fc = go.Figure()
        fig_fc.add_trace(
            go.Scatter(
                x=forecast_df["date"],
                y=forecast_df["predicted_units"],
                name="Forecast",
                line={"color": "orange"},
            )
        )
        fig_fc.add_trace(
            go.Scatter(
                x=pd.concat([forecast_df["date"], forecast_df["date"][::-1]]),
                y=pd.concat([forecast_df["upper_bound"], forecast_df["lower_bound"][::-1]]),
                fill="toself",
                fillcolor="rgba(255,165,0,0.2)",
                line={"color": "rgba(255,255,255,0)"},
                name="90% CI",
            )
        )
        fig_fc.update_layout(title="Demand Forecast (30 days)", xaxis_title="Date", yaxis_title="Units")
        st.plotly_chart(fig_fc, use_container_width=True)
    except Exception as exc:
        st.warning(f"Could not generate forecast: {exc}")


# ---------------------------------------------------------------------------
# TAB 3: External Event Simulator
# ---------------------------------------------------------------------------

def _tab_event_simulator(master_df, product_profiles, forecaster, recommender):
    st.header("External Event Simulator")

    detector = EventDetector()
    fetcher = ExternalSignalFetcher()
    categories = product_profiles["product_category_name_english"].dropna().unique().tolist()

    col_left, col_right = st.columns([2, 1])
    with col_left:
        headline = st.text_input(
            "Enter a news headline or event description",
            placeholder='e.g. "Black Friday deals on electronics across Brazil"',
        )
        detect_btn = st.button("Detect Impact")

    with col_right:
        fetch_btn = st.button("Fetch Latest GDELT News")

    articles: List[Dict] = []

    if fetch_btn:
        with st.spinner("Fetching GDELT news…"):
            articles = fetcher.fetch_brazil_retail_news(days_back=7)
        if articles:
            st.success(f"Fetched {len(articles)} articles.")
            with st.expander("View fetched articles"):
                for a in articles[:10]:
                    st.write(f"- [{a.get('title', 'No title')}]({a.get('url', '#')})")
        else:
            st.info("No articles returned (GDELT may be unavailable).")

    if detect_btn and headline:
        articles = [{"title": headline}]

    if articles or (detect_btn and headline):
        if not articles:
            articles = [{"title": headline}]

        detected = detector.detect_from_articles(articles)

        if detected:
            st.subheader("Detected Events")
            summary_df = detector.summarise_events(detected)
            st.dataframe(summary_df, use_container_width=True)

            multipliers = detector.compute_demand_multipliers(detected, categories)

            st.subheader("Demand Multipliers by Category")
            if multipliers:
                mult_df = pd.DataFrame(
                    [{"Category": k, "Multiplier": v} for k, v in multipliers.items()]
                ).sort_values("Multiplier", ascending=False)
                fig_mult = px.bar(
                    mult_df, x="Category", y="Multiplier",
                    color="Multiplier", color_continuous_scale="RdYlGn",
                    title="Category Demand Multipliers",
                )
                fig_mult.add_hline(y=1.0, line_dash="dash", line_color="gray")
                st.plotly_chart(fig_mult, use_container_width=True)

                # Before vs After recommendation for a sample user
                st.subheader("Before vs After — Recommendations for Sample User")
                sample_user = master_df["customer_unique_id"].dropna().iloc[0]
                recs_before = recommender.recommend_for_user(sample_user, n=5)
                recs_after = recommender.recommend_for_user(
                    sample_user, n=5, event_multipliers=multipliers
                )
                c1, c2 = st.columns(2)
                with c1:
                    st.write("**Before event**")
                    st.dataframe(recs_before[["product_id", "category", "score"]], use_container_width=True)
                with c2:
                    st.write("**After event**")
                    st.dataframe(recs_after[["product_id", "category", "score"]], use_container_width=True)

                # Forecast with/without event for a sample product in the most-affected category
                st.subheader("Demand Forecast — With vs Without Event")
                top_cat = mult_df.iloc[0]["Category"] if not mult_df.empty else None
                if top_cat:
                    cat_prods = product_profiles[
                        product_profiles["product_category_name_english"].str.lower()
                        == str(top_cat).lower()
                    ]["product_id"].tolist()
                    if cat_prods:
                        sample_pid = cat_prods[0]
                        try:
                            fc_base = forecaster.predict(sample_pid, n_days=14)
                            fc_event = forecaster.predict(
                                sample_pid, n_days=14, event_multipliers=multipliers
                            )
                            fig_cmp = go.Figure()
                            fig_cmp.add_trace(
                                go.Scatter(x=fc_base["date"], y=fc_base["predicted_units"],
                                           name="Base Forecast", line={"color": "blue"})
                            )
                            fig_cmp.add_trace(
                                go.Scatter(x=fc_event["date"], y=fc_event["predicted_units"],
                                           name="Event Forecast", line={"color": "red", "dash": "dash"})
                            )
                            fig_cmp.update_layout(
                                title=f"Forecast: {top_cat} — {sample_pid[:20]}",
                                xaxis_title="Date", yaxis_title="Units",
                            )
                            st.plotly_chart(fig_cmp, use_container_width=True)
                        except Exception as exc:
                            st.warning(f"Forecast error: {exc}")
            else:
                st.info("No demand multipliers generated for detected events.")
        else:
            st.info("No events detected from the provided text/articles. Try keywords like 'Black Friday', 'heat wave', 'storm', etc.")


# ---------------------------------------------------------------------------
# TAB 4: Live Signals Dashboard
# ---------------------------------------------------------------------------

def _tab_live_signals(product_profiles):
    st.header("Live Signals Dashboard")

    fetcher = ExternalSignalFetcher()
    detector = EventDetector()
    categories = product_profiles["product_category_name_english"].dropna().unique().tolist()

    # Auto-refresh toggle
    auto_refresh = st.checkbox("Auto-refresh every 5 minutes", value=False)

    col_news, col_weather = st.columns(2)

    with col_news:
        st.subheader("Latest Brazil Retail News (GDELT)")
        with st.spinner("Fetching news…"):
            articles = fetcher.fetch_brazil_retail_news(days_back=3)

        if articles:
            for a in articles[:8]:
                st.markdown(f"- [{a.get('title', 'No title')}]({a.get('url', '#')}) — *{a.get('domain', '')}*")
        else:
            st.info("No news articles returned. GDELT may be temporarily unavailable.")

    with col_weather:
        st.subheader("São Paulo Weather (7-day)")
        with st.spinner("Fetching weather…"):
            weather_df = fetcher.get_brazil_weather(days=7)

        if not weather_df.empty:
            fig_w = go.Figure()
            fig_w.add_trace(
                go.Bar(x=weather_df["date"].astype(str), y=weather_df["precipitation"],
                       name="Precipitation (mm)", marker_color="steelblue", yaxis="y2")
            )
            fig_w.add_trace(
                go.Scatter(x=weather_df["date"].astype(str), y=weather_df["max_temp"],
                           name="Max Temp (°C)", line={"color": "orange"})
            )
            fig_w.update_layout(
                title="São Paulo 7-Day Forecast",
                yaxis={"title": "Temp (°C)"},
                yaxis2={"title": "Precipitation (mm)", "overlaying": "y", "side": "right"},
                legend={"x": 0, "y": 1},
            )
            st.plotly_chart(fig_w, use_container_width=True)
        else:
            st.info("Weather data unavailable (Open-Meteo may be unreachable).")

    st.subheader("Active Detected Events")
    all_articles = articles if articles else []
    news_events = detector.detect_from_articles(all_articles)
    weather_events = detector.detect_from_weather(weather_df) if not weather_df.empty else []
    all_events = news_events + weather_events

    if all_events:
        event_summary = detector.summarise_events(all_events)
        st.dataframe(event_summary, use_container_width=True)

        st.subheader("Top Categories to Watch")
        multipliers = detector.compute_demand_multipliers(all_events, categories)
        if multipliers:
            watch_df = (
                pd.DataFrame([{"Category": k, "Multiplier": v} for k, v in multipliers.items()])
                .sort_values("Multiplier", ascending=False)
                .head(10)
            )
            fig_watch = px.bar(
                watch_df, x="Multiplier", y="Category", orientation="h",
                color="Multiplier", color_continuous_scale="RdYlGn",
                title="Top Categories — Current Demand Multipliers",
            )
            fig_watch.add_vline(x=1.0, line_dash="dash", line_color="gray")
            st.plotly_chart(fig_watch, use_container_width=True)
        else:
            st.info("No category multipliers computed from current events.")
    else:
        st.info("No active events detected from current news/weather.")

    if auto_refresh:
        time.sleep(300)
        st.rerun()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()

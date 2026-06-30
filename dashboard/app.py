"""
Trading Research Platform — Dashboard
======================================
Streamlit app visualizing all three modes:
    - Research: feature engineering, model training, CV results
    - Simulation: backtest equity curve, trade log, metrics
    - Order Book: live depth visualization and benchmark stats

Run with:
    streamlit run dashboard/app.py
"""

import sys

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from data.pipeline      import DataPipeline
from signals.model      import SignalModel
from simulation.backtester import Backtester
from orderbook.engine   import OrderBook, Order, Side, OrderType
from orderbook.benchmark import run_benchmark
from risk.engine        import RiskEngine, RiskConfig
import random


# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Trading Research Platform",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .metric-card {
        background: #1e1e2e; border-radius: 8px;
        padding: 1rem; margin: 0.3rem 0;
    }
    .stMetric { background: #1e1e2e; border-radius: 8px; padding: 0.8rem; }
    h1 { color: #cba6f7; }
    h2 { color: #89b4fa; }
    h3 { color: #94e2d5; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────

st.sidebar.title("⚙️ Configuration")

symbol     = st.sidebar.selectbox("Symbol",     ["AAPL", "MSFT", "GOOGL", "TSLA", "SPY"])
period     = st.sidebar.selectbox("Data Period", ["1y", "2y", "3y"])
model_type = st.sidebar.selectbox("Model",      ["xgboost", "random_forest", "logistic"])
capital    = st.sidebar.number_input("Capital ($)", value=100_000, step=10_000)
mode       = st.sidebar.radio("Mode", ["📊 Research", "🔁 Simulation", "📖 Order Book"])

st.sidebar.markdown("---")
st.sidebar.markdown("""
**Academic Grounding**
- Fama & French (1993) — factors
- Shiller (1981) — mean-reversion
- López de Prado (2018) — ML pipeline

**GitHub:** `Kaizen-11/trading-platform`
""")


# ── Main header ───────────────────────────────────────────────────────────────

st.title("📈 Trading Research + Execution Platform")
st.caption(
    "A production-style quantitative research system implementing Fama-French "
    "factor features, Shiller mean-reversion signals, and López de Prado's ML "
    "methodology — evaluated under realistic market microstructure constraints."
)


# ══ MODE 1: RESEARCH ══════════════════════════════════════════════════════════

if mode == "📊 Research":
    st.header("Research Mode — Feature Engineering & Signal Training")

    with st.spinner("Fetching data and engineering features..."):
        dp  = DataPipeline([symbol])
        raw = dp.fetch(symbol, period=period)
        df  = dp.engineer_features(raw)
        df["close"] = raw["close"]
        df.dropna(inplace=True)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Bars",         len(df))
    col2.metric("Features",     len(df.columns) - 3)
    col3.metric("Buy Labels",   int((df["label"] == 1).sum()))
    col4.metric("Sell Labels",  int((df["label"] == -1).sum()))

    # Price + signals
    st.subheader("Price History with Triple-Barrier Labels")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["close"], name="Price",
                             line=dict(color="#89b4fa", width=1.5)))

    buy_idx  = df[df["label"] ==  1].index
    sell_idx = df[df["label"] == -1].index

    fig.add_trace(go.Scatter(
        x=buy_idx, y=df.loc[buy_idx, "close"],
        mode="markers", name="Buy Label",
        marker=dict(color="#a6e3a1", symbol="triangle-up", size=8)
    ))
    fig.add_trace(go.Scatter(
        x=sell_idx, y=df.loc[sell_idx, "close"],
        mode="markers", name="Sell Label",
        marker=dict(color="#f38ba8", symbol="triangle-down", size=8)
    ))
    fig.update_layout(template="plotly_dark", height=350,
                      title="Triple-Barrier Labels (López de Prado, 2018)")
    st.plotly_chart(fig, use_container_width=True)

    # Feature heatmap (correlation)
    st.subheader("Feature Correlation Matrix")
    feat_cols = [c for c in df.columns if c not in ["label", "ret_fwd", "close"]]
    corr = df[feat_cols].corr()
    fig2 = px.imshow(corr, color_continuous_scale="RdBu_r",
                     title="Feature Correlations",
                     template="plotly_dark", height=500)
    st.plotly_chart(fig2, use_container_width=True)

    # Train model and show CV results
    st.subheader("Signal Model — Purged Cross-Validation")
    with st.spinner(f"Training {model_type}..."):
        model = SignalModel(model_type)
        cv    = model.train(df, verbose=False)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("CV Accuracy",   f"{cv['cv_accuracy']:.3f} ± {cv['cv_std']:.3f}")
    col2.metric("Signal Sharpe", f"{cv['signal_sharpe']:.3f}")
    col3.metric("Signal Rate",   f"{cv['signal_rate']:.1%}")
    col4.metric("N Signals",     cv['n_signals'])

    # Feature importance
    fi = model.feature_importance()
    if len(fi) > 0:
        st.subheader("Feature Importances")
        fig3 = px.bar(
            x=fi.values[:15], y=fi.index[:15],
            orientation="h", template="plotly_dark",
            color=fi.values[:15], color_continuous_scale="Viridis",
            title="Top 15 Feature Importances"
        )
        fig3.update_layout(height=400, showlegend=False,
                           yaxis={"autorange": "reversed"})
        st.plotly_chart(fig3, use_container_width=True)

    st.info("""
    **Note on accuracy:** Financial ML CV accuracy of 35-50% is realistic and honest.
    The signal Sharpe ratio (not raw accuracy) is what determines trading value.
    Overfitted models show 70%+ accuracy in-sample but fail out-of-sample — a known
    failure mode documented in López de Prado (2018).
    """)


# ══ MODE 2: SIMULATION ════════════════════════════════════════════════════════

elif mode == "🔁 Simulation":
    st.header("Simulation Mode — Backtest with Market Realism")

    with st.spinner("Running backtest..."):
        bt     = Backtester(capital=capital, fee_rate=0.001, slippage=0.0005)
        result = bt.run(symbol, model_type=model_type, period=period, verbose=False)

    m  = result["metrics"]
    eq = result["equity_curve"]
    tl = result["trade_log"]

    # Metrics row
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Return",  f"{m['total_return']:+.2%}",
                delta=f"vs B&H: {m['bh_return']:+.2%}")
    col2.metric("Sharpe",        f"{m['sharpe']:.3f}")
    col3.metric("Sortino",       f"{m['sortino']:.3f}")
    col4.metric("Max Drawdown",  f"{m['max_drawdown']:.2%}")
    col5.metric("N Trades",      m['n_trades'])

    # Equity curve
    st.subheader("Equity Curve vs Buy & Hold")
    df_test = result["df_test"]

    bh_equity = capital * (df_test["close"] / df_test["close"].iloc[0])
    eq_series = pd.Series(eq[1:], index=df_test.index[:len(eq)-1])

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=eq_series.index, y=eq_series.values,
        name="Strategy", line=dict(color="#cba6f7", width=2)
    ))
    fig.add_trace(go.Scatter(
        x=bh_equity.index, y=bh_equity.values,
        name="Buy & Hold", line=dict(color="#89b4fa", width=2, dash="dot")
    ))
    fig.add_hline(y=capital, line_dash="dash", line_color="gray",
                  annotation_text="Initial Capital")
    fig.update_layout(template="plotly_dark", height=380,
                      title="Strategy vs Benchmark (Out-of-Sample Only)")
    st.plotly_chart(fig, use_container_width=True)

    # Drawdown chart
    eq_arr = np.array(eq)
    peak   = np.maximum.accumulate(eq_arr)
    dd     = (eq_arr - peak) / peak

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=list(range(len(dd))), y=dd * 100,
        fill="tozeroy", name="Drawdown %",
        line=dict(color="#f38ba8"), fillcolor="rgba(243,139,168,0.3)"
    ))
    fig2.update_layout(template="plotly_dark", height=200,
                       title="Drawdown (%)", yaxis_title="%")
    st.plotly_chart(fig2, use_container_width=True)

    # Trade log
    if len(tl) > 0:
        st.subheader("Trade Log")
        st.dataframe(tl, use_container_width=True)

    # Market realism disclosure
    st.subheader("Market Realism Parameters")
    col1, col2, col3 = st.columns(3)
    col1.metric("Fee Rate",     "0.10% per side")
    col2.metric("Slippage",     "0.05% market impact")
    col3.metric("Spread Model", "OHLC-based proxy")

    st.warning("""
    **Research Disclaimer:** This system is not designed to be a profitable trading strategy.
    The goal is to model market mechanics, evaluate signal quality under realistic execution
    constraints, and validate the gap between academic factor returns (frictionless) and
    real-world returns (with costs). This is the gap documented by Fama-French (1993) critics.
    """)


# ══ MODE 3: ORDER BOOK ════════════════════════════════════════════════════════

elif mode == "📖 Order Book":
    st.header("Order Book Engine — Live Simulation")

    col1, col2 = st.columns([2, 1])

    with col2:
        st.subheader("Benchmark Results")
        with st.spinner("Running 100k order benchmark..."):
            bench = run_benchmark(n_orders=100_000)

        st.metric("Throughput",    f"{bench['orders_per_sec']:,} orders/sec")
        st.metric("p50 Latency",   f"{bench['latency_p50_us']:.1f} µs")
        st.metric("p99 Latency",   f"{bench['latency_p99_us']:.1f} µs")
        st.metric("Trades Matched",f"{bench['total_trades']:,}")
        st.metric("Total Volume",  f"{bench['total_volume']:,.0f}")

        st.caption("""
        **Pure Python implementation**
        O(log n) insertion via SortedDict
        O(1) best bid/ask lookup
        Price-time priority (FIFO within level)
        """)

    with col1:
        st.subheader("Live Order Book Depth")

        # Simulate an order book
        book = OrderBook("AAPL", fee_rate=0.001)
        base = 150.0

        # Seed with realistic depth
        rng = np.random.default_rng(42)
        for _ in range(30):
            book.submit(Order(Side.BUY, OrderType.LIMIT,
                              rng.uniform(1, 20),
                              round(base - rng.uniform(0.1, 3.0), 2), "AAPL"))
            book.submit(Order(Side.SELL, OrderType.LIMIT,
                              rng.uniform(1, 20),
                              round(base + rng.uniform(0.1, 3.0), 2), "AAPL"))

        depth = book.depth(levels=8)

        bids_df = pd.DataFrame(depth["bids"])
        asks_df = pd.DataFrame(depth["asks"])

        fig = make_subplots(rows=1, cols=2, subplot_titles=["Bids (Buy)", "Asks (Sell)"])

        if len(bids_df) > 0:
            fig.add_trace(go.Bar(
                x=bids_df["volume"], y=bids_df["price"].astype(str),
                orientation="h", name="Bids",
                marker_color="#a6e3a1"
            ), row=1, col=1)

        if len(asks_df) > 0:
            fig.add_trace(go.Bar(
                x=asks_df["volume"], y=asks_df["price"].astype(str),
                orientation="h", name="Asks",
                marker_color="#f38ba8"
            ), row=1, col=2)

        fig.update_layout(template="plotly_dark", height=400,
                          title=f"Order Book Depth — Best Bid: {depth['best_bid']:.2f} | "
                                f"Best Ask: {depth['best_ask']:.2f} | "
                                f"Spread: {depth['spread']:.4f}")
        st.plotly_chart(fig, use_container_width=True)

        # Submit a test order
        st.subheader("Submit Test Order")
        c1, c2, c3, c4 = st.columns(4)
        test_side  = c1.selectbox("Side",  ["BUY", "SELL"])
        test_type  = c2.selectbox("Type",  ["LIMIT", "MARKET"])
        test_qty   = c3.number_input("Quantity", value=5.0, min_value=0.1)
        test_price = c4.number_input("Price", value=150.0, min_value=0.01)

        if st.button("Submit Order"):
            order = Order(
                side       = Side[test_side],
                order_type = OrderType[test_type],
                quantity   = test_qty,
                price      = test_price if test_type == "LIMIT" else None,
                symbol     = "AAPL"
            )
            result_order, trades = book.submit(order)
            st.success(f"Order {result_order.order_id}: {result_order.status.value}")
            if trades:
                st.write(f"Generated {len(trades)} trade(s):")
                for t in trades:
                    st.write(f"  Trade {t.trade_id}: {t.quantity:.2f} @ ${t.price:.2f}")
            st.write(f"Book: {book}")

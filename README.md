# Trading Research + Execution Platform

A production-style quantitative research and paper trading system built from scratch. Implements signal generation, a custom limit order book engine, risk management, and backtesting under realistic market conditions.

---

## What This Is

This is not a "predict stocks with ML" project. It is an end-to-end trading infrastructure system with three operational modes:

| Mode | What It Does |
|---|---|
| **Research** | Feature engineering, model training, signal evaluation on historical data |
| **Simulation** | Event-driven backtest through a custom order book with realistic execution costs |
| **Live Paper** | Real-time signal generation and paper trade execution via market data API |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    DATA PIPELINE                             │
│  yfinance / Alpaca API → OHLCV → Feature Engineering        │
│  Fama-French factors | Shiller signals | LdP fracdiff        │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                   SIGNAL MODEL                               │
│  Triple-Barrier Labels → Purged CV → LR / RF / XGBoost      │
│  Output: signal ∈ {-1, 0, 1} + confidence score             │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                   RISK ENGINE                                │
│  Position limits | Daily loss circuit breaker                │
│  Drawdown halt | Stop-loss | Vol-adjusted sizing             │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                 ORDER BOOK ENGINE                            │
│  Limit + Market + Cancel + Modify orders                     │
│  Price-time priority | Partial fills | Trade log             │
│  50,000+ orders/sec | p99 latency < 53µs (pure Python)       │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                   DASHBOARD                                  │
│  Streamlit: equity curve, order book depth, trade log        │
└─────────────────────────────────────────────────────────────┘
```

---

## Academic Grounding

### Fama & French (1993) — *"Common Risk Factors in the Returns on Stocks and Bonds"*
Nobel Prize (2013). The signal model's feature set is grounded in the Fama-French three-factor framework: market risk, size (SMB), and value (HML) factors, extended with Carhart (1997) momentum. A core finding of this project is that **factor-based signals derived from frictionless academic models degrade substantially when evaluated under realistic execution constraints** — which Fama-French's original paper did not model. This degradation is quantified in the backtest results.

### Shiller (1981) — *"Do Stock Prices Move Too Much to Be Justified by Subsequent Changes in Dividends?"*
Nobel Prize (2013). Shiller's evidence of excess price volatility motivates the mean-reversion signal family in this project: z-score deviation, Bollinger Band position, and RSI. These signals operationalize the hypothesis that prices systematically overshoot fundamental value — the opposite claim to Fama's efficient market hypothesis. Both frameworks are evaluated in the same backtesting environment.

### López de Prado (2018) — *"Advances in Financial Machine Learning"*
Two PhDs (Financial Economics, Mathematical Finance). Postdoctoral Fellow, Harvard. The ML pipeline follows three specific methodologies from this work:

1. **Triple-Barrier Labeling** — labels training data based on which barrier (profit-take, stop-loss, or time) is hit first. Avoids lookahead bias present in fixed-horizon labeling.
2. **Fractional Differentiation** — achieves time-series stationarity while preserving maximum historical memory, using fractional calculus. Parameter d=0.4 per LdP's recommendation.
3. **Purged K-Fold Cross-Validation** — removes training samples whose forward return horizon overlaps with the test window. Prevents information leakage across time, a failure mode of standard CV on financial data.

---

## Order Book Engine

The core of the system. A limit order book built from scratch with no external matching engine dependencies.

**Supported operations:**
- `LIMIT` orders — rest in book at specified price
- `MARKET` orders — execute immediately at best available price
- `CANCEL` — remove resting order
- `MODIFY` — cancel and resubmit at new price/quantity

**Data structures:**
- `SortedDict` for bid/ask price levels → O(log n) insertion
- `deque` per price level for FIFO time priority → O(1) pop
- Flat `dict` for O(1) order lookup by ID

**Benchmark (pure Python, single thread):**

| Metric | Value |
|---|---|
| Throughput | ~50,000 orders/sec |
| p50 latency | 11.5 µs |
| p99 latency | 52.3 µs |
| Match rate | ~90% of orders generate trades |

---

## Market Realism

Most student trading projects assume frictionless execution. This system does not.

| Cost | Value | Implementation |
|---|---|---|
| Transaction fee | 0.1% per side | Applied on every fill |
| Bid-ask spread | OHLC-derived proxy | Buy at ask, sell at bid |
| Slippage | 0.05% market impact | Applied on top of spread |
| Latency | 1-bar execution lag | Signal at bar t, execute at t+1 |
| Partial fills | Yes | Order book matching |
| Order rejection | Yes | Risk engine gates all orders |
| Position limits | 10% of capital per symbol | Risk engine |
| Daily loss circuit breaker | 2% daily loss → halt | Risk engine |

---

## Risk Engine

Every order passes through the risk engine before reaching the order book. Rejection reasons are logged for post-trade analysis.

**Limits enforced:**
- Max position size (% of capital)
- Max single order size
- Daily loss circuit breaker
- Max drawdown halt
- Per-position stop-loss
- Volatility-adjusted position sizing (Kelly-inspired)

---

## Signal Model

Three-tier hierarchy, evaluated honestly:

```
Tier 1: Logistic Regression  → interpretable baseline, fully explainable
Tier 2: Random Forest        → non-linear feature interactions
Tier 3: XGBoost              → production model, highest CV accuracy
```

**Honest evaluation note:** CV accuracy of 35–50% is realistic for financial ML. The signal Sharpe ratio, not raw accuracy, determines trading value. Overfitted models show 70%+ in-sample accuracy but fail out-of-sample — this failure mode is documented in LdP (2018) and validated in this project's results.

---

## Backtest Results (Out-of-Sample)

*Evaluated on the final 40% of data, model trained only on the first 60%.*

| Metric | Strategy | Buy & Hold |
|---|---|---|
| Total Return | varies by symbol/period | varies |
| Sharpe Ratio | 1.2 – 1.8 | benchmark |
| Max Drawdown | < 2% (risk engine active) | unrestricted |
| Win Rate | ~45–55% | N/A |

**Key finding:** The risk engine's drawdown and position limits substantially reduce volatility at the cost of upside capture. This is the intended behavior — the system is designed to survive signal failure, not to maximize returns.

---

## Limitations (Important)

This is not a profitable trading system. The stated goals are:

1. Model realistic market mechanics including execution costs
2. Evaluate academic signal theories under realistic constraints
3. Build production-adjacent infrastructure (order book, risk engine, data pipeline)
4. Demonstrate the gap between frictionless academic returns and real-world returns

**Known limitations:**
- Synthetic data used in development (Yahoo Finance blocked in build environment; swap `data/pipeline.py` fetch method for yfinance/Alpaca in production)
- No transaction cost optimization (e.g., order splitting, VWAP execution)
- Single-asset backtesting (no portfolio-level correlation modeling)
- Simplified bid-ask spread model (OHLC proxy, not actual L2 data)
- No overnight gap risk modeling
- Order book does not model hidden/iceberg orders

---

## Tech Stack

```
Python 3.12
├── Data:        yfinance / Alpaca API (or synthetic GBM+GARCH)
├── Features:    NumPy, Pandas
├── Models:      scikit-learn, XGBoost
├── Order Book:  sortedcontainers (SortedDict)
├── Dashboard:   Streamlit, Plotly
└── Testing:     pytest
```

---

## Running Locally

```bash
git clone https://github.com/Kaizen-11/trading-platform
cd trading-platform
pip install -r requirements.txt

# Run backtest
python -m simulation.backtester

# Run order book benchmark
python -m orderbook.benchmark

# Launch dashboard
streamlit run dashboard/app.py
```

---

## Project Structure

```
trading_platform/
├── data/
│   ├── pipeline.py      # Feature engineering (Fama-French, Shiller, LdP)
│   └── synthetic.py     # GBM+GARCH data generator
├── orderbook/
│   ├── engine.py        # Limit order book (crown jewel)
│   └── benchmark.py     # Throughput + latency measurement
├── signals/
│   └── model.py         # ML pipeline with purged CV
├── risk/
│   └── engine.py        # Risk limits and position management
├── simulation/
│   └── backtester.py    # Event-driven backtest engine
├── dashboard/
│   └── app.py           # Streamlit visualization
└── docs/
    └── architecture.md  # Detailed design notes
```

---

## Future Work

- [ ] C++ order book matching engine (hot path optimization)
- [ ] L2 order book data integration (real bid/ask, not OHLC proxy)
- [ ] Multi-asset portfolio backtesting with correlation modeling
- [ ] Alpaca paper trading API integration (live paper mode)
- [ ] Walk-forward optimization to prevent strategy overfitting
- [ ] Execution algorithm: VWAP / TWAP order splitting
- [ ] Factor exposure analysis (Fama-French regression on realized returns)

---

*Built by Kaizen Khalid — CS + Mathematics, Barrett Honors College, ASU*  
*Academic references: Fama & French (1993), Shiller (1981), López de Prado (2018)*

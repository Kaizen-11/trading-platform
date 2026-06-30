"""
Synthetic Market Data Generator
================================
Generates realistic OHLCV data using geometric Brownian motion
with fat tails, volatility clustering (GARCH-like), and realistic
volume patterns. Used when live data APIs are unavailable.

In production, swap fetch() in pipeline.py for yfinance/Alpaca.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def generate_ohlcv(
    symbol: str = "AAPL",
    n_days: int = 504,          # ~2 years of trading days
    start_price: float = 150.0,
    mu: float = 0.0003,         # daily drift
    sigma: float = 0.015,       # daily volatility
    seed: int = 42,
) -> pd.DataFrame:
    """
    Geometric Brownian Motion with:
    - Volatility clustering (GARCH-like via EWMA vol)
    - Fat tails via t-distribution shocks
    - Realistic OHLC construction
    - Volume correlated with volatility
    """
    rng = np.random.default_rng(seed)

    # GBM with t-distributed shocks (fat tails, df=5)
    shocks = rng.standard_t(df=5, size=n_days) / np.sqrt(5 / 3)

    # GARCH-like volatility clustering
    vols = np.zeros(n_days)
    vols[0] = sigma
    alpha, beta = 0.08, 0.90
    for t in range(1, n_days):
        vols[t] = np.sqrt(
            (1 - alpha - beta) * sigma**2
            + alpha * (shocks[t-1] * vols[t-1])**2
            + beta * vols[t-1]**2
        )

    # Daily log returns
    log_returns = mu + vols * shocks

    # Price path
    prices = np.zeros(n_days)
    prices[0] = start_price
    for t in range(1, n_days):
        prices[t] = prices[t-1] * np.exp(log_returns[t])

    # OHLC construction
    intraday_vol = vols * 0.5
    highs  = prices * np.exp( intraday_vol * np.abs(rng.standard_normal(n_days)))
    lows   = prices * np.exp(-intraday_vol * np.abs(rng.standard_normal(n_days)))
    opens  = np.roll(prices, 1)
    opens[0] = start_price

    # Volume: higher on volatile days
    base_volume = 50_000_000
    volume = (base_volume * (1 + 5 * np.abs(log_returns)) *
              np.exp(rng.standard_normal(n_days) * 0.3)).astype(int)

    # Build date index (trading days only)
    dates = pd.bdate_range(
        end=datetime.today().strftime("%Y-%m-%d"),
        periods=n_days
    )

    df = pd.DataFrame({
        "open":   opens,
        "high":   highs,
        "low":    lows,
        "close":  prices,
        "volume": volume,
    }, index=dates)

    return df

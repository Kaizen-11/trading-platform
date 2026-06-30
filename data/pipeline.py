"""
Data Pipeline
=============
Fetches market data and engineers features grounded in
three bodies of academic research:

1. Fama & French (1993) — size, value, momentum factors
2. Shiller (1981)       — mean-reversion / excess volatility signals
3. López de Prado (2018)— fractional differentiation for stationarity
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from data.synthetic import generate_ohlcv


def frac_diff(series: pd.Series, d: float = 0.4, threshold: float = 1e-4) -> pd.Series:
    """
    Fractional differentiation (López de Prado, 2018, Ch. 5).
    d=0.4 balances stationarity with maximum memory preservation.
    """
    def get_weights(d, size):
        w = [1.0]
        for k in range(1, size):
            w.append(-w[-1] * (d - k + 1) / k)
        return np.array(w[::-1])

    weights = get_weights(d, len(series))
    weights = weights[np.abs(weights) > threshold]
    width   = len(weights)

    output = pd.Series(index=series.index, dtype=float)
    for i in range(width - 1, len(series)):
        window = series.iloc[i - width + 1: i + 1].values
        output.iloc[i] = np.dot(weights, window)
    return output


class DataPipeline:
    def __init__(self, symbols: list, fee_rate: float = 0.001):
        self.symbols  = symbols
        self.fee_rate = fee_rate

    def fetch(self, symbol: str, period: str = "2y") -> pd.DataFrame:
        """
        Fetch OHLCV. In production: replace with yfinance or Alpaca.
        Here we use synthetic data with realistic GBM + GARCH properties.
        """
        n_days = {"1y": 252, "2y": 504, "3y": 756, "5y": 1260}.get(period, 504)
        seed   = sum(ord(c) for c in symbol)  # deterministic per symbol
        return generate_ohlcv(symbol=symbol, n_days=n_days, seed=seed)

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        f = pd.DataFrame(index=df.index)
        c = df["close"]
        v = df["volume"]

        # Returns
        f["ret_1d"]  = c.pct_change(1)
        f["ret_5d"]  = c.pct_change(5)
        f["ret_21d"] = c.pct_change(21)

        # Fama-French momentum factors
        f["momentum_5d"]  = c.pct_change(5)
        f["momentum_21d"] = c.pct_change(21)
        f["momentum_63d"] = c.pct_change(63)

        # Volatility (risk factor proxy)
        f["volatility_5d"]  = f["ret_1d"].rolling(5).std()
        f["volatility_21d"] = f["ret_1d"].rolling(21).std()

        # Volume / liquidity (size factor proxy)
        f["volume_ratio"] = v / v.rolling(20).mean()
        f["log_volume"]   = np.log1p(v)

        # Shiller mean-reversion features
        roll_mean_20 = c.rolling(20).mean()
        roll_std_20  = c.rolling(20).std()
        f["z_score_20"]      = (c - roll_mean_20) / roll_std_20
        f["mean_rev_signal"] = -f["z_score_20"]

        roll_mean_60 = c.rolling(60).mean()
        roll_std_60  = c.rolling(60).std()
        f["z_score_60"] = (c - roll_mean_60) / roll_std_60

        # RSI (14-period)
        delta = c.diff()
        gain  = delta.clip(lower=0).rolling(14).mean()
        loss  = (-delta.clip(upper=0)).rolling(14).mean()
        rs    = gain / (loss + 1e-9)
        f["rsi_14"] = 100 - (100 / (1 + rs))

        # Bollinger Band position
        bb_upper = roll_mean_20 + 2 * roll_std_20
        bb_lower = roll_mean_20 - 2 * roll_std_20
        f["bb_position"] = (c - bb_lower) / (bb_upper - bb_lower + 1e-9)

        # López de Prado: fractional differentiation
        f["frac_diff_close"] = frac_diff(np.log(c),      d=0.4)
        f["frac_diff_vol"]   = frac_diff(np.log1p(v),    d=0.4)

        # Market microstructure
        f["bid_ask_proxy"] = (df["high"] - df["low"]) / df["close"]
        high_low   = df["high"] - df["low"]
        high_close = (df["high"] - df["close"].shift()).abs()
        low_close  = (df["low"]  - df["close"].shift()).abs()
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        f["atr_14"]    = true_range.rolling(14).mean()
        f["atr_ratio"] = f["atr_14"] / df["close"]

        up_vol   = v.where(df["close"] > df["open"], 0)
        down_vol = v.where(df["close"] < df["open"], 0)
        f["vol_imbalance"] = up_vol.rolling(10).sum() / (down_vol.rolling(10).sum() + 1e-9)

        # MACD
        ema12 = c.ewm(span=12, adjust=False).mean()
        ema26 = c.ewm(span=26, adjust=False).mean()
        macd  = ema12 - ema26
        f["macd"]           = macd
        f["macd_signal"]    = macd.ewm(span=9, adjust=False).mean()
        f["macd_histogram"] = macd - f["macd_signal"]

        # Triple-barrier labeling (López de Prado, 2018)
        f = self._triple_barrier_label(f, c, tp=0.02, sl=0.01, horizon=5)

        f.dropna(inplace=True)
        return f

    def _triple_barrier_label(self, f, close, tp, sl, horizon):
        labels  = pd.Series(0, index=close.index, dtype=int)
        ret_fwd = pd.Series(np.nan, index=close.index, dtype=float)
        prices  = close.values

        for i in range(len(prices) - horizon):
            entry  = prices[i]
            window = prices[i+1: i+1+horizon]
            label  = 0
            for p in window:
                pct = (p - entry) / entry
                if pct >= tp:
                    label = 1
                    break
                elif pct <= -sl:
                    label = -1
                    break
            labels.iloc[i]  = label
            ret_fwd.iloc[i] = (prices[min(i+horizon, len(prices)-1)] - entry) / entry

        f["label"]   = labels
        f["ret_fwd"] = ret_fwd
        return f

    def fetch_and_engineer(self, symbol: str, period: str = "2y") -> pd.DataFrame:
        print(f"  Fetching {symbol} ({period})...")
        raw = self.fetch(symbol, period=period)
        print(f"  Engineering features ({len(raw)} bars)...")
        features = self.engineer_features(raw)
        vc = features["label"].value_counts().to_dict()
        print(f"  Done. Shape: {features.shape} | Labels: {vc}")
        return features


if __name__ == "__main__":
    dp = DataPipeline(["AAPL"])
    df = dp.fetch_and_engineer("AAPL", period="2y")
    print(f"\nFeature columns ({len(df.columns)}):")
    for col in df.columns:
        print(f"  {col:30s}  mean={df[col].mean():.4f}")

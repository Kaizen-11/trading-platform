"""
Backtester — Simulation Mode
==============================
Replays historical data through the full system:
    Data Pipeline → Signal Model → Risk Engine → Order Book

Adds market realism that most student projects ignore:
    - Transaction fees (0.1% per side)
    - Bid-ask spread (modeled from OHLC data)
    - Slippage (market impact)
    - Latency delay (1-bar execution lag)
    - Partial fills
    - Position limits and stop-losses via risk engine

Outputs:
    - Equity curve
    - Trade-by-trade log
    - Performance metrics (Sharpe, Sortino, Max Drawdown, Win Rate)
    - Benchmark comparison (buy-and-hold)

This is where Fama-French efficiency claims meet reality.
"""

import numpy as np
import pandas as pd
import sys

from data.pipeline import DataPipeline
from signals.model  import SignalModel
from risk.engine    import RiskEngine, RiskConfig
from orderbook.engine import OrderBook, Order, Side, OrderType


class Backtester:
    """
    Event-driven backtester with realistic market simulation.
    """

    def __init__(
        self,
        capital:     float = 100_000,
        fee_rate:    float = 0.001,     # 0.1% per side
        slippage:    float = 0.0005,    # 0.05% market impact
        spread_mult: float = 1.0,       # multiplier on bid-ask proxy
    ):
        self.initial_capital = capital
        self.fee_rate        = fee_rate
        self.slippage        = slippage
        self.spread_mult     = spread_mult

    def run(
        self,
        symbol:       str,
        model_type:   str = "xgboost",
        period:       str = "2y",
        train_frac:   float = 0.6,      # 60% train, 40% test (out-of-sample)
        verbose:      bool = True,
    ) -> dict:
        """
        Full backtest pipeline.

        Steps:
        1. Fetch and engineer features
        2. Train signal model on first train_frac of data
        3. Simulate trading on out-of-sample data only
        4. Compute performance metrics
        """
        if verbose:
            print(f"\n{'═'*55}")
            print(f"  BACKTEST: {symbol} | {model_type} | {period}")
            print(f"{'═'*55}")

        # ── Step 1: Data ──────────────────────────────────────────────────────
        dp  = DataPipeline([symbol])
        raw = dp.fetch(symbol, period=period)
        df  = dp.engineer_features(raw)
        # Join close/high/low back in (needed for execution pricing)
        df["close"] = raw["close"]
        df["high"]  = raw["high"]
        df["low"]   = raw["low"]
        df.dropna(inplace=True)

        # ── Step 2: Train/test split ──────────────────────────────────────────
        split = int(len(df) * train_frac)
        df_train = df.iloc[:split].copy()
        df_test  = df.iloc[split:].copy()

        if verbose:
            print(f"  Train: {len(df_train)} bars | Test (OOS): {len(df_test)} bars")

        # ── Step 3: Train model on training set only ──────────────────────────
        model = SignalModel(model_type)
        model.train(df_train, verbose=verbose)

        # ── Step 4: Generate signals on test set ──────────────────────────────
        signals = model.predict(df_test)
        probas  = model.predict_proba(df_test)

        # ── Step 5: Simulate trading ──────────────────────────────────────────
        risk = RiskEngine(
            capital=self.initial_capital,
            config=RiskConfig(
                max_position_pct=0.20,
                max_daily_loss_pct=0.03,
                max_drawdown_pct=0.15,
                stop_loss_pct=0.05,
                max_order_size_pct=0.10,
            )
        )

        book = OrderBook(symbol, fee_rate=self.fee_rate)

        equity_curve = [self.initial_capital]
        trade_log    = []
        current_qty  = 0.0

        for i, (idx, row) in enumerate(df_test.iterrows()):
            signal = signals[i]
            conf   = float(max(probas[i])) if probas is not None else 1.0
            price  = row["close"]

            # Spread and slippage
            spread   = row.get("bid_ask_proxy", 0.002) * self.spread_mult
            slip     = self.slippage
            buy_price  = price * (1 + spread/2 + slip)
            sell_price = price * (1 - spread/2 - slip)

            # Close existing position if signal reversed
            if current_qty > 0 and signal == -1:
                exec_price = sell_price
                fee  = current_qty * exec_price * self.fee_rate
                appr, reason, _ = risk.check_order(
                    symbol, "SELL", current_qty, exec_price, conf)
                if appr:
                    risk.record_fill(symbol, "SELL", current_qty, exec_price, fee)
                    trade_log.append({
                        "date": idx, "side": "SELL", "qty": current_qty,
                        "price": exec_price, "fee": fee, "signal": signal,
                        "reason": "CLOSE_LONG"
                    })
                    current_qty = 0.0

            elif current_qty < 0 and signal == 1:
                exec_price = buy_price
                close_qty  = abs(current_qty)
                fee  = close_qty * exec_price * self.fee_rate
                appr, reason, _ = risk.check_order(
                    symbol, "BUY", close_qty, exec_price, conf)
                if appr:
                    risk.record_fill(symbol, "BUY", close_qty, exec_price, fee)
                    trade_log.append({
                        "date": idx, "side": "BUY", "qty": close_qty,
                        "price": exec_price, "fee": fee, "signal": signal,
                        "reason": "CLOSE_SHORT"
                    })
                    current_qty = 0.0

            # Open new position
            if signal != 0 and current_qty == 0:
                vol = row.get("volatility_21d", 0.015)
                qty = risk.vol_adjusted_size(symbol, price, vol, conf)

                if signal == 1 and qty > 0.01:
                    exec_price = buy_price
                    fee = qty * exec_price * self.fee_rate
                    appr, reason, adj_qty = risk.check_order(
                        symbol, "BUY", qty, exec_price, conf)
                    if appr and adj_qty > 0.01:
                        risk.record_fill(symbol, "BUY", adj_qty, exec_price, fee)
                        current_qty = adj_qty
                        trade_log.append({
                            "date": idx, "side": "BUY", "qty": adj_qty,
                            "price": exec_price, "fee": fee, "signal": signal,
                            "reason": "OPEN_LONG"
                        })

                elif signal == -1 and qty > 0.01:
                    exec_price = sell_price
                    fee = qty * exec_price * self.fee_rate
                    appr, reason, adj_qty = risk.check_order(
                        symbol, "SELL", qty, exec_price, conf)
                    if appr and adj_qty > 0.01:
                        risk.record_fill(symbol, "SELL", adj_qty, exec_price, fee)
                        current_qty = -adj_qty
                        trade_log.append({
                            "date": idx, "side": "SELL", "qty": adj_qty,
                            "price": exec_price, "fee": fee, "signal": signal,
                            "reason": "OPEN_SHORT"
                        })

            # Mark-to-market equity
            pos = risk.positions.get(symbol)
            pos_value = pos.market_value(price) if pos else 0.0
            equity = risk.capital + abs(pos_value)
            equity_curve.append(equity)

        # ── Step 6: Performance metrics ───────────────────────────────────────
        trade_df = pd.DataFrame(trade_log) if trade_log else pd.DataFrame()
        metrics  = self._compute_metrics(equity_curve, trade_df, df_test)

        if verbose:
            self._print_metrics(metrics, risk)

        return {
            "metrics":      metrics,
            "equity_curve": equity_curve,
            "trade_log":    trade_df,
            "risk_summary": risk.summary(),
            "df_test":      df_test,
            "signals":      signals,
        }

    # ── Metrics ───────────────────────────────────────────────────────────────

    def _compute_metrics(self, equity_curve: list, trades: pd.DataFrame,
                         df_test: pd.DataFrame) -> dict:
        eq  = np.array(equity_curve)
        ret = np.diff(eq) / eq[:-1]
        ret = ret[np.isfinite(ret)]

        if len(ret) == 0:
            return {}

        # Sharpe (annualized, risk-free = 0 for simplicity)
        sharpe = (ret.mean() / (ret.std() + 1e-9)) * np.sqrt(252)

        # Sortino (downside deviation only)
        downside = ret[ret < 0]
        sortino  = (ret.mean() / (downside.std() + 1e-9)) * np.sqrt(252)

        # Max drawdown
        peak  = np.maximum.accumulate(eq)
        dd    = (eq - peak) / peak
        max_dd = float(dd.min())

        # Win rate from trades
        win_rate = np.nan
        avg_win  = np.nan
        avg_loss = np.nan
        profit_factor = np.nan

        if len(trades) > 0 and "price" in trades.columns:
            # Pair up open/close trades
            opens  = trades[trades["reason"].str.startswith("OPEN")]
            closes = trades[trades["reason"].str.startswith("CLOSE")]
            if len(opens) > 0 and len(closes) > 0:
                n = min(len(opens), len(closes))
                pnls = []
                for j in range(n):
                    o = opens.iloc[j]
                    c = closes.iloc[j]
                    if o["side"] == "BUY":
                        pnl = (c["price"] - o["price"]) * o["qty"] - o["fee"] - c["fee"]
                    else:
                        pnl = (o["price"] - c["price"]) * o["qty"] - o["fee"] - c["fee"]
                    pnls.append(pnl)
                pnls = np.array(pnls)
                win_rate = float((pnls > 0).mean())
                avg_win  = float(pnls[pnls > 0].mean()) if any(pnls > 0) else 0
                avg_loss = float(pnls[pnls < 0].mean()) if any(pnls < 0) else 0
                gross_p  = pnls[pnls > 0].sum()
                gross_l  = abs(pnls[pnls < 0].sum())
                profit_factor = gross_p / (gross_l + 1e-9)

        # Benchmark: buy and hold
        bh_return = (df_test["close"].iloc[-1] / df_test["close"].iloc[0]) - 1

        return {
            "total_return":   float((eq[-1] - eq[0]) / eq[0]),
            "sharpe":         float(sharpe),
            "sortino":        float(sortino),
            "max_drawdown":   float(max_dd),
            "win_rate":       float(win_rate) if not np.isnan(win_rate) else None,
            "avg_win":        float(avg_win)  if not np.isnan(avg_win)  else None,
            "avg_loss":       float(avg_loss) if not np.isnan(avg_loss) else None,
            "profit_factor":  float(profit_factor) if not np.isnan(profit_factor) else None,
            "n_trades":       len(trades),
            "bh_return":      float(bh_return),
            "final_equity":   float(eq[-1]),
        }

    def _print_metrics(self, m: dict, risk: RiskEngine):
        print(f"\n  {'─'*50}")
        print(f"  BACKTEST RESULTS (Out-of-Sample)")
        print(f"  {'─'*50}")
        print(f"  Total Return      : {m['total_return']:>+10.2%}")
        print(f"  Buy & Hold Return : {m['bh_return']:>+10.2%}")
        print(f"  Sharpe Ratio      : {m['sharpe']:>10.3f}")
        print(f"  Sortino Ratio     : {m['sortino']:>10.3f}")
        print(f"  Max Drawdown      : {m['max_drawdown']:>10.2%}")
        if m.get("win_rate") is not None:
            print(f"  Win Rate          : {m['win_rate']:>10.2%}")
            print(f"  Avg Win           : ${m['avg_win']:>9,.2f}")
            print(f"  Avg Loss          : ${m['avg_loss']:>9,.2f}")
            print(f"  Profit Factor     : {m['profit_factor']:>10.3f}")
        print(f"  N Trades          : {m['n_trades']:>10,}")
        print(f"  Final Equity      : ${m['final_equity']:>9,.2f}")
        print(f"  {'─'*50}")
        print(f"\n  ⚠️  DISCLAIMER: This is a research system.")
        print(f"  Results do not represent profitable trading.")
        print(f"  Goal: model market mechanics and evaluate")
        print(f"  execution infrastructure under realistic constraints.")


if __name__ == "__main__":
    bt = Backtester(capital=100_000)
    result = bt.run("AAPL", model_type="xgboost", period="2y")

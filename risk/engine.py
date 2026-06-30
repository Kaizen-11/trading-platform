"""
Risk Engine
===========
The guardrail layer. Every order passes through here before
reaching the order book. If any limit is breached, the order
is blocked and logged.

This is what makes the project feel like real trading infrastructure.
Quant firms spend as much engineering effort on risk systems as on
signal generation — the risk engine is what keeps firms alive when
signals fail.

Implements:
- Max position size per symbol
- Max daily loss (circuit breaker)
- Drawdown limit
- Volatility-adjusted position sizing (Kelly-inspired)
- Exposure tracking
- Stop-loss per position
"""

import time
from dataclasses import dataclass, field
from typing import Optional
from collections import defaultdict
import numpy as np


@dataclass
class RiskConfig:
    """All risk parameters in one place. Tune these for your strategy."""
    max_position_pct:    float = 0.10    # max 10% of capital in one symbol
    max_daily_loss_pct:  float = 0.02    # halt if down 2% in a day
    max_drawdown_pct:    float = 0.10    # halt if down 10% from peak
    stop_loss_pct:       float = 0.03    # per-position stop loss: 3%
    max_leverage:        float = 1.0     # no leverage by default
    max_order_size_pct:  float = 0.05    # single order ≤ 5% of capital
    volatility_target:   float = 0.15   # annualized vol target (Kelly sizing)
    min_signal_conf:     float = 0.0     # minimum model confidence to trade


@dataclass
class Position:
    symbol:       str
    quantity:     float = 0.0
    avg_price:    float = 0.0
    realized_pnl: float = 0.0
    entry_time:   float = field(default_factory=time.time)

    def market_value(self, current_price: float) -> float:
        return self.quantity * current_price

    def unrealized_pnl(self, current_price: float) -> float:
        return self.quantity * (current_price - self.avg_price)

    def total_pnl(self, current_price: float) -> float:
        return self.realized_pnl + self.unrealized_pnl(current_price)

    def pnl_pct(self, current_price: float) -> float:
        if self.avg_price == 0:
            return 0.0
        return (current_price - self.avg_price) / self.avg_price

    def update(self, qty_delta: float, fill_price: float):
        """Update position after a fill."""
        if self.quantity + qty_delta == 0:
            # Position closed — realize PnL
            self.realized_pnl += self.quantity * (fill_price - self.avg_price)
            self.quantity = 0.0
            self.avg_price = 0.0
        elif (self.quantity > 0 and qty_delta > 0) or (self.quantity < 0 and qty_delta < 0):
            # Adding to position — update avg price
            total_qty   = self.quantity + qty_delta
            self.avg_price = ((self.quantity * self.avg_price + qty_delta * fill_price)
                              / total_qty)
            self.quantity = total_qty
        else:
            # Partial close
            closed_qty = min(abs(self.quantity), abs(qty_delta))
            sign       = 1 if self.quantity > 0 else -1
            self.realized_pnl += closed_qty * sign * (fill_price - self.avg_price)
            self.quantity += qty_delta
            if abs(self.quantity) < 1e-9:
                self.quantity  = 0.0
                self.avg_price = 0.0


class RiskEngine:
    """
    Stateful risk manager. Tracks portfolio state and approves/rejects orders.

    Every order must pass through check_order() before submission.
    If rejected, reason is logged — this is what makes post-trade
    analysis possible.
    """

    def __init__(self, capital: float, config: RiskConfig = None):
        self.initial_capital = capital
        self.capital         = capital
        self.config          = config or RiskConfig()

        self.positions:   dict[str, Position]     = {}
        self.daily_pnl:   float                   = 0.0
        self.peak_capital: float                  = capital
        self.trade_count: int                     = 0
        self.rejection_log: list[dict]            = []
        self.trade_log:     list[dict]            = []

        self._day_start_capital = capital
        self._circuit_breaker   = False   # True = halt all trading

    # ── Main interface ────────────────────────────────────────────────────────

    def check_order(
        self,
        symbol: str,
        side: str,            # "BUY" or "SELL"
        quantity: float,
        price: float,
        signal_confidence: float = 1.0,
    ) -> tuple[bool, str, float]:
        """
        Validate an order against all risk limits.

        Returns:
            (approved, reason, approved_quantity)
            approved_quantity may be smaller than requested (size capping)
        """
        approved_qty = quantity

        # 1. Circuit breaker
        if self._circuit_breaker:
            return self._reject("CIRCUIT_BREAKER", symbol, quantity, price,
                                "Daily loss or drawdown limit breached — trading halted")

        # 2. Signal confidence filter
        if signal_confidence < self.config.min_signal_conf:
            return self._reject("LOW_CONFIDENCE", symbol, quantity, price,
                                f"Signal confidence {signal_confidence:.2f} below threshold")

        # 3. Max order size
        order_value  = quantity * price
        max_order_val = self.capital * self.config.max_order_size_pct
        if order_value > max_order_val:
            # Cap the order rather than reject
            approved_qty = max_order_val / price
            reason = f"Order capped: {quantity:.2f} → {approved_qty:.2f} (max order size)"

        # 4. Position limit
        pos = self.positions.get(symbol)
        current_pos_val = abs(pos.market_value(price)) if pos else 0.0
        new_pos_val     = current_pos_val + approved_qty * price
        max_pos_val     = self.capital * self.config.max_position_pct
        if new_pos_val > max_pos_val:
            allowed = max(0.0, (max_pos_val - current_pos_val) / price)
            if allowed < 1e-6:
                return self._reject("POSITION_LIMIT", symbol, quantity, price,
                                    f"Position limit reached ({self.config.max_position_pct:.0%})")
            approved_qty = allowed

        # 5. Stop-loss check (auto-close if existing position is underwater)
        if pos and pos.quantity != 0:
            pnl_pct = pos.pnl_pct(price)
            if abs(pnl_pct) >= self.config.stop_loss_pct and \
               ((pnl_pct < 0 and pos.quantity > 0) or (pnl_pct > 0 and pos.quantity < 0)):
                return self._reject("STOP_LOSS", symbol, quantity, price,
                                    f"Stop-loss triggered: position P&L = {pnl_pct:.2%}")

        # 6. Daily loss limit
        daily_pnl_pct = self.daily_pnl / self._day_start_capital
        if daily_pnl_pct <= -self.config.max_daily_loss_pct:
            self._circuit_breaker = True
            return self._reject("DAILY_LOSS_LIMIT", symbol, quantity, price,
                                f"Daily loss limit breached: {daily_pnl_pct:.2%}")

        # 7. Drawdown limit
        drawdown = (self.peak_capital - self.capital) / self.peak_capital
        if drawdown >= self.config.max_drawdown_pct:
            self._circuit_breaker = True
            return self._reject("DRAWDOWN_LIMIT", symbol, quantity, price,
                                f"Max drawdown breached: {drawdown:.2%}")

        return True, "APPROVED", approved_qty

    def record_fill(self, symbol: str, side: str, quantity: float,
                    fill_price: float, fee: float = 0.0):
        """Update portfolio state after a fill is confirmed."""
        if symbol not in self.positions:
            self.positions[symbol] = Position(symbol=symbol)

        qty_delta = quantity if side == "BUY" else -quantity
        self.positions[symbol].update(qty_delta, fill_price)

        # Update cash
        cash_delta = -quantity * fill_price - fee if side == "BUY" \
                     else quantity * fill_price - fee
        self.capital     += cash_delta
        self.daily_pnl   += cash_delta
        self.peak_capital = max(self.peak_capital, self.portfolio_value(fill_price, symbol))
        self.trade_count += 1

        self.trade_log.append({
            "symbol":     symbol,
            "side":       side,
            "quantity":   quantity,
            "price":      fill_price,
            "fee":        fee,
            "timestamp":  time.time(),
        })

    def reset_daily(self):
        """Call at start of each trading day."""
        self._day_start_capital = self.capital
        self.daily_pnl          = 0.0
        self._circuit_breaker   = False

    # ── Volatility-adjusted sizing (Kelly-inspired) ───────────────────────────

    def vol_adjusted_size(self, symbol: str, price: float,
                          realized_vol: float,
                          signal_strength: float = 1.0) -> float:
        """
        Size a position based on volatility target.

        target_vol / realized_vol gives a scaling factor.
        signal_strength (0-1) further scales down for weak signals.

        This is a simplified Kelly criterion implementation.
        Full Kelly is dangerous; this uses a fractional version.
        """
        if realized_vol <= 0:
            return 0.0

        vol_scale    = self.config.volatility_target / (realized_vol * np.sqrt(252))
        max_dollars  = self.capital * self.config.max_position_pct
        target_dol   = max_dollars * vol_scale * signal_strength
        target_dol   = min(target_dol, max_dollars)   # cap at position limit

        return target_dol / price

    # ── Portfolio summary ─────────────────────────────────────────────────────

    def portfolio_value(self, current_price: float, symbol: str = None) -> float:
        """Approximate portfolio value (simplified: single-price mark)."""
        pos_value = sum(
            abs(p.market_value(current_price))
            for s, p in self.positions.items()
            if s == symbol or symbol is None
        )
        return self.capital + pos_value

    def summary(self) -> dict:
        drawdown = (self.peak_capital - self.capital) / self.peak_capital
        return {
            "capital":          round(self.capital, 2),
            "initial_capital":  round(self.initial_capital, 2),
            "total_pnl":        round(self.capital - self.initial_capital, 2),
            "total_pnl_pct":    round((self.capital - self.initial_capital) / self.initial_capital, 4),
            "daily_pnl":        round(self.daily_pnl, 2),
            "peak_capital":     round(self.peak_capital, 2),
            "drawdown":         round(drawdown, 4),
            "trade_count":      self.trade_count,
            "n_positions":      len([p for p in self.positions.values() if p.quantity != 0]),
            "rejections":       len(self.rejection_log),
            "circuit_breaker":  self._circuit_breaker,
        }

    def print_summary(self):
        s = self.summary()
        print("\n  ┌─────────────────────────────────────┐")
        print(  "  │         RISK ENGINE SUMMARY          │")
        print(  "  ├─────────────────────────────────────┤")
        print(f"  │  Capital       : ${s['capital']:>12,.2f}       │")
        print(f"  │  Total P&L     : ${s['total_pnl']:>+12,.2f}       │")
        print(f"  │  Total P&L %   : {s['total_pnl_pct']:>+12.2%}       │")
        print(f"  │  Drawdown      : {s['drawdown']:>12.2%}       │")
        print(f"  │  Trades        : {s['trade_count']:>12,}       │")
        print(f"  │  Rejections    : {s['rejections']:>12,}       │")
        print(f"  │  Circuit Brkr  : {'ON' if s['circuit_breaker'] else 'OFF':>12}       │")
        print(  "  └─────────────────────────────────────┘")

    # ── Internal ──────────────────────────────────────────────────────────────

    def _reject(self, code: str, symbol: str, qty: float,
                price: float, reason: str):
        self.rejection_log.append({
            "code": code, "symbol": symbol,
            "qty": qty, "price": price,
            "reason": reason, "timestamp": time.time()
        })
        return False, reason, 0.0


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    re = RiskEngine(capital=100_000)

    tests = [
        ("AAPL", "BUY",  100, 150.0, "Normal buy"),
        ("AAPL", "BUY", 9000, 150.0, "Oversized — should be capped"),
        ("MSFT", "BUY",  100, 380.0, "Second symbol"),
    ]

    for sym, side, qty, price, desc in tests:
        approved, reason, adj_qty = re.check_order(sym, side, qty, price)
        status = "✓" if approved else "✗"
        print(f"  {status} {desc:35s} qty={adj_qty:.1f}  reason={reason}")
        if approved:
            fee = adj_qty * price * 0.001
            re.record_fill(sym, side, adj_qty, price, fee)

    re.print_summary()

"""
Order Book Engine
=================
A limit order book with price-time priority matching.

Implements:
- Limit orders, market orders, cancel orders, modify orders
- Price-time priority (FIFO within same price level)
- Partial fills
- Trade execution logs
- Best bid/ask lookup in O(1)
- Order insertion in O(log n)

Academic grounding:
    Market microstructure theory — Glosten & Milgrom (1985),
    "Bid, Ask and Transaction Prices in a Specialist Market
    with Heterogeneously Informed Traders."
"""

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from collections import deque
from sortedcontainers import SortedDict
from typing import Optional
import threading


# ── Enums ────────────────────────────────────────────────────────────────────

class Side(Enum):
    BUY  = "BUY"
    SELL = "SELL"

class OrderType(Enum):
    LIMIT  = "LIMIT"
    MARKET = "MARKET"

class OrderStatus(Enum):
    OPEN           = "OPEN"
    FILLED         = "FILLED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    CANCELLED      = "CANCELLED"
    REJECTED       = "REJECTED"


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class Order:
    side:       Side
    order_type: OrderType
    quantity:   float
    price:      Optional[float]          # None for market orders
    symbol:     str
    order_id:   str   = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp:  float = field(default_factory=time.time)
    status:     OrderStatus = OrderStatus.OPEN
    filled_qty: float = 0.0
    avg_fill_price: float = 0.0

    @property
    def remaining_qty(self) -> float:
        return self.quantity - self.filled_qty

    def __repr__(self):
        return (f"Order({self.order_id} | {self.side.value} {self.remaining_qty:.2f} "
                f"@ {self.price} | {self.status.value})")


@dataclass
class Trade:
    """Represents a single matched trade between a maker and taker."""
    trade_id:     str
    symbol:       str
    price:        float
    quantity:     float
    buyer_id:     str
    seller_id:    str
    timestamp:    float = field(default_factory=time.time)
    taker_side:   Side = Side.BUY

    def __repr__(self):
        return (f"Trade({self.trade_id[:6]} | {self.symbol} "
                f"{self.quantity:.2f} @ {self.price:.4f})")


# ── Price Level ───────────────────────────────────────────────────────────────

class PriceLevel:
    """
    All orders sitting at a single price point.
    FIFO queue: first in, first matched.
    """
    def __init__(self, price: float):
        self.price   = price
        self.orders: deque[Order] = deque()
        self.volume  = 0.0          # total resting volume at this level

    def add(self, order: Order):
        self.orders.append(order)
        self.volume += order.remaining_qty

    def remove(self, order_id: str) -> Optional[Order]:
        for i, o in enumerate(self.orders):
            if o.order_id == order_id:
                self.volume -= o.remaining_qty
                del self.orders[i]
                return o
        return None

    def is_empty(self) -> bool:
        return len(self.orders) == 0

    def __repr__(self):
        return f"PriceLevel({self.price:.4f} | vol={self.volume:.2f} | orders={len(self.orders)})"


# ── Order Book ────────────────────────────────────────────────────────────────

class OrderBook:
    """
    Central limit order book for a single symbol.

    Data structures:
        bids  — SortedDict (descending): price → PriceLevel
        asks  — SortedDict (ascending):  price → PriceLevel
        orders — flat dict for O(1) lookup by order_id

    Complexity:
        Best bid/ask:  O(1)
        Add order:     O(log n)
        Cancel order:  O(log n)
        Match:         O(k) where k = number of levels consumed
    """

    def __init__(self, symbol: str, fee_rate: float = 0.001):
        self.symbol    = symbol
        self.fee_rate  = fee_rate           # 0.1% per side (realistic)

        # bids: highest price first  → negate keys for SortedDict
        self._bids: SortedDict = SortedDict()   # -price → PriceLevel
        # asks: lowest price first
        self._asks: SortedDict = SortedDict()   #  price → PriceLevel

        self._orders: dict[str, Order] = {}     # order_id → Order
        self._trades: list[Trade]      = []
        self._lock   = threading.Lock()

        # Metrics
        self.total_volume   = 0.0
        self.total_trades   = 0
        self._sequence_num  = 0

    # ── Public interface ──────────────────────────────────────────────────────

    def submit(self, order: Order) -> tuple[Order, list[Trade]]:
        """
        Submit an order. Returns (updated_order, trades_generated).
        Thread-safe.
        """
        with self._lock:
            self._sequence_num += 1

            # Validate
            if order.order_type == OrderType.LIMIT and (order.price is None or order.price <= 0):
                order.status = OrderStatus.REJECTED
                return order, []

            if order.quantity <= 0:
                order.status = OrderStatus.REJECTED
                return order, []

            trades = self._match(order)

            # If limit order has remaining quantity, rest it in the book
            if order.order_type == OrderType.LIMIT and order.remaining_qty > 0:
                order.status = OrderStatus.OPEN
                self._rest(order)
            elif order.remaining_qty == 0:
                order.status = OrderStatus.FILLED

            self._orders[order.order_id] = order
            return order, trades

    def cancel(self, order_id: str) -> Optional[Order]:
        """Cancel a resting order. Returns the cancelled order or None."""
        with self._lock:
            order = self._orders.get(order_id)
            if order is None or order.status != OrderStatus.OPEN:
                return None

            book = self._bids if order.side == Side.BUY else self._asks
            key  = -order.price if order.side == Side.BUY else order.price

            if key in book:
                book[key].remove(order_id)
                if book[key].is_empty():
                    del book[key]

            order.status = OrderStatus.CANCELLED
            return order

    def modify(self, order_id: str, new_price: float = None,
               new_qty: float = None) -> Optional[Order]:
        """
        Modify price or qty of a resting order.
        Implementation: cancel + resubmit (loses time priority).
        """
        old = self.cancel(order_id)
        if old is None:
            return None

        new_order = Order(
            side       = old.side,
            order_type = old.order_type,
            quantity   = new_qty   or old.quantity,
            price      = new_price or old.price,
            symbol     = old.symbol,
        )
        result, _ = self.submit(new_order)
        return result

    # ── Market snapshot ───────────────────────────────────────────────────────

    @property
    def best_bid(self) -> Optional[float]:
        if not self._bids:
            return None
        return -next(iter(self._bids))      # O(1)

    @property
    def best_ask(self) -> Optional[float]:
        if not self._asks:
            return None
        return next(iter(self._asks))       # O(1)

    @property
    def spread(self) -> Optional[float]:
        if self.best_bid is None or self.best_ask is None:
            return None
        return self.best_ask - self.best_bid

    @property
    def mid_price(self) -> Optional[float]:
        if self.best_bid is None or self.best_ask is None:
            return None
        return (self.best_bid + self.best_ask) / 2

    def depth(self, levels: int = 5) -> dict:
        """Return top N price levels on each side."""
        bids = []
        for neg_price, pl in list(self._bids.items())[:levels]:
            bids.append({"price": -neg_price, "volume": pl.volume,
                         "orders": len(pl.orders)})
        asks = []
        for price, pl in list(self._asks.items())[:levels]:
            asks.append({"price": price, "volume": pl.volume,
                         "orders": len(pl.orders)})
        return {
            "symbol":    self.symbol,
            "bids":      bids,
            "asks":      asks,
            "best_bid":  self.best_bid,
            "best_ask":  self.best_ask,
            "spread":    self.spread,
            "mid_price": self.mid_price,
        }

    @property
    def trade_log(self) -> list[Trade]:
        return list(self._trades)

    # ── Internal matching ─────────────────────────────────────────────────────

    def _match(self, aggressor: Order) -> list[Trade]:
        """
        Match incoming order against resting orders.
        Implements price-time priority.
        """
        trades = []

        if aggressor.side == Side.BUY:
            opposite_book = self._asks
            price_ok      = lambda ask_price: (
                aggressor.order_type == OrderType.MARKET
                or aggressor.price >= ask_price
            )
            key_fn        = lambda p: p          # asks sorted ascending
        else:
            opposite_book = self._bids
            price_ok      = lambda neg_bid_price: (
                aggressor.order_type == OrderType.MARKET
                or aggressor.price <= -neg_bid_price
            )
            key_fn        = lambda p: -p         # bids stored as negatives

        while aggressor.remaining_qty > 0 and opposite_book:
            best_key    = next(iter(opposite_book))
            best_level  = opposite_book[best_key]
            best_price  = key_fn(best_key)

            if not price_ok(best_key if aggressor.side == Side.SELL else best_price):
                break

            while best_level.orders and aggressor.remaining_qty > 0:
                resting = best_level.orders[0]
                fill_qty = min(aggressor.remaining_qty, resting.remaining_qty)
                fill_price = best_price     # maker's price wins

                # Apply fee
                fee = fill_qty * fill_price * self.fee_rate

                # Update aggressor
                aggressor.filled_qty    += fill_qty
                aggressor.avg_fill_price = (
                    (aggressor.avg_fill_price * (aggressor.filled_qty - fill_qty)
                     + fill_price * fill_qty) / aggressor.filled_qty
                )

                # Update resting order
                resting.filled_qty    += fill_qty
                best_level.volume     -= fill_qty
                resting.avg_fill_price = fill_price

                if resting.remaining_qty == 0:
                    resting.status = OrderStatus.FILLED
                    best_level.orders.popleft()
                else:
                    resting.status = OrderStatus.PARTIALLY_FILLED

                # Record trade
                trade = Trade(
                    trade_id  = str(uuid.uuid4())[:8],
                    symbol    = self.symbol,
                    price     = fill_price,
                    quantity  = fill_qty,
                    buyer_id  = aggressor.order_id if aggressor.side == Side.BUY else resting.order_id,
                    seller_id = resting.order_id   if aggressor.side == Side.BUY else aggressor.order_id,
                    taker_side= aggressor.side,
                )
                trades.append(trade)
                self._trades.append(trade)
                self.total_volume += fill_qty
                self.total_trades += 1

            # Clean up empty price levels
            if best_level.is_empty():
                del opposite_book[best_key]

        if aggressor.filled_qty > 0 and aggressor.remaining_qty > 0:
            aggressor.status = OrderStatus.PARTIALLY_FILLED

        return trades

    def _rest(self, order: Order):
        """Add a limit order to the book at its price level."""
        if order.side == Side.BUY:
            key = -order.price
            book = self._bids
        else:
            key = order.price
            book = self._asks

        if key not in book:
            book[key] = PriceLevel(order.price)
        book[key].add(order)

    def __repr__(self):
        return (f"OrderBook({self.symbol} | "
                f"bid={self.best_bid} ask={self.best_ask} "
                f"spread={self.spread:.4f if self.spread else 'N/A'} | "
                f"trades={self.total_trades})")

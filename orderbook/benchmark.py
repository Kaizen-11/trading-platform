"""
Order Book Benchmark
====================
Measures raw engine performance.
Target: 500k+ orders/second, p99 latency < 1ms

This is the number that goes in the README.
"""

import time
import random
import statistics
from orderbook.engine import OrderBook, Order, Side, OrderType


def run_benchmark(n_orders: int = 1_000_000) -> dict:
    book = OrderBook("BENCH", fee_rate=0.001)
    latencies = []

    # Seed book with resting orders so matching actually happens
    base_price = 100.0
    for i in range(500):
        # resting bids
        book.submit(Order(
            side=Side.BUY, order_type=OrderType.LIMIT,
            quantity=random.uniform(1, 10),
            price=round(base_price - random.uniform(0.01, 2.0), 2),
            symbol="BENCH"
        ))
        # resting asks
        book.submit(Order(
            side=Side.SELL, order_type=OrderType.LIMIT,
            quantity=random.uniform(1, 10),
            price=round(base_price + random.uniform(0.01, 2.0), 2),
            symbol="BENCH"
        ))

    print(f"\n🔥 Running benchmark: {n_orders:,} orders...")
    print(f"   Seeded book with 1,000 resting orders")

    start_wall = time.perf_counter()

    for i in range(n_orders):
        side  = random.choice([Side.BUY, Side.SELL])
        otype = random.choices(
            [OrderType.LIMIT, OrderType.MARKET],
            weights=[0.85, 0.15]
        )[0]
        price = round(base_price + random.uniform(-1.5, 1.5), 2) if otype == OrderType.LIMIT else None
        qty   = random.uniform(0.1, 5.0)

        t0 = time.perf_counter_ns()
        book.submit(Order(side=side, order_type=otype, quantity=qty,
                          price=price, symbol="BENCH"))
        t1 = time.perf_counter_ns()
        latencies.append((t1 - t0) / 1_000)   # convert to microseconds

    end_wall = time.perf_counter()
    elapsed  = end_wall - start_wall

    results = {
        "n_orders":        n_orders,
        "elapsed_sec":     round(elapsed, 3),
        "orders_per_sec":  round(n_orders / elapsed),
        "total_trades":    book.total_trades,
        "total_volume":    round(book.total_volume, 2),
        "latency_mean_us": round(statistics.mean(latencies), 2),
        "latency_p50_us":  round(statistics.median(latencies), 2),
        "latency_p99_us":  round(sorted(latencies)[int(0.99 * len(latencies))], 2),
        "latency_p999_us": round(sorted(latencies)[int(0.999 * len(latencies))], 2),
        "latency_max_us":  round(max(latencies), 2),
    }
    return results


def print_results(r: dict):
    print("\n" + "=" * 55)
    print("  ORDER BOOK BENCHMARK RESULTS")
    print("=" * 55)
    print(f"  Orders processed   : {r['n_orders']:>15,}")
    print(f"  Elapsed time       : {r['elapsed_sec']:>14.3f}s")
    print(f"  Throughput         : {r['orders_per_sec']:>12,} orders/sec")
    print(f"  Trades generated   : {r['total_trades']:>15,}")
    print(f"  Total volume       : {r['total_volume']:>15,.2f}")
    print("-" * 55)
    print(f"  Latency mean       : {r['latency_mean_us']:>13.2f} µs")
    print(f"  Latency p50        : {r['latency_p50_us']:>13.2f} µs")
    print(f"  Latency p99        : {r['latency_p99_us']:>13.2f} µs")
    print(f"  Latency p99.9      : {r['latency_p999_us']:>13.2f} µs")
    print(f"  Latency max        : {r['latency_max_us']:>13.2f} µs")
    print("=" * 55)


if __name__ == "__main__":
    results = run_benchmark(1_000_000)
    print_results(results)

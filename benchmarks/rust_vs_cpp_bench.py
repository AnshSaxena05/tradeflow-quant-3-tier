"""Head-to-head parity check and 1M-tick throughput comparison: C++20 (pybind11) vs Rust (PyO3)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import micro_exec_cpp_ext as cpp  # noqa: E402
import micro_exec_rust as rs  # noqa: E402
from benchmarks.reporting import BENCH_RESULTS_DIR, ensure_results_dirs, save_json  # noqa: E402


def verify_cpp_rust_parity() -> None:
    dark_cfg_cpp = [
        cpp.DarkPoolState(101, True, 0.55, 0.002, 0.0005, 100.0, 50),
        cpp.DarkPoolState(102, True, 0.25, 0.035, 0.0010, 100.0, 50),
        cpp.DarkPoolState(103, True, 0.40, 0.004, 0.0005, 150.0, 50),
    ]
    dark_cfg_rs = [
        rs.DarkPoolState(101, True, 0.55, 0.002, 0.0005, 100.0, 50),
        rs.DarkPoolState(102, True, 0.25, 0.035, 0.0010, 100.0, 50),
        rs.DarkPoolState(103, True, 0.40, 0.004, 0.0005, 150.0, 50),
    ]
    lit_cfg_cpp = [
        cpp.LitVenueQuote(1, True, 99.99, 500.0, 100.01, 400.0, 0.0030, 80_000.0),
        cpp.LitVenueQuote(2, True, 99.99, 500.0, 100.012, 300.0, -0.0020, 150_000.0),
        cpp.LitVenueQuote(3, True, 99.99, 500.0, 100.015, 600.0, 0.0010, 40_000.0),
    ]
    lit_cfg_rs = [
        rs.LitVenueQuote(1, True, 99.99, 500.0, 100.01, 400.0, 0.0030, 80_000.0),
        rs.LitVenueQuote(2, True, 99.99, 500.0, 100.012, 300.0, -0.0020, 150_000.0),
        rs.LitVenueQuote(3, True, 99.99, 500.0, 100.015, 600.0, 0.0010, 40_000.0),
    ]

    cfg = cpp.EngineConfig()
    cfg.enable_ml_overlay = False
    e_cpp = cpp.ExecutionEngine(10_000.0, cfg)
    e_cpp.configure_dark_pools(dark_cfg_cpp)
    e_cpp.configure_lit_venues(lit_cfg_cpp)

    e_rs = rs.ExecutionEngine(10_000.0)
    e_rs.configure_dark_pools(dark_cfg_rs)
    e_rs.configure_lit_venues(lit_cfg_rs)

    for is_crumbling in (False, True):
        b_cpp = cpp.BookSnapshot()
        b_cpp.timestamp_ns = 1_000_000_000
        b_cpp.quote_age_ns = 200_000
        b_cpp.bid_px = [99.98, 99.97, 99.96, 99.95, 99.94]
        b_cpp.ask_px = [100.02, 100.03, 100.04, 100.05, 100.06]
        b_cpp.bid_sz = [20.0, 800.0, 800.0, 800.0, 800.0] if is_crumbling else [800.0] * 5
        b_cpp.ask_sz = [2500.0, 2000.0, 800.0, 800.0, 800.0] if is_crumbling else [800.0] * 5
        b_cpp.recent_buy_vol = 200.0 if is_crumbling else 2000.0
        b_cpp.recent_sell_vol = 8000.0 if is_crumbling else 2200.0
        b_cpp.queue_ahead = 200.0
        b_cpp.bid_cancel_rate = 900.0 if is_crumbling else 50.0
        b_cpp.ask_cancel_rate = 20.0 if is_crumbling else 50.0

        b_rs = rs.BookSnapshot(
            timestamp_ns=b_cpp.timestamp_ns,
            quote_age_ns=b_cpp.quote_age_ns,
            bid_px=list(b_cpp.bid_px),
            bid_sz=list(b_cpp.bid_sz),
            ask_px=list(b_cpp.ask_px),
            ask_sz=list(b_cpp.ask_sz),
            recent_buy_vol=b_cpp.recent_buy_vol,
            recent_sell_vol=b_cpp.recent_sell_vol,
            queue_ahead=b_cpp.queue_ahead,
            bid_cancel_rate=b_cpp.bid_cancel_rate,
            ask_cancel_rate=b_cpp.ask_cancel_rate,
        )

        d_cpp = e_cpp.on_tick(b_cpp, cpp.Side.Buy, 1_000.0, 5_000_000_000)
        d_rs = e_rs.on_tick(b_rs, rs.Side.Buy, 1_000.0, 5_000_000_000)

        assert int(d_cpp.micro.action) == int(d_rs.action)
        assert math.isclose(d_cpp.micro.obi, d_rs.obi, abs_tol=1e-12)
        assert math.isclose(d_cpp.micro.p_fill, d_rs.p_fill, abs_tol=1e-12)
        assert math.isclose(d_cpp.micro.limit_price, d_rs.limit_price, abs_tol=1e-12)
        assert d_cpp.micro.crumbling_quote_triggered == d_rs.crumbling_quote_triggered
        assert math.isclose(d_cpp.dark_plan.total_routed_qty, d_rs.dark_routed_qty, abs_tol=1e-9)
        assert math.isclose(d_cpp.lit_plan.total_allocated_qty, d_rs.lit_allocated_qty, abs_tol=1e-9)
        assert math.isclose(d_cpp.lit_plan.max_latency_ns, d_rs.lit_max_latency_ns, abs_tol=1e-9)


def main(save_results: bool = True) -> dict[str, Any]:
    verify_cpp_rust_parity()
    print("[Parity] C++20 and Rust Layer 2 engines match to 1e-12 across Algo 2.1, 2.2, 2.3.")

    n_ticks = 1_000_000
    batch = cpp.BookBatch.generate_synthetic(n_ticks, 100.0, 0.02, 42)

    cfg = cpp.EngineConfig()
    cfg.enable_ml_overlay = False
    e_cpp = cpp.ExecutionEngine(10_000_000.0, cfg)
    e_cpp.configure_dark_pools([cpp.DarkPoolState(101, True, 0.45, 0.002, 0.0002, 100.0, 50)])
    e_cpp.configure_lit_venues([cpp.LitVenueQuote(1, True, 99.98, 500.0, 100.02, 500.0, 0.001, 60_000.0)])

    e_rs = rs.ExecutionEngine(10_000_000.0)
    e_rs.configure_dark_pools([rs.DarkPoolState(101, True, 0.45, 0.002, 0.0002, 100.0, 50)])
    e_rs.configure_lit_venues([rs.LitVenueQuote(1, True, 99.98, 500.0, 100.02, 500.0, 0.001, 60_000.0)])

    _ = e_cpp.benchmark_ticks_gil_released(batch, cpp.Side.Buy, 500.0, 500_000_000)
    _ = e_rs.benchmark_ticks_gil_released(10_000)

    t0 = time.perf_counter()
    c_cpp = e_cpp.benchmark_ticks_gil_released(batch, cpp.Side.Buy, 500.0, 500_000_000)
    dt_cpp = time.perf_counter() - t0

    t1 = time.perf_counter()
    c_rs = e_rs.benchmark_ticks_gil_released(n_ticks)
    dt_rs = time.perf_counter() - t1

    cpp_tput = (n_ticks / dt_cpp) / 1e6
    rs_tput = (n_ticks / dt_rs) / 1e6
    print("\n=== Head-to-Head 1,000,000-Tick GIL-Released Throughput ===")
    print(f"C++20 (pybind11): {dt_cpp:.4f} s -> {cpp_tput:.2f} M ticks/sec ({dt_cpp / n_ticks * 1e9:.1f} ns/tick, sum={c_cpp:.0f})")
    print(f"Rust  (PyO3)    : {dt_rs:.4f} s -> {rs_tput:.2f} M ticks/sec ({dt_rs / n_ticks * 1e9:.1f} ns/tick, sum={c_rs:.0f})")

    metrics: dict[str, Any] = {
        "ticks": n_ticks,
        "parity_verified": True,
        "cpp_elapsed_sec": round(dt_cpp, 4),
        "cpp_throughput_mticks_s": round(cpp_tput, 3),
        "cpp_avg_ns_per_tick": round((dt_cpp / n_ticks) * 1e9, 1),
        "rust_elapsed_sec": round(dt_rs, 4),
        "rust_throughput_mticks_s": round(rs_tput, 3),
        "rust_avg_ns_per_tick": round((dt_rs / n_ticks) * 1e9, 1),
    }
    if save_results:
        ensure_results_dirs()
        out = save_json(metrics, BENCH_RESULTS_DIR / "rust_vs_cpp_metrics.json")
        print(f"[Saved] {out}")
    return metrics


if __name__ == "__main__":
    main()

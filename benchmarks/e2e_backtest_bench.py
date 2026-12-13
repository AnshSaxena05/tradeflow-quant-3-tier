"""End-to-end throughput (1M+ ticks) & latency suite across Layer 1 <-> pybind11 <-> C++20 Layer 2/3."""

from __future__ import annotations

from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import micro_exec_cpp_ext as cpp  # noqa: E402
from benchmarks.reporting import BENCH_RESULTS_DIR, ensure_results_dirs, save_json  # noqa: E402
from layer3_ml_overlay import AdverseSelectionTrainer  # noqa: E402


def main(save_results: bool = True) -> dict[str, Any]:
    n_ticks = 1_000_000
    print(f"Generating {n_ticks:,} synthetic LOB ticks inside C++...")
    t_gen0 = time.perf_counter()
    batch = cpp.BookBatch.generate_synthetic(n_ticks, start_mid=100.0, half_spread=0.02, seed=42)
    t_gen1 = time.perf_counter()
    print(f"Generated {len(batch):,} ticks in {t_gen1 - t_gen0:.3f} s")

    trainer = AdverseSelectionTrainer()
    adverse_model = trainer.train(seed=42)

    cfg = cpp.EngineConfig()
    cfg.enable_ml_overlay = True
    engine = cpp.ExecutionEngine(5_000_000.0, cfg)
    engine.configure_dark_pools([
        cpp.DarkPoolState(101, True, 0.45, 0.002, 0.0002, 100.0, 50),
        cpp.DarkPoolState(102, True, 0.35, 0.005, 0.0003, 100.0, 50),
        cpp.DarkPoolState(103, True, 0.28, 0.015, 0.0002, 150.0, 50),
    ])
    engine.configure_lit_venues([
        cpp.LitVenueQuote(1, True, 99.98, 600.0, 100.02, 600.0, 0.0025, 45_000.0),
        cpp.LitVenueQuote(2, True, 99.98, 400.0, 100.02, 400.0, -0.0010, 95_000.0),
        cpp.LitVenueQuote(3, True, 99.98, 800.0, 100.02, 800.0, 0.0015, 65_000.0),
        cpp.LitVenueQuote(4, True, 99.98, 500.0, 100.02, 500.0, 0.0005, 120_000.0),
    ])
    adverse_model.load_into_cpp_engine(engine)

    # Warmup
    _ = engine.benchmark_ticks_gil_released(batch, cpp.Side.Buy, 500.0, 500_000_000)

    # 1. GIL-released 1M tick full Layer 2 + LightGBM C++ inference throughput
    t0 = time.perf_counter()
    checksum = engine.benchmark_ticks_gil_released(batch, cpp.Side.Buy, 500.0, 500_000_000)
    t1 = time.perf_counter()
    elapsed = t1 - t0
    tput_mticks = (n_ticks / elapsed) / 1e6
    avg_ns = (elapsed / n_ticks) * 1e9
    print("\n=== Python -> pybind11 (GIL released) -> C++20 Layer 2 + LightGBM Inference ===")
    print(f"Ticks processed : {n_ticks:,}")
    print(f"Elapsed wall    : {elapsed:.4f} s")
    print(f"Throughput      : {tput_mticks:.2f} M ticks/sec")
    print(f"Avg tick cost   : {avg_ns:.1f} ns/tick (checksum={checksum:.1f})")

    # 2. Sample per-call pybind11 overhead (Python -> C++ single-tick boundary)
    sample_n = 20_000
    lat_ns = np.empty(sample_n, dtype=np.float64)
    b0 = batch[0]
    for i in range(sample_n):
        s0 = time.perf_counter_ns()
        _ = engine.on_tick(b0, cpp.Side.Buy, 500.0, 500_000_000)
        s1 = time.perf_counter_ns()
        lat_ns[i] = float(s1 - s0)

    p50 = float(np.percentile(lat_ns, 50))
    p95 = float(np.percentile(lat_ns, 95))
    p99 = float(np.percentile(lat_ns, 99))
    p999 = float(np.percentile(lat_ns, 99.9))
    print("\n=== Single-Tick Python <-> C++20 Boundary Call Latency ===")
    print(f"p50={p50:.0f} ns, p95={p95:.0f} ns, p99={p99:.0f} ns, p99.9={p999:.0f} ns")

    metrics: dict[str, Any] = {
        "gil_released_1m": {
            "ticks_processed": n_ticks,
            "generation_sec": round(t_gen1 - t_gen0, 4),
            "elapsed_sec": round(elapsed, 4),
            "throughput_mticks_s": round(tput_mticks, 3),
            "avg_tick_ns": round(avg_ns, 1),
            "val_auc": round(adverse_model.val_auc, 4),
        },
        "single_tick_boundary": {
            "samples": sample_n,
            "p50_ns": round(p50, 1),
            "p95_ns": round(p95, 1),
            "p99_ns": round(p99, 1),
            "p999_ns": round(p999, 1),
        },
    }
    if save_results:
        ensure_results_dirs()
        out = save_json(metrics, BENCH_RESULTS_DIR / "e2e_throughput_metrics.json")
        print(f"[Saved] {out}")
    return metrics


if __name__ == "__main__":
    main()

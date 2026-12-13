"""End-to-end integration tests across pybind11 bridge, GIL release, and full 3-layer loop."""

from __future__ import annotations

import math

from pathlib import Path

import micro_exec_cpp_ext as cpp
from benchmarks.reporting import PLOTS_RESULTS_DIR, TCA_RESULTS_DIR
from benchmarks.rust_vs_cpp_bench import verify_cpp_rust_parity
from simulation.run_e2e import main as run_e2e_main


def test_pybind_sor_and_latency_alignment() -> None:
    sor = cpp.LitSmartOrderRouter()
    venues = [
        cpp.LitVenueQuote(1, True, 99.99, 300.0, 100.01, 300.0, 0.003, 50_000.0),
        cpp.LitVenueQuote(2, True, 99.99, 400.0, 100.012, 400.0, -0.002, 120_000.0),
    ]
    plan = sor.allocate(500.0, cpp.Side.Buy, venues)
    items = plan.items()
    assert len(items) == 2
    assert items[0].venue_id == 2  # net 100.010 < 100.013
    assert math.isclose(plan.max_latency_ns, 120_000.0)
    for it in items:
        assert math.isclose(it.ewma_latency_ns + it.release_delay_ns, plan.max_latency_ns, abs_tol=1e-6)


def test_gil_released_batch_simulation() -> None:
    batch = cpp.BookBatch.generate_synthetic(5_000, start_mid=100.0, half_spread=0.02, seed=9)
    engine = cpp.ExecutionEngine(10_000.0)
    engine.configure_dark_pools([cpp.DarkPoolState(101, True, 0.45, 0.002, 0.0002, 100.0, 10)])
    engine.configure_lit_venues([cpp.LitVenueQuote(1, True, 99.98, 500.0, 100.02, 500.0, 0.001, 60_000.0)])

    res, fills = engine.execute_slice_from_batch(
        batch, 0, 5_000, cpp.Side.Buy, 4_000.0, 5_000_000_000, 42, True, True
    )
    assert res.ticks_processed > 0
    assert math.isclose(res.slice_filled_qty, 4_000.0, rel_tol=1e-6)
    assert len(fills) > 0
    assert math.isclose(engine.telemetry().remaining_qty, 6_000.0, rel_tol=1e-6)


def test_full_three_layer_e2e_pipeline() -> None:
    reports = run_e2e_main(save_plot=True)
    assert len(reports) == 4
    for r in reports:
        assert r.fill_rate > 0.99, f"Strategy {r.strategy_name} under-filled: {r.fill_rate}"
        assert r.num_child_fills > 0
    # Dynamic AC + ML + C++ SOR should outperform naive TWAP on Implementation Shortfall
    twap_is = reports[0].slippage_vs_arrival_bps
    ml_is = reports[3].slippage_vs_arrival_bps
    assert ml_is <= twap_is + 0.5  # Sanity bound across stochastic paths
    assert (PLOTS_RESULTS_DIR / "tca_frontier.png").exists()
    assert (TCA_RESULTS_DIR / "e2e_synthetic_tca.csv").exists()
    assert (TCA_RESULTS_DIR / "e2e_synthetic_tca.json").exists()


def test_rust_vs_cpp20_layer2_parity() -> None:
    verify_cpp_rust_parity()

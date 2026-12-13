"""Unit tests for Layer 1: Square-Root Impact, Almgren-Chriss Scheduler, and TCA Evaluator."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from layer1_scheduler import (
    AlmgrenChrissScheduler,
    ChildFill,
    ImpactCalibrator,
    Side,
    TCAEvaluator,
    twap_schedule,
    vwap_schedule,
)
from layer1_scheduler.impact_model import generate_synthetic_metaorder_history


def test_impact_calibrator_analytical_and_empirical() -> None:
    cal = ImpactCalibrator()
    params = cal.calibrate_from_observables(
        sigma_daily=0.02,
        adv=5_000_000.0,
        half_spread=0.02,
        arrival_price=100.0,
        horizon_sec=1_800.0,
    )
    assert params.gamma > 0.0
    assert params.eta > 0.0
    assert params.square_root_cost_bps(50_000.0) > params.square_root_cost_bps(5_000.0)

    qtys, horizons, is_usd, perm_usd = generate_synthetic_metaorder_history(params, n_orders=120, seed=11)
    fitted = cal.calibrate_from_executions(
        qtys, horizons, is_usd, perm_usd,
        sigma_daily=0.02, adv=5_000_000.0, half_spread=0.02, arrival_price=100.0,
    )
    assert math.isclose(fitted.gamma, params.gamma, rel_tol=0.15)
    assert math.isclose(fitted.eta, params.eta, rel_tol=0.20)


def test_almgren_chriss_monotonic_frontier_and_dynamic_replan() -> None:
    cal = ImpactCalibrator()
    params = cal.calibrate_from_observables(0.02, 5_000_000.0, 0.02, 100.0, horizon_sec=1_800.0)
    sched = AlmgrenChrissScheduler(params)

    twap = twap_schedule(40_000.0, 1_800.0, 20, params)
    ac_zero = sched.compute_static_schedule(40_000.0, 1_800.0, 20, risk_aversion_lambda=0.0)
    assert math.isclose(sum(s.target_qty for s in ac_zero.slices), 40_000.0, rel_tol=1e-6)
    assert math.isclose(ac_zero.slices[0].target_qty, twap.slices[0].target_qty, rel_tol=1e-6)

    ac_urgent = sched.compute_static_schedule(40_000.0, 1_800.0, 20, risk_aversion_lambda=5e-4)
    assert math.isclose(sum(s.target_qty for s in ac_urgent.slices), 40_000.0, rel_tol=1e-6)
    assert ac_urgent.slices[0].target_qty > ac_urgent.slices[-1].target_qty
    assert ac_urgent.expected_shortfall_bps > ac_zero.expected_shortfall_bps
    assert ac_urgent.std_shortfall_usd < ac_zero.std_shortfall_usd

    vwap = vwap_schedule(40_000.0, 1_800.0, np.array([3.0, 1.0, 1.0, 3.0]), params)
    assert math.isclose(vwap.slices[0].target_qty, 15_000.0, rel_tol=1e-6)
    assert math.isclose(vwap.slices[1].target_qty, 5_000.0, rel_tol=1e-6)

    # Dynamic re-plan after under-fill feedback from Layer 2
    nxt = sched.next_slice(
        step_idx=1,
        remaining_qty=38_000.0,
        remaining_horizon_sec=1_710.0,
        remaining_slices=19,
        risk_aversion_lambda=2e-4,
    )
    assert nxt.target_qty > 0.0 and nxt.remaining_before == 38_000.0


def test_tca_evaluator_and_plot(tmp_path: Path) -> None:
    fills = [
        ChildFill(1_000, 300.0, 100.00, 1, False, True, 100.01, 100.02),
        ChildFill(2_000, 400.0, 100.02, 101, True, False, 100.02, 100.01),
        ChildFill(3_000, 300.0, 100.04, 2, False, False, 100.02, 100.03),
    ]
    buy_rep = TCAEvaluator.evaluate(
        fills, Side.BUY, 1_000.0, arrival_price=100.00,
        benchmark_twap_mids=[100.01, 100.03], strategy_name="TestBuy", realized_risk_bps=4.0,
    )
    assert math.isclose(buy_rep.fill_rate, 1.0, rel_tol=1e-9)
    assert math.isclose(buy_rep.passive_fill_pct, 30.0, rel_tol=1e-9)
    assert math.isclose(buy_rep.dark_fill_pct, 40.0, rel_tol=1e-9)
    assert math.isclose(buy_rep.lit_fill_pct, 30.0, rel_tol=1e-9)
    assert buy_rep.slippage_vs_arrival_bps > 0.0
    assert math.isclose(buy_rep.slippage_vs_twap_bps, 0.0, abs_tol=1e-6)

    sell_rep = TCAEvaluator.evaluate(
        fills, Side.SELL, 1_000.0, arrival_price=100.00,
        benchmark_twap_mids=[100.01, 100.03], strategy_name="TestSell", realized_risk_bps=4.0,
    )
    assert sell_rep.slippage_vs_arrival_bps < 0.0  # Selling above arrival = negative cost (price improvement)

    png = TCAEvaluator.plot_cost_vs_risk_frontier(
        [(0.0, 3.0, 8.0), (1e-4, 4.5, 4.0)],
        [buy_rep],
        tmp_path / "frontier.png",
    )
    assert png.exists() and png.stat().st_size > 1_000

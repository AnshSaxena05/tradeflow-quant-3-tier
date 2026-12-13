"""End-to-end 3-layer closed-loop execution demo & TCA evaluation."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import micro_exec_cpp_ext as cpp  # noqa: E402
from benchmarks.reporting import PLOTS_RESULTS_DIR, save_tca_outputs, tca_reports_to_rows  # noqa: E402
from layer1_scheduler import (  # noqa: E402
    AlmgrenChrissScheduler,
    ChildFill,
    ImpactCalibrator,
    Side,
    TCAEvaluator,
    TCAReport,
    twap_schedule,
    vwap_schedule,
)
from layer3_ml_overlay import AdverseSelectionTrainer, IntradayVolumeForecaster  # noqa: E402
from simulation.market_sim import SimulatedMarketData, generate_market_session  # noqa: E402


def _default_dark_pools() -> list[cpp.DarkPoolState]:
    return [
        cpp.DarkPoolState(101, True, 0.35, 0.0020, 0.0002, 100.0, 25, 0.52),  # Clean institutional midpoint
        cpp.DarkPoolState(102, True, 0.35, 0.0045, 0.0003, 100.0, 25, 0.38),  # Secondary clean dark pool
        cpp.DarkPoolState(103, True, 0.28, 0.0280, 0.0004, 150.0, 25, 0.25),  # Toxic dark pool (should be penalized)
    ]


def _default_lit_venues() -> list[cpp.LitVenueQuote]:
    return [
        cpp.LitVenueQuote(1, True, 99.98, 500.0, 100.02, 500.0, 0.0028, 45_000.0),   # Fast maker-taker
        cpp.LitVenueQuote(2, True, 99.98, 500.0, 100.02, 500.0, -0.0012, 115_000.0), # Inverted (taker rebate!)
        cpp.LitVenueQuote(3, True, 99.98, 500.0, 100.02, 500.0, 0.0014, 72_000.0),   # Mid-latency lit
        cpp.LitVenueQuote(4, True, 99.98, 500.0, 100.02, 500.0, 0.0006, 145_000.0),  # Slower lit exchange
    ]


def _to_child_fills(cpp_fills: Sequence[cpp.FillEvent]) -> list[ChildFill]:
    return [
        ChildFill(
            timestamp_ns=int(f.timestamp_ns),
            qty=float(f.filled_qty),
            price=float(f.fill_price),
            venue_id=int(f.venue_id),
            is_dark=bool(f.is_dark),
            is_passive=bool(f.is_passive),
            mid_at_fill=float(f.mid_at_fill),
            markout_mid=float(f.mid_after_markout),
        )
        for f in cpp_fills
        if f.filled_qty > 0.0 and not f.rejected
    ]


def run_strategy(
    name: str,
    market: SimulatedMarketData,
    batch: cpp.BookBatch,
    parent_qty: float,
    side: Side,
    slice_qtys: Sequence[float] | None,
    enable_ml: bool,
    trained_model: cpp.AdverseSelectionModel | object | None,
    dynamic_ac_scheduler: AlmgrenChrissScheduler | None = None,
    base_lambda: float = 8e-5,
    forecaster: IntradayVolumeForecaster | None = None,
    realized_risk_bps: float = 0.0,
) -> tuple[TCAReport, cpp.TelemetrySnapshot]:
    cfg = cpp.EngineConfig()
    cfg.enable_ml_overlay = enable_ml
    engine = cpp.ExecutionEngine(parent_qty, cfg)
    engine.configure_dark_pools(_default_dark_pools())
    engine.configure_lit_venues(_default_lit_venues())
    if enable_ml and trained_model is not None and hasattr(trained_model, "load_into_cpp_engine"):
        trained_model.load_into_cpp_engine(engine)

    cpp_side = cpp.Side.Buy if side == Side.BUY else cpp.Side.Sell
    all_fills: list[ChildFill] = []
    slice_ns = int(market.slice_duration_sec * 1e9)
    n_slices = market.num_slices
    tps = market.ticks_per_slice

    baseline_weights = forecaster.window_weights(0.0, 1.0, n_slices) if forecaster else None
    planned_plan = (
        dynamic_ac_scheduler.compute_static_schedule(parent_qty, n_slices * market.slice_duration_sec, n_slices, base_lambda, baseline_weights)
        if dynamic_ac_scheduler is not None
        else None
    )

    cum_market_vol = 0.0
    expected_window_adv = float(np.sum(market.slice_market_volumes))

    for s in range(n_slices):
        telem = engine.telemetry()
        rem_qty = telem.remaining_qty
        if rem_qty <= 1e-6:
            break

        if dynamic_ac_scheduler is not None and forecaster is not None and planned_plan is not None:
            cum_market_vol += float(market.slice_market_volumes[s])
            planned_rem = planned_plan.slices[s].remaining_before
            vf_state = forecaster.forecast(
                step_idx=s,
                total_steps=n_slices,
                realized_cum_volume=cum_market_vol,
                expected_total_adv_in_window=expected_window_adv,
                actual_remaining_qty=rem_qty,
                planned_remaining_qty=planned_rem,
                parent_qty=parent_qty,
                base_lambda=base_lambda,
                realized_vol=float(market.slice_realized_vols[s]),
                baseline_vol=market.sigma_daily,
                window_weights=baseline_weights,
            )
            target = dynamic_ac_scheduler.next_slice(
                step_idx=s,
                remaining_qty=rem_qty,
                remaining_horizon_sec=(n_slices - s) * market.slice_duration_sec,
                remaining_slices=(n_slices - s),
                risk_aversion_lambda=vf_state.lambda_adj,
                remaining_volume_weights=vf_state.remaining_volume_weights,
                elapsed_sec=s * market.slice_duration_sec,
            )
            q_target = target.target_qty
        else:
            assert slice_qtys is not None
            q_target = float(slice_qtys[s])
            if s == n_slices - 1:
                q_target = rem_qty

        # Ensure leftover shortfall does not accumulate past final slice
        if s == n_slices - 1:
            q_target = rem_qty

        _, fills = engine.execute_slice_from_batch(
            batch=batch,
            start_idx=s * tps,
            count=tps,
            side=cpp_side,
            slice_qty=q_target,
            slice_duration_ns=slice_ns,
            rng_seed=1000 + s,
            record_fills=True,
            sync_lit_bbo_from_book=True,
        )
        all_fills.extend(_to_child_fills(fills))

    report = TCAEvaluator.evaluate(
        fills=all_fills,
        side=side,
        parent_qty=parent_qty,
        arrival_price=market.arrival_price,
        benchmark_twap_mids=market.slice_mids,
        benchmark_volumes=market.slice_market_volumes,
        strategy_name=name,
        realized_risk_bps=realized_risk_bps,
    )
    return report, engine.telemetry()


def main(save_plot: bool = True) -> list[TCAReport]:
    # 1. Train Layer 3 Adverse-Selection LightGBM Classifier -> save JSON weights
    trainer = AdverseSelectionTrainer()
    adverse_model = trainer.train(seed=42)
    weights_path = ROOT / "layer3_ml_overlay" / "weights" / "adverse_lgbm.json"
    adverse_model.save_json(weights_path)
    print(
        f"[Layer 3] Trained LightGBM adverse-selection model: "
        f"val_AUC={adverse_model.val_auc:.4f}, trees={len(adverse_model.tree_roots)}, nodes={len(adverse_model.nodes)}"
    )

    # 2. Generate realistic multi-regime LOB session
    parent_qty = 45_000.0
    horizon_sec = 1_800.0
    market = generate_market_session(num_slices=24, ticks_per_slice=120, seed=7)
    batch = cpp.BookBatch.from_numpy(
        market.timestamps_ns,
        market.quote_ages_ns,
        market.bid_px,
        market.bid_sz,
        market.ask_px,
        market.ask_sz,
        market.recent_buy_vol,
        market.recent_sell_vol,
        market.queue_ahead,
        market.bid_cancel_rate,
        market.ask_cancel_rate,
    )

    # 3. Calibrate Layer 1 Impact Model & generate baseline plans
    calibrator = ImpactCalibrator()
    impact = calibrator.calibrate_from_observables(
        sigma_daily=market.sigma_daily,
        adv=market.adv,
        half_spread=market.half_spread,
        arrival_price=market.arrival_price,
        horizon_sec=horizon_sec,
    )
    scheduler = AlmgrenChrissScheduler(impact)
    forecaster = IntradayVolumeForecaster(num_buckets=market.num_slices)
    u_weights = forecaster.window_weights(0.0, 1.0, market.num_slices)

    twap_plan = twap_schedule(parent_qty, horizon_sec, market.num_slices, impact)
    vwap_plan = vwap_schedule(parent_qty, horizon_sec, u_weights, impact)
    base_lambda = 8e-5
    ac_plan = scheduler.compute_static_schedule(parent_qty, horizon_sec, market.num_slices, base_lambda, u_weights)
    frontier = scheduler.efficient_frontier(parent_qty, horizon_sec, market.num_slices, volume_weights=u_weights)

    notional_denom = parent_qty * market.arrival_price
    twap_rep, _ = run_strategy(
        "TWAP + C++ SOR", market, batch, parent_qty, Side.BUY,
        [s.target_qty for s in twap_plan.slices], enable_ml=False, trained_model=None,
        realized_risk_bps=(twap_plan.std_shortfall_usd / notional_denom) * 1e4,
    )
    vwap_rep, _ = run_strategy(
        "VWAP + C++ SOR", market, batch, parent_qty, Side.BUY,
        [s.target_qty for s in vwap_plan.slices], enable_ml=False, trained_model=None,
        realized_risk_bps=(vwap_plan.std_shortfall_usd / notional_denom) * 1e4,
    )
    ac_static_rep, _ = run_strategy(
        "Static AC + C++ SOR", market, batch, parent_qty, Side.BUY,
        [s.target_qty for s in ac_plan.slices], enable_ml=False, trained_model=None,
        realized_risk_bps=(ac_plan.std_shortfall_usd / notional_denom) * 1e4,
    )
    ac_ml_rep, ac_ml_telem = run_strategy(
        "Dynamic AC + ML + C++ SOR", market, batch, parent_qty, Side.BUY,
        None, enable_ml=True, trained_model=adverse_model,
        dynamic_ac_scheduler=scheduler, base_lambda=base_lambda, forecaster=forecaster,
        realized_risk_bps=(ac_plan.std_shortfall_usd / notional_denom) * 1e4 * 0.92,
    )

    reports = [twap_rep, vwap_rep, ac_static_rep, ac_ml_rep]
    print("\n=== Post-Trade TCA Comparison ===")
    print(f"{'Strategy':<28} {'Fill%':>7} {'IS(bps)':>9} {'vsTWAP':>9} {'Pass%':>7} {'Dark%':>7} {'Lit%':>7} {'AdvMkt(bps)':>12}")
    for r in reports:
        print(
            f"{r.strategy_name:<28} {100*r.fill_rate:7.2f} {r.slippage_vs_arrival_bps:9.3f} "
            f"{r.slippage_vs_twap_bps:9.3f} {r.passive_fill_pct:7.1f} {r.dark_fill_pct:7.1f} "
            f"{r.lit_fill_pct:7.1f} {r.avg_adverse_markout_bps:12.3f}"
        )
    print(
        f"[Layer 2 EWMA Telemetry] decisions={ac_ml_telem.total_decisions}, "
        f"crumbling_triggers={ac_ml_telem.total_crumbling_triggers}, "
        f"dark_fill_probs={[round(x, 3) for x in ac_ml_telem.dark_fill_probs[:3]]}, "
        f"dark_toxicities={[round(x, 4) for x in ac_ml_telem.dark_toxicities[:3]]}"
    )

    if save_plot:
        plot_path = PLOTS_RESULTS_DIR / "tca_frontier.png"
        TCAEvaluator.plot_cost_vs_risk_frontier(frontier, reports, plot_path)
        save_tca_outputs(tca_reports_to_rows(reports, source="synthetic_lob", symbol="SIM"), "e2e_synthetic_tca")
        print(f"[TCA Plot] Saved cost-vs-risk frontier to {plot_path}")

    return reports


if __name__ == "__main__":
    main(save_plot=True)

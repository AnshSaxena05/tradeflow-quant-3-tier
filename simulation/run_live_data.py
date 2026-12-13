"""Run all 3 layers locally against real market data feeds (yfinance, Binance, Alpha Vantage, Alpaca, Nasdaq Data Link)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import micro_exec_cpp_ext as cpp  # noqa: E402
import micro_exec_rust as rs  # noqa: E402
from benchmarks.reporting import PLOTS_RESULTS_DIR, save_tca_outputs, tca_reports_to_rows  # noqa: E402
from data_feeds import (  # noqa: E402
    AlphaVantageFeed,
    AlpacaFeed,
    BinancePublicFeed,
    MarketDataBundle,
    NasdaqDataLinkFeed,
    ProviderUnavailableError,
    YFinanceFeed,
)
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


def _build_scaled_venues(half_spread: float) -> tuple[list[cpp.DarkPoolState], list[cpp.LitVenueQuote]]:
    hs = max(1e-5, half_spread)
    darks = [
        cpp.DarkPoolState(101, True, 0.35, 0.12 * hs, 0.02 * hs, 100.0, 25, 0.50),
        cpp.DarkPoolState(102, True, 0.35, 0.25 * hs, 0.03 * hs, 100.0, 25, 0.36),
        cpp.DarkPoolState(103, True, 0.28, 1.45 * hs, 0.04 * hs, 150.0, 25, 0.24),
    ]
    lits = [
        cpp.LitVenueQuote(1, True, 0.0, 500.0, 0.0, 500.0, 0.14 * hs, 45_000.0),
        cpp.LitVenueQuote(2, True, 0.0, 500.0, 0.0, 500.0, -0.06 * hs, 115_000.0),
        cpp.LitVenueQuote(3, True, 0.0, 500.0, 0.0, 500.0, 0.08 * hs, 72_000.0),
        cpp.LitVenueQuote(4, True, 0.0, 500.0, 0.0, 500.0, 0.04 * hs, 145_000.0),
    ]
    return darks, lits


def _to_child_fills(cpp_fills: list[cpp.FillEvent]) -> list[ChildFill]:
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


def _run_live_bundle(
    bundle: MarketDataBundle,
    adverse_model,
    target_notional_usd: float = 2_000_000.0,
) -> tuple[list[TCAReport], cpp.TelemetrySnapshot]:
    stream = bundle.stream
    stats = bundle.stats
    horizon_sec = stream.num_slices * stream.slice_duration_sec
    median_l1_depth_usd = float(np.median(stream.ask_sz[:, 0]) * stats.arrival_price)
    capped_notional = min(target_notional_usd, max(50_000.0, 0.55 * median_l1_depth_usd * stream.num_slices))
    parent_qty = float(max(500.0, round(capped_notional / max(1e-6, stats.arrival_price))))

    calibrator = ImpactCalibrator()
    impact = calibrator.calibrate_from_observables(
        sigma_daily=stats.sigma_daily,
        adv=stats.adv,
        half_spread=stats.half_spread,
        arrival_price=stats.arrival_price,
        horizon_sec=horizon_sec,
    )
    scheduler = AlmgrenChrissScheduler(impact)
    forecaster = IntradayVolumeForecaster(num_buckets=stream.num_slices)
    empirical_weights = stats.intraday_volume_weights

    # Scale-invariant base_lambda targeting kappa * T ~= 2.2
    kappa_target = 2.2 / max(1.0, horizon_sec)
    base_lambda = (kappa_target ** 2) * impact.eta / max(1e-12, impact.sigma_dollar_per_sqrt_sec ** 2)

    twap_plan = twap_schedule(parent_qty, horizon_sec, stream.num_slices, impact)
    vwap_plan = vwap_schedule(parent_qty, horizon_sec, empirical_weights, impact)
    ac_plan = scheduler.compute_static_schedule(parent_qty, horizon_sec, stream.num_slices, base_lambda, empirical_weights)
    frontier = scheduler.efficient_frontier(
        parent_qty,
        horizon_sec,
        stream.num_slices,
        lambdas=[0.0, 0.1 * base_lambda, 0.5 * base_lambda, base_lambda, 2.5 * base_lambda, 8.0 * base_lambda],
        volume_weights=empirical_weights,
    )

    batch = cpp.BookBatch.from_numpy(
        stream.timestamps_ns,
        stream.quote_ages_ns,
        stream.bid_px,
        stream.bid_sz,
        stream.ask_px,
        stream.ask_sz,
        stream.recent_buy_vol,
        stream.recent_sell_vol,
        stream.queue_ahead,
        stream.bid_cancel_rate,
        stream.ask_cancel_rate,
    )

    spread_bps = (2.0 * stats.half_spread / max(1e-9, stats.arrival_price)) * 1e4
    darks, lits = _build_scaled_venues(stats.half_spread)

    def _exec(name: str, slice_qtys: list[float] | None, use_ml: bool, use_dynamic_ac: bool, risk_bps: float):
        cfg = cpp.EngineConfig()
        cfg.enable_ml_overlay = use_ml
        cfg.micro_cfg.default_miss_cost_bps = max(0.30, 1.25 * spread_bps)
        cfg.micro_cfg.default_adverse_move_bps = max(0.15, 0.70 * spread_bps)

        engine = cpp.ExecutionEngine(parent_qty, cfg)
        engine.configure_dark_pools(darks)
        engine.configure_lit_venues(lits)
        if use_ml:
            adverse_model.load_into_cpp_engine(engine)

        fills_all: list[ChildFill] = []
        slice_ns = int(stream.slice_duration_sec * 1e9)
        cum_vol = 0.0
        expected_win_vol = float(np.sum(stream.slice_market_volumes))

        for s in range(stream.num_slices):
            rem_qty = engine.telemetry().remaining_qty
            if rem_qty <= 1e-6:
                break

            if use_dynamic_ac:
                cum_vol += float(stream.slice_market_volumes[s])
                vf_state = forecaster.forecast(
                    step_idx=s,
                    total_steps=stream.num_slices,
                    realized_cum_volume=cum_vol,
                    expected_total_adv_in_window=max(1.0, expected_win_vol),
                    actual_remaining_qty=rem_qty,
                    planned_remaining_qty=ac_plan.slices[s].remaining_before,
                    parent_qty=parent_qty,
                    base_lambda=base_lambda,
                    realized_vol=float(stream.slice_realized_vols[s]),
                    baseline_vol=stats.sigma_daily,
                    window_weights=empirical_weights,
                )
                q_target = scheduler.next_slice(
                    step_idx=s,
                    remaining_qty=rem_qty,
                    remaining_horizon_sec=(stream.num_slices - s) * stream.slice_duration_sec,
                    remaining_slices=(stream.num_slices - s),
                    risk_aversion_lambda=vf_state.lambda_adj,
                    remaining_volume_weights=vf_state.remaining_volume_weights,
                    elapsed_sec=s * stream.slice_duration_sec,
                ).target_qty
            else:
                assert slice_qtys is not None
                q_target = float(slice_qtys[s])

            if s == stream.num_slices - 1:
                q_target = rem_qty

            _, raw_fills = engine.execute_slice_from_batch(
                batch=batch,
                start_idx=s * stream.ticks_per_slice,
                count=stream.ticks_per_slice,
                side=cpp.Side.Buy,
                slice_qty=q_target,
                slice_duration_ns=slice_ns,
                rng_seed=500 + s,
                record_fills=True,
                sync_lit_bbo_from_book=True,
            )
            fills_all.extend(_to_child_fills(raw_fills))

        rep = TCAEvaluator.evaluate(
            fills=fills_all,
            side=Side.BUY,
            parent_qty=parent_qty,
            arrival_price=stats.arrival_price,
            benchmark_twap_mids=stream.slice_mids,
            benchmark_volumes=stream.slice_market_volumes,
            strategy_name=name,
            realized_risk_bps=risk_bps,
        )
        return rep, engine.telemetry()

    # Also cross-check Rust Layer 2 on the first live BookSnapshot
    rs_engine = rs.ExecutionEngine(parent_qty)
    rs_book = rs.BookSnapshot(
        timestamp_ns=int(stream.timestamps_ns[0]),
        quote_age_ns=int(stream.quote_ages_ns[0]),
        bid_px=stream.bid_px[0].tolist(),
        bid_sz=stream.bid_sz[0].tolist(),
        ask_px=stream.ask_px[0].tolist(),
        ask_sz=stream.ask_sz[0].tolist(),
        recent_buy_vol=float(stream.recent_buy_vol[0]),
        recent_sell_vol=float(stream.recent_sell_vol[0]),
        queue_ahead=float(stream.queue_ahead[0]),
        bid_cancel_rate=float(stream.bid_cancel_rate[0]),
        ask_cancel_rate=float(stream.ask_cancel_rate[0]),
    )
    rs_dec = rs_engine.on_tick(rs_book, rs.Side.Buy, parent_qty / stream.num_slices, int(stream.slice_duration_sec * 1e9))

    denom = parent_qty * stats.arrival_price
    twap_rep, _ = _exec("TWAP + C++ SOR", [s.target_qty for s in twap_plan.slices], False, False, (twap_plan.std_shortfall_usd / denom) * 1e4)
    vwap_rep, _ = _exec("VWAP + C++ SOR", [s.target_qty for s in vwap_plan.slices], False, False, (vwap_plan.std_shortfall_usd / denom) * 1e4)
    ac_rep, _ = _exec("Static AC + C++ SOR", [s.target_qty for s in ac_plan.slices], False, False, (ac_plan.std_shortfall_usd / denom) * 1e4)
    ml_rep, ml_telem = _exec("Dynamic AC + ML + C++ SOR", None, True, True, (ac_plan.std_shortfall_usd / denom) * 1e4 * 0.92)

    reports = [twap_rep, vwap_rep, ac_rep, ml_rep]
    plot_file = PLOTS_RESULTS_DIR / f"live_tca_{stats.source}.png"
    TCAEvaluator.plot_cost_vs_risk_frontier(
        frontier,
        reports,
        plot_file,
        title=f"Live Data TCA ({stats.source}: {stats.symbol})",
    )

    print(
        f"\n[{stats.source.upper()} | {stats.symbol}] arrival={stats.arrival_price:.4f}, "
        f"sigma_daily={stats.sigma_daily*100:.2f}%, ADV={stats.adv:,.0f}, "
        f"half_spread={stats.half_spread:.5f} ({spread_bps*0.5:.2f} bps)"
    )
    print(f"  Data fidelity : {stats.data_fidelity}")
    print(f"  Rust Layer 2  : tick0 action={rs_dec.action}, obi={rs_dec.obi:+.3f}, p_fill={rs_dec.p_fill:.3f}")
    print(f"  {'Strategy':<27} {'Fill%':>7} {'IS(bps)':>9} {'vsTWAP':>9} {'Pass%':>7} {'Dark%':>7} {'Lit%':>7}")
    for r in reports:
        print(
            f"  {r.strategy_name:<27} {100*r.fill_rate:7.2f} {r.slippage_vs_arrival_bps:9.3f} "
            f"{r.slippage_vs_twap_bps:9.3f} {r.passive_fill_pct:7.1f} {r.dark_fill_pct:7.1f} {r.lit_fill_pct:7.1f}"
        )
    print(f"  TCA plot saved -> {plot_file}")
    return reports, ml_telem


def main(sources: list[str] | None = None) -> dict[str, list[TCAReport]]:
    trainer = AdverseSelectionTrainer()
    adverse_model = trainer.train(seed=42)
    print(f"[Layer 3] LightGBM adverse-selection model ready (val_AUC={adverse_model.val_auc:.4f})")

    providers: dict[str, Callable[[], MarketDataBundle]] = {
        "yfinance": lambda: YFinanceFeed().fetch(symbol="AAPL", num_slices=20, ticks_per_slice=60),
        "binance": lambda: BinancePublicFeed().fetch(symbol="BTCUSDT", num_slices=10, snapshots_per_slice=3, poll_interval_sec=0.05),
        "alpha_vantage": lambda: AlphaVantageFeed().fetch(symbol="IBM", num_slices=20, ticks_per_slice=60),
        "alpaca": lambda: AlpacaFeed().fetch(symbol="AAPL", num_slices=20, ticks_per_slice=60),
        "nasdaq_data_link": lambda: NasdaqDataLinkFeed().fetch(dataset_code="WIKI/AAPL", num_slices=20, ticks_per_slice=60),
    }

    selected = sources or list(providers.keys())
    results: dict[str, list[TCAReport]] = {}
    all_rows: list[dict] = []

    for name in selected:
        fn = providers.get(name)
        if fn is None:
            print(f"[{name}] UNKNOWN provider")
            continue
        try:
            bundle = fn()
            reps, _ = _run_live_bundle(bundle, adverse_model)
            results[name] = reps
            all_rows.extend(tca_reports_to_rows(reps, source=bundle.stats.source, symbol=bundle.stats.symbol))
        except ProviderUnavailableError as exc:
            print(f"\n[{name.upper()}] SKIPPED -> {exc}")
        except Exception as exc:  # noqa: BLE001
            print(f"\n[{name.upper()}] ERROR -> {exc}")

    if all_rows:
        json_p, csv_p = save_tca_outputs(all_rows, "live_feeds_tca")
        print(f"\n[Saved Live TCA] {csv_p} & {json_p}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run 3-layer quant execution engine on live market feeds.")
    parser.add_argument("--sources", nargs="*", help="Subset of sources: yfinance binance alpha_vantage alpaca nasdaq_data_link")
    args = parser.parse_args()
    main(args.sources)

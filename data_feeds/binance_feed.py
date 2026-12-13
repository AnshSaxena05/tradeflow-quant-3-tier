"""Binance Public REST API L2 Order Book, aggTrades & klines adapter (no API key required)."""

from __future__ import annotations

import time
import numpy as np
import requests

from .base import (
    MacroMarketStats,
    MarketDataBundle,
    MicroTickStream,
    ProviderUnavailableError,
    compute_daily_vol_and_adv,
)


class BinancePublicFeed:
    """
    Fetches real-time 5-level L2 Order Book snapshots, recent aggressor trade flow,
    and historical klines from Binance's unauthenticated public REST endpoints.
    """

    ENDPOINTS = (
        "https://data-api.binance.vision",
        "https://api.binance.com",
    )

    def __init__(self, timeout_sec: float = 6.0) -> None:
        self.timeout_sec = timeout_sec
        self.session = requests.Session()

    def _get_json(self, path: str, params: dict) -> dict | list:
        last_err: Exception | None = None
        for base in self.ENDPOINTS:
            try:
                resp = self.session.get(f"{base}{path}", params=params, timeout=self.timeout_sec)
                if resp.status_code == 200:
                    return resp.json()
                last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            except Exception as exc:  # noqa: BLE001
                last_err = exc
        raise ProviderUnavailableError(f"Binance public API unreachable: {last_err}")

    def fetch(
        self,
        symbol: str = "BTCUSDT",
        num_slices: int = 10,
        snapshots_per_slice: int = 3,
        poll_interval_sec: float = 0.08,
        horizon_sec: float = 600.0,
    ) -> MarketDataBundle:
        # Express BTCUSDT in milli-BTC (1 lot = 0.001 BTC) so lot sizing & prices
        # match institutional integer lot semantics (~$90/mBTC) while preserving exact bps metrics.
        lot_scale = 1000.0 if symbol.upper().startswith("BTC") else 1.0
        px_scale = 1.0 / lot_scale

        # 1. Historical daily klines -> real sigma_daily and ADV
        daily_klines = self._get_json("/api/v3/klines", {"symbol": symbol, "interval": "1d", "limit": 30})
        daily_closes = np.array([float(k[4]) * px_scale for k in daily_klines], dtype=np.float64)
        daily_vols = np.array([float(k[5]) * lot_scale for k in daily_klines], dtype=np.float64)
        sigma_daily, adv = compute_daily_vol_and_adv(daily_closes, daily_vols)

        # 2. Recent 1m klines for session volume pace
        min_klines = self._get_json("/api/v3/klines", {"symbol": symbol, "interval": "1m", "limit": max(20, num_slices)})
        min_vols = np.array([float(k[5]) * lot_scale for k in min_klines[-num_slices:]], dtype=np.float64)

        # 3. Capture real live L2 Order Book snapshots + aggressor trades
        n_ticks = num_slices * snapshots_per_slice
        bid_px = np.zeros((n_ticks, 5), dtype=np.float64)
        bid_sz = np.zeros((n_ticks, 5), dtype=np.float64)
        ask_px = np.zeros((n_ticks, 5), dtype=np.float64)
        ask_sz = np.zeros((n_ticks, 5), dtype=np.float64)
        timestamps_ns = np.zeros(n_ticks, dtype=np.uint64)
        quote_ages_ns = np.zeros(n_ticks, dtype=np.uint64)
        recent_buy_vol = np.zeros(n_ticks, dtype=np.float64)
        recent_sell_vol = np.zeros(n_ticks, dtype=np.float64)
        queue_ahead = np.zeros(n_ticks, dtype=np.float64)
        bid_cancel_rate = np.zeros(n_ticks, dtype=np.float64)
        ask_cancel_rate = np.zeros(n_ticks, dtype=np.float64)
        mids = np.zeros(n_ticks, dtype=np.float64)

        prev_b0_sz: float | None = None
        prev_a0_sz: float | None = None
        last_agg_id: int | None = None
        buy_q = 1.0
        sell_q = 1.0

        for i in range(n_ticks):
            t_req = time.time_ns()
            depth = self._get_json("/api/v3/depth", {"symbol": symbol, "limit": 10})
            bids = depth.get("bids", [])
            asks = depth.get("asks", [])
            if len(bids) < 5 or len(asks) < 5:
                raise ProviderUnavailableError(f"Binance depth returned fewer than 5 levels for {symbol}")

            for lvl in range(5):
                bid_px[i, lvl] = float(bids[lvl][0]) * px_scale
                bid_sz[i, lvl] = float(bids[lvl][1]) * lot_scale
                ask_px[i, lvl] = float(asks[lvl][0]) * px_scale
                ask_sz[i, lvl] = float(asks[lvl][1]) * lot_scale

            mids[i] = 0.5 * (bid_px[i, 0] + ask_px[i, 0])
            timestamps_ns[i] = np.uint64(t_req)
            quote_ages_ns[i] = np.uint64(max(10_000, time.time_ns() - t_req))
            queue_ahead[i] = 0.5 * bid_sz[i, 0]

            # Real L1 size depletion proxy across live polling intervals
            if prev_b0_sz is not None and prev_a0_sz is not None:
                dt_s = max(0.01, poll_interval_sec)
                bid_cancel_rate[i] = max(0.0, (prev_b0_sz - bid_sz[i, 0]) / dt_s)
                ask_cancel_rate[i] = max(0.0, (prev_a0_sz - ask_sz[i, 0]) / dt_s)
            prev_b0_sz = bid_sz[i, 0]
            prev_a0_sz = ask_sz[i, 0]

            # Poll real recent aggTrades for true buyer/seller-initiated flow
            if i == 0 or (i % snapshots_per_slice == 0):
                trade_params: dict[str, object] = {"symbol": symbol, "limit": 200}
                if last_agg_id is not None:
                    trade_params["fromId"] = last_agg_id
                trades = self._get_json("/api/v3/aggTrades", trade_params)
                buy_q = sum(float(tr["q"]) * lot_scale for tr in trades if not bool(tr["m"]))
                sell_q = sum(float(tr["q"]) * lot_scale for tr in trades if bool(tr["m"]))
                if trades:
                    last_agg_id = int(trades[-1]["a"])
            recent_buy_vol[i] = max(1e-4, buy_q)
            recent_sell_vol[i] = max(1e-4, sell_q)

            if i + 1 < n_ticks and poll_interval_sec > 0.0:
                time.sleep(poll_interval_sec)

        arrival_price = float(mids[0])
        raw_hs = float(np.median(0.5 * (ask_px[:, 0] - bid_px[:, 0])))
        half_spread = max(arrival_price * 1e-5, raw_hs)

        slice_mids = np.array(
            [float(np.mean(mids[s * snapshots_per_slice : (s + 1) * snapshots_per_slice])) for s in range(num_slices)],
            dtype=np.float64,
        )
        slice_realized_vols = np.full(num_slices, sigma_daily, dtype=np.float64)
        vol_weights = min_vols / max(1e-9, float(np.sum(min_vols)))

        stream = MicroTickStream(
            source="binance_public",
            symbol=symbol,
            num_slices=num_slices,
            ticks_per_slice=snapshots_per_slice,
            arrival_price=arrival_price,
            sigma_daily=sigma_daily,
            adv=adv,
            half_spread=half_spread,
            slice_duration_sec=horizon_sec / num_slices,
            timestamps_ns=timestamps_ns,
            quote_ages_ns=quote_ages_ns,
            bid_px=bid_px,
            bid_sz=bid_sz,
            ask_px=ask_px,
            ask_sz=ask_sz,
            recent_buy_vol=recent_buy_vol,
            recent_sell_vol=recent_sell_vol,
            queue_ahead=queue_ahead,
            bid_cancel_rate=bid_cancel_rate,
            ask_cancel_rate=ask_cancel_rate,
            slice_market_volumes=min_vols,
            slice_realized_vols=slice_realized_vols,
            slice_mids=slice_mids,
        )
        stats = MacroMarketStats(
            source="binance_public",
            symbol=symbol,
            asset_class="crypto",
            arrival_price=arrival_price,
            sigma_daily=sigma_daily,
            adv=adv,
            half_spread=half_spread,
            intraday_volume_weights=vol_weights,
            bars_count=n_ticks,
            data_fidelity=f"live L2 5-level depth snapshots ({n_ticks} real polls) + aggTrades + 1m/1d klines",
        )
        return MarketDataBundle(stats=stats, stream=stream)

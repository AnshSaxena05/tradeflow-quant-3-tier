"""Synthetic multi-venue L2 limit order book & dark/lit execution market generator."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from layer3_ml_overlay.volume_forecast import IntradayVolumeForecaster


@dataclass(frozen=True)
class SimulatedMarketData:
    """Contiguous market arrays convertible directly into C++ BookBatch without copying overhead."""

    num_slices: int
    ticks_per_slice: int
    arrival_price: float
    sigma_daily: float
    adv: float
    half_spread: float
    slice_duration_sec: float
    timestamps_ns: np.ndarray
    quote_ages_ns: np.ndarray
    bid_px: np.ndarray
    bid_sz: np.ndarray
    ask_px: np.ndarray
    ask_sz: np.ndarray
    recent_buy_vol: np.ndarray
    recent_sell_vol: np.ndarray
    queue_ahead: np.ndarray
    bid_cancel_rate: np.ndarray
    ask_cancel_rate: np.ndarray
    slice_market_volumes: np.ndarray
    slice_realized_vols: np.ndarray
    slice_mids: np.ndarray


def generate_market_session(
    num_slices: int = 24,
    ticks_per_slice: int = 120,
    arrival_price: float = 100.0,
    sigma_daily: float = 0.022,
    adv: float = 5_000_000.0,
    half_spread: float = 0.02,
    horizon_sec: float = 1_800.0,
    seed: int = 42,
) -> SimulatedMarketData:
    """
    Generate realistic multi-regime LOB ticks with U-shaped volume, volatility clustering,
    and periodic crumbling-quote / toxic flow bursts.
    """
    rng = np.random.default_rng(seed)
    n_ticks = num_slices * ticks_per_slice
    dt_tick_sec = horizon_sec / n_ticks
    dt_tick_ns = max(1_000_000, int(dt_tick_sec * 1e9))

    forecaster = IntradayVolumeForecaster(num_buckets=num_slices)
    u_weights = forecaster.window_weights(0.0, 1.0, num_slices)
    # Volume burst shock across session
    vol_regime = np.exp(rng.normal(0.0, 0.25, size=num_slices))
    expected_window_vol = adv * (horizon_sec / 23_400.0)
    slice_market_volumes = expected_window_vol * u_weights * vol_regime

    sigma_sec = arrival_price * sigma_daily / np.sqrt(23_400.0)
    slice_realized_vols = sigma_daily * np.clip(vol_regime ** 0.5, 0.7, 1.8)

    timestamps_ns = np.uint64(1_000_000_000) + np.arange(n_ticks, dtype=np.uint64) * np.uint64(dt_tick_ns)
    quote_ages_ns = rng.exponential(350_000.0, size=n_ticks).astype(np.uint64)

    bid_px = np.zeros((n_ticks, 5), dtype=np.float64)
    ask_px = np.zeros((n_ticks, 5), dtype=np.float64)
    bid_sz = rng.lognormal(mean=6.4, sigma=0.45, size=(n_ticks, 5))
    ask_sz = rng.lognormal(mean=6.4, sigma=0.45, size=(n_ticks, 5))
    recent_buy_vol = rng.lognormal(mean=7.1, sigma=0.65, size=n_ticks)
    recent_sell_vol = rng.lognormal(mean=7.1, sigma=0.65, size=n_ticks)
    queue_ahead = rng.uniform(120.0, 450.0, size=n_ticks)
    bid_cancel_rate = rng.lognormal(mean=3.6, sigma=0.6, size=n_ticks)
    ask_cancel_rate = rng.lognormal(mean=3.6, sigma=0.6, size=n_ticks)

    mids = np.empty(n_ticks, dtype=np.float64)
    fundamental_mid = arrival_price
    transient_dip = 0.0
    # Slight upward drift + Brownian volatility + zero-mean reverting microstructure toxic pick-off dips
    drift_per_tick = 0.00018
    for s in range(num_slices):
        vol_mult = float(slice_realized_vols[s] / sigma_daily)
        tick_sigma = sigma_sec * np.sqrt(dt_tick_sec) * vol_mult
        for t in range(ticks_per_slice):
            idx = s * ticks_per_slice + t
            is_crumbling = ((idx % 13) == 3) or (rng.random() < 0.14)
            fundamental_mid = max(1.0, fundamental_mid + rng.normal(drift_per_tick, tick_sigma))
            transient_dip *= 0.65
            if is_crumbling:
                # Imminent transient pick-off against passive bid (dips next tick, then mean-reverts)
                bid_sz[idx, 0] = rng.uniform(15.0, 45.0)
                ask_sz[idx, :3] *= rng.uniform(2.0, 3.8, size=3)
                bid_cancel_rate[idx] *= rng.uniform(5.0, 12.0)
                recent_sell_vol[idx] *= rng.uniform(3.0, 6.5)
                transient_dip -= 1.2 * half_spread
            cur_mid = max(1.0, fundamental_mid + transient_dip)
            mids[idx] = cur_mid
            spread_jitter = half_spread * (1.0 + 0.35 * (vol_mult - 1.0))
            for lvl in range(5):
                bid_px[idx, lvl] = cur_mid - spread_jitter - 0.01 * lvl
                ask_px[idx, lvl] = cur_mid + spread_jitter + 0.01 * lvl

    slice_mids = np.array(
        [float(np.mean(mids[s * ticks_per_slice : (s + 1) * ticks_per_slice])) for s in range(num_slices)],
        dtype=np.float64,
    )

    return SimulatedMarketData(
        num_slices=num_slices,
        ticks_per_slice=ticks_per_slice,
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
        slice_market_volumes=slice_market_volumes,
        slice_realized_vols=slice_realized_vols,
        slice_mids=slice_mids,
    )

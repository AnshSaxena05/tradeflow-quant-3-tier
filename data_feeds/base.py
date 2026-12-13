"""Shared data structures and bar/depth conversion helpers for live market data feeds."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


class ProviderUnavailableError(RuntimeError):
    """Raised when a market data provider lacks required credentials or returns no usable data."""


@dataclass(frozen=True)
class MacroMarketStats:
    """Real asset summary metrics extracted for Layer 1 & Layer 3 calibration."""

    source: str
    symbol: str
    asset_class: str
    arrival_price: float
    sigma_daily: float
    adv: float
    half_spread: float
    intraday_volume_weights: np.ndarray
    bars_count: int
    data_fidelity: str


@dataclass(frozen=True)
class MicroTickStream:
    """Contiguous L2 LOB arrays duck-type compatible with simulation.run_e2e.run_strategy."""

    source: str
    symbol: str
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


@dataclass(frozen=True)
class MarketDataBundle:
    """Combined Layer 1 macro statistics and Layer 2 micro tick stream from a live provider."""

    stats: MacroMarketStats
    stream: MicroTickStream


def compute_daily_vol_and_adv(
    daily_closes: np.ndarray,
    daily_volumes: np.ndarray,
    default_sigma: float = 0.02,
) -> tuple[float, float]:
    """Compute realized daily log-return volatility and ADV from real daily OHLCV bars."""
    closes = np.asarray(daily_closes, dtype=np.float64)
    vols = np.asarray(daily_volumes, dtype=np.float64)
    valid_c = closes[closes > 0.0]
    if len(valid_c) >= 3:
        log_ret = np.diff(np.log(valid_c))
        sigma_daily = float(np.std(log_ret, ddof=1))
        sigma_daily = max(0.002, min(0.25, sigma_daily))
    else:
        sigma_daily = default_sigma
    valid_v = vols[vols > 0.0]
    adv = float(np.mean(valid_v)) if len(valid_v) > 0 else 1_000_000.0
    return sigma_daily, max(1.0, adv)


def build_lob_stream_from_bars(
    source: str,
    symbol: str,
    closes: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    volumes: np.ndarray,
    sigma_daily: float,
    adv: float,
    tick_size: float = 0.01,
    horizon_sec: float = 1_800.0,
    num_slices: int = 20,
    ticks_per_slice: int = 60,
    seed: int = 42,
) -> MicroTickStream:
    """
    Reconstruct multi-level L2 LOB snapshots anchored directly to real OHLCV prices & volumes.
    Used for providers that supply bar-level market data without full L2 order-book depth.
    """
    c = np.asarray(closes, dtype=np.float64)
    h = np.asarray(highs, dtype=np.float64)
    l = np.asarray(lows, dtype=np.float64)
    v = np.maximum(1.0, np.asarray(volumes, dtype=np.float64))
    if len(c) < 2:
        raise ProviderUnavailableError(f"{source}: need at least 2 bars to construct stream")

    n_ticks = num_slices * ticks_per_slice
    rng = np.random.default_rng(seed)

    # Interpolate real bar path cleanly to n_ticks points with intra-bar range volatility
    bar_idx = np.linspace(0.0, float(len(c) - 1), n_ticks)
    lo_i = np.floor(bar_idx).astype(int)
    hi_i = np.minimum(lo_i + 1, len(c) - 1)
    frac = bar_idx - lo_i

    mids_base = (1.0 - frac) * c[lo_i] + frac * c[hi_i]
    bar_range = np.maximum(tick_size, h[lo_i] - l[lo_i])
    bar_vol = (1.0 - frac) * v[lo_i] + frac * v[hi_i]

    arrival_price = float(mids_base[0])
    # Empirical half-spread proxy scaled from tick_size and real intraday bar range
    median_rel_range = float(np.median(bar_range / np.maximum(mids_base, 1e-9)))
    half_spread = max(tick_size, min(arrival_price * 0.0015, 0.08 * arrival_price * median_rel_range))

    dt_tick_sec = horizon_sec / n_ticks
    dt_tick_ns = max(1_000_000, int(dt_tick_sec * 1e9))
    timestamps_ns = np.uint64(1_000_000_000) + np.arange(n_ticks, dtype=np.uint64) * np.uint64(dt_tick_ns)
    quote_ages_ns = rng.exponential(300_000.0, size=n_ticks).astype(np.uint64)

    mids = mids_base + rng.normal(0.0, 0.08 * bar_range / math.sqrt(max(1.0, n_ticks / len(c))))
    mids = np.maximum(tick_size, mids)

    bid_px = np.zeros((n_ticks, 5), dtype=np.float64)
    ask_px = np.zeros((n_ticks, 5), dtype=np.float64)
    rel_vol = bar_vol / max(1.0, float(np.mean(bar_vol)))
    depth_scale = np.clip(500.0 * np.sqrt(rel_vol), 80.0, 5_000.0)
    bid_sz = rng.uniform(0.6, 1.4, size=(n_ticks, 5)) * depth_scale[:, None]
    ask_sz = rng.uniform(0.6, 1.4, size=(n_ticks, 5)) * depth_scale[:, None]

    # Signed directional trade flow inferred from bar price returns + real volume
    ret = np.diff(mids, prepend=mids[0])
    buy_share = 1.0 / (1.0 + np.exp(-np.clip(ret / max(half_spread, 1e-9), -4.0, 4.0)))
    tick_flow = np.clip(bar_vol / max(1.0, ticks_per_slice / 2.0), 50.0, 50_000.0)
    recent_buy_vol = tick_flow * buy_share
    recent_sell_vol = tick_flow * (1.0 - buy_share)

    queue_ahead = np.clip(0.35 * bid_sz[:, 0], 10.0, 2_000.0)
    range_spike = bar_range / max(1e-9, float(np.median(bar_range)))
    bid_cancel_rate = 45.0 * np.clip(range_spike, 0.5, 8.0) * np.where(ret < -0.5 * half_spread, 3.0, 1.0)
    ask_cancel_rate = 45.0 * np.clip(range_spike, 0.5, 8.0) * np.where(ret > 0.5 * half_spread, 3.0, 1.0)

    # Mark high-stress real volatility ticks as realistic thin-BBO microstructure events
    stress = (ret < -0.75 * half_spread) & (range_spike > 1.3)
    bid_sz[stress, 0] *= 0.15
    bid_cancel_rate[stress] *= 4.0

    for lvl in range(5):
        lvl_hs = half_spread * (1.0 + 0.2 * np.clip(range_spike - 1.0, 0.0, 2.0))
        bid_px[:, lvl] = mids - lvl_hs - tick_size * lvl
        ask_px[:, lvl] = mids + lvl_hs + tick_size * lvl

    slice_market_volumes = np.array(
        [float(np.mean(bar_vol[s * ticks_per_slice : (s + 1) * ticks_per_slice])) for s in range(num_slices)],
        dtype=np.float64,
    )
    # Scale slice volumes to session window scale
    expected_window = adv * (horizon_sec / 23_400.0)
    if np.sum(slice_market_volumes) > 0.0:
        slice_market_volumes = slice_market_volumes * (expected_window / np.sum(slice_market_volumes))

    slice_realized_vols = np.array(
        [
            sigma_daily * float(np.clip(np.mean(range_spike[s * ticks_per_slice : (s + 1) * ticks_per_slice]), 0.6, 2.2))
            for s in range(num_slices)
        ],
        dtype=np.float64,
    )
    slice_mids = np.array(
        [float(np.mean(mids[s * ticks_per_slice : (s + 1) * ticks_per_slice])) for s in range(num_slices)],
        dtype=np.float64,
    )

    return MicroTickStream(
        source=source,
        symbol=symbol,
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

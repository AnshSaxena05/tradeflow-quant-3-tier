"""Yahoo Finance (yfinance) market data adapter."""

from __future__ import annotations

import numpy as np
import yfinance as yf

from .base import (
    MacroMarketStats,
    MarketDataBundle,
    ProviderUnavailableError,
    build_lob_stream_from_bars,
    compute_daily_vol_and_adv,
)


class YFinanceFeed:
    """Fetches real daily & intraday equity OHLCV bars from Yahoo Finance."""

    def fetch(
        self,
        symbol: str = "AAPL",
        daily_period: str = "60d",
        intraday_period: str = "5d",
        intraday_interval: str = "5m",
        num_slices: int = 20,
        ticks_per_slice: int = 60,
        horizon_sec: float = 1_800.0,
        seed: int = 42,
    ) -> MarketDataBundle:
        ticker = yf.Ticker(symbol)
        daily_df = ticker.history(period=daily_period, interval="1d")
        if daily_df is None or daily_df.empty:
            raise ProviderUnavailableError(f"yfinance returned no daily data for {symbol}")

        sigma_daily, adv = compute_daily_vol_and_adv(
            daily_df["Close"].to_numpy(dtype=np.float64),
            daily_df["Volume"].to_numpy(dtype=np.float64),
        )

        intraday_df = ticker.history(period=intraday_period, interval=intraday_interval)
        if intraday_df is None or len(intraday_df) < 10:
            intraday_df = daily_df
            fidelity = "daily OHLCV bars (intraday fallback)"
        else:
            fidelity = f"real {intraday_interval} intraday OHLCV + {daily_period} daily calibration"

        # Use the most recent ~num_slices*2 bars for realistic session execution path
        tail_df = intraday_df.tail(max(30, num_slices * 3))
        closes = tail_df["Close"].to_numpy(dtype=np.float64)
        highs = tail_df["High"].to_numpy(dtype=np.float64)
        lows = tail_df["Low"].to_numpy(dtype=np.float64)
        volumes = tail_df["Volume"].to_numpy(dtype=np.float64)

        stream = build_lob_stream_from_bars(
            source="yfinance",
            symbol=symbol,
            closes=closes,
            highs=highs,
            lows=lows,
            volumes=volumes,
            sigma_daily=sigma_daily,
            adv=adv,
            tick_size=0.01,
            horizon_sec=horizon_sec,
            num_slices=num_slices,
            ticks_per_slice=ticks_per_slice,
            seed=seed,
        )

        vol_weights = stream.slice_market_volumes / max(1e-9, float(np.sum(stream.slice_market_volumes)))
        stats = MacroMarketStats(
            source="yfinance",
            symbol=symbol,
            asset_class="equity",
            arrival_price=stream.arrival_price,
            sigma_daily=sigma_daily,
            adv=adv,
            half_spread=stream.half_spread,
            intraday_volume_weights=vol_weights,
            bars_count=len(tail_df),
            data_fidelity=fidelity,
        )
        return MarketDataBundle(stats=stats, stream=stream)

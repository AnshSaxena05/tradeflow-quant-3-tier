"""Alpha Vantage REST API market data adapter (supports user key or IBM demo endpoint)."""

from __future__ import annotations

import os
import numpy as np
import requests

from .base import (
    MacroMarketStats,
    MarketDataBundle,
    ProviderUnavailableError,
    build_lob_stream_from_bars,
    compute_daily_vol_and_adv,
)


class AlphaVantageFeed:
    """Fetches daily & 5-min intraday OHLCV series from Alpha Vantage."""

    BASE_URL = "https://www.alphavantage.co/query"

    def __init__(self, api_key: str | None = None, timeout_sec: float = 10.0) -> None:
        self.api_key = (
            api_key
            or os.getenv("ALPHAVANTAGE_API_KEY")
            or os.getenv("ALPHA_VANTAGE_API_KEY")
        )
        self.timeout_sec = timeout_sec

    def fetch(
        self,
        symbol: str = "IBM",
        interval: str = "5min",
        num_slices: int = 20,
        ticks_per_slice: int = 60,
        horizon_sec: float = 1_800.0,
        seed: int = 42,
    ) -> MarketDataBundle:
        key = self.api_key
        if not key:
            if symbol.upper() == "IBM":
                key = "demo"
            else:
                raise ProviderUnavailableError(
                    "Alpha Vantage requires ALPHAVANTAGE_API_KEY for non-demo symbols (only IBM works with demo key)"
                )

        daily_resp = requests.get(
            self.BASE_URL,
            params={"function": "TIME_SERIES_DAILY", "symbol": symbol, "apikey": key},
            timeout=self.timeout_sec,
        ).json()
        daily_ts = daily_resp.get("Time Series (Daily)")
        if not daily_ts:
            msg = daily_resp.get("Note") or daily_resp.get("Information") or daily_resp.get("Error Message") or str(daily_resp)[:200]
            raise ProviderUnavailableError(f"Alpha Vantage daily error for {symbol}: {msg}")

        sorted_days = sorted(daily_ts.keys())[-60:]
        daily_closes = np.array([float(daily_ts[d]["4. close"]) for d in sorted_days], dtype=np.float64)
        daily_vols = np.array([float(daily_ts[d]["5. volume"]) for d in sorted_days], dtype=np.float64)
        sigma_daily, adv = compute_daily_vol_and_adv(daily_closes, daily_vols)

        intra_resp = requests.get(
            self.BASE_URL,
            params={"function": "TIME_SERIES_INTRADAY", "symbol": symbol, "interval": interval, "apikey": key},
            timeout=self.timeout_sec,
        ).json()
        intra_key = f"Time Series ({interval})"
        intra_ts = intra_resp.get(intra_key)
        if intra_ts:
            sorted_bars = sorted(intra_ts.keys())[-(max(30, num_slices * 3)) :]
            closes = np.array([float(intra_ts[t]["4. close"]) for t in sorted_bars], dtype=np.float64)
            highs = np.array([float(intra_ts[t]["2. high"]) for t in sorted_bars], dtype=np.float64)
            lows = np.array([float(intra_ts[t]["3. low"]) for t in sorted_bars], dtype=np.float64)
            volumes = np.array([float(intra_ts[t]["5. volume"]) for t in sorted_bars], dtype=np.float64)
            fidelity = f"real Alpha Vantage {interval} intraday + daily series (key={'demo' if key == 'demo' else 'env'})"
        else:
            closes = daily_closes
            highs = np.array([float(daily_ts[d]["2. high"]) for d in sorted_days], dtype=np.float64)
            lows = np.array([float(daily_ts[d]["3. low"]) for d in sorted_days], dtype=np.float64)
            volumes = daily_vols
            fidelity = f"Alpha Vantage daily OHLCV fallback (key={'demo' if key == 'demo' else 'env'})"

        stream = build_lob_stream_from_bars(
            source="alpha_vantage",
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
            source="alpha_vantage",
            symbol=symbol,
            asset_class="equity",
            arrival_price=stream.arrival_price,
            sigma_daily=sigma_daily,
            adv=adv,
            half_spread=stream.half_spread,
            intraday_volume_weights=vol_weights,
            bars_count=len(closes),
            data_fidelity=fidelity,
        )
        return MarketDataBundle(stats=stats, stream=stream)

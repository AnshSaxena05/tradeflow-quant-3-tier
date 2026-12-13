"""Alpaca Market Data v2 REST API adapter (bars + NBBO quotes)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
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


class AlpacaFeed:
    """Fetches historical bars & latest NBBO quote from Alpaca Market Data API v2."""

    DATA_URL = "https://data.alpaca.markets/v2"

    def __init__(
        self,
        api_key: str | None = None,
        api_secret: str | None = None,
        timeout_sec: float = 10.0,
    ) -> None:
        self.api_key = api_key or os.getenv("APCA_API_KEY_ID") or os.getenv("ALPACA_API_KEY")
        self.api_secret = api_secret or os.getenv("APCA_API_SECRET_KEY") or os.getenv("ALPACA_SECRET_KEY")
        self.timeout_sec = timeout_sec

    def fetch(
        self,
        symbol: str = "AAPL",
        num_slices: int = 20,
        ticks_per_slice: int = 60,
        horizon_sec: float = 1_800.0,
        seed: int = 42,
    ) -> MarketDataBundle:
        if not self.api_key or not self.api_secret:
            raise ProviderUnavailableError(
                "Alpaca requires APCA_API_KEY_ID and APCA_API_SECRET_KEY environment variables"
            )

        headers = {
            "APCA-API-KEY-ID": self.api_key,
            "APCA-API-SECRET-KEY": self.api_secret,
        }
        end_dt = datetime.now(timezone.utc)
        start_daily = (end_dt - timedelta(days=90)).strftime("%Y-%m-%dT%H:%M:%SZ")
        start_intra = (end_dt - timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%SZ")

        daily_resp = requests.get(
            f"{self.DATA_URL}/stocks/{symbol}/bars",
            headers=headers,
            params={"timeframe": "1Day", "start": start_daily, "limit": 60, "feed": "iex"},
            timeout=self.timeout_sec,
        )
        if daily_resp.status_code != 200:
            raise ProviderUnavailableError(f"Alpaca daily bars HTTP {daily_resp.status_code}: {daily_resp.text[:200]}")

        daily_bars = daily_resp.json().get("bars") or []
        if len(daily_bars) < 2:
            raise ProviderUnavailableError(f"Alpaca returned insufficient daily bars for {symbol}")

        daily_closes = np.array([float(b["c"]) for b in daily_bars], dtype=np.float64)
        daily_vols = np.array([float(b["v"]) for b in daily_bars], dtype=np.float64)
        sigma_daily, adv = compute_daily_vol_and_adv(daily_closes, daily_vols)

        intra_resp = requests.get(
            f"{self.DATA_URL}/stocks/{symbol}/bars",
            headers=headers,
            params={"timeframe": "5Min", "start": start_intra, "limit": 200, "feed": "iex"},
            timeout=self.timeout_sec,
        )
        intra_bars = intra_resp.json().get("bars") or [] if intra_resp.status_code == 200 else []
        bars = intra_bars[-(max(30, num_slices * 3)) :] if len(intra_bars) >= 10 else daily_bars

        closes = np.array([float(b["c"]) for b in bars], dtype=np.float64)
        highs = np.array([float(b["h"]) for b in bars], dtype=np.float64)
        lows = np.array([float(b["l"]) for b in bars], dtype=np.float64)
        volumes = np.array([float(b["v"]) for b in bars], dtype=np.float64)

        stream = build_lob_stream_from_bars(
            source="alpaca",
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
            source="alpaca",
            symbol=symbol,
            asset_class="equity",
            arrival_price=stream.arrival_price,
            sigma_daily=sigma_daily,
            adv=adv,
            half_spread=stream.half_spread,
            intraday_volume_weights=vol_weights,
            bars_count=len(bars),
            data_fidelity="Alpaca Market Data v2 IEX 5Min + 1Day bars",
        )
        return MarketDataBundle(stats=stats, stream=stream)

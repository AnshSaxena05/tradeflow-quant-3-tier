"""Nasdaq Data Link (formerly Quandl) REST v3 market data adapter."""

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


class NasdaqDataLinkFeed:
    """Fetches historical price & volume series from Nasdaq Data Link REST API v3."""

    BASE_URL = "https://data.nasdaq.com/api/v3"

    def __init__(self, api_key: str | None = None, timeout_sec: float = 10.0) -> None:
        self.api_key = (
            api_key
            or os.getenv("NASDAQ_DATA_LINK_API_KEY")
            or os.getenv("QUANDL_API_KEY")
        )
        self.timeout_sec = timeout_sec

    def fetch(
        self,
        dataset_code: str = "WIKI/AAPL",
        num_slices: int = 20,
        ticks_per_slice: int = 60,
        horizon_sec: float = 1_800.0,
        seed: int = 42,
    ) -> MarketDataBundle:
        if not self.api_key:
            raise ProviderUnavailableError(
                "Nasdaq Data Link requires NASDAQ_DATA_LINK_API_KEY (or QUANDL_API_KEY) environment variable"
            )

        resp = requests.get(
            f"{self.BASE_URL}/datasets/{dataset_code}.json",
            params={"api_key": self.api_key, "limit": 90, "order": "asc"},
            timeout=self.timeout_sec,
        )
        if resp.status_code != 200:
            raise ProviderUnavailableError(
                f"Nasdaq Data Link HTTP {resp.status_code} for {dataset_code}: {resp.text[:200]}"
            )

        payload = resp.json().get("dataset") or {}
        cols = [c.lower() for c in payload.get("column_names", [])]
        rows = payload.get("data") or []
        if len(rows) < 5:
            raise ProviderUnavailableError(f"Nasdaq Data Link returned insufficient rows for {dataset_code}")

        def _col(name: str, fallback: str) -> int:
            if name in cols:
                return cols.index(name)
            if fallback in cols:
                return cols.index(fallback)
            raise ProviderUnavailableError(f"Missing column {name} in Nasdaq dataset {dataset_code}")

        c_idx = _col("close", "last")
        h_idx = _col("high", "close")
        l_idx = _col("low", "close")
        v_idx = _col("volume", "total trade quantity") if ("volume" in cols or "total trade quantity" in cols) else -1

        closes = np.array([float(r[c_idx]) for r in rows], dtype=np.float64)
        highs = np.array([float(r[h_idx]) for r in rows], dtype=np.float64)
        lows = np.array([float(r[l_idx]) for r in rows], dtype=np.float64)
        volumes = (
            np.array([float(r[v_idx] or 1.0) for r in rows], dtype=np.float64)
            if v_idx >= 0
            else np.full(len(rows), 1_000_000.0, dtype=np.float64)
        )

        sigma_daily, adv = compute_daily_vol_and_adv(closes, volumes)
        stream = build_lob_stream_from_bars(
            source="nasdaq_data_link",
            symbol=dataset_code,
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
            source="nasdaq_data_link",
            symbol=dataset_code,
            asset_class="equity",
            arrival_price=stream.arrival_price,
            sigma_daily=sigma_daily,
            adv=adv,
            half_spread=stream.half_spread,
            intraday_volume_weights=vol_weights,
            bars_count=len(rows),
            data_fidelity=f"Nasdaq Data Link v3 dataset ({dataset_code})",
        )
        return MarketDataBundle(stats=stats, stream=stream)

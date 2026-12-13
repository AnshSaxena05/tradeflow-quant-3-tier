"""Unit tests for data_feeds bar/depth conversion and API adapter parsing."""

from __future__ import annotations

import math
from unittest.mock import Mock

import numpy as np
import pytest

from data_feeds import (
    AlphaVantageFeed,
    AlpacaFeed,
    NasdaqDataLinkFeed,
    ProviderUnavailableError,
)
from data_feeds.base import build_lob_stream_from_bars, compute_daily_vol_and_adv


def test_bar_to_lob_stream_invariants() -> None:
    closes = np.linspace(100.0, 102.5, 40)
    highs = closes + 0.35
    lows = closes - 0.30
    volumes = np.full(40, 250_000.0)
    sigma, adv = compute_daily_vol_and_adv(closes, volumes)
    assert sigma > 0.0 and adv == 250_000.0

    stream = build_lob_stream_from_bars(
        source="unit_test",
        symbol="TEST",
        closes=closes,
        highs=highs,
        lows=lows,
        volumes=volumes,
        sigma_daily=sigma,
        adv=adv,
        num_slices=10,
        ticks_per_slice=20,
    )
    assert stream.bid_px.shape == (200, 5)
    assert stream.ask_px.shape == (200, 5)
    assert np.all(stream.ask_px[:, 0] > stream.bid_px[:, 0])
    assert np.all(stream.recent_buy_vol >= 0.0)
    assert len(stream.slice_mids) == 10


def test_missing_api_keys_raise_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "APCA_API_KEY_ID",
        "APCA_API_SECRET_KEY",
        "ALPACA_API_KEY",
        "ALPACA_SECRET_KEY",
        "NASDAQ_DATA_LINK_API_KEY",
        "QUANDL_API_KEY",
        "ALPHAVANTAGE_API_KEY",
        "ALPHA_VANTAGE_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    with pytest.raises(ProviderUnavailableError, match="APCA_API_KEY_ID"):
        AlpacaFeed().fetch("AAPL")

    with pytest.raises(ProviderUnavailableError, match="NASDAQ_DATA_LINK_API_KEY"):
        NasdaqDataLinkFeed().fetch("WIKI/AAPL")

    with pytest.raises(ProviderUnavailableError, match="ALPHAVANTAGE_API_KEY"):
        AlphaVantageFeed().fetch("AAPL")


def test_alpaca_and_nasdaq_payload_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    # Verify Alpaca REST v2 JSON parsing via mocked requests.get
    alpaca_daily = {
        "bars": [
            {"c": 180.0 + i * 0.4, "h": 181.0 + i * 0.4, "l": 179.0 + i * 0.4, "v": 4_000_000}
            for i in range(15)
        ]
    }
    alpaca_intra = {
        "bars": [
            {"c": 185.0 + i * 0.05, "h": 185.3 + i * 0.05, "l": 184.8 + i * 0.05, "v": 120_000}
            for i in range(40)
        ]
    }

    def fake_alpaca_get(url, headers=None, params=None, timeout=10.0):
        resp = Mock()
        resp.status_code = 200
        resp.json.return_value = alpaca_daily if params["timeframe"] == "1Day" else alpaca_intra
        return resp

    monkeypatch.setattr("data_feeds.alpaca_feed.requests.get", fake_alpaca_get)
    alpaca_bundle = AlpacaFeed(api_key="k", api_secret="s").fetch("AAPL", num_slices=10, ticks_per_slice=15)
    assert alpaca_bundle.stats.source == "alpaca"
    assert math.isclose(alpaca_bundle.stats.adv, 4_000_000.0)
    assert alpaca_bundle.stream.bid_px.shape == (150, 5)

    # Verify Nasdaq Data Link v3 JSON parsing via mocked requests.get
    nasdaq_payload = {
        "dataset": {
            "column_names": ["Date", "Open", "High", "Low", "Close", "Volume"],
            "data": [
                [f"2025-01-{i+1:02d}", 190.0 + i, 191.5 + i, 189.0 + i, 190.5 + i, 2_500_000.0]
                for i in range(20)
            ],
        }
    }

    def fake_nasdaq_get(url, params=None, timeout=10.0):
        resp = Mock()
        resp.status_code = 200
        resp.json.return_value = nasdaq_payload
        return resp

    monkeypatch.setattr("data_feeds.nasdaq_feed.requests.get", fake_nasdaq_get)
    nasdaq_bundle = NasdaqDataLinkFeed(api_key="qkey").fetch("WIKI/AAPL", num_slices=10, ticks_per_slice=15)
    assert nasdaq_bundle.stats.source == "nasdaq_data_link"
    assert math.isclose(nasdaq_bundle.stats.adv, 2_500_000.0)
    assert nasdaq_bundle.stream.bid_px.shape == (150, 5)

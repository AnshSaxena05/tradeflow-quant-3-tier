"""Unified market data feed adapters for all 5 external providers."""

from .base import (
    MacroMarketStats,
    MarketDataBundle,
    MicroTickStream,
    ProviderUnavailableError,
)
from .alpha_vantage_feed import AlphaVantageFeed
from .alpaca_feed import AlpacaFeed
from .binance_feed import BinancePublicFeed
from .nasdaq_feed import NasdaqDataLinkFeed
from .yfinance_feed import YFinanceFeed

__all__ = [
    "MacroMarketStats",
    "MarketDataBundle",
    "MicroTickStream",
    "ProviderUnavailableError",
    "AlphaVantageFeed",
    "AlpacaFeed",
    "BinancePublicFeed",
    "NasdaqDataLinkFeed",
    "YFinanceFeed",
]

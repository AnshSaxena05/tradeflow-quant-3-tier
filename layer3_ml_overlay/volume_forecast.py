"""Algo 3.2: Intraday Volume Profile & Dynamic Urgency Forecaster."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class VolumeForecastState:
    """Layer 3 output passed to Layer 1 (Algo 1.2) on each macro clock tick."""

    elapsed_frac: float
    pace_ratio: float
    realized_vol_ratio: float
    inventory_lag: float
    lambda_adj: float
    remaining_volume_weights: np.ndarray


class IntradayVolumeForecaster:
    """
    Models the classic U-shaped intraday equity volume curve and updates Layer 1's
    volume-time clock + dynamic risk aversion (lambda_adj) from real-time pace and inventory lag.
    """

    def __init__(
        self,
        num_buckets: int = 30,
        open_weight: float = 1.8,
        close_weight: float = 2.1,
        midday_base: float = 0.55,
        decay_rate: float = 5.5,
        prior_strength: float = 0.15,
    ) -> None:
        if num_buckets <= 0:
            raise ValueError("num_buckets must be positive")
        self.num_buckets = int(num_buckets)
        self.prior_strength = float(prior_strength)

        u = np.linspace(0.02, 0.98, self.num_buckets, dtype=np.float64)
        raw_curve = (
            midday_base
            + open_weight * np.exp(-decay_rate * u)
            + close_weight * np.exp(-decay_rate * (1.0 - u))
        )
        self.baseline_weights = raw_curve / np.sum(raw_curve)
        self.cum_baseline = np.cumsum(self.baseline_weights)

    def window_weights(self, start_frac: float = 0.0, end_frac: float = 1.0, num_slices: int = 20) -> np.ndarray:
        """Sample normalized baseline U-shaped weights over an arbitrary execution window [start_frac, end_frac]."""
        if num_slices <= 0:
            raise ValueError("num_slices must be positive")
        u = np.linspace(
            max(0.0, start_frac) + 0.5 * (end_frac - start_frac) / num_slices,
            min(1.0, end_frac) - 0.5 * (end_frac - start_frac) / num_slices,
            num_slices,
            dtype=np.float64,
        )
        raw = 0.55 + 1.8 * np.exp(-5.5 * u) + 2.1 * np.exp(-5.5 * (1.0 - u))
        return raw / np.sum(raw)

    def forecast(
        self,
        step_idx: int,
        total_steps: int,
        realized_cum_volume: float,
        expected_total_adv_in_window: float,
        actual_remaining_qty: float,
        planned_remaining_qty: float,
        parent_qty: float,
        base_lambda: float,
        realized_vol: float,
        baseline_vol: float,
        window_weights: np.ndarray | None = None,
        lag_sensitivity: float = 2.5,
        vol_sensitivity: float = 0.6,
        pace_sensitivity: float = 0.35,
        min_mult: float = 0.4,
        max_mult: float = 3.5,
    ) -> VolumeForecastState:
        """
        Update volume-time remaining bucket weights and compute dynamically adjusted urgency lambda_adj.
        """
        weights = window_weights if window_weights is not None else self.baseline_weights
        if len(weights) != total_steps:
            weights = self.window_weights(0.0, 1.0, total_steps)

        cum_expected_frac = float(np.sum(weights[: max(1, step_idx)]))
        expected_cum_vol = max(1.0, expected_total_adv_in_window * cum_expected_frac)

        # Bayesian shrinkage pace ratio so early-window noise doesn't over-react
        prior_vol = self.prior_strength * expected_cum_vol
        pace_ratio = (max(0.0, realized_cum_volume) + prior_vol) / (expected_cum_vol + prior_vol)

        vol_ratio = max(0.2, realized_vol / max(1e-9, baseline_vol))
        inv_lag = (actual_remaining_qty - planned_remaining_qty) / max(1.0, parent_qty)

        # Positive inventory lag (behind schedule) and elevated vol raise urgency lambda_adj;
        # abundant market volume pace lowers urgency penalty slightly.
        mult = 1.0 + lag_sensitivity * inv_lag + vol_sensitivity * (vol_ratio ** 2 - 1.0) - pace_sensitivity * (
            pace_ratio - 1.0
        )
        mult = float(np.clip(mult, min_mult, max_mult))
        lambda_adj = max(0.0, base_lambda * mult)

        rem_weights = weights[step_idx:].copy()
        if len(rem_weights) > 0:
            # Blend front-loaded pace adjustment into remaining volume clock
            tilt = np.linspace(pace_ratio, 1.0, len(rem_weights), dtype=np.float64)
            rem_weights = np.maximum(1e-9, rem_weights * np.clip(tilt, 0.5, 2.0))
            rem_weights /= np.sum(rem_weights)

        return VolumeForecastState(
            elapsed_frac=float(step_idx) / max(1, total_steps),
            pace_ratio=float(pace_ratio),
            realized_vol_ratio=float(vol_ratio),
            inventory_lag=float(inv_lag),
            lambda_adj=float(lambda_adj),
            remaining_volume_weights=rem_weights,
        )

"""Algo 1.1: Square-Root Market Impact & Almgren-Chriss Parameter Calibrator."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import numpy as np
from scipy.optimize import least_squares


TRADING_DAY_SECONDS: float = 23_400.0  # 6.5h regular US equities session


@dataclass(frozen=True)
class ImpactParameters:
    """Calibrated Almgren-Chriss and square-root market impact parameters."""

    sigma_daily: float
    sigma_dollar_per_sqrt_sec: float
    adv: float
    half_spread: float
    arrival_price: float
    gamma: float       # Permanent impact: USD / share
    eta: float         # Temporary impact: USD / (share / sec)
    y_coeff: float     # Universal square-root impact coefficient Y
    trading_day_seconds: float = TRADING_DAY_SECONDS

    def square_root_cost_usd(self, metaorder_qty: float) -> float:
        """Expected cost per share under the square-root impact law + half-spread."""
        if metaorder_qty <= 0.0 or self.adv <= 0.0:
            return self.half_spread
        return self.half_spread + self.y_coeff * self.sigma_daily * self.arrival_price * math.sqrt(
            metaorder_qty / self.adv
        )

    def square_root_cost_bps(self, metaorder_qty: float) -> float:
        """Expected square-root impact cost in basis points of arrival price."""
        if self.arrival_price <= 0.0:
            return 0.0
        return (self.square_root_cost_usd(metaorder_qty) / self.arrival_price) * 1e4


class ImpactCalibrator:
    """Calibrates permanent (gamma) and temporary (eta) impact parameters."""

    def __init__(self, trading_day_seconds: float = TRADING_DAY_SECONDS) -> None:
        if trading_day_seconds <= 0.0:
            raise ValueError("trading_day_seconds must be positive")
        self.trading_day_seconds = float(trading_day_seconds)

    def calibrate_from_observables(
        self,
        sigma_daily: float,
        adv: float,
        half_spread: float,
        arrival_price: float,
        horizon_sec: float = 1_800.0,
        reference_participation: float = 0.10,
        gamma_scale: float = 0.35,
        y_coeff: float = 0.65,
    ) -> ImpactParameters:
        """Calibrate (gamma, eta) analytically from volatility, ADV, and half-spread."""
        if sigma_daily <= 0.0 or adv <= 0.0 or arrival_price <= 0.0:
            raise ValueError("sigma_daily, adv, and arrival_price must be positive")
        if half_spread < 0.0 or horizon_sec <= 0.0 or reference_participation <= 0.0:
            raise ValueError("half_spread >= 0, horizon_sec > 0, reference_participation > 0 required")

        sigma_dollar = arrival_price * sigma_daily / math.sqrt(self.trading_day_seconds)
        gamma = gamma_scale * (sigma_daily * arrival_price) / adv

        q_ref = max(1.0, reference_participation * adv * (horizon_sec / self.trading_day_seconds))
        v_ref = q_ref / horizon_sec
        sqrt_impact_usd = y_coeff * sigma_daily * arrival_price * math.sqrt(q_ref / adv)
        temp_component_usd = max(0.25 * max(half_spread, 1e-6), sqrt_impact_usd - 0.5 * gamma * q_ref)
        eta = temp_component_usd / v_ref

        return ImpactParameters(
            sigma_daily=float(sigma_daily),
            sigma_dollar_per_sqrt_sec=float(sigma_dollar),
            adv=float(adv),
            half_spread=float(half_spread),
            arrival_price=float(arrival_price),
            gamma=float(gamma),
            eta=float(eta),
            y_coeff=float(y_coeff),
            trading_day_seconds=self.trading_day_seconds,
        )

    def calibrate_from_executions(
        self,
        metaorder_qtys: Sequence[float] | np.ndarray,
        horizons_sec: Sequence[float] | np.ndarray,
        observed_shortfall_usd: Sequence[float] | np.ndarray,
        observed_perm_shift_usd: Sequence[float] | np.ndarray,
        sigma_daily: float,
        adv: float,
        half_spread: float,
        arrival_price: float,
    ) -> ImpactParameters:
        """Empirical least-squares calibration of (Y, gamma, eta) from historical metaorders."""
        q = np.asarray(metaorder_qtys, dtype=np.float64)
        t = np.asarray(horizons_sec, dtype=np.float64)
        is_usd = np.asarray(observed_shortfall_usd, dtype=np.float64)
        perm_usd = np.asarray(observed_perm_shift_usd, dtype=np.float64)

        if not (len(q) == len(t) == len(is_usd) == len(perm_usd)) or len(q) == 0:
            raise ValueError("All execution history arrays must have equal non-zero length")
        if np.any(q <= 0.0) or np.any(t <= 0.0):
            raise ValueError("metaorder_qtys and horizons_sec must be strictly positive")

        # 1. Fit permanent impact: delta_P_perm = gamma * Q
        denom_gamma = float(np.dot(q, q))
        gamma_fit = max(1e-12, float(np.dot(q, perm_usd)) / max(1e-12, denom_gamma))

        # 2. Fit square-root universal coefficient Y via non-linear least squares
        sqrt_basis = sigma_daily * arrival_price * np.sqrt(q / adv)
        res_y = least_squares(
            lambda y: half_spread + y[0] * sqrt_basis - is_usd,
            x0=np.array([0.65]),
            bounds=([0.05], [5.0]),
        )
        y_fit = float(res_y.x[0])

        # 3. Fit linear temporary impact eta against execution rate v = Q / T
        rates = q / t
        temp_residual = np.maximum(0.0, is_usd - half_spread - 0.5 * gamma_fit * q)
        denom_eta = float(np.dot(rates, rates))
        eta_fit = max(1e-9, float(np.dot(rates, temp_residual)) / max(1e-12, denom_eta))

        sigma_dollar = arrival_price * sigma_daily / math.sqrt(self.trading_day_seconds)
        return ImpactParameters(
            sigma_daily=float(sigma_daily),
            sigma_dollar_per_sqrt_sec=float(sigma_dollar),
            adv=float(adv),
            half_spread=float(half_spread),
            arrival_price=float(arrival_price),
            gamma=gamma_fit,
            eta=eta_fit,
            y_coeff=y_fit,
            trading_day_seconds=self.trading_day_seconds,
        )


def generate_synthetic_metaorder_history(
    params: ImpactParameters,
    n_orders: int = 80,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate noisy synthetic metaorder history consistent with ImpactParameters for testing."""
    rng = np.random.default_rng(seed)
    qtys = rng.uniform(0.002 * params.adv, 0.05 * params.adv, size=n_orders)
    horizons = rng.uniform(300.0, 3_600.0, size=n_orders)
    rates = qtys / horizons

    perm_shift = params.gamma * qtys + rng.normal(0.0, 0.05 * params.half_spread, size=n_orders)
    temp_cost = params.half_spread + params.eta * rates + 0.5 * params.gamma * qtys
    noise = rng.normal(0.0, 0.03 * np.maximum(params.half_spread, temp_cost), size=n_orders)
    return qtys, horizons, np.maximum(params.half_spread, temp_cost + noise), perm_shift

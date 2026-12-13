"""Algo 1.2: Almgren-Chriss Implementation Shortfall Scheduler + TWAP/VWAP Baselines."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import math
from typing import Sequence

import numpy as np

from .impact_model import ImpactParameters


class Side(IntEnum):
    BUY = 1
    SELL = -1


@dataclass(frozen=True)
class SliceTarget:
    """Target child slice emitted by Layer 1 to Layer 2 (Algo 2.1)."""

    step_idx: int
    start_sec: float
    end_sec: float
    dt_sec: float
    target_qty: float
    remaining_before: float
    volume_weight: float
    urgency_lambda: float


@dataclass(frozen=True)
class ExecutionPlan:
    """Full macro schedule plus analytical Implementation Shortfall expectation and variance."""

    strategy_name: str
    total_qty: float
    horizon_sec: float
    slices: tuple[SliceTarget, ...]
    expected_shortfall_usd: float
    variance_usd2: float
    std_shortfall_usd: float
    expected_shortfall_bps: float


def _normalize_weights(weights: Sequence[float] | np.ndarray | None, n: int) -> np.ndarray:
    if n <= 0:
        raise ValueError("num_slices must be positive")
    if weights is None:
        return np.full(n, 1.0 / n, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if len(w) != n:
        raise ValueError(f"Expected {n} volume weights, got {len(w)}")
    w = np.maximum(w, 1e-9)
    return w / np.sum(w)


def _evaluate_plan_cost_risk(
    slices: Sequence[SliceTarget],
    total_qty: float,
    impact: ImpactParameters,
) -> tuple[float, float]:
    """Compute Almgren-Chriss E[IS] (USD) and V[IS] (USD^2) for any slice trajectory."""
    if total_qty <= 0.0:
        return 0.0, 0.0

    perm_cost = 0.5 * impact.gamma * (total_qty ** 2)
    spread_cost = impact.half_spread * total_qty

    temp_cost = 0.0
    variance = 0.0
    sigma2 = impact.sigma_dollar_per_sqrt_sec ** 2

    for s in slices:
        dt = max(1e-6, s.dt_sec)
        rate = s.target_qty / dt
        temp_cost += impact.eta * (rate ** 2) * dt
        rem_after = max(0.0, s.remaining_before - s.target_qty)
        # Mid-bucket inventory risk over dt
        avg_inv = 0.5 * (s.remaining_before + rem_after)
        variance += sigma2 * dt * (avg_inv ** 2)

    return perm_cost + spread_cost + temp_cost, variance


def twap_schedule(
    total_qty: float,
    horizon_sec: float,
    num_slices: int,
    impact: ImpactParameters | None = None,
) -> ExecutionPlan:
    """Uniform time-weighted average price baseline schedule."""
    if total_qty < 0.0 or horizon_sec <= 0.0 or num_slices <= 0:
        raise ValueError("total_qty >= 0, horizon_sec > 0, num_slices > 0 required")
    dt = horizon_sec / num_slices
    q_slice = total_qty / num_slices
    slices: list[SliceTarget] = []
    rem = total_qty
    for i in range(num_slices):
        slices.append(
            SliceTarget(
                step_idx=i,
                start_sec=i * dt,
                end_sec=(i + 1) * dt,
                dt_sec=dt,
                target_qty=q_slice,
                remaining_before=rem,
                volume_weight=1.0 / num_slices,
                urgency_lambda=0.0,
            )
        )
        rem -= q_slice

    e_is, v_is = _evaluate_plan_cost_risk(slices, total_qty, impact) if impact else (0.0, 0.0)
    std_is = math.sqrt(max(0.0, v_is))
    bps = (e_is / (total_qty * impact.arrival_price)) * 1e4 if (impact and total_qty > 0.0) else 0.0
    return ExecutionPlan("TWAP", total_qty, horizon_sec, tuple(slices), e_is, v_is, std_is, bps)


def vwap_schedule(
    total_qty: float,
    horizon_sec: float,
    volume_weights: Sequence[float] | np.ndarray,
    impact: ImpactParameters | None = None,
) -> ExecutionPlan:
    """Volume-weighted average price baseline schedule following intraday volume profile."""
    n = len(volume_weights)
    w = _normalize_weights(volume_weights, n)
    dt = horizon_sec / n
    slices: list[SliceTarget] = []
    rem = total_qty
    for i in range(n):
        q_i = total_qty * float(w[i])
        slices.append(
            SliceTarget(
                step_idx=i,
                start_sec=i * dt,
                end_sec=(i + 1) * dt,
                dt_sec=dt,
                target_qty=q_i,
                remaining_before=rem,
                volume_weight=float(w[i]),
                urgency_lambda=0.0,
            )
        )
        rem -= q_i

    e_is, v_is = _evaluate_plan_cost_risk(slices, total_qty, impact) if impact else (0.0, 0.0)
    std_is = math.sqrt(max(0.0, v_is))
    bps = (e_is / (total_qty * impact.arrival_price)) * 1e4 if (impact and total_qty > 0.0) else 0.0
    return ExecutionPlan("VWAP", total_qty, horizon_sec, tuple(slices), e_is, v_is, std_is, bps)


class AlmgrenChrissScheduler:
    """
    Almgren-Chriss Implementation Shortfall Scheduler supporting:
    - Closed-form static trajectory in wall-clock or Layer 3 volume-time
    - Dynamic online re-solving from Layer 2 remaining inventory & Layer 3 urgency lambda_adj
    - Analytical cost-vs-risk efficient frontier computation
    """

    def __init__(self, impact_params: ImpactParameters) -> None:
        self.impact = impact_params

    def _kappa(self, risk_aversion_lambda: float, dt_ref: float) -> float:
        if risk_aversion_lambda <= 0.0:
            return 0.0
        eta_tilde = self.impact.eta - 0.5 * self.impact.gamma * dt_ref
        eta_eff = eta_tilde if eta_tilde > 0.1 * self.impact.eta else self.impact.eta
        sigma2 = self.impact.sigma_dollar_per_sqrt_sec ** 2
        kappa2 = (risk_aversion_lambda * sigma2) / max(1e-12, eta_eff)
        return math.sqrt(max(0.0, kappa2))

    def compute_static_schedule(
        self,
        total_qty: float,
        horizon_sec: float,
        num_slices: int,
        risk_aversion_lambda: float,
        volume_weights: Sequence[float] | np.ndarray | None = None,
        strategy_name: str = "Almgren-Chriss",
    ) -> ExecutionPlan:
        """Compute optimal Almgren-Chriss trajectory over [0, horizon_sec]."""
        if total_qty < 0.0 or horizon_sec <= 0.0 or num_slices <= 0:
            raise ValueError("total_qty >= 0, horizon_sec > 0, num_slices > 0 required")

        w = _normalize_weights(volume_weights, num_slices)
        dt_wall = horizon_sec / num_slices
        kappa = self._kappa(risk_aversion_lambda, dt_wall)
        kappa_t = kappa * horizon_sec

        # Volume-time cumulative clock tau_j in [0, horizon_sec]
        cum_tau = np.concatenate(([0.0], np.cumsum(w) * horizon_sec))

        if kappa_t < 1e-5:
            # Smooth Taylor limit -> proportional to volume-time weights (TWAP if uniform)
            inv_traj = total_qty * (1.0 - cum_tau / horizon_sec)
        else:
            # Prevent overflow for huge kappa*T by using log/exp ratios cleanly
            if kappa_t > 50.0:
                inv_traj = total_qty * np.exp(-kappa * cum_tau)
                inv_traj[-1] = 0.0
            else:
                denom = math.sinh(kappa_t)
                inv_traj = np.array(
                    [total_qty * math.sinh(kappa * max(0.0, horizon_sec - t_j)) / denom for t_j in cum_tau],
                    dtype=np.float64,
                )

        slices: list[SliceTarget] = []
        for i in range(num_slices):
            rem_before = float(inv_traj[i])
            rem_after = float(inv_traj[i + 1])
            q_i = max(0.0, rem_before - rem_after)
            slices.append(
                SliceTarget(
                    step_idx=i,
                    start_sec=i * dt_wall,
                    end_sec=(i + 1) * dt_wall,
                    dt_sec=dt_wall,
                    target_qty=q_i,
                    remaining_before=rem_before,
                    volume_weight=float(w[i]),
                    urgency_lambda=float(risk_aversion_lambda),
                )
            )

        e_is, v_is = _evaluate_plan_cost_risk(slices, total_qty, self.impact)
        std_is = math.sqrt(max(0.0, v_is))
        bps = (e_is / (total_qty * self.impact.arrival_price)) * 1e4 if total_qty > 0.0 else 0.0
        return ExecutionPlan(strategy_name, total_qty, horizon_sec, tuple(slices), e_is, v_is, std_is, bps)

    def next_slice(
        self,
        step_idx: int,
        remaining_qty: float,
        remaining_horizon_sec: float,
        remaining_slices: int,
        risk_aversion_lambda: float,
        remaining_volume_weights: Sequence[float] | np.ndarray | None = None,
        elapsed_sec: float = 0.0,
    ) -> SliceTarget:
        """
        Dynamic online re-solver called at each macro clock tick.
        Ingests live remaining_qty from Layer 2 (Algo 2.4) and dynamic lambda_adj / weights from Layer 3.
        """
        if remaining_slices <= 0 or remaining_horizon_sec <= 0.0 or remaining_qty <= 0.0:
            return SliceTarget(
                step_idx=step_idx,
                start_sec=elapsed_sec,
                end_sec=elapsed_sec,
                dt_sec=0.0,
                target_qty=0.0,
                remaining_before=max(0.0, remaining_qty),
                volume_weight=0.0,
                urgency_lambda=float(risk_aversion_lambda),
            )

        if remaining_slices == 1:
            return SliceTarget(
                step_idx=step_idx,
                start_sec=elapsed_sec,
                end_sec=elapsed_sec + remaining_horizon_sec,
                dt_sec=remaining_horizon_sec,
                target_qty=remaining_qty,
                remaining_before=remaining_qty,
                volume_weight=1.0,
                urgency_lambda=float(risk_aversion_lambda),
            )

        replan = self.compute_static_schedule(
            total_qty=remaining_qty,
            horizon_sec=remaining_horizon_sec,
            num_slices=remaining_slices,
            risk_aversion_lambda=risk_aversion_lambda,
            volume_weights=remaining_volume_weights,
        )
        first = replan.slices[0]
        return SliceTarget(
            step_idx=step_idx,
            start_sec=elapsed_sec,
            end_sec=elapsed_sec + first.dt_sec,
            dt_sec=first.dt_sec,
            target_qty=first.target_qty,
            remaining_before=remaining_qty,
            volume_weight=first.volume_weight,
            urgency_lambda=float(risk_aversion_lambda),
        )

    def efficient_frontier(
        self,
        total_qty: float,
        horizon_sec: float,
        num_slices: int,
        lambdas: Sequence[float] | None = None,
        volume_weights: Sequence[float] | np.ndarray | None = None,
    ) -> list[tuple[float, float, float]]:
        """
        Compute cost-vs-risk efficient frontier [(lambda, expected_shortfall_bps, std_shortfall_bps), ...].
        """
        if lambdas is None:
            lambdas = [0.0, 1e-6, 5e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]

        denom = max(1e-9, total_qty * self.impact.arrival_price)
        frontier: list[tuple[float, float, float]] = []
        for lam in lambdas:
            plan = self.compute_static_schedule(
                total_qty=total_qty,
                horizon_sec=horizon_sec,
                num_slices=num_slices,
                risk_aversion_lambda=float(lam),
                volume_weights=volume_weights,
            )
            std_bps = (plan.std_shortfall_usd / denom) * 1e4
            frontier.append((float(lam), plan.expected_shortfall_bps, std_bps))
        return frontier

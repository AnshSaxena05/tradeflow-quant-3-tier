"""Algo 1.3: Post-Trade Transaction Cost Analysis (TCA) Evaluator & Frontier Plots."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .almgren_chriss import Side


@dataclass(frozen=True)
class ChildFill:
    """Single child fill record reported up from Layer 2 execution."""

    timestamp_ns: int
    qty: float
    price: float
    venue_id: int
    is_dark: bool
    is_passive: bool
    mid_at_fill: float
    markout_mid: float = 0.0


@dataclass(frozen=True)
class TCAReport:
    """Post-trade execution quality metrics in basis points and fill-mix attribution."""

    strategy_name: str
    side: Side
    parent_qty: float
    filled_qty: float
    fill_rate: float
    arrival_price: float
    twap_benchmark_price: float
    market_vwap_price: float
    avg_exec_price: float
    slippage_vs_arrival_bps: float
    slippage_vs_twap_bps: float
    slippage_vs_vwap_bps: float
    passive_fill_pct: float
    dark_fill_pct: float
    lit_fill_pct: float
    avg_adverse_markout_bps: float
    num_child_fills: int
    realized_risk_bps: float = 0.0


class TCAEvaluator:
    """Computes institutional TCA metrics and renders cost-vs-risk frontier plots."""

    @staticmethod
    def evaluate(
        fills: Sequence[ChildFill],
        side: Side,
        parent_qty: float,
        arrival_price: float,
        benchmark_twap_mids: Sequence[float] | np.ndarray,
        benchmark_volumes: Sequence[float] | np.ndarray | None = None,
        strategy_name: str = "Execution",
        realized_risk_bps: float = 0.0,
    ) -> TCAReport:
        if parent_qty <= 0.0 or arrival_price <= 0.0:
            raise ValueError("parent_qty and arrival_price must be positive")

        mids = np.asarray(benchmark_twap_mids, dtype=np.float64)
        twap_px = float(np.mean(mids)) if len(mids) > 0 else arrival_price
        if benchmark_volumes is not None and len(benchmark_volumes) == len(mids):
            vols = np.maximum(0.0, np.asarray(benchmark_volumes, dtype=np.float64))
            v_sum = float(np.sum(vols))
            vwap_px = float(np.dot(mids, vols) / v_sum) if v_sum > 0.0 else twap_px
        else:
            vwap_px = twap_px

        if not fills:
            return TCAReport(
                strategy_name=strategy_name,
                side=side,
                parent_qty=parent_qty,
                filled_qty=0.0,
                fill_rate=0.0,
                arrival_price=arrival_price,
                twap_benchmark_price=twap_px,
                market_vwap_price=vwap_px,
                avg_exec_price=arrival_price,
                slippage_vs_arrival_bps=0.0,
                slippage_vs_twap_bps=0.0,
                slippage_vs_vwap_bps=0.0,
                passive_fill_pct=0.0,
                dark_fill_pct=0.0,
                lit_fill_pct=0.0,
                avg_adverse_markout_bps=0.0,
                num_child_fills=0,
                realized_risk_bps=realized_risk_bps,
            )

        sgn = float(int(side))
        qtys = np.array([f.qty for f in fills], dtype=np.float64)
        prices = np.array([f.price for f in fills], dtype=np.float64)
        filled_qty = float(np.sum(qtys))
        avg_px = float(np.dot(qtys, prices) / filled_qty) if filled_qty > 0.0 else arrival_price

        slip_arrival = sgn * ((avg_px - arrival_price) / arrival_price) * 1e4
        slip_twap = sgn * ((avg_px - twap_px) / twap_px) * 1e4
        slip_vwap = sgn * ((avg_px - vwap_px) / vwap_px) * 1e4

        passive_q = sum(f.qty for f in fills if f.is_passive)
        dark_q = sum(f.qty for f in fills if f.is_dark)
        lit_q = max(0.0, filled_qty - passive_q - dark_q)

        markouts = []
        markout_weights = []
        for f in fills:
            if f.mid_at_fill > 0.0 and f.markout_mid > 0.0 and f.qty > 0.0:
                adv_bps = max(0.0, -sgn * ((f.markout_mid - f.mid_at_fill) / f.mid_at_fill) * 1e4)
                markouts.append(adv_bps)
                markout_weights.append(f.qty)
        avg_markout = (
            float(np.average(markouts, weights=markout_weights))
            if markouts and sum(markout_weights) > 0.0
            else 0.0
        )

        return TCAReport(
            strategy_name=strategy_name,
            side=side,
            parent_qty=parent_qty,
            filled_qty=filled_qty,
            fill_rate=filled_qty / parent_qty,
            arrival_price=arrival_price,
            twap_benchmark_price=twap_px,
            market_vwap_price=vwap_px,
            avg_exec_price=avg_px,
            slippage_vs_arrival_bps=float(slip_arrival),
            slippage_vs_twap_bps=float(slip_twap),
            slippage_vs_vwap_bps=float(slip_vwap),
            passive_fill_pct=100.0 * passive_q / max(1e-9, filled_qty),
            dark_fill_pct=100.0 * dark_q / max(1e-9, filled_qty),
            lit_fill_pct=100.0 * lit_q / max(1e-9, filled_qty),
            avg_adverse_markout_bps=avg_markout,
            num_child_fills=len(fills),
            realized_risk_bps=realized_risk_bps,
        )

    @staticmethod
    def plot_cost_vs_risk_frontier(
        frontier_points: Sequence[tuple[float, float, float]],
        reports: Sequence[TCAReport],
        output_path: str | Path,
        title: str = "Almgren-Chriss Efficient Frontier & Realized Strategy TCA",
    ) -> Path:
        """Render and save cost-vs-risk efficient frontier + venue fill attribution chart."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

        # Left subplot: Efficient Frontier (Std IS bps vs Expected IS bps)
        if frontier_points:
            stds = [pt[2] for pt in frontier_points]
            costs = [pt[1] for pt in frontier_points]
            ax1.plot(stds, costs, "-o", color="#1f77b4", lw=2.0, ms=4, label="AC Theoretical Frontier")

        palette = ["#d62728", "#ff7f0e", "#2ca02c", "#9467bd", "#17becf"]
        for idx, rep in enumerate(reports):
            if rep.realized_risk_bps > 0.0:
                ax1.scatter(
                    [rep.realized_risk_bps],
                    [rep.slippage_vs_arrival_bps],
                    s=95,
                    zorder=5,
                    color=palette[idx % len(palette)],
                    label=f"{rep.strategy_name} ({rep.slippage_vs_arrival_bps:.2f} bps)",
                )

        ax1.set_title("Implementation Shortfall Cost vs. Risk Frontier")
        ax1.set_xlabel("Shortfall Timing Risk Std (bps)")
        ax1.set_ylabel("Expected / Realized IS vs. Arrival (bps)")
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=8, loc="best")

        # Right subplot: Strategy Slippage vs Arrival + Fill Mix Attribution
        if reports:
            names = [r.strategy_name for r in reports]
            slips = [r.slippage_vs_arrival_bps for r in reports]
            x = np.arange(len(names))
            colors = [palette[i % len(palette)] for i in range(len(names))]
            bars = ax2.bar(x, slips, color=colors, width=0.55)
            ax2.axhline(0.0, color="black", lw=0.8, ls="--")
            ax2.set_xticks(x)
            ax2.set_xticklabels(names, rotation=15, ha="right", fontsize=9)
            ax2.set_ylabel("Slippage vs. Arrival Price (bps)")
            ax2.set_title("Strategy Slippage Comparison (Lower = Better)")
            ax2.grid(True, axis="y", alpha=0.3)
            for bar, rep in zip(bars, reports):
                ax2.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height(),
                    f"{rep.slippage_vs_arrival_bps:.2f}\n(P:{rep.passive_fill_pct:.0f}% D:{rep.dark_fill_pct:.0f}%)",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )

        fig.suptitle(title, fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        return out

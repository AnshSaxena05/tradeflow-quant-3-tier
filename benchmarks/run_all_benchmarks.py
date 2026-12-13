"""Unified runner executing all C++20, Rust, Python, E2E, and live-feed suites into results/."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.e2e_backtest_bench import main as run_e2e_bench  # noqa: E402
from benchmarks.reporting import (  # noqa: E402
    BENCH_RESULTS_DIR,
    RESULTS_DIR,
    ensure_results_dirs,
    plot_latency_throughput_summary,
    save_json,
)
from benchmarks.rust_vs_cpp_bench import main as run_rust_vs_cpp  # noqa: E402
from simulation.run_e2e import main as run_e2e_tca  # noqa: E402
from simulation.run_live_data import main as run_live_tca  # noqa: E402


def _parse_native_bench_output(stdout: str, name: str) -> dict[str, Any]:
    def _grab(pattern: str) -> float:
        m = re.search(pattern, stdout)
        if not m:
            raise RuntimeError(f"Failed to parse {pattern!r} from {name} output:\n{stdout}")
        return float(m.group(1))

    return {
        "iterations": int(_grab(r"Iterations\s*:\s*([0-9]+)")),
        "throughput_mticks_s": _grab(r"Throughput\s*:\s*([0-9.]+)\s*M ticks/sec"),
        "p50_ns": _grab(r"p50 latency\s*:\s*([0-9.]+)\s*ns"),
        "p95_ns": _grab(r"p95 latency\s*:\s*([0-9.]+)\s*ns"),
        "p99_ns": _grab(r"p99 latency\s*:\s*([0-9.]+)\s*ns"),
        "p999_ns": _grab(r"p99\.9 latency\s*:\s*([0-9.]+)\s*ns"),
    }


def _run_native_cpp_bench() -> dict[str, Any]:
    exe = ROOT / "build" / ("cpp_latency_bench.exe" if sys.platform == "win32" else "cpp_latency_bench")
    proc = subprocess.run([str(exe)], cwd=str(ROOT), check=True, capture_output=True, text=True)
    print(proc.stdout.strip())
    metrics = _parse_native_bench_output(proc.stdout, "cpp_latency_bench")
    save_json(metrics, BENCH_RESULTS_DIR / "cpp_latency_metrics.json")
    return metrics


def _run_native_rust_bench() -> dict[str, Any]:
    proc = subprocess.run(
        ["cargo", "run", "--release", "--example", "rust_latency_bench"],
        cwd=str(ROOT / "layer2_engine_rust"),
        check=True,
        capture_output=True,
        text=True,
    )
    print(proc.stdout.strip())
    metrics = _parse_native_bench_output(proc.stdout, "rust_latency_bench")
    save_json(metrics, BENCH_RESULTS_DIR / "rust_latency_metrics.json")
    return metrics


def _write_results_readme(
    cpp_native: dict[str, Any],
    rust_native: dict[str, Any],
    e2e_gil: dict[str, Any],
    head_to_head: dict[str, Any],
    e2e_reports: list[Any],
    live_results: dict[str, list[Any]],
) -> Path:
    lines = [
        "# Benchmark & Execution Output Results",
        "",
        f"Generated: `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}`",
        "",
        "## Folder Layout",
        "- [benchmarks/](benchmarks/) — JSON metric artifacts for C++20, Rust, `pybind11` + LightGBM, and head-to-head runs",
        "- [tca/](tca/) — CSV & JSON Transaction Cost Analysis tables for synthetic and live market feeds",
        "- [plots/](plots/) — Latency/throughput charts and cost-vs-risk efficient frontier plots",
        "",
        "## Latency & Throughput Summary",
        "",
        "| Benchmark | Throughput | p50 | p95 | p99 | p99.9 |",
        "|---|---:|---:|---:|---:|---:|",
        (
            f"| **Rust Native Layer 2** (`rust_latency_bench`) | {rust_native['throughput_mticks_s']:.2f} M ticks/s "
            f"| {rust_native['p50_ns']:.1f} ns | {rust_native['p95_ns']:.1f} ns "
            f"| {rust_native['p99_ns']:.1f} ns | {rust_native['p999_ns']:.1f} ns |"
        ),
        (
            f"| **C++20 Native Layer 2 + ML** (`cpp_latency_bench`) | {cpp_native['throughput_mticks_s']:.2f} M ticks/s "
            f"| {cpp_native['p50_ns']:.1f} ns | {cpp_native['p95_ns']:.1f} ns "
            f"| {cpp_native['p99_ns']:.1f} ns | {cpp_native['p999_ns']:.1f} ns |"
        ),
        (
            f"| **Python → `pybind11` Boundary** (`on_tick`) | — "
            f"| {e2e_gil['single_tick_boundary']['p50_ns']:.0f} ns | {e2e_gil['single_tick_boundary']['p95_ns']:.0f} ns "
            f"| {e2e_gil['single_tick_boundary']['p99_ns']:.0f} ns | {e2e_gil['single_tick_boundary']['p999_ns']:.0f} ns |"
        ),
        "",
        "| 1M-Tick GIL-Released Throughput | Elapsed (s) | Throughput | Avg Cost / Tick |",
        "|---|---:|---:|---:|",
        (
            f"| **C++20 (`pybind11`) Pure Layer 2** | {head_to_head['cpp_elapsed_sec']:.4f} "
            f"| {head_to_head['cpp_throughput_mticks_s']:.2f} M ticks/s | {head_to_head['cpp_avg_ns_per_tick']:.1f} ns |"
        ),
        (
            f"| **Rust (`PyO3`) Pure Layer 2** | {head_to_head['rust_elapsed_sec']:.4f} "
            f"| {head_to_head['rust_throughput_mticks_s']:.2f} M ticks/s | {head_to_head['rust_avg_ns_per_tick']:.1f} ns |"
        ),
        (
            f"| **C++20 (`pybind11`) + 40-Tree LightGBM** | {e2e_gil['gil_released_1m']['elapsed_sec']:.4f} "
            f"| {e2e_gil['gil_released_1m']['throughput_mticks_s']:.2f} M ticks/s | {e2e_gil['gil_released_1m']['avg_tick_ns']:.1f} ns |"
        ),
        "",
        "![Latency and Throughput Summary](plots/latency_throughput_summary.png)",
        "",
        "## Synthetic 3-Layer Closed-Loop TCA ([e2e_synthetic_tca.csv](tca/e2e_synthetic_tca.csv))",
        "",
        "| Strategy | Fill % | IS vs Arrival (bps) | vs TWAP (bps) | Passive % | Dark % | Lit % | Adv Markout (bps) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in e2e_reports:
        lines.append(
            f"| {r.strategy_name} | {100*r.fill_rate:.2f} | {r.slippage_vs_arrival_bps:.3f} "
            f"| {r.slippage_vs_twap_bps:.3f} | {r.passive_fill_pct:.1f} | {r.dark_fill_pct:.1f} "
            f"| {r.lit_fill_pct:.1f} | {r.avg_adverse_markout_bps:.3f} |"
        )
    lines += ["", "![Synthetic TCA Frontier](plots/tca_frontier.png)", ""]

    if live_results:
        lines += [
            "## Live Market Feeds TCA ([live_feeds_tca.csv](tca/live_feeds_tca.csv))",
            "",
            "| Provider | Strategy | Fill % | IS vs Arrival (bps) | vs TWAP (bps) | Passive % | Dark % | Lit % |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for source, reps in live_results.items():
            for r in reps:
                lines.append(
                    f"| {source} | {r.strategy_name} | {100*r.fill_rate:.2f} | {r.slippage_vs_arrival_bps:.3f} "
                    f"| {r.slippage_vs_twap_bps:.3f} | {r.passive_fill_pct:.1f} | {r.dark_fill_pct:.1f} "
                    f"| {r.lit_fill_pct:.1f} |"
                )
        lines.append("")
        for source in live_results:
            plot_name = "live_tca_binance_public.png" if source == "binance" else f"live_tca_{source}.png"
            if (RESULTS_DIR / "plots" / plot_name).exists():
                lines.append(f"![{source} TCA](plots/{plot_name})")

    readme_path = RESULTS_DIR / "README.md"
    readme_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return readme_path


def main(skip_live: bool = False) -> None:
    ensure_results_dirs()
    cpp_native = _run_native_cpp_bench()
    rust_native = _run_native_rust_bench()
    e2e_gil = run_e2e_bench(save_results=True)
    head_to_head = run_rust_vs_cpp(save_results=True)
    plot_latency_throughput_summary(cpp_native, rust_native, e2e_gil, head_to_head)
    e2e_reports = run_e2e_tca(save_plot=True)
    live_results = {} if skip_live else run_live_tca()
    readme_path = _write_results_readme(cpp_native, rust_native, e2e_gil, head_to_head, e2e_reports, live_results)
    print(f"\n[Done] All benchmark & TCA artifacts saved under {RESULTS_DIR} (summary: {readme_path})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run all benchmarks and save structured outputs to results/.")
    parser.add_argument("--skip-live", action="store_true", help="Skip network live-data feed benchmark")
    args = parser.parse_args()
    main(skip_live=args.skip_live)

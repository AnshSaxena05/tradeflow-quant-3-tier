"""Shared serialization and plotting helpers for benchmark and TCA output results."""

from __future__ import annotations

import csv
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
BENCH_RESULTS_DIR = RESULTS_DIR / "benchmarks"
TCA_RESULTS_DIR = RESULTS_DIR / "tca"
PLOTS_RESULTS_DIR = RESULTS_DIR / "plots"


def ensure_results_dirs() -> None:
    BENCH_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    TCA_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def save_json(payload: dict[str, Any] | list[Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def tca_reports_to_rows(
    reports: Sequence[Any],
    source: str = "synthetic",
    symbol: str = "SIM",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rep in reports:
        d = asdict(rep)
        d["side"] = rep.side.name
        d["source"] = source
        d["symbol"] = symbol
        rows.append(d)
    return rows


def save_tca_outputs(
    rows: Sequence[dict[str, Any]],
    stem: str,
) -> tuple[Path, Path]:
    ensure_results_dirs()
    json_path = save_json(list(rows), TCA_RESULTS_DIR / f"{stem}.json")
    csv_path = TCA_RESULTS_DIR / f"{stem}.csv"
    if rows:
        fieldnames = list(rows[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    return json_path, csv_path


def plot_latency_throughput_summary(
    cpp_native: dict[str, Any],
    rust_native: dict[str, Any],
    e2e_gil: dict[str, Any],
    head_to_head: dict[str, Any],
    output_path: Path | None = None,
) -> Path:
    ensure_results_dirs()
    out = output_path or (PLOTS_RESULTS_DIR / "latency_throughput_summary.png")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0), dpi=150)

    # Left: Latency Percentiles (ns)
    percentiles = ["p50_ns", "p95_ns", "p99_ns", "p999_ns"]
    labels = ["p50", "p95", "p99", "p99.9"]
    x = np.arange(len(labels))
    w = 0.26

    cpp_vals = [float(cpp_native[k]) for k in percentiles]
    rust_vals = [float(rust_native[k]) for k in percentiles]
    py_vals = [float(e2e_gil["single_tick_boundary"][k]) for k in percentiles]

    b1 = ax1.bar(x - w, rust_vals, width=w, label="Rust Native (Layer 2)", color="#e67e22")
    b2 = ax1.bar(x, cpp_vals, width=w, label="C++20 Native (Layer 2 + ML)", color="#1f77b4")
    b3 = ax1.bar(x + w, py_vals, width=w, label="Python <-> pybind11 Boundary", color="#2ca02c")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Latency (nanoseconds)")
    ax1.set_title("Per-Tick Micro-Execution Latency Percentiles")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=8)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h, f"{h:.0f}", ha="center", va="bottom", fontsize=7.5)

    # Right: 1M-Tick GIL-Released & Native Throughput (M ticks/sec)
    tput_labels = [
        "C++20 (pybind11)\nPure Layer 2",
        "Rust (PyO3)\nPure Layer 2",
        "Rust Native\n(bench)",
        "C++20 Native\n(w/ ML)",
        "Python->C++20\n(w/ 40-Tree LGBM)",
    ]
    tput_vals = [
        float(head_to_head["cpp_throughput_mticks_s"]),
        float(head_to_head["rust_throughput_mticks_s"]),
        float(rust_native["throughput_mticks_s"]),
        float(cpp_native["throughput_mticks_s"]),
        float(e2e_gil["gil_released_1m"]["throughput_mticks_s"]),
    ]
    colors = ["#1f77b4", "#e67e22", "#d35400", "#2980b9", "#2ca02c"]
    bars2 = ax2.bar(np.arange(len(tput_labels)), tput_vals, color=colors, width=0.58)
    ax2.set_xticks(np.arange(len(tput_labels)))
    ax2.set_xticklabels(tput_labels, fontsize=8)
    ax2.set_ylabel("Throughput (Million ticks / sec)")
    ax2.set_title("1M-Tick Throughput Comparison")
    ax2.grid(True, axis="y", alpha=0.3)
    for bar, val in zip(bars2, tput_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, val, f"{val:.2f}M", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Layer 2 & Layer 3 Latency and Throughput Benchmarks", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out

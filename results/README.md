# Benchmark & Execution Output Results

Generated: `2026-12-13 10:04:10 UTC`

## Folder Layout
- [benchmarks/](benchmarks/) — JSON metric artifacts for C++20, Rust, `pybind11` + LightGBM, and head-to-head runs
- [tca/](tca/) — CSV & JSON Transaction Cost Analysis tables for synthetic and live market feeds
- [plots/](plots/) — Latency/throughput charts and cost-vs-risk efficient frontier plots

## Latency & Throughput Summary

| Benchmark | Throughput | p50 | p95 | p99 | p99.9 |
|---|---:|---:|---:|---:|---:|
| **Rust Native Layer 2** (`rust_latency_bench`) | 3.60 M ticks/s | 200.0 ns | 300.0 ns | 300.0 ns | 500.0 ns |
| **C++20 Native Layer 2 + ML** (`cpp_latency_bench`) | 4.50 M ticks/s | 200.0 ns | 300.0 ns | 300.0 ns | 700.0 ns |
| **Python → `pybind11` Boundary** (`on_tick`) | — | 1200 ns | 1300 ns | 1500 ns | 4600 ns |

| 1M-Tick GIL-Released Throughput | Elapsed (s) | Throughput | Avg Cost / Tick |
|---|---:|---:|---:|
| **C++20 (`pybind11`) Pure Layer 2** | 0.0578 | 17.31 M ticks/s | 57.8 ns |
| **Rust (`PyO3`) Pure Layer 2** | 0.0816 | 12.26 M ticks/s | 81.6 ns |
| **C++20 (`pybind11`) + 40-Tree LightGBM** | 0.5676 | 1.76 M ticks/s | 567.6 ns |

![Latency and Throughput Summary](plots/latency_throughput_summary.png)

## Synthetic 3-Layer Closed-Loop TCA ([e2e_synthetic_tca.csv](tca/e2e_synthetic_tca.csv))

| Strategy | Fill % | IS vs Arrival (bps) | vs TWAP (bps) | Passive % | Dark % | Lit % | Adv Markout (bps) |
|---|---:|---:|---:|---:|---:|---:|---:|
| TWAP + C++ SOR | 100.00 | 23.846 | -3.070 | 12.7 | 56.8 | 30.5 | 0.311 |
| VWAP + C++ SOR | 100.00 | 27.975 | 1.049 | 13.9 | 49.1 | 36.9 | 0.309 |
| Static AC + C++ SOR | 100.00 | 8.791 | -18.084 | 13.3 | 52.9 | 33.8 | 0.266 |
| Dynamic AC + ML + C++ SOR | 100.00 | 7.992 | -18.881 | 10.7 | 54.3 | 35.0 | 0.241 |

![Synthetic TCA Frontier](plots/tca_frontier.png)

## Live Market Feeds TCA ([live_feeds_tca.csv](tca/live_feeds_tca.csv))

| Provider | Strategy | Fill % | IS vs Arrival (bps) | vs TWAP (bps) | Passive % | Dark % | Lit % |
|---|---|---:|---:|---:|---:|---:|---:|
| yfinance | TWAP + C++ SOR | 100.00 | 32.383 | 1.352 | 93.2 | 2.0 | 4.8 |
| yfinance | VWAP + C++ SOR | 100.00 | 25.615 | -5.396 | 95.1 | 0.0 | 4.9 |
| yfinance | Static AC + C++ SOR | 100.00 | 29.109 | -1.912 | 89.3 | 4.5 | 6.1 |
| yfinance | Dynamic AC + ML + C++ SOR | 100.00 | 28.468 | -2.552 | 65.0 | 14.0 | 21.0 |
| binance | TWAP + C++ SOR | 100.00 | 1.145 | -0.085 | 0.0 | 0.0 | 100.0 |
| binance | VWAP + C++ SOR | 100.00 | 1.256 | 0.026 | 0.0 | 0.0 | 100.0 |
| binance | Static AC + C++ SOR | 100.00 | 1.031 | -0.199 | 0.0 | 0.0 | 100.0 |
| binance | Dynamic AC + ML + C++ SOR | 100.00 | 1.006 | -0.224 | 0.0 | 0.0 | 100.0 |
| alpha_vantage | TWAP + C++ SOR | 100.00 | 33.676 | -2.410 | 85.0 | 0.0 | 15.0 |
| alpha_vantage | VWAP + C++ SOR | 100.00 | 20.213 | -15.824 | 36.8 | 38.7 | 24.5 |
| alpha_vantage | Static AC + C++ SOR | 100.00 | 18.531 | -17.500 | 57.6 | 29.5 | 12.9 |
| alpha_vantage | Dynamic AC + ML + C++ SOR | 100.00 | 17.678 | -18.351 | 55.5 | 29.2 | 15.4 |

![yfinance TCA](plots/live_tca_yfinance.png)
![binance TCA](plots/live_tca_binance_public.png)
![alpha_vantage TCA](plots/live_tca_alpha_vantage.png)

# Benchmark & Execution Output Results

Generated: `2026-12-13 10:43:59 UTC`

## Folder Layout
- [benchmarks/](benchmarks/) — JSON metric artifacts for C++20, Rust, `pybind11` + LightGBM, and head-to-head runs
- [tca/](tca/) — CSV & JSON Transaction Cost Analysis tables for synthetic and live market feeds
- [plots/](plots/) — Latency/throughput charts and cost-vs-risk efficient frontier plots

## Latency & Throughput Summary

| Benchmark | Throughput | p50 | p95 | p99 | p99.9 |
|---|---:|---:|---:|---:|---:|
| **Rust Native Layer 2** (`rust_latency_bench`) | 6.74 M ticks/s | 100.0 ns | 100.0 ns | 200.0 ns | 400.0 ns |
| **C++20 Native Layer 2 + ML** (`cpp_latency_bench`) | 5.40 M ticks/s | 100.0 ns | 200.0 ns | 300.0 ns | 600.0 ns |
| **Python → `pybind11` Boundary** (`on_tick`) | — | 1100 ns | 1400 ns | 2000 ns | 5800 ns |

| 1M-Tick GIL-Released Throughput | Elapsed (s) | Throughput | Avg Cost / Tick |
|---|---:|---:|---:|
| **C++20 (`pybind11`) Pure Layer 2** | 0.0923 | 10.84 M ticks/s | 92.3 ns |
| **Rust (`PyO3`) Pure Layer 2** | 0.0853 | 11.72 M ticks/s | 85.3 ns |
| **C++20 (`pybind11`) + 40-Tree LightGBM** | 0.7540 | 1.33 M ticks/s | 754.0 ns |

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
| binance | TWAP + C++ SOR | 100.00 | 0.347 | -0.002 | 0.0 | 0.0 | 100.0 |
| binance | VWAP + C++ SOR | 100.00 | 0.334 | -0.015 | 0.0 | 0.0 | 100.0 |
| binance | Static AC + C++ SOR | 100.00 | 0.319 | -0.030 | 0.0 | 0.0 | 100.0 |
| binance | Dynamic AC + ML + C++ SOR | 100.00 | 0.319 | -0.030 | 0.0 | 0.0 | 100.0 |
| alpha_vantage | TWAP + C++ SOR | 100.00 | 33.676 | -2.410 | 85.0 | 0.0 | 15.0 |
| alpha_vantage | VWAP + C++ SOR | 100.00 | 20.213 | -15.824 | 36.8 | 38.7 | 24.5 |
| alpha_vantage | Static AC + C++ SOR | 100.00 | 18.531 | -17.500 | 57.6 | 29.5 | 12.9 |
| alpha_vantage | Dynamic AC + ML + C++ SOR | 100.00 | 17.678 | -18.351 | 55.5 | 29.2 | 15.4 |

![yfinance TCA](plots/live_tca_yfinance.png)
![binance TCA](plots/live_tca_binance_public.png)
![alpha_vantage TCA](plots/live_tca_alpha_vantage.png)

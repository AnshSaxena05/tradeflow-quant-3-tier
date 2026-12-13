# tradeflow-quant-3-tier

> **How Quant Firms & Hedge Funds Execute Large Trades in Milliseconds:** A beginner-friendly yet production-grade **3-tier algorithmic execution & Smart Order Routing (SOR) engine** built in Python, Zero-Allocation C++20 (`pybind11`), Rust (`PyO3`), and LightGBM.

---

## Why Do Quant Firms Use a 3-Tier Execution Architecture?

When a quantitative hedge fund or trading firm (like Citadel, Two Sigma, D. E. Shaw, Jane Street, or HRT) needs to buy **50,000 shares** of a stock or millions in crypto, dumping it all at once pushes the price against them (*market impact*). Sending orders blindly also reveals intent to high-frequency market makers (*adverse selection*).

Quant desks solve this by splitting execution into **three specialized layers running on different clocks**:

| Tier | Name | Clock Speed | Language | What It Does in Plain English |
|---|---|---|---|---|
| **Tier 1** | **Macro Scheduler** | Seconds → Minutes | Python | Splits a large parent order into optimal time slices (Almgren–Chriss) and measures post-trade slippage (TCA). |
| **Tier 2** | **Micro-Execution & SOR** | Nanoseconds → Milliseconds | C++20 & Rust | For each slice, decides whether to rest passively on the order book, probe dark pools safely, or sweep lit exchanges simultaneously (`0` heap allocations). |
| **Tier 3** | **Adaptive ML Overlay** | Offline Train → ns Inference | LightGBM → C++20 | Predicts short-term price pick-off risk from order-book signals and adapts trading urgency to intraday volume pace. |

---

## Quick Start for First-Time Users

### 1. Install Python Dependencies
```bash
git clone https://github.com/AnshSaxena05/tradeflow-quant-3-tier.git
cd tradeflow-quant-3-tier
pip install -r requirements.txt
```

### 2. Build the C++20 Execution Engine (`pybind11`)
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/cpp_unit_tests
```

### 3. Build the Rust Layer 2 Mirror (`PyO3`) *(Optional / Dual-Engine Comparison)*
```bash
cd layer2_engine_rust
cargo test
cargo build --release --features python
# Windows: copy target/release/micro_exec_rust.dll ../micro_exec_rust.pyd
# Linux:   cp target/release/libmicro_exec_rust.so ../micro_exec_rust.so
cd ..
```

### 4. Run It Yourself (Live Data + Simulation + Full Benchmarks)
```bash
# Run all 13 unit & parity tests
pytest -v

# Run all 3 tiers on live market data (Yahoo Finance AAPL, Binance BTCUSDT L2 book, Alpha Vantage IBM)
python simulation/run_live_data.py

# Run the closed-loop synthetic 3-tier execution backtest (TWAP vs VWAP vs AC vs AC+ML)
python simulation/run_e2e.py

# Run all C++, Rust, and Python benchmarks -> outputs saved in results/
python benchmarks/run_all_benchmarks.py
```

---

## System Architecture

```text
+-----------------------------------------------------------------------------+
| TIER 1: MACRO EXECUTION SCHEDULER (Python, seconds-to-minutes clock)        |
|  - Algo 1.1: impact_model.py (sigma, V, eps -> gamma, eta, Y)               |
|  - Algo 1.2: almgren_chriss.py (dynamic re-solve from Tier 2 & Tier 3)      |
|  - Algo 1.3: tca.py (bps vs Arrival/TWAP/VWAP + Cost-vs-Risk Frontier)      |
+---------------------+---------------------------------------+---------------+
                      | (q_slice, dt_slice)                   ^ Live Fills &
                      v                                       | Rem Inventory
+-------------------------------------------------------------+---------------+
| TIER 3: ADAPTIVE ML OVERLAY (LightGBM Python Training -> C++20 Inference)   |
|  - Algo 3.1: adverse_model.py -> ml_inference.hpp (40-tree LightGBM GBDT)   |
|  - Algo 3.2: volume_forecast.py -> U-shaped clock & dynamic lambda_adj      |
+---------------------+-------------------------------------------------------+
                      | Dynamic (p_adv, dP_adv)               ^
                      v                                       |
+-------------------------------------------------------------+---------------+
| TIER 2: MICRO-EXECUTION & SOR (Zero-Alloc C++20 & Rust, ns-to-ms clock)     |
|  - Algo 2.1: OBI + Queue p_fill + Crumbling-Quote Trigger                   |
|  - Algo 2.2: Dark-Pool Toxicity CMAB (Score_d > 0 + Min Fill Qty)           |
|  - Algo 2.3: Net-of-Fee Lit SOR & Latency Alignment (dt_i = L_max - L_hat_i)|
|  - Algo 2.4: O(1) Live Telemetry EWMA (L_hat_i, p_hat_d, tau_hat_d)         |
+-----------------------------------------------------------------------------+
```

---

## Repository Layout

```text
tradeflow-quant-3-tier/
├── layer1_scheduler/
│   ├── impact_model.py          # Algo 1.1: Square-root impact & OLS/NLS calibrator
│   ├── almgren_chriss.py        # Algo 1.2: Almgren-Chriss IS + TWAP/VWAP + dynamic re-solve
│   └── tca.py                   # Algo 1.3: Post-trade TCA metrics & efficient frontier plots
├── layer2_engine_cpp/
│   ├── common_types.hpp         # Cache-aligned trivially copyable fixed-capacity structs
│   ├── micro_decision.hpp       # Algo 2.1: Multi-level OBI, queue p_fill, crumbling trigger
│   ├── dark_scorer.hpp          # Algo 2.2: Dark-pool CMAB scorer + MFQ enforcement
│   ├── lit_sor.hpp              # Algo 2.3: Net-of-fee greedy lit router & latency alignment
│   ├── telemetry_ewma.hpp       # Algo 2.4: O(1) EWMA latency, fill-rate & toxicity updater
│   └── execution_engine.hpp     # Unified zero-alloc orchestrator & fast tick-batch simulator
├── layer2_engine_rust/
│   ├── Cargo.toml
│   ├── examples/rust_latency_bench.rs
│   └── src/                     # Safe zero-alloc Rust mirror (#![forbid(unsafe_code)]) + PyO3
├── layer3_ml_overlay/
│   ├── adverse_model.py         # Algo 3.1: LightGBM training + flat-tree JSON export
│   ├── ml_inference.hpp         # Zero-alloc C++20 flat tree traversal (10 microstructure features)
│   ├── volume_forecast.py       # Algo 3.2: Intraday U-shaped volume clock & lambda_adj
│   └── weights/adverse_lgbm.json
├── data_feeds/                  # Live market adapters (yfinance, Binance L2, Alpha Vantage, Alpaca, Nasdaq Data Link)
├── bindings/
│   └── pybind_module.cpp        # pybind11 bridge with BookBatch & py::gil_scoped_release
├── simulation/
│   ├── market_sim.py            # Multi-regime LOB + crumbling-quote & volume-regime simulator
│   ├── run_e2e.py               # Closed-loop 3-tier runner comparing TWAP/VWAP/AC/AC+ML
│   └── run_live_data.py         # Live market data runner across all 5 feed providers
├── benchmarks/
│   ├── cpp_latency_bench.cpp    # Native C++20 p50/p95/p99/p99.9 latency suite
│   ├── e2e_backtest_bench.py    # 1M-tick GIL-released C++20 + LightGBM throughput suite
│   ├── rust_vs_cpp_bench.py     # C++20 vs Rust parity & 1M-tick head-to-head benchmark
│   ├── reporting.py             # JSON/CSV/plot output helpers
│   └── run_all_benchmarks.py    # Master benchmark & TCA runner writing into results/
├── results/
│   ├── README.md                # Auto-generated consolidated benchmark & TCA report
│   ├── benchmarks/              # JSON latency & throughput benchmark metrics
│   ├── tca/                     # CSV & JSON post-trade TCA outputs (synthetic + live feeds)
│   └── plots/                   # Latency summary & cost-vs-risk frontier PNGs
├── tests/
│   ├── cpp_unit_tests.cpp       # C++20 Release tests + operator new 0-alloc proof
│   ├── test_data_feeds.py
│   ├── test_layer1.py
│   ├── test_layer3.py
│   └── test_e2e_bindings.py
└── CMakeLists.txt
```

---

## Algorithms Explained

### Tier 1 — Macro Execution Scheduler (`layer1_scheduler/`)
- **Algo 1.1 (`impact_model.py`):** Calibrates permanent impact $\gamma$ and temporary impact $\eta$ from daily volatility $\sigma$, ADV $V$, and half-spread $\varepsilon$ via square-root law scaling $I(Q) = \varepsilon + Y \sigma P_0 \sqrt{Q / V}$ and empirical least-squares metaorder regression.
- **Algo 1.2 (`almgren_chriss.py`):** Computes optimal Implementation Shortfall trajectories in wall-clock or Tier 3 volume-time:
  $$x_j = Q_{\text{rem}} \frac{\sinh(\kappa (T_{\text{rem}} - \tau_j))}{\sinh(\kappa T_{\text{rem}})}, \qquad \kappa = \sqrt{\frac{\lambda_{\text{adj}} \sigma_\$^2}{\tilde{\eta}}}$$
  Smoothly converges to TWAP as $\lambda \to 0$, accepts live remaining inventory from Tier 2 (`Algo 2.4`), and compares against TWAP and VWAP baselines.
- **Algo 1.3 (`tca.py`):** Computes slippage in basis points vs. Arrival Price, TWAP, and Market VWAP, venue attribution (Passive %, Dark %, Lit %), post-fill adverse markout (bps), and renders the cost-vs.-risk efficient frontier (`results/plots/tca_frontier.png`).

### Tier 2 — Micro-Execution & Smart Order Router (`layer2_engine_cpp/` & `layer2_engine_rust/`)
- **Algo 2.1 (`micro_decision.hpp` / `micro_decision.rs`):** Computes exponentially weighted 5-level Order Book Imbalance ($\text{OBI}$), queue-aware passive fill probability $p_{\text{fill}}$, and crumbling-quote triggers (top-level thinning, cancel bursts, adverse OBI, and Tier 3 ML override). Posts passive limits when expected edge beats immediate crossing ($-\varepsilon$), otherwise enters the SOR.
- **Algo 2.2 (`dark_scorer.hpp` / `dark_scorer.rs`):** Contextual Multi-Armed Bandit (CMAB) dark pool scorer combining EWMA fill probability $\hat{p}_d$, context-weighted adverse drift toxicity $\hat{\tau}_d$, fees, and scale-invariant UCB exploration:
  $$\text{Score}_d = \hat{p}_d\left(\varepsilon - (1 + w_{\text{ctx}} \hat{p}_{\text{adv}})\hat{\tau}_d\right) - f_d + c\,\varepsilon\sqrt{\frac{\ln N}{n_d}}$$
  Routes only to venues with $\text{Score}_d > 0$ respecting Minimum Fill Quantity (MFQ) to prevent information leakage.
- **Algo 2.3 (`lit_sor.hpp` / `lit_sor.rs`):** Greedy lit allocator ranked by effective net price ($P_i^{\text{ask}} + f_i$ ascending for Buy; $P_i^{\text{bid}} - f_i$ descending for Sell, prioritizing inverted maker-rebate venues) with staggered release delays $\Delta t_i = L_{\max} - \hat{L}_i$ so all IOC sweeps arrive simultaneously.
- **Algo 2.4 (`telemetry_ewma.hpp` / `telemetry_ewma.rs`):** $O(1)$ EWMA updates of lit wire latencies $\hat{L}_i$, dark fill probabilities $\hat{p}_d$, post-fill toxicities $\hat{\tau}_d$, and live remaining parent inventory.

### Tier 3 — Adaptive ML Overlay (`layer3_ml_overlay/`)
- **Algo 3.1 (`adverse_model.py` → `ml_inference.hpp`):** Trains a 40-tree LightGBM classifier (`val_AUC = 0.8532`) on 10 side-symmetric microstructure features and flattens all trees into a cache-resident `std::array<FlatTreeNode, 2048>` structure (`max_abs_diff < 1e-6` vs. Python `predict_proba`).
- **Algo 3.2 (`volume_forecast.py`):** Models U-shaped intraday volume profiles with Bayesian pace shrinkage and dynamically updates Tier 1's remaining volume clock and urgency $\lambda_{\text{adj}}$ from inventory lag and realized volatility.

---

## Verified Benchmarks & TCA Results

Measured locally on Windows x64 (`g++ 16.2.0 -O3 -mstackrealign`, `rustc 1.100.1 --release`, `Python 3.12.10` via `python benchmarks/run_all_benchmarks.py`):

| Suite | Metric | Measured Result |
|---|---|---|
| **C++20 Unit Tests** (`cpp_unit_tests`) | Hot-path heap allocations (`operator new`) | **0 allocations** |
| **C++20 Native Layer 2 + ML** (`cpp_latency_bench`) | 200k ticks throughput / percentiles | **5.40 M ticks/sec** (`p50=100.0 ns`, `p95=200.0 ns`, `p99=300.0 ns`, `p99.9=600.0 ns`) |
| **Rust Native Layer 2** (`rust_latency_bench`) | 200k ticks throughput / percentiles | **6.74 M ticks/sec** (`p50=100.0 ns`, `p95=100.0 ns`, `p99=200.0 ns`, `p99.9=400.0 ns`) |
| **Python → `pybind11` (GIL released) + LightGBM** | 1,000,000 ticks | **1.33 M ticks/sec** (`0.7540 s`, `754.0 ns/tick`) |
| **Single-Tick Python ↔ `pybind11` Boundary** (`on_tick`) | 20k sampled calls | `p50=1100 ns`, `p95=1400 ns`, `p99=2000 ns`, `p99.9=5800 ns` |
| **Pure Layer 2 Head-to-Head (GIL released, 1M ticks)** | C++20 (`pybind11`) vs. Rust (`PyO3`) | **10.84 M ticks/sec** (`92.3 ns/tick`) vs. **11.72 M ticks/sec** (`85.3 ns/tick`) |
| **C++20 ↔ Rust Parity / Python ↔ C++20 ML Parity** | Numerical agreement | **`< 1e-12` (Layer 2)** / **`< 1e-6` (LightGBM trees)** |

![Latency and Throughput Summary](results/plots/latency_throughput_summary.png)

### Closed-Loop 3-Tier TCA Summary (`simulation/run_e2e.py`)

| Strategy | Fill % | IS vs Arrival (bps) | vs TWAP (bps) | Passive % | Dark % | Lit % | Adverse Markout (bps) |
|---|---:|---:|---:|---:|---:|---:|---:|
| TWAP + C++ SOR | 100.00 | 23.846 | -3.070 | 12.7 | 56.8 | 30.5 | 0.311 |
| VWAP + C++ SOR | 100.00 | 27.975 | 1.049 | 13.9 | 49.1 | 36.9 | 0.309 |
| Static AC + C++ SOR | 100.00 | 8.791 | -18.084 | 13.3 | 52.9 | 33.8 | 0.266 |
| **Dynamic AC + ML + C++ SOR** | **100.00** | **7.992** | **-18.881** | 10.7 | 54.3 | 35.0 | **0.241** |

![Almgren-Chriss Cost vs Risk Frontier](results/plots/tca_frontier.png)

### Live Market Feeds TCA Summary (`simulation/run_live_data.py`)

| Provider & Asset | Strategy | Fill % | IS vs Arrival (bps) | vs TWAP (bps) | Passive % | Dark % | Lit % |
|---|---|---:|---:|---:|---:|---:|---:|
| `yfinance` (`AAPL`) | TWAP + C++ SOR | 100.00 | 32.383 | 1.352 | 93.2 | 2.0 | 4.8 |
| `yfinance` (`AAPL`) | **Dynamic AC + ML + C++ SOR** | **100.00** | **28.468** | **-2.552** | 65.0 | 14.0 | 21.0 |
| `binance` (`BTCUSDT` L2) | TWAP + C++ SOR | 100.00 | 0.347 | -0.002 | 0.0 | 0.0 | 100.0 |
| `binance` (`BTCUSDT` L2) | **Dynamic AC + ML + C++ SOR** | **100.00** | **0.319** | **-0.030** | 0.0 | 0.0 | 100.0 |
| `alpha_vantage` (`IBM`) | TWAP + C++ SOR | 100.00 | 33.676 | -2.410 | 85.0 | 0.0 | 15.0 |
| `alpha_vantage` (`IBM`) | **Dynamic AC + ML + C++ SOR** | **100.00** | **17.678** | **-18.351** | 55.5 | 29.2 | 15.4 |

Full structured artifacts (JSON/CSV metrics, latency summary charts, and live market TCA plots) are saved in [`results/`](results/README.md).

---

## Live Market Data Feeds (`data_feeds/`)
- **No API key needed:** `yfinance` (`AAPL`), `BinancePublicFeed` (`BTCUSDT` live 5-level L2 order book depth + `aggTrades` + `1m/1d` klines), `AlphaVantageFeed` (`IBM` demo endpoint).
- **Optional API keys (auto-enabled when set):**
  - `APCA_API_KEY_ID` & `APCA_API_SECRET_KEY` for `AlpacaFeed`
  - `NASDAQ_DATA_LINK_API_KEY` (or `QUANDL_API_KEY`) for `NasdaqDataLinkFeed`
  - `ALPHAVANTAGE_API_KEY` for non-demo Alpha Vantage symbols

#include "../layer2_engine_cpp/execution_engine.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

using namespace micro_exec;

double percentile(std::vector<double>& sorted, double p) {
    if (sorted.empty()) {
        return 0.0;
    }
    const double idx = p * static_cast<double>(sorted.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(idx);
    const std::size_t hi = std::min(lo + 1, sorted.size() - 1);
    const double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

}  // namespace

int main() {
    ExecutionEngine engine{10'000'000.0};

    std::array<DarkPoolState, MAX_DARK_POOLS> darks{};
    darks[0] = DarkPoolState{101, true, 0.45, 0.002, 0.0002, 100.0, 100};
    darks[1] = DarkPoolState{102, true, 0.35, 0.005, 0.0003, 100.0, 100};
    darks[2] = DarkPoolState{103, true, 0.28, 0.012, 0.0002, 150.0, 100};
    engine.configure_dark_pools(darks, 3);

    std::array<LitVenueQuote, MAX_LIT_VENUES> lits{};
    lits[0] = LitVenueQuote{1, true, 99.98, 600.0, 100.02, 600.0, 0.0025, 45'000.0};
    lits[1] = LitVenueQuote{2, true, 99.98, 400.0, 100.02, 400.0, -0.0010, 95'000.0};
    lits[2] = LitVenueQuote{3, true, 99.98, 800.0, 100.02, 800.0, 0.0015, 65'000.0};
    lits[3] = LitVenueQuote{4, true, 99.98, 500.0, 100.02, 500.0, 0.0005, 120'000.0};
    engine.configure_lit_venues(lits, 4);

    constexpr std::size_t kWarmup = 10'000;
    constexpr std::size_t kIters = 200'000;
    std::vector<BookSnapshot> books(kIters);
    for (std::size_t i = 0; i < kIters; ++i) {
        BookSnapshot b{};
        b.timestamp_ns = 1'000'000'000ULL + i * 100'000ULL;
        b.quote_age_ns = 150'000ULL + (i % 10) * 50'000ULL;
        const double mid = 100.0 + 0.001 * static_cast<double>(i % 20);
        for (std::size_t lvl = 0; lvl < MAX_BOOK_LEVELS; ++lvl) {
            b.bid_px[lvl] = mid - 0.02 - 0.01 * static_cast<double>(lvl);
            b.ask_px[lvl] = mid + 0.02 + 0.01 * static_cast<double>(lvl);
            b.bid_sz[lvl] = 400.0 + static_cast<double>((i * 17 + lvl * 31) % 700);
            b.ask_sz[lvl] = 400.0 + static_cast<double>((i * 29 + lvl * 13) % 700);
        }
        b.recent_buy_vol = 1200.0 + static_cast<double>((i * 53) % 3000);
        b.recent_sell_vol = 1200.0 + static_cast<double>((i * 37) % 3000);
        b.queue_ahead = 250.0;
        b.bid_cancel_rate = 40.0 + static_cast<double>((i * 19) % 400);
        b.ask_cancel_rate = 40.0 + static_cast<double>((i * 23) % 400);
        books[i] = b;
    }

    // Warmup branch predictor and L1/L2 caches
    volatile double sink = 0.0;
    for (std::size_t i = 0; i < kWarmup; ++i) {
        const auto dec = engine.on_tick(books[i], Side::Buy, 500.0, 1'000'000'000ULL);
        sink += dec.micro.limit_price;
    }

    // Measure batched throughput and per-tick latency samples
    std::vector<double> latencies_ns;
    latencies_ns.reserve(kIters);

    const auto batch_t0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < kIters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        const auto dec = engine.on_tick(books[i], Side::Buy, 500.0, 500'000'000ULL);
        const auto t1 = std::chrono::steady_clock::now();
        sink += dec.micro.obi + dec.dark_plan.total_routed_qty + dec.lit_plan.total_allocated_qty;
        latencies_ns.push_back(
            static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()));
    }
    const auto batch_t1 = std::chrono::steady_clock::now();

    const double total_s = std::chrono::duration<double>(batch_t1 - batch_t0).count();
    std::sort(latencies_ns.begin(), latencies_ns.end());

    std::cout << std::fixed << std::setprecision(1);
    std::cout << "=== C++20 Layer 2 Micro-Execution + ML Inference Latency Benchmark ===\n";
    std::cout << "Iterations     : " << kIters << "\n";
    std::cout << "Throughput     : " << (static_cast<double>(kIters) / total_s) / 1e6 << " M ticks/sec\n";
    std::cout << "p50 latency    : " << percentile(latencies_ns, 0.50) << " ns\n";
    std::cout << "p95 latency    : " << percentile(latencies_ns, 0.95) << " ns\n";
    std::cout << "p99 latency    : " << percentile(latencies_ns, 0.99) << " ns\n";
    std::cout << "p99.9 latency  : " << percentile(latencies_ns, 0.999) << " ns\n";
    std::cout << "(sink=" << sink << ")\n";
    return 0;
}

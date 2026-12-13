#include "../layer2_engine_cpp/execution_engine.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <new>

namespace {

thread_local bool g_track_allocations = false;
thread_local std::size_t g_alloc_count = 0;

}  // namespace

void* operator new(std::size_t size) {
    if (g_track_allocations) {
        ++g_alloc_count;
    }
    if (void* ptr = std::malloc(size)) {
        return ptr;
    }
    throw std::bad_alloc{};
}

void operator delete(void* ptr) noexcept {
    std::free(ptr);
}

void operator delete(void* ptr, std::size_t) noexcept {
    std::free(ptr);
}

#define REQUIRE(cond)                                                                         \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::cerr << "FAILED: " << #cond << " at " << __FILE__ << ":" << __LINE__ << "\n"; \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

namespace {

using namespace micro_exec;

BookSnapshot make_balanced_book(double mid = 100.00, double half_spread = 0.02) {
    BookSnapshot b{};
    b.timestamp_ns = 1'000'000'000ULL;
    b.quote_age_ns = 250'000ULL;
    for (std::size_t i = 0; i < MAX_BOOK_LEVELS; ++i) {
        b.bid_px[i] = mid - half_spread - 0.01 * static_cast<double>(i);
        b.ask_px[i] = mid + half_spread + 0.01 * static_cast<double>(i);
        b.bid_sz[i] = 800.0;
        b.ask_sz[i] = 800.0;
    }
    b.recent_buy_vol = 2000.0;
    b.recent_sell_vol = 2200.0;
    b.queue_ahead = 200.0;
    b.bid_cancel_rate = 50.0;
    b.ask_cancel_rate = 50.0;
    return b;
}

void test_algo_2_1_passive_vs_crumbling() {
    MicroDecisionEngine engine{};
    const auto balanced = make_balanced_book();
    const auto dec1 = engine.evaluate(balanced, Side::Buy, 300.0, 5'000'000'000ULL);
    REQUIRE(std::abs(dec1.obi) < 1e-9);
    REQUIRE(dec1.p_fill > 0.5);
    REQUIRE(!dec1.crumbling_quote_triggered);
    REQUIRE(dec1.action == MicroAction::PostPassive);
    REQUIRE(std::abs(dec1.limit_price - balanced.bid_px[0]) < 1e-12);

    // Crumbling bid quote: L1 bid vanishes, sellers swarm, cancels spike on bid
    auto crumbling = balanced;
    crumbling.bid_sz[0] = 20.0;
    crumbling.ask_sz[0] = 2500.0;
    crumbling.ask_sz[1] = 2000.0;
    crumbling.bid_cancel_rate = 900.0;
    crumbling.ask_cancel_rate = 20.0;
    crumbling.recent_sell_vol = 8000.0;
    crumbling.recent_buy_vol = 200.0;

    const auto dec2 = engine.evaluate(crumbling, Side::Buy, 300.0, 5'000'000'000ULL);
    REQUIRE(dec2.obi < -0.45);
    REQUIRE(dec2.crumbling_quote_triggered);
    REQUIRE(dec2.action == MicroAction::RouteSOR);

    // Layer 3 adverse-selection prediction override
    MicroSignalPrediction ml_bad{0.85, 0.06, true};
    const auto dec3 = engine.evaluate(balanced, Side::Buy, 300.0, 5'000'000'000ULL, ml_bad);
    REQUIRE(dec3.crumbling_quote_triggered);
    REQUIRE(dec3.action == MicroAction::RouteSOR);
}

void test_algo_2_2_dark_scorer_and_mfq() {
    DarkPoolScorer scorer{};
    std::array<DarkPoolState, MAX_DARK_POOLS> pools{};
    pools[0] = DarkPoolState{101, true, 0.55, 0.002, 0.0005, 100.0, 50};  // clean, high fill
    pools[1] = DarkPoolState{102, true, 0.25, 0.035, 0.0010, 100.0, 50};  // toxic (tau > half_spread=0.02)
    pools[2] = DarkPoolState{103, true, 0.40, 0.004, 0.0005, 150.0, 50};  // moderate clean

    const double half_spread = 0.02;
    const double s0 = scorer.score_pool(pools[0], half_spread, 150, 0.1);
    const double s1 = scorer.score_pool(pools[1], half_spread, 150, 0.1);
    REQUIRE(s0 > 0.0);
    REQUIRE(s1 < 0.0);  // toxic dark pool must be excluded

    const auto plan = scorer.score_and_allocate(1000.0, half_spread, pools, 3, 0.1);
    REQUIRE(plan.count == 2);
    REQUIRE(plan.allocations[0].venue_id == 101);
    REQUIRE(plan.allocations[0].alloc_qty >= pools[0].min_fill_qty);
    REQUIRE(plan.allocations[1].venue_id == 103);
    REQUIRE(plan.allocations[1].alloc_qty >= pools[2].min_fill_qty);
    REQUIRE(std::abs(plan.total_routed_qty + plan.residual_qty - 1000.0) < 1e-9);

    // MFQ check: small aggressive slice below MFQ goes straight to lit residual
    const auto tiny_plan = scorer.score_and_allocate(50.0, half_spread, pools, 3, 0.1);
    REQUIRE(tiny_plan.count == 0);
    REQUIRE(std::abs(tiny_plan.residual_qty - 50.0) < 1e-9);
}

void test_algo_2_3_lit_sor_net_fee_and_latency_alignment() {
    LitSmartOrderRouter sor{};
    std::array<LitVenueQuote, MAX_LIT_VENUES> venues{};
    // Venue 1: cheapest gross ask 100.01, high taker fee 0.003 => net = 100.013, lat = 80 us
    venues[0] = LitVenueQuote{1, true, 99.99, 500.0, 100.01, 400.0, 0.0030, 80'000.0};
    // Venue 2: gross ask 100.012, inverted rebate -0.002 => net = 100.010 (BEST!), lat = 150 us
    venues[1] = LitVenueQuote{2, true, 99.99, 500.0, 100.012, 300.0, -0.0020, 150'000.0};
    // Venue 3: gross ask 100.015, fee 0.001 => net = 100.016, lat = 40 us
    venues[2] = LitVenueQuote{3, true, 99.99, 500.0, 100.015, 600.0, 0.0010, 40'000.0};

    const auto buy_plan = sor.allocate(800.0, Side::Buy, venues, 3);
    REQUIRE(buy_plan.count == 3);
    REQUIRE(buy_plan.allocations[0].venue_id == 2);
    REQUIRE(std::abs(buy_plan.allocations[0].alloc_qty - 300.0) < 1e-9);
    REQUIRE(buy_plan.allocations[1].venue_id == 1);
    REQUIRE(std::abs(buy_plan.allocations[1].alloc_qty - 400.0) < 1e-9);
    REQUIRE(buy_plan.allocations[2].venue_id == 3);
    REQUIRE(std::abs(buy_plan.allocations[2].alloc_qty - 100.0) < 1e-9);

    // Check simultaneous arrival alignment: L_max = 150_000 ns
    REQUIRE(std::abs(buy_plan.max_latency_ns - 150'000.0) < 1e-9);
    for (uint8_t i = 0; i < buy_plan.count; ++i) {
        const double arrival = buy_plan.allocations[i].ewma_latency_ns + buy_plan.allocations[i].release_delay_ns;
        REQUIRE(std::abs(arrival - buy_plan.max_latency_ns) < 1e-6);
    }

    // Verify Sell ranking uses P_bid - taker_fee descending
    venues[0].bid_px = 100.00;
    venues[0].taker_fee = 0.003;   // net = 99.997
    venues[1].bid_px = 99.999;
    venues[1].taker_fee = -0.002;  // net = 100.001 (BEST for sell!)
    const auto sell_plan = sor.allocate(300.0, Side::Sell, venues, 3);
    REQUIRE(sell_plan.allocations[0].venue_id == 2);
}

void test_algo_2_4_ewma_and_zero_alloc_hot_loop() {
    ExecutionEngine engine{5000.0};
    std::array<DarkPoolState, MAX_DARK_POOLS> darks{};
    darks[0] = DarkPoolState{201, true, 0.50, 0.001, 0.0002, 100.0, 10};
    darks[1] = DarkPoolState{202, true, 0.40, 0.005, 0.0002, 100.0, 10};
    engine.configure_dark_pools(darks, 2);

    std::array<LitVenueQuote, MAX_LIT_VENUES> lits{};
    lits[0] = LitVenueQuote{1, true, 99.98, 500.0, 100.02, 500.0, 0.0020, 60'000.0};
    lits[1] = LitVenueQuote{2, true, 99.98, 500.0, 100.02, 500.0, -0.0010, 110'000.0};
    engine.configure_lit_venues(lits, 2);

    // Pre-allocate book array outside hot path
    std::array<BookSnapshot, 256> books{};
    for (std::size_t i = 0; i < books.size(); ++i) {
        books[i] = make_balanced_book(100.0 + 0.001 * static_cast<double>(i % 5), 0.02);
        books[i].timestamp_ns = 1'000'000'000ULL + i * 1'000'000ULL;
        if (i % 4 == 0) {
            books[i].bid_sz[0] = 15.0;
            books[i].bid_cancel_rate = 1200.0;
            books[i].recent_sell_vol = 9000.0;
        }
    }
    std::array<FillEvent, 512> fills{};
    std::size_t fill_count = 0;

    g_alloc_count = 0;
    g_track_allocations = true;
    const auto batch = engine.execute_slice_ticks(
        books.data(),
        books.size(),
        Side::Buy,
        2000.0,
        300'000'000ULL,
        123ULL,
        fills.data(),
        fills.size(),
        &fill_count);
    g_track_allocations = false;

    REQUIRE(g_alloc_count == 0);
    REQUIRE(batch.ticks_processed > 0);
    REQUIRE(batch.slice_filled_qty > 0.0);
    REQUIRE(fill_count > 0);
    REQUIRE(std::abs(engine.telemetry().total_filled_qty - batch.slice_filled_qty) < 1e-6);
    REQUIRE(std::abs(engine.telemetry().remaining_qty - (5000.0 - batch.slice_filled_qty)) < 1e-6);
}

}  // namespace

int main() {
    test_algo_2_1_passive_vs_crumbling();
    test_algo_2_2_dark_scorer_and_mfq();
    test_algo_2_3_lit_sor_net_fee_and_latency_alignment();
    test_algo_2_4_ewma_and_zero_alloc_hot_loop();
    std::cout << "ALL C++20 LAYER 2 UNIT TESTS PASSED (0 hot-path heap allocations verified).\n";
    return 0;
}

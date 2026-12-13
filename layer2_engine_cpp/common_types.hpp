#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace micro_exec {

inline constexpr std::size_t MAX_BOOK_LEVELS = 5;
inline constexpr std::size_t MAX_DARK_POOLS = 6;
inline constexpr std::size_t MAX_LIT_VENUES = 8;
inline constexpr std::size_t NUM_ML_FEATURES = 10;

enum class Side : int8_t {
    Buy = 1,
    Sell = -1
};

enum class MicroAction : uint8_t {
    PostPassive = 0,
    RouteSOR = 1,
    Hold = 2
};

struct alignas(64) BookSnapshot {
    uint64_t timestamp_ns{0};
    uint64_t quote_age_ns{0};
    std::array<double, MAX_BOOK_LEVELS> bid_px{};
    std::array<double, MAX_BOOK_LEVELS> bid_sz{};
    std::array<double, MAX_BOOK_LEVELS> ask_px{};
    std::array<double, MAX_BOOK_LEVELS> ask_sz{};
    double recent_buy_vol{0.0};
    double recent_sell_vol{0.0};
    double queue_ahead{0.0};
    double bid_cancel_rate{0.0};
    double ask_cancel_rate{0.0};

    [[nodiscard]] constexpr double mid_price() const noexcept {
        return 0.5 * (bid_px[0] + ask_px[0]);
    }

    [[nodiscard]] constexpr double half_spread() const noexcept {
        const double hs = 0.5 * (ask_px[0] - bid_px[0]);
        return hs > 0.0 ? hs : 0.0;
    }

    [[nodiscard]] constexpr double spread_bps() const noexcept {
        const double mid = mid_price();
        return mid > 0.0 ? ((ask_px[0] - bid_px[0]) / mid) * 10000.0 : 0.0;
    }

    [[nodiscard]] constexpr double microprice() const noexcept {
        const double denom = bid_sz[0] + ask_sz[0];
        if (denom <= 0.0) {
            return mid_price();
        }
        return (bid_px[0] * ask_sz[0] + ask_px[0] * bid_sz[0]) / denom;
    }
};

struct MicroSignalPrediction {
    double adverse_prob{0.0};
    double predicted_adverse_move{0.0};
    bool valid{false};
};

struct MicroDecisionConfig {
    double obi_decay_alpha{0.55};
    double obi_queue_sensitivity{1.25};
    double crumbling_obi_threshold{0.45};
    double crumbling_bbo_ratio{0.25};
    double crumbling_cancel_ratio{2.5};
    double default_miss_cost_bps{3.0};
    double default_adverse_move_bps{1.5};
    double adverse_prob_trigger{0.62};
    double passive_edge_threshold{0.0};
    uint64_t force_cross_remaining_ns{1'000'000ULL};  // 1 ms remaining in macro slice
};

struct MicroDecisionResult {
    MicroAction action{MicroAction::Hold};
    double limit_price{0.0};
    double target_qty{0.0};
    double obi{0.0};
    double p_fill{0.0};
    double passive_ev{0.0};
    double cross_ev{0.0};
    bool crumbling_quote_triggered{false};
};

struct DarkPoolConfig {
    double ucb_exploration_c{0.35};
    double context_toxicity_weight{0.50};
    double default_min_fill_qty{100.0};
    double max_single_pool_frac{0.60};
};

struct DarkPoolState {
    uint16_t venue_id{0};
    bool active{false};
    double ewma_fill_prob{0.35};
    double ewma_toxicity{0.0};  // adverse post-fill drift in USD/share
    double fee_per_share{0.0};
    double min_fill_qty{100.0};
    uint64_t pull_count{1};
    double sim_true_fill_prob{-1.0};  // optional fixed market fill prob for closed-loop sim
};

struct DarkPoolPlanItem {
    uint16_t venue_id{0};
    uint8_t pool_index{0};
    double alloc_qty{0.0};
    double min_fill_qty{0.0};
    double score{0.0};
};

struct DarkPoolPlan {
    std::array<DarkPoolPlanItem, MAX_DARK_POOLS> allocations{};
    uint8_t count{0};
    double total_routed_qty{0.0};
    double residual_qty{0.0};
};

struct LitVenueQuote {
    uint16_t venue_id{0};
    bool active{false};
    double bid_px{0.0};
    double bid_sz{0.0};
    double ask_px{0.0};
    double ask_sz{0.0};
    double taker_fee{0.0};  // USD/share (>0 taker fee, <0 rebate)
    double ewma_latency_ns{50'000.0};
};

struct LitAllocationItem {
    uint16_t venue_id{0};
    uint8_t venue_index{0};
    double alloc_qty{0.0};
    double gross_price{0.0};
    double net_price{0.0};
    double taker_fee{0.0};
    double ewma_latency_ns{0.0};
    double release_delay_ns{0.0};
};

struct LitAllocationPlan {
    std::array<LitAllocationItem, MAX_LIT_VENUES> allocations{};
    uint8_t count{0};
    double total_allocated_qty{0.0};
    double unfilled_qty{0.0};
    double max_latency_ns{0.0};
    double expected_vwap{0.0};
    double expected_net_vwap{0.0};
};

struct OrderDecision {
    MicroDecisionResult micro{};
    DarkPoolPlan dark_plan{};
    LitAllocationPlan lit_plan{};
    double predicted_adverse_prob{0.0};
    double predicted_adverse_move{0.0};
};

struct FillEvent {
    uint16_t venue_id{0};
    bool is_dark{false};
    bool is_passive{false};
    bool rejected{false};
    Side side{Side::Buy};
    double sent_qty{0.0};
    double filled_qty{0.0};
    double fill_price{0.0};
    double mid_at_fill{0.0};
    double mid_after_markout{0.0};
    double observed_latency_ns{0.0};
    uint64_t timestamp_ns{0};
};

struct EwmaConfig {
    double alpha_latency{0.20};
    double alpha_fill_prob{0.15};
    double alpha_toxicity{0.20};
};

struct TelemetrySnapshot {
    double initial_parent_qty{0.0};
    double remaining_qty{0.0};
    double total_filled_qty{0.0};
    double passive_filled_qty{0.0};
    double dark_filled_qty{0.0};
    double lit_filled_qty{0.0};
    double notional_filled{0.0};
    double avg_fill_price{0.0};
    uint64_t total_decisions{0};
    uint64_t total_passive_posts{0};
    uint64_t total_dark_routes{0};
    uint64_t total_lit_routes{0};
    uint64_t total_crumbling_triggers{0};
    std::array<double, MAX_DARK_POOLS> dark_fill_probs{};
    std::array<double, MAX_DARK_POOLS> dark_toxicities{};
    std::array<double, MAX_LIT_VENUES> lit_latencies_ns{};
};

static_assert(std::is_trivially_copyable_v<BookSnapshot>, "BookSnapshot must be trivially copyable");
static_assert(std::is_trivially_copyable_v<MicroDecisionResult>, "MicroDecisionResult must be trivially copyable");
static_assert(std::is_trivially_copyable_v<DarkPoolPlan>, "DarkPoolPlan must be trivially copyable");
static_assert(std::is_trivially_copyable_v<LitAllocationPlan>, "LitAllocationPlan must be trivially copyable");
static_assert(std::is_trivially_copyable_v<OrderDecision>, "OrderDecision must be trivially copyable");
static_assert(std::is_trivially_copyable_v<FillEvent>, "FillEvent must be trivially copyable");

}  // namespace micro_exec

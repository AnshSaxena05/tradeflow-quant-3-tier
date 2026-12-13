#pragma once

#include "common_types.hpp"
#include "dark_scorer.hpp"
#include "lit_sor.hpp"
#include "micro_decision.hpp"
#include "telemetry_ewma.hpp"
#include "../layer3_ml_overlay/ml_inference.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace micro_exec {

struct EngineConfig {
    MicroDecisionConfig micro_cfg{};
    DarkPoolConfig dark_cfg{};
    EwmaConfig ewma_cfg{};
    bool enable_ml_overlay{true};
    double expected_dark_fill_haircut{1.0};  // 1.0 = pass residual assuming dark fills at ewma_fill_prob when pre-planning
};

/**
 * Unified Zero-Allocation Layer 2 Execution Engine.
 * Wires Algo 2.1 -> Algo 2.2 -> Algo 2.3 -> Algo 2.4 + Layer 3 C++20 ML Inference.
 */
class ExecutionEngine {
public:
    explicit ExecutionEngine(double parent_qty = 0.0, EngineConfig cfg = {}) noexcept
        : cfg_(cfg),
          micro_engine_(cfg.micro_cfg),
          dark_scorer_(cfg.dark_cfg),
          telemetry_(parent_qty, cfg.ewma_cfg) {}

    void reset(double parent_qty) noexcept {
        telemetry_.reset_parent_order(parent_qty);
        telemetry_.sync_venue_telemetry(dark_pools_, active_dark_count_, lit_venues_, active_lit_count_);
    }

    void configure_dark_pools(
        const std::array<DarkPoolState, MAX_DARK_POOLS>& pools,
        std::size_t count) noexcept {
        active_dark_count_ = std::min(count, MAX_DARK_POOLS);
        for (std::size_t i = 0; i < active_dark_count_; ++i) {
            dark_pools_[i] = pools[i];
        }
        telemetry_.sync_venue_telemetry(dark_pools_, active_dark_count_, lit_venues_, active_lit_count_);
    }

    void configure_lit_venues(
        const std::array<LitVenueQuote, MAX_LIT_VENUES>& venues,
        std::size_t count) noexcept {
        active_lit_count_ = std::min(count, MAX_LIT_VENUES);
        for (std::size_t i = 0; i < active_lit_count_; ++i) {
            lit_venues_[i] = venues[i];
        }
        telemetry_.sync_venue_telemetry(dark_pools_, active_dark_count_, lit_venues_, active_lit_count_);
    }

    void set_ml_enabled(bool enabled) noexcept { cfg_.enable_ml_overlay = enabled; }
    [[nodiscard]] bool ml_enabled() const noexcept { return cfg_.enable_ml_overlay; }

    [[nodiscard]] AdverseSelectionModel& ml_model() noexcept { return ml_model_; }
    [[nodiscard]] const AdverseSelectionModel& ml_model() const noexcept { return ml_model_; }

    /**
     * Single-tick decision across Algos 2.1 -> 2.2 -> 2.3 with zero heap allocations.
     * Note: If dark_plan routes qty > 0, lit_plan plans for the expected/immediate residual
     * (or caller can invoke route_lit_remainder() after receiving actual dark IOC responses).
     */
    [[nodiscard]] OrderDecision on_tick(
        const BookSnapshot& book,
        Side side,
        double slice_qty,
        uint64_t remaining_slice_ns) noexcept {
        OrderDecision decision{};

        const double capped_qty = std::min(std::max(0.0, slice_qty), telemetry_.remaining_qty());
        MicroSignalPrediction ml_pred{};
        if (cfg_.enable_ml_overlay) {
            ml_pred = ml_model_.predict(book, side);
            decision.predicted_adverse_prob = ml_pred.adverse_prob;
            decision.predicted_adverse_move = ml_pred.predicted_adverse_move;
        }

        decision.micro = micro_engine_.evaluate(book, side, capped_qty, remaining_slice_ns, ml_pred);

        if (decision.micro.action == MicroAction::RouteSOR && capped_qty > 0.0) {
            decision.dark_plan = dark_scorer_.score_and_allocate(
                capped_qty,
                book.half_spread(),
                dark_pools_,
                active_dark_count_,
                ml_pred.valid ? ml_pred.adverse_prob : 0.0);

            if (decision.dark_plan.residual_qty > 0.0) {
                decision.lit_plan = lit_sor_.allocate(
                    decision.dark_plan.residual_qty,
                    side,
                    lit_venues_,
                    active_lit_count_);
            }
        }

        telemetry_.record_decision(decision);
        return decision;
    }

    [[nodiscard]] LitAllocationPlan route_lit_remainder(double unfilled_dark_rem, Side side) const noexcept {
        return lit_sor_.allocate(unfilled_dark_rem, side, lit_venues_, active_lit_count_);
    }

    void on_fill(const FillEvent& ev) noexcept {
        telemetry_.on_fill(ev, dark_pools_, active_dark_count_, lit_venues_, active_lit_count_);
    }

    [[nodiscard]] const TelemetrySnapshot& telemetry() const noexcept {
        return telemetry_.snapshot();
    }

    [[nodiscard]] const std::array<DarkPoolState, MAX_DARK_POOLS>& dark_pools() const noexcept {
        return dark_pools_;
    }
    [[nodiscard]] std::size_t active_dark_count() const noexcept { return active_dark_count_; }

    [[nodiscard]] const std::array<LitVenueQuote, MAX_LIT_VENUES>& lit_venues() const noexcept {
        return lit_venues_;
    }
    [[nodiscard]] std::size_t active_lit_count() const noexcept { return active_lit_count_; }

    /**
     * High-throughput native tick-stream execution simulator (runs fully in C++ with GIL released).
     * Processes an array of BookSnapshots for a target slice and generates realistic passive/dark/lit fills
     * + Algo 2.4 telemetry updates with zero heap allocations inside the loop.
     */
    struct BatchSimResult {
        double slice_filled_qty{0.0};
        double slice_notional{0.0};
        double passive_filled_qty{0.0};
        double dark_filled_qty{0.0};
        double lit_filled_qty{0.0};
        uint64_t ticks_processed{0};
        uint64_t passive_posts{0};
        uint64_t sor_routes{0};
        uint64_t crumbling_triggers{0};
    };

    BatchSimResult execute_slice_ticks(
        const BookSnapshot* books,
        std::size_t num_books,
        Side side,
        double slice_qty,
        uint64_t slice_duration_ns,
        uint64_t rng_seed = 42ULL,
        FillEvent* out_fills = nullptr,
        std::size_t max_fills = 0,
        std::size_t* out_fill_count = nullptr,
        bool sync_lit_bbo_from_book = true) noexcept {
        BatchSimResult out{};
        if (out_fill_count) {
            *out_fill_count = 0;
        }
        if (!books || num_books == 0 || slice_qty <= 0.0 || telemetry_.remaining_qty() <= 0.0) {
            return out;
        }

        double slice_rem = std::min(slice_qty, telemetry_.remaining_qty());
        uint64_t state = rng_seed ^ 0x9E3779B97F4A7C15ULL;
        auto next_u01 = [&state]() noexcept -> double {
            // SplitMix64 deterministic fast PRNG (zero allocation)
            state += 0x9E3779B97F4A7C15ULL;
            uint64_t z = state;
            z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
            z = z ^ (z >> 31U);
            return static_cast<double>(z >> 11U) * (1.0 / 9007199254740992.0);
        };

        auto emit_fill = [&](const FillEvent& fev) noexcept {
            if (out_fills && out_fill_count && *out_fill_count < max_fills) {
                out_fills[(*out_fill_count)++] = fev;
            }
        };

        const uint64_t start_ts = books[0].timestamp_ns;
        for (std::size_t idx = 0; idx < num_books && slice_rem > 1e-9; ++idx) {
            const auto& book = books[idx];
            const uint64_t elapsed = (book.timestamp_ns >= start_ts) ? (book.timestamp_ns - start_ts) : 0ULL;
            const uint64_t rem_ns = (slice_duration_ns > elapsed) ? (slice_duration_ns - elapsed) : 0ULL;

            if (sync_lit_bbo_from_book) {
                for (std::size_t v = 0; v < active_lit_count_; ++v) {
                    lit_venues_[v].bid_px = book.bid_px[0];
                    lit_venues_[v].ask_px = book.ask_px[0];
                    const double frac = 0.25 + 0.15 * static_cast<double>(v % 3);
                    lit_venues_[v].bid_sz = std::max(10.0, book.bid_sz[0] * frac);
                    lit_venues_[v].ask_sz = std::max(10.0, book.ask_sz[0] * frac);
                }
            }

            const OrderDecision dec = on_tick(book, side, slice_rem, rem_ns);
            ++out.ticks_processed;
            if (dec.micro.crumbling_quote_triggered) {
                ++out.crumbling_triggers;
            }

            const double markout_mid = (idx + 1 < num_books) ? books[idx + 1].mid_price() : book.mid_price();

            if (dec.micro.action == MicroAction::PostPassive) {
                ++out.passive_posts;
                const double tick_fill_prob = std::clamp(dec.micro.p_fill * 0.12, 0.03, 0.35);
                if (next_u01() < tick_fill_prob) {
                    const double top_sz = (side == Side::Buy) ? book.bid_sz[0] : book.ask_sz[0];
                    const double fill_q = std::min(
                        slice_rem,
                        std::max(1.0, std::floor(std::min(slice_rem, std::max(75.0, 0.25 * top_sz)))));
                    FillEvent fev{};
                    fev.venue_id = (active_lit_count_ > 0) ? lit_venues_[0].venue_id : 1;
                    fev.is_dark = false;
                    fev.is_passive = true;
                    fev.side = side;
                    fev.sent_qty = slice_rem;
                    fev.filled_qty = fill_q;
                    fev.fill_price = dec.micro.limit_price;
                    fev.mid_at_fill = book.mid_price();
                    fev.mid_after_markout = markout_mid;
                    fev.timestamp_ns = book.timestamp_ns;
                    on_fill(fev);
                    emit_fill(fev);

                    slice_rem -= fill_q;
                    out.slice_filled_qty += fill_q;
                    out.passive_filled_qty += fill_q;
                    out.slice_notional += fill_q * fev.fill_price;
                }
            } else if (dec.micro.action == MicroAction::RouteSOR) {
                ++out.sor_routes;
                const bool final_tick = (idx + 1 == num_books) || (rem_ns <= cfg_.micro_cfg.force_cross_remaining_ns);
                double sor_rem = final_tick
                    ? slice_rem
                    : std::min(slice_rem, std::max(100.0, std::floor(0.25 * slice_qty)));
                const double mid = book.mid_price();

                // 1. Simulate Dark Pool executions first (Algo 2.2)
                for (uint8_t d = 0; d < dec.dark_plan.count && sor_rem > 1e-9; ++d) {
                    const auto& item = dec.dark_plan.allocations[d];
                    const auto& pool = dark_pools_[item.pool_index];
                    const double market_p = (pool.sim_true_fill_prob >= 0.0)
                        ? pool.sim_true_fill_prob
                        : pool.ewma_fill_prob;
                    const bool filled = (next_u01() < market_p);
                    const double filled_q = filled ? std::min(sor_rem, item.alloc_qty) : 0.0;

                    FillEvent dev{};
                    dev.venue_id = item.venue_id;
                    dev.is_dark = true;
                    dev.is_passive = false;
                    dev.rejected = !filled;
                    dev.side = side;
                    dev.sent_qty = item.alloc_qty;
                    dev.filled_qty = filled_q;
                    dev.fill_price = mid + static_cast<double>(static_cast<int8_t>(side)) * pool.fee_per_share;
                    dev.mid_at_fill = mid;
                    dev.mid_after_markout = markout_mid;
                    dev.timestamp_ns = book.timestamp_ns;
                    on_fill(dev);

                    if (filled_q > 0.0) {
                        emit_fill(dev);
                        sor_rem -= filled_q;
                        slice_rem -= filled_q;
                        out.slice_filled_qty += filled_q;
                        out.dark_filled_qty += filled_q;
                        out.slice_notional += filled_q * dev.fill_price;
                    }
                }

                // 2. Sweep unfilled remainder across Latency-Aligned Lit SOR (Algo 2.3)
                if (sor_rem > 1e-9) {
                    const LitAllocationPlan lit_plan = route_lit_remainder(sor_rem, side);
                    for (uint8_t l = 0; l < lit_plan.count && sor_rem > 1e-9; ++l) {
                        const auto& item = lit_plan.allocations[l];
                        const double fill_q = std::min(sor_rem, item.alloc_qty);
                        const double jitter = (next_u01() - 0.5) * 0.10 * item.ewma_latency_ns;

                        FillEvent lev{};
                        lev.venue_id = item.venue_id;
                        lev.is_dark = false;
                        lev.is_passive = false;
                        lev.side = side;
                        lev.sent_qty = item.alloc_qty;
                        lev.filled_qty = fill_q;
                        lev.fill_price = item.net_price;
                        lev.mid_at_fill = mid;
                        lev.mid_after_markout = markout_mid;
                        lev.observed_latency_ns = std::max(1000.0, item.ewma_latency_ns + jitter);
                        lev.timestamp_ns = book.timestamp_ns + static_cast<uint64_t>(lit_plan.max_latency_ns);
                        on_fill(lev);
                        emit_fill(lev);

                        sor_rem -= fill_q;
                        slice_rem -= fill_q;
                        out.slice_filled_qty += fill_q;
                        out.lit_filled_qty += fill_q;
                        out.slice_notional += fill_q * lev.fill_price;
                    }
                }
            }
        }
        return out;
    }

private:
    EngineConfig cfg_{};
    MicroDecisionEngine micro_engine_{};
    DarkPoolScorer dark_scorer_{};
    LitSmartOrderRouter lit_sor_{};
    TelemetryEwmaUpdater telemetry_{};
    AdverseSelectionModel ml_model_{};
    std::array<DarkPoolState, MAX_DARK_POOLS> dark_pools_{};
    std::size_t active_dark_count_{0};
    std::array<LitVenueQuote, MAX_LIT_VENUES> lit_venues_{};
    std::size_t active_lit_count_{0};
};

}  // namespace micro_exec

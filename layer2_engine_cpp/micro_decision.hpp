#pragma once

#include "common_types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace micro_exec {

/**
 * Algo 2.1: Multi-level OBI + Queue-aware Passive Fill Probability + Crumbling-Quote Trigger.
 * Pure, zero-allocation C++20 decision engine operating on nanosecond-to-millisecond ticks.
 */
class MicroDecisionEngine {
public:
    explicit MicroDecisionEngine(MicroDecisionConfig config = {}) noexcept
        : config_(config) {
        for (std::size_t i = 0; i < MAX_BOOK_LEVELS; ++i) {
            level_weights_[i] = std::exp(-config_.obi_decay_alpha * static_cast<double>(i));
        }
    }

    [[nodiscard]] const MicroDecisionConfig& config() const noexcept { return config_; }

    void set_config(const MicroDecisionConfig& cfg) noexcept {
        config_ = cfg;
        for (std::size_t i = 0; i < MAX_BOOK_LEVELS; ++i) {
            level_weights_[i] = std::exp(-config_.obi_decay_alpha * static_cast<double>(i));
        }
    }

    [[nodiscard]] double compute_obi(const BookSnapshot& book) const noexcept {
        double bid_weighted = 0.0;
        double ask_weighted = 0.0;
        for (std::size_t i = 0; i < MAX_BOOK_LEVELS; ++i) {
            const double w = level_weights_[i];
            bid_weighted += w * std::max(0.0, book.bid_sz[i]);
            ask_weighted += w * std::max(0.0, book.ask_sz[i]);
        }
        const double denom = bid_weighted + ask_weighted;
        if (denom <= 1e-12) {
            return 0.0;
        }
        return (bid_weighted - ask_weighted) / denom;
    }

    [[nodiscard]] double estimate_queue_fill_prob(
        const BookSnapshot& book,
        Side side,
        double slice_qty,
        uint64_t remaining_slice_ns,
        double obi) const noexcept {
        if (slice_qty <= 0.0 || remaining_slice_ns == 0) {
            return 0.0;
        }

        const double dt_sec = static_cast<double>(remaining_slice_ns) * 1e-9;
        // For Buy passive bid, aggressive sellers hitting the bid + ahead-of-us bid cancels deplete queue.
        const double opp_trade_flow = (side == Side::Buy) ? book.recent_sell_vol : book.recent_buy_vol;
        const double own_cancel_rate = (side == Side::Buy) ? book.bid_cancel_rate : book.ask_cancel_rate;
        const double top_size = (side == Side::Buy) ? book.bid_sz[0] : book.ask_sz[0];

        const double queue_ahead = (book.queue_ahead > 0.0) ? book.queue_ahead : 0.5 * std::max(0.0, top_size);
        const double side_obi = (side == Side::Buy) ? obi : -obi;
        const double obi_modulator = std::exp(-config_.obi_queue_sensitivity * side_obi);

        const double base_depletion_rate = std::max(1.0, opp_trade_flow + 0.5 * std::max(0.0, own_cancel_rate));
        const double expected_depletion = base_depletion_rate * std::max(0.001, dt_sec) * obi_modulator;
        const double effective_queue = std::max(1.0, queue_ahead + 0.5 * slice_qty);

        const double p = 1.0 - std::exp(-expected_depletion / effective_queue);
        return std::clamp(p, 0.0, 1.0);
    }

    [[nodiscard]] bool detect_crumbling_quote(
        const BookSnapshot& book,
        Side side,
        double obi,
        const MicroSignalPrediction& ml_pred) const noexcept {
        // 1. Layer 3 adverse-selection classifier override
        if (ml_pred.valid && ml_pred.adverse_prob >= config_.adverse_prob_trigger) {
            return true;
        }

        // 2. Top-of-book thinning relative to deeper own-side depth
        const auto& own_sz = (side == Side::Buy) ? book.bid_sz : book.ask_sz;
        double deeper_avg = 0.0;
        for (std::size_t i = 1; i < MAX_BOOK_LEVELS; ++i) {
            deeper_avg += std::max(0.0, own_sz[i]);
        }
        deeper_avg /= static_cast<double>(MAX_BOOK_LEVELS - 1);
        const bool bbo_thinning = (deeper_avg > 1e-6) && (own_sz[0] < config_.crumbling_bbo_ratio * deeper_avg);

        // 3. Cancel burst & toxic trade flow against our passive side
        const double own_cancel = (side == Side::Buy) ? book.bid_cancel_rate : book.ask_cancel_rate;
        const double opp_cancel = (side == Side::Buy) ? book.ask_cancel_rate : book.bid_cancel_rate;
        const bool cancel_spike = own_cancel > config_.crumbling_cancel_ratio * std::max(1.0, opp_cancel);

        // For Buy passive bid: crumbling downward => obi << 0; for Sell passive ask: obi >> 0
        const double toxic_obi = (side == Side::Buy) ? -obi : obi;
        const bool toxic_pressure = toxic_obi >= config_.crumbling_obi_threshold;

        return (bbo_thinning && (cancel_spike || toxic_pressure)) || (cancel_spike && toxic_pressure);
    }

    [[nodiscard]] MicroDecisionResult evaluate(
        const BookSnapshot& book,
        Side side,
        double slice_qty,
        uint64_t remaining_slice_ns,
        const MicroSignalPrediction& ml_pred = {}) const noexcept {
        MicroDecisionResult res{};
        res.target_qty = slice_qty;

        if (slice_qty <= 0.0 || book.bid_px[0] <= 0.0 || book.ask_px[0] <= 0.0) {
            res.action = MicroAction::Hold;
            return res;
        }

        const double mid = book.mid_price();
        const double half_spread = book.half_spread();
        const double obi = compute_obi(book);
        const double p_fill = estimate_queue_fill_prob(book, side, slice_qty, remaining_slice_ns, obi);
        const bool crumbling = detect_crumbling_quote(book, side, obi, ml_pred);

        res.obi = obi;
        res.p_fill = p_fill;
        res.crumbling_quote_triggered = crumbling;

        const double base_miss_cost = mid * (config_.default_miss_cost_bps * 1e-4);
        const double base_adv_move = mid * (config_.default_adverse_move_bps * 1e-4);

        const double adverse_move = ml_pred.valid
            ? std::max(0.0, ml_pred.predicted_adverse_move)
            : (crumbling ? 2.5 * base_adv_move : base_adv_move);

        // If quote is crumbling or slice deadline is imminent, miss cost escalates.
        const double urgency_mult = (remaining_slice_ns <= config_.force_cross_remaining_ns)
            ? 4.0
            : (crumbling ? 2.0 : 1.0);
        const double miss_cost = base_miss_cost * urgency_mult;

        // Expected edge per share relative to current mid:
        // Passive captures +half_spread if filled (less adverse selection), pays miss_cost if unfilled.
        const double passive_ev = p_fill * (half_spread - adverse_move) - (1.0 - p_fill) * miss_cost;
        // Crossing pays half_spread immediately with zero miss cost.
        const double cross_ev = -half_spread;

        res.passive_ev = passive_ev;
        res.cross_ev = cross_ev;

        const bool force_cross = (remaining_slice_ns <= config_.force_cross_remaining_ns) || crumbling;
        if (!force_cross && (passive_ev - cross_ev) > config_.passive_edge_threshold) {
            res.action = MicroAction::PostPassive;
            res.limit_price = (side == Side::Buy) ? book.bid_px[0] : book.ask_px[0];
        } else {
            res.action = MicroAction::RouteSOR;
            res.limit_price = (side == Side::Buy) ? book.ask_px[0] : book.bid_px[0];
        }

        return res;
    }

private:
    MicroDecisionConfig config_{};
    std::array<double, MAX_BOOK_LEVELS> level_weights_{};
};

}  // namespace micro_exec

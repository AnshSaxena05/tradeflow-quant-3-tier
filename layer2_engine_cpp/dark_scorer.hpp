#pragma once

#include "common_types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace micro_exec {

/**
 * Algo 2.2: Dark-Pool Toxicity Scorer / Contextual Multi-Armed Bandit (CMAB).
 * Ranks dark pools by expected midpoint savings minus EWMA toxicity + scale-invariant UCB bonus,
 * routing only to positive-score pools above Minimum Fill Quantity (MFQ).
 */
class DarkPoolScorer {
public:
    explicit DarkPoolScorer(DarkPoolConfig config = {}) noexcept : config_(config) {}

    [[nodiscard]] const DarkPoolConfig& config() const noexcept { return config_; }

    void set_config(const DarkPoolConfig& cfg) noexcept { config_ = cfg; }

    [[nodiscard]] double score_pool(
        const DarkPoolState& pool,
        double half_spread,
        uint64_t total_pulls,
        double adverse_prob = 0.0) const noexcept {
        if (!pool.active || half_spread <= 0.0) {
            return -1e9;
        }
        const double ctx_scale = 1.0 + config_.context_toxicity_weight * std::clamp(adverse_prob, 0.0, 1.0);
        const double net_midpoint_edge = half_spread - (ctx_scale * std::max(0.0, pool.ewma_toxicity));
        const double expected_gain = std::clamp(pool.ewma_fill_prob, 0.0, 1.0) * net_midpoint_edge - pool.fee_per_share;

        const double n_tot = static_cast<double>(std::max<uint64_t>(2ULL, total_pulls));
        const double n_pool = static_cast<double>(std::max<uint64_t>(1ULL, pool.pull_count));
        const double ucb_bonus = config_.ucb_exploration_c * half_spread * std::sqrt(std::log(n_tot) / n_pool);

        return expected_gain + ucb_bonus;
    }

    [[nodiscard]] DarkPoolPlan score_and_allocate(
        double aggressive_qty,
        double half_spread,
        const std::array<DarkPoolState, MAX_DARK_POOLS>& pools,
        std::size_t active_pool_count,
        double adverse_prob = 0.0) const noexcept {
        DarkPoolPlan plan{};
        if (aggressive_qty <= 0.0 || active_pool_count == 0) {
            plan.residual_qty = std::max(0.0, aggressive_qty);
            return plan;
        }

        const std::size_t n_pools = std::min(active_pool_count, MAX_DARK_POOLS);
        uint64_t total_pulls = 0;
        for (std::size_t i = 0; i < n_pools; ++i) {
            if (pools[i].active) {
                total_pulls += std::max<uint64_t>(1ULL, pools[i].pull_count);
            }
        }

        struct Candidate {
            uint8_t idx;
            double score;
        };
        std::array<Candidate, MAX_DARK_POOLS> positive{};
        std::size_t pos_count = 0;
        double score_sum = 0.0;

        for (std::size_t i = 0; i < n_pools; ++i) {
            const double s = score_pool(pools[i], half_spread, total_pulls, adverse_prob);
            if (s > 0.0) {
                positive[pos_count++] = Candidate{static_cast<uint8_t>(i), s};
                score_sum += s;
            }
        }

        if (pos_count == 0 || score_sum <= 1e-12) {
            plan.residual_qty = aggressive_qty;
            return plan;
        }

        // Insertion sort descending by Score_d (zero allocations, n <= 6)
        for (std::size_t i = 1; i < pos_count; ++i) {
            const Candidate key = positive[i];
            std::size_t j = i;
            while (j > 0 && positive[j - 1].score < key.score) {
                positive[j] = positive[j - 1];
                --j;
            }
            positive[j] = key;
        }

        double remaining = aggressive_qty;
        for (std::size_t k = 0; k < pos_count && remaining > 1e-9; ++k) {
            const uint8_t idx = positive[k].idx;
            const auto& pool = pools[idx];
            const double mfq = std::max(1.0, pool.min_fill_qty > 0.0 ? pool.min_fill_qty : config_.default_min_fill_qty);
            if (remaining < mfq) {
                continue;
            }

            const double weight = positive[k].score / score_sum;
            double desired = std::floor(aggressive_qty * weight);
            const double max_cap = std::floor(aggressive_qty * config_.max_single_pool_frac);
            if (max_cap >= mfq) {
                desired = std::min(desired, max_cap);
            }
            // Ensure minimum fill quantity or take remaining if close
            desired = std::max(desired, mfq);
            desired = std::min(desired, std::floor(remaining));
            if (desired < mfq) {
                continue;
            }

            plan.allocations[plan.count++] = DarkPoolPlanItem{
                pool.venue_id,
                idx,
                desired,
                mfq,
                positive[k].score
            };
            plan.total_routed_qty += desired;
            remaining -= desired;
        }

        plan.residual_qty = std::max(0.0, remaining);
        return plan;
    }

private:
    DarkPoolConfig config_{};
};

}  // namespace micro_exec

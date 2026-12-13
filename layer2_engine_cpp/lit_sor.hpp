#pragma once

#include "common_types.hpp"

#include <algorithm>
#include <array>
#include <cstdint>

namespace micro_exec {

/**
 * Algo 2.3: Net-of-Fee Greedy Allocator & Latency-Aligned Lit SOR.
 * Ranks venues by effective net price (Buy: P_ask + f_i ascending; Sell: P_bid - f_i descending)
 * and computes staggered release delays delta_t_i = L_max - L_hat_i so all IOC sweeps land simultaneously.
 */
class LitSmartOrderRouter {
public:
    [[nodiscard]] LitAllocationPlan allocate(
        double remaining_qty,
        Side side,
        const std::array<LitVenueQuote, MAX_LIT_VENUES>& venues,
        std::size_t active_venue_count) const noexcept {
        LitAllocationPlan plan{};
        if (remaining_qty <= 0.0 || active_venue_count == 0) {
            plan.unfilled_qty = std::max(0.0, remaining_qty);
            return plan;
        }

        const std::size_t n_venues = std::min(active_venue_count, MAX_LIT_VENUES);

        struct RankedVenue {
            uint8_t idx;
            double gross_price;
            double net_price;
            double visible_qty;
            double taker_fee;
            double latency_ns;
        };

        std::array<RankedVenue, MAX_LIT_VENUES> ranked{};
        std::size_t valid_count = 0;

        for (std::size_t i = 0; i < n_venues; ++i) {
            const auto& v = venues[i];
            if (!v.active) {
                continue;
            }
            const double px = (side == Side::Buy) ? v.ask_px : v.bid_px;
            const double sz = (side == Side::Buy) ? v.ask_sz : v.bid_sz;
            if (px <= 0.0 || sz <= 0.0) {
                continue;
            }
            const double net_px = (side == Side::Buy) ? (px + v.taker_fee) : (px - v.taker_fee);
            ranked[valid_count++] = RankedVenue{
                static_cast<uint8_t>(i),
                px,
                net_px,
                sz,
                v.taker_fee,
                std::max(0.0, v.ewma_latency_ns)
            };
        }

        if (valid_count == 0) {
            plan.unfilled_qty = remaining_qty;
            return plan;
        }

        auto is_better = [side](const RankedVenue& a, const RankedVenue& b) noexcept {
            if (side == Side::Buy) {
                if (a.net_price != b.net_price) {
                    return a.net_price < b.net_price;
                }
            } else {
                if (a.net_price != b.net_price) {
                    return a.net_price > b.net_price;
                }
            }
            if (a.latency_ns != b.latency_ns) {
                return a.latency_ns < b.latency_ns;
            }
            return a.visible_qty > b.visible_qty;
        };

        // Zero-allocation insertion sort (valid_count <= 8)
        for (std::size_t i = 1; i < valid_count; ++i) {
            const RankedVenue key = ranked[i];
            std::size_t j = i;
            while (j > 0 && is_better(key, ranked[j - 1])) {
                ranked[j] = ranked[j - 1];
                --j;
            }
            ranked[j] = key;
        }

        double rem = remaining_qty;
        double gross_notional = 0.0;
        double net_notional = 0.0;
        double max_lat = 0.0;

        for (std::size_t k = 0; k < valid_count && rem > 1e-9; ++k) {
            const auto& r = ranked[k];
            const double alloc = std::min(rem, r.visible_qty);
            if (alloc <= 0.0) {
                continue;
            }
            plan.allocations[plan.count++] = LitAllocationItem{
                venues[r.idx].venue_id,
                r.idx,
                alloc,
                r.gross_price,
                r.net_price,
                r.taker_fee,
                r.latency_ns,
                0.0
            };
            plan.total_allocated_qty += alloc;
            gross_notional += alloc * r.gross_price;
            net_notional += alloc * r.net_price;
            if (r.latency_ns > max_lat) {
                max_lat = r.latency_ns;
            }
            rem -= alloc;
        }

        plan.max_latency_ns = max_lat;
        plan.unfilled_qty = std::max(0.0, rem);
        if (plan.total_allocated_qty > 0.0) {
            plan.expected_vwap = gross_notional / plan.total_allocated_qty;
            plan.expected_net_vwap = net_notional / plan.total_allocated_qty;
        }

        // Compute simultaneous-arrival release delays: delta_t_i = L_max - L_hat_i
        for (uint8_t i = 0; i < plan.count; ++i) {
            plan.allocations[i].release_delay_ns = std::max(0.0, max_lat - plan.allocations[i].ewma_latency_ns);
        }

        return plan;
    }
};

}  // namespace micro_exec

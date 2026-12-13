#pragma once

#include "common_types.hpp"

#include <algorithm>
#include <array>
#include <cstdint>

namespace micro_exec {

/**
 * Algo 2.4: O(1) Live Fill & Telemetry EWMA Updater.
 * Updates per-venue wire latency L_hat_i, dark fill prob p_hat_d, toxicity tau_hat_d,
 * and live inventory telemetry reported back to Layer 1.
 */
class TelemetryEwmaUpdater {
public:
    explicit TelemetryEwmaUpdater(double parent_qty = 0.0, EwmaConfig cfg = {}) noexcept
        : cfg_(cfg) {
        telemetry_.initial_parent_qty = std::max(0.0, parent_qty);
        telemetry_.remaining_qty = std::max(0.0, parent_qty);
    }

    void reset_parent_order(double parent_qty) noexcept {
        telemetry_.initial_parent_qty = std::max(0.0, parent_qty);
        telemetry_.remaining_qty = std::max(0.0, parent_qty);
        telemetry_.total_filled_qty = 0.0;
        telemetry_.passive_filled_qty = 0.0;
        telemetry_.dark_filled_qty = 0.0;
        telemetry_.lit_filled_qty = 0.0;
        telemetry_.notional_filled = 0.0;
        telemetry_.avg_fill_price = 0.0;
        telemetry_.total_decisions = 0;
        telemetry_.total_passive_posts = 0;
        telemetry_.total_dark_routes = 0;
        telemetry_.total_lit_routes = 0;
        telemetry_.total_crumbling_triggers = 0;
    }

    void record_decision(const OrderDecision& decision) noexcept {
        ++telemetry_.total_decisions;
        if (decision.micro.crumbling_quote_triggered) {
            ++telemetry_.total_crumbling_triggers;
        }
        if (decision.micro.action == MicroAction::PostPassive) {
            ++telemetry_.total_passive_posts;
        } else if (decision.micro.action == MicroAction::RouteSOR) {
            if (decision.dark_plan.count > 0) {
                ++telemetry_.total_dark_routes;
            }
            if (decision.lit_plan.count > 0) {
                ++telemetry_.total_lit_routes;
            }
        }
    }

    void update_lit_latency(
        std::array<LitVenueQuote, MAX_LIT_VENUES>& venues,
        std::size_t active_venue_count,
        uint16_t venue_id,
        double observed_latency_ns) noexcept {
        if (observed_latency_ns <= 0.0) {
            return;
        }
        const std::size_t n = std::min(active_venue_count, MAX_LIT_VENUES);
        for (std::size_t i = 0; i < n; ++i) {
            if (venues[i].venue_id == venue_id) {
                const double a = cfg_.alpha_latency;
                venues[i].ewma_latency_ns = (1.0 - a) * venues[i].ewma_latency_ns + a * observed_latency_ns;
                telemetry_.lit_latencies_ns[i] = venues[i].ewma_latency_ns;
                return;
            }
        }
    }

    void update_dark_telemetry(
        std::array<DarkPoolState, MAX_DARK_POOLS>& pools,
        std::size_t active_pool_count,
        const FillEvent& ev) noexcept {
        const std::size_t n = std::min(active_pool_count, MAX_DARK_POOLS);
        for (std::size_t i = 0; i < n; ++i) {
            if (pools[i].venue_id == ev.venue_id) {
                ++pools[i].pull_count;
                const double fill_obs = (!ev.rejected && ev.sent_qty > 0.0)
                    ? std::clamp(ev.filled_qty / ev.sent_qty, 0.0, 1.0)
                    : 0.0;
                const double ap = cfg_.alpha_fill_prob;
                pools[i].ewma_fill_prob = (1.0 - ap) * pools[i].ewma_fill_prob + ap * fill_obs;

                if (ev.filled_qty > 0.0 && ev.mid_at_fill > 0.0 && ev.mid_after_markout > 0.0) {
                    const double signed_dir = static_cast<double>(static_cast<int8_t>(ev.side));
                    // Adverse selection occurs when post-fill mid moves opposite to our trade direction
                    const double adverse_drift = std::max(0.0, -signed_dir * (ev.mid_after_markout - ev.mid_at_fill));
                    const double at = cfg_.alpha_toxicity;
                    pools[i].ewma_toxicity = (1.0 - at) * pools[i].ewma_toxicity + at * adverse_drift;
                }
                telemetry_.dark_fill_probs[i] = pools[i].ewma_fill_prob;
                telemetry_.dark_toxicities[i] = pools[i].ewma_toxicity;
                return;
            }
        }
    }

    void on_fill(
        const FillEvent& ev,
        std::array<DarkPoolState, MAX_DARK_POOLS>& dark_pools,
        std::size_t active_dark_count,
        std::array<LitVenueQuote, MAX_LIT_VENUES>& lit_venues,
        std::size_t active_lit_count) noexcept {
        if (ev.is_dark) {
            update_dark_telemetry(dark_pools, active_dark_count, ev);
        } else if (ev.observed_latency_ns > 0.0) {
            update_lit_latency(lit_venues, active_lit_count, ev.venue_id, ev.observed_latency_ns);
        }

        if (ev.rejected || ev.filled_qty <= 0.0) {
            return;
        }

        const double qty = ev.filled_qty;
        telemetry_.total_filled_qty += qty;
        telemetry_.remaining_qty = std::max(0.0, telemetry_.remaining_qty - qty);
        telemetry_.notional_filled += qty * ev.fill_price;
        if (telemetry_.total_filled_qty > 0.0) {
            telemetry_.avg_fill_price = telemetry_.notional_filled / telemetry_.total_filled_qty;
        }

        if (ev.is_dark) {
            telemetry_.dark_filled_qty += qty;
        } else if (ev.is_passive) {
            telemetry_.passive_filled_qty += qty;
        } else {
            telemetry_.lit_filled_qty += qty;
        }
    }

    void sync_venue_telemetry(
        const std::array<DarkPoolState, MAX_DARK_POOLS>& dark_pools,
        std::size_t active_dark_count,
        const std::array<LitVenueQuote, MAX_LIT_VENUES>& lit_venues,
        std::size_t active_lit_count) noexcept {
        const std::size_t nd = std::min(active_dark_count, MAX_DARK_POOLS);
        for (std::size_t i = 0; i < nd; ++i) {
            telemetry_.dark_fill_probs[i] = dark_pools[i].ewma_fill_prob;
            telemetry_.dark_toxicities[i] = dark_pools[i].ewma_toxicity;
        }
        const std::size_t nl = std::min(active_lit_count, MAX_LIT_VENUES);
        for (std::size_t i = 0; i < nl; ++i) {
            telemetry_.lit_latencies_ns[i] = lit_venues[i].ewma_latency_ns;
        }
    }

    [[nodiscard]] const TelemetrySnapshot& snapshot() const noexcept { return telemetry_; }
    [[nodiscard]] double remaining_qty() const noexcept { return telemetry_.remaining_qty; }

private:
    EwmaConfig cfg_{};
    TelemetrySnapshot telemetry_{};
};

}  // namespace micro_exec

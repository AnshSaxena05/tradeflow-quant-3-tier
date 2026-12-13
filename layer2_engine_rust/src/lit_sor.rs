#![forbid(unsafe_code)]

use crate::types::{LitAllocationItem, LitAllocationPlan, LitVenueQuote, Side, MAX_LIT_VENUES};

/// Algo 2.3: Net-of-Fee Greedy Allocator & Latency-Aligned Lit SOR in zero-alloc Rust.
#[derive(Debug, Clone, Copy, Default)]
pub struct LitSmartOrderRouter;

impl LitSmartOrderRouter {
    #[inline]
    pub fn allocate(
        &self,
        remaining_qty: f64,
        side: Side,
        venues: &[LitVenueQuote; MAX_LIT_VENUES],
        active_venue_count: usize,
    ) -> LitAllocationPlan {
        let mut plan = LitAllocationPlan::default();
        if remaining_qty <= 0.0 || active_venue_count == 0 {
            plan.unfilled_qty = remaining_qty.max(0.0);
            return plan;
        }

        let n_venues = active_venue_count.min(MAX_LIT_VENUES);

        #[derive(Clone, Copy, Default)]
        struct RankedVenue {
            idx: u8,
            gross_price: f64,
            net_price: f64,
            visible_qty: f64,
            taker_fee: f64,
            latency_ns: f64,
        }

        let mut ranked = [RankedVenue::default(); MAX_LIT_VENUES];
        let mut valid_count = 0usize;

        for (i, v) in venues.iter().take(n_venues).enumerate() {
            if !v.active {
                continue;
            }
            let (px, sz, net_px) = match side {
                Side::Buy => (v.ask_px, v.ask_sz, v.ask_px + v.taker_fee),
                Side::Sell => (v.bid_px, v.bid_sz, v.bid_px - v.taker_fee),
            };
            if px <= 0.0 || sz <= 0.0 {
                continue;
            }
            ranked[valid_count] = RankedVenue {
                idx: i as u8,
                gross_price: px,
                net_price: net_px,
                visible_qty: sz,
                taker_fee: v.taker_fee,
                latency_ns: v.ewma_latency_ns.max(0.0),
            };
            valid_count += 1;
        }

        if valid_count == 0 {
            plan.unfilled_qty = remaining_qty;
            return plan;
        }

        let is_better = |a: &RankedVenue, b: &RankedVenue| -> bool {
            match side {
                Side::Buy => {
                    if a.net_price != b.net_price {
                        return a.net_price < b.net_price;
                    }
                }
                Side::Sell => {
                    if a.net_price != b.net_price {
                        return a.net_price > b.net_price;
                    }
                }
            }
            if a.latency_ns != b.latency_ns {
                return a.latency_ns < b.latency_ns;
            }
            a.visible_qty > b.visible_qty
        };

        for i in 1..valid_count {
            let key = ranked[i];
            let mut j = i;
            while j > 0 && is_better(&key, &ranked[j - 1]) {
                ranked[j] = ranked[j - 1];
                j -= 1;
            }
            ranked[j] = key;
        }

        let mut rem = remaining_qty;
        let mut gross_notional = 0.0;
        let mut net_notional = 0.0;
        let mut max_lat = 0.0_f64;

        for r in ranked.iter().take(valid_count) {
            if rem <= 1e-9 {
                break;
            }
            let alloc = rem.min(r.visible_qty);
            if alloc <= 0.0 {
                continue;
            }
            plan.allocations[plan.count] = LitAllocationItem {
                venue_id: venues[r.idx as usize].venue_id,
                venue_index: r.idx,
                alloc_qty: alloc,
                gross_price: r.gross_price,
                net_price: r.net_price,
                taker_fee: r.taker_fee,
                ewma_latency_ns: r.latency_ns,
                release_delay_ns: 0.0,
            };
            plan.count += 1;
            plan.total_allocated_qty += alloc;
            gross_notional += alloc * r.gross_price;
            net_notional += alloc * r.net_price;
            if r.latency_ns > max_lat {
                max_lat = r.latency_ns;
            }
            rem -= alloc;
        }

        plan.max_latency_ns = max_lat;
        plan.unfilled_qty = rem.max(0.0);
        if plan.total_allocated_qty > 0.0 {
            plan.expected_vwap = gross_notional / plan.total_allocated_qty;
            plan.expected_net_vwap = net_notional / plan.total_allocated_qty;
        }

        for item in plan.allocations.iter_mut().take(plan.count) {
            item.release_delay_ns = (max_lat - item.ewma_latency_ns).max(0.0);
        }

        plan
    }
}

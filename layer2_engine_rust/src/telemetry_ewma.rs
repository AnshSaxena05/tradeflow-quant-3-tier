#![forbid(unsafe_code)]

use crate::types::{
    DarkPoolState, EwmaConfig, FillEvent, LitVenueQuote, MicroAction, OrderDecision, Side,
    TelemetrySnapshot, MAX_DARK_POOLS, MAX_LIT_VENUES,
};

/// Algo 2.4: O(1) Live Fill & Telemetry EWMA Updater in zero-alloc Rust.
#[derive(Debug, Clone)]
pub struct TelemetryEwmaUpdater {
    cfg: EwmaConfig,
    telemetry: TelemetrySnapshot,
}

impl TelemetryEwmaUpdater {
    pub fn new(parent_qty: f64, cfg: EwmaConfig) -> Self {
        let q = parent_qty.max(0.0);
        let mut telemetry = TelemetrySnapshot::default();
        telemetry.initial_parent_qty = q;
        telemetry.remaining_qty = q;
        Self { cfg, telemetry }
    }

    pub fn reset_parent_order(&mut self, parent_qty: f64) {
        let q = parent_qty.max(0.0);
        let dark_probs = self.telemetry.dark_fill_probs;
        let dark_tox = self.telemetry.dark_toxicities;
        let lit_lat = self.telemetry.lit_latencies_ns;
        self.telemetry = TelemetrySnapshot::default();
        self.telemetry.initial_parent_qty = q;
        self.telemetry.remaining_qty = q;
        self.telemetry.dark_fill_probs = dark_probs;
        self.telemetry.dark_toxicities = dark_tox;
        self.telemetry.lit_latencies_ns = lit_lat;
    }

    #[inline]
    pub fn record_decision(&mut self, decision: &OrderDecision) {
        self.telemetry.total_decisions += 1;
        if decision.micro.crumbling_quote_triggered {
            self.telemetry.total_crumbling_triggers += 1;
        }
        match decision.micro.action {
            MicroAction::PostPassive => self.telemetry.total_passive_posts += 1,
            MicroAction::RouteSOR => {
                if decision.dark_plan.count > 0 {
                    self.telemetry.total_dark_routes += 1;
                }
                if decision.lit_plan.count > 0 {
                    self.telemetry.total_lit_routes += 1;
                }
            }
            MicroAction::Hold => {}
        }
    }

    #[inline]
    pub fn update_lit_latency(
        &mut self,
        venues: &mut [LitVenueQuote; MAX_LIT_VENUES],
        active_lit_count: usize,
        venue_id: u16,
        observed_latency_ns: f64,
    ) {
        if observed_latency_ns <= 0.0 {
            return;
        }
        let n = active_lit_count.min(MAX_LIT_VENUES);
        for (i, v) in venues.iter_mut().take(n).enumerate() {
            if v.venue_id == venue_id {
                let a = self.cfg.alpha_latency;
                v.ewma_latency_ns = (1.0 - a) * v.ewma_latency_ns + a * observed_latency_ns;
                self.telemetry.lit_latencies_ns[i] = v.ewma_latency_ns;
                return;
            }
        }
    }

    #[inline]
    pub fn update_dark_telemetry(
        &mut self,
        pools: &mut [DarkPoolState; MAX_DARK_POOLS],
        active_dark_count: usize,
        ev: &FillEvent,
    ) {
        let n = active_dark_count.min(MAX_DARK_POOLS);
        for (i, pool) in pools.iter_mut().take(n).enumerate() {
            if pool.venue_id == ev.venue_id {
                pool.pull_count += 1;
                let fill_obs = if !ev.rejected && ev.sent_qty > 0.0 {
                    (ev.filled_qty / ev.sent_qty).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let ap = self.cfg.alpha_fill_prob;
                pool.ewma_fill_prob = (1.0 - ap) * pool.ewma_fill_prob + ap * fill_obs;

                if ev.filled_qty > 0.0 && ev.mid_at_fill > 0.0 && ev.mid_after_markout > 0.0 {
                    let sgn = match ev.side {
                        Side::Buy => 1.0,
                        Side::Sell => -1.0,
                    };
                    let adverse_drift = (-sgn * (ev.mid_after_markout - ev.mid_at_fill)).max(0.0);
                    let at = self.cfg.alpha_toxicity;
                    pool.ewma_toxicity = (1.0 - at) * pool.ewma_toxicity + at * adverse_drift;
                }
                self.telemetry.dark_fill_probs[i] = pool.ewma_fill_prob;
                self.telemetry.dark_toxicities[i] = pool.ewma_toxicity;
                return;
            }
        }
    }

    #[inline]
    pub fn on_fill(
        &mut self,
        ev: &FillEvent,
        dark_pools: &mut [DarkPoolState; MAX_DARK_POOLS],
        active_dark_count: usize,
        lit_venues: &mut [LitVenueQuote; MAX_LIT_VENUES],
        active_lit_count: usize,
    ) {
        if ev.is_dark {
            self.update_dark_telemetry(dark_pools, active_dark_count, ev);
        } else if ev.observed_latency_ns > 0.0 {
            self.update_lit_latency(lit_venues, active_lit_count, ev.venue_id, ev.observed_latency_ns);
        }

        if ev.rejected || ev.filled_qty <= 0.0 {
            return;
        }

        let qty = ev.filled_qty;
        self.telemetry.total_filled_qty += qty;
        self.telemetry.remaining_qty = (self.telemetry.remaining_qty - qty).max(0.0);
        self.telemetry.notional_filled += qty * ev.fill_price;
        if self.telemetry.total_filled_qty > 0.0 {
            self.telemetry.avg_fill_price = self.telemetry.notional_filled / self.telemetry.total_filled_qty;
        }
        if ev.is_dark {
            self.telemetry.dark_filled_qty += qty;
        } else if ev.is_passive {
            self.telemetry.passive_filled_qty += qty;
        } else {
            self.telemetry.lit_filled_qty += qty;
        }
    }

    pub fn sync_venue_telemetry(
        &mut self,
        dark_pools: &[DarkPoolState; MAX_DARK_POOLS],
        active_dark_count: usize,
        lit_venues: &[LitVenueQuote; MAX_LIT_VENUES],
        active_lit_count: usize,
    ) {
        for (i, pool) in dark_pools.iter().take(active_dark_count.min(MAX_DARK_POOLS)).enumerate() {
            self.telemetry.dark_fill_probs[i] = pool.ewma_fill_prob;
            self.telemetry.dark_toxicities[i] = pool.ewma_toxicity;
        }
        for (i, v) in lit_venues.iter().take(active_lit_count.min(MAX_LIT_VENUES)).enumerate() {
            self.telemetry.lit_latencies_ns[i] = v.ewma_latency_ns;
        }
    }

    #[inline]
    pub fn snapshot(&self) -> &TelemetrySnapshot {
        &self.telemetry
    }

    #[inline]
    pub fn remaining_qty(&self) -> f64 {
        self.telemetry.remaining_qty
    }
}

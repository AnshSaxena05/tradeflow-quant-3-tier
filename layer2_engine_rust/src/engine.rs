#![forbid(unsafe_code)]

use crate::dark_scorer::DarkPoolScorer;
use crate::lit_sor::LitSmartOrderRouter;
use crate::micro_decision::MicroDecisionEngine;
use crate::telemetry_ewma::TelemetryEwmaUpdater;
use crate::types::{
    BookSnapshot, DarkPoolConfig, DarkPoolState, EwmaConfig, FillEvent, LitAllocationPlan,
    LitVenueQuote, MicroAction, MicroDecisionConfig, MicroSignalPrediction, OrderDecision, Side,
    TelemetrySnapshot, MAX_DARK_POOLS, MAX_LIT_VENUES,
};

// Stack-friendly zero-allocation Layer 2 engine during on_tick / on_fill.
#[derive(Debug, Clone)]
pub struct RustExecutionEngine {
    micro_engine: MicroDecisionEngine,
    dark_scorer: DarkPoolScorer,
    lit_sor: LitSmartOrderRouter,
    telemetry: TelemetryEwmaUpdater,
    dark_pools: [DarkPoolState; MAX_DARK_POOLS],
    active_dark_count: usize,
    lit_venues: [LitVenueQuote; MAX_LIT_VENUES],
    active_lit_count: usize,
}

impl RustExecutionEngine {
    pub fn new(
        parent_qty: f64,
        micro_cfg: MicroDecisionConfig,
        dark_cfg: DarkPoolConfig,
        ewma_cfg: EwmaConfig,
    ) -> Self {
        Self {
            micro_engine: MicroDecisionEngine::new(micro_cfg),
            dark_scorer: DarkPoolScorer::new(dark_cfg),
            lit_sor: LitSmartOrderRouter,
            telemetry: TelemetryEwmaUpdater::new(parent_qty, ewma_cfg),
            dark_pools: [DarkPoolState::default(); MAX_DARK_POOLS],
            active_dark_count: 0,
            lit_venues: [LitVenueQuote::default(); MAX_LIT_VENUES],
            active_lit_count: 0,
        }
    }

    pub fn reset(&mut self, parent_qty: f64) {
        self.telemetry.reset_parent_order(parent_qty);
        self.telemetry.sync_venue_telemetry(
            &self.dark_pools,
            self.active_dark_count,
            &self.lit_venues,
            self.active_lit_count,
        );
    }

    pub fn configure_dark_pools(&mut self, pools: &[DarkPoolState]) {
        self.active_dark_count = pools.len().min(MAX_DARK_POOLS);
        for (i, p) in pools.iter().take(self.active_dark_count).enumerate() {
            self.dark_pools[i] = *p;
        }
        self.telemetry.sync_venue_telemetry(
            &self.dark_pools,
            self.active_dark_count,
            &self.lit_venues,
            self.active_lit_count,
        );
    }

    pub fn configure_lit_venues(&mut self, venues: &[LitVenueQuote]) {
        self.active_lit_count = venues.len().min(MAX_LIT_VENUES);
        for (i, v) in venues.iter().take(self.active_lit_count).enumerate() {
            self.lit_venues[i] = *v;
        }
        self.telemetry.sync_venue_telemetry(
            &self.dark_pools,
            self.active_dark_count,
            &self.lit_venues,
            self.active_lit_count,
        );
    }

    #[inline]
    pub fn on_tick(
        &mut self,
        book: &BookSnapshot,
        side: Side,
        slice_qty: f64,
        remaining_slice_ns: u64,
        ml_pred: MicroSignalPrediction,
    ) -> OrderDecision {
        let mut decision = OrderDecision::default();
        let capped_qty = slice_qty.max(0.0).min(self.telemetry.remaining_qty());
        decision.micro =
            self.micro_engine
                .evaluate(book, side, capped_qty, remaining_slice_ns, ml_pred);

        if decision.micro.action == MicroAction::RouteSOR && capped_qty > 0.0 {
            let adv_prob = if ml_pred.valid { ml_pred.adverse_prob } else { 0.0 };
            decision.dark_plan = self.dark_scorer.score_and_allocate(
                capped_qty,
                book.half_spread(),
                &self.dark_pools,
                self.active_dark_count,
                adv_prob,
            );
            if decision.dark_plan.residual_qty > 0.0 {
                decision.lit_plan = self.lit_sor.allocate(
                    decision.dark_plan.residual_qty,
                    side,
                    &self.lit_venues,
                    self.active_lit_count,
                );
            }
        }
        self.telemetry.record_decision(&decision);
        decision
    }

    #[inline]
    pub fn route_lit_remainder(&self, unfilled_dark_rem: f64, side: Side) -> LitAllocationPlan {
        self.lit_sor
            .allocate(unfilled_dark_rem, side, &self.lit_venues, self.active_lit_count)
    }

    #[inline]
    pub fn on_fill(&mut self, ev: &FillEvent) {
        self.telemetry.on_fill(
            ev,
            &mut self.dark_pools,
            self.active_dark_count,
            &mut self.lit_venues,
            self.active_lit_count,
        );
    }

    #[inline]
    pub fn telemetry(&self) -> &TelemetrySnapshot {
        self.telemetry.snapshot()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_balanced_book() -> BookSnapshot {
        let mut b = BookSnapshot::default();
        b.timestamp_ns = 1_000_000_000;
        b.quote_age_ns = 250_000;
        for i in 0..crate::types::MAX_BOOK_LEVELS {
            b.bid_px[i] = 99.98 - 0.01 * (i as f64);
            b.ask_px[i] = 100.02 + 0.01 * (i as f64);
            b.bid_sz[i] = 800.0;
            b.ask_sz[i] = 800.0;
        }
        b.recent_buy_vol = 2000.0;
        b.recent_sell_vol = 2200.0;
        b.queue_ahead = 200.0;
        b.bid_cancel_rate = 50.0;
        b.ask_cancel_rate = 50.0;
        b
    }

    #[test]
    fn test_rust_algos_2_1_through_2_4() {
        let mut engine = RustExecutionEngine::new(
            5000.0,
            MicroDecisionConfig::default(),
            DarkPoolConfig::default(),
            EwmaConfig::default(),
        );
        engine.configure_dark_pools(&[
            DarkPoolState {
                venue_id: 101,
                active: true,
                ewma_fill_prob: 0.55,
                ewma_toxicity: 0.002,
                fee_per_share: 0.0005,
                min_fill_qty: 100.0,
                pull_count: 50,
                sim_true_fill_prob: -1.0,
            },
            DarkPoolState {
                venue_id: 102,
                active: true,
                ewma_fill_prob: 0.25,
                ewma_toxicity: 0.035,
                fee_per_share: 0.001,
                min_fill_qty: 100.0,
                pull_count: 50,
                sim_true_fill_prob: -1.0,
            },
        ]);
        engine.configure_lit_venues(&[
            LitVenueQuote {
                venue_id: 1,
                active: true,
                bid_px: 99.99,
                bid_sz: 500.0,
                ask_px: 100.01,
                ask_sz: 400.0,
                taker_fee: 0.003,
                ewma_latency_ns: 80_000.0,
            },
            LitVenueQuote {
                venue_id: 2,
                active: true,
                bid_px: 99.99,
                bid_sz: 500.0,
                ask_px: 100.012,
                ask_sz: 300.0,
                taker_fee: -0.002,
                ewma_latency_ns: 150_000.0,
            },
        ]);

        let balanced = make_balanced_book();
        let dec1 = engine.on_tick(
            &balanced,
            Side::Buy,
            300.0,
            5_000_000_000,
            MicroSignalPrediction::default(),
        );
        assert_eq!(dec1.micro.action, MicroAction::PostPassive);
        assert!(!dec1.micro.crumbling_quote_triggered);

        let mut crumbling = balanced;
        crumbling.bid_sz[0] = 20.0;
        crumbling.ask_sz[0] = 2500.0;
        crumbling.bid_cancel_rate = 900.0;
        crumbling.recent_sell_vol = 8000.0;
        let dec2 = engine.on_tick(
            &crumbling,
            Side::Buy,
            600.0,
            5_000_000_000,
            MicroSignalPrediction::default(),
        );
        assert_eq!(dec2.micro.action, MicroAction::RouteSOR);
        assert!(dec2.micro.crumbling_quote_triggered);
        // Toxic pool 102 excluded, only 101 routed
        assert_eq!(dec2.dark_plan.count, 1);
        assert_eq!(dec2.dark_plan.allocations[0].venue_id, 101);
        // Lit SOR ranks rebate venue 2 ahead of venue 1 & aligns latencies
        assert_eq!(dec2.lit_plan.allocations[0].venue_id, 2);
        assert!((dec2.lit_plan.max_latency_ns - 150_000.0).abs() < 1e-6);
    }
}

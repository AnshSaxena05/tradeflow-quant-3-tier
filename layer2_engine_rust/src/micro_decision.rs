#![forbid(unsafe_code)]

use crate::types::{
    BookSnapshot, MicroAction, MicroDecisionConfig, MicroDecisionResult, MicroSignalPrediction,
    Side, MAX_BOOK_LEVELS,
};

/// Algo 2.1: Multi-level OBI + Queue-aware p_fill + Crumbling-Quote Trigger in zero-alloc Rust.
#[derive(Debug, Clone, Copy)]
pub struct MicroDecisionEngine {
    config: MicroDecisionConfig,
    level_weights: [f64; MAX_BOOK_LEVELS],
}

impl Default for MicroDecisionEngine {
    fn default() -> Self {
        Self::new(MicroDecisionConfig::default())
    }
}

impl MicroDecisionEngine {
    pub fn new(config: MicroDecisionConfig) -> Self {
        let mut level_weights = [0.0_f64; MAX_BOOK_LEVELS];
        for (i, w) in level_weights.iter_mut().enumerate() {
            *w = (-config.obi_decay_alpha * (i as f64)).exp();
        }
        Self {
            config,
            level_weights,
        }
    }

    #[inline]
    pub fn compute_obi(&self, book: &BookSnapshot) -> f64 {
        let mut bid_weighted = 0.0;
        let mut ask_weighted = 0.0;
        for i in 0..MAX_BOOK_LEVELS {
            let w = self.level_weights[i];
            bid_weighted += w * book.bid_sz[i].max(0.0);
            ask_weighted += w * book.ask_sz[i].max(0.0);
        }
        let denom = bid_weighted + ask_weighted;
        if denom <= 1e-12 {
            0.0
        } else {
            (bid_weighted - ask_weighted) / denom
        }
    }

    #[inline]
    pub fn estimate_queue_fill_prob(
        &self,
        book: &BookSnapshot,
        side: Side,
        slice_qty: f64,
        remaining_slice_ns: u64,
        obi: f64,
    ) -> f64 {
        if slice_qty <= 0.0 || remaining_slice_ns == 0 {
            return 0.0;
        }
        let dt_sec = (remaining_slice_ns as f64) * 1e-9;
        let (opp_trade_flow, own_cancel_rate, top_size) = match side {
            Side::Buy => (book.recent_sell_vol, book.bid_cancel_rate, book.bid_sz[0]),
            Side::Sell => (book.recent_buy_vol, book.ask_cancel_rate, book.ask_sz[0]),
        };
        let queue_ahead = if book.queue_ahead > 0.0 {
            book.queue_ahead
        } else {
            0.5 * top_size.max(0.0)
        };
        let side_obi = match side {
            Side::Buy => obi,
            Side::Sell => -obi,
        };
        let obi_modulator = (-self.config.obi_queue_sensitivity * side_obi).exp();
        let base_depletion = (opp_trade_flow + 0.5 * own_cancel_rate.max(0.0)).max(1.0);
        let expected_depletion = base_depletion * dt_sec.max(0.001) * obi_modulator;
        let effective_queue = (queue_ahead + 0.5 * slice_qty).max(1.0);
        (1.0 - (-expected_depletion / effective_queue).exp()).clamp(0.0, 1.0)
    }

    #[inline]
    pub fn detect_crumbling_quote(
        &self,
        book: &BookSnapshot,
        side: Side,
        obi: f64,
        ml_pred: &MicroSignalPrediction,
    ) -> bool {
        if ml_pred.valid && ml_pred.adverse_prob >= self.config.adverse_prob_trigger {
            return true;
        }
        let own_sz = match side {
            Side::Buy => &book.bid_sz,
            Side::Sell => &book.ask_sz,
        };
        let mut deeper_avg = 0.0;
        for sz in own_sz.iter().skip(1) {
            deeper_avg += sz.max(0.0);
        }
        deeper_avg /= (MAX_BOOK_LEVELS - 1) as f64;
        let bbo_thinning = deeper_avg > 1e-6 && own_sz[0] < self.config.crumbling_bbo_ratio * deeper_avg;

        let (own_cancel, opp_cancel, toxic_obi) = match side {
            Side::Buy => (book.bid_cancel_rate, book.ask_cancel_rate, -obi),
            Side::Sell => (book.ask_cancel_rate, book.bid_cancel_rate, obi),
        };
        let cancel_spike = own_cancel > self.config.crumbling_cancel_ratio * opp_cancel.max(1.0);
        let toxic_pressure = toxic_obi >= self.config.crumbling_obi_threshold;

        (bbo_thinning && (cancel_spike || toxic_pressure)) || (cancel_spike && toxic_pressure)
    }

    #[inline]
    pub fn evaluate(
        &self,
        book: &BookSnapshot,
        side: Side,
        slice_qty: f64,
        remaining_slice_ns: u64,
        ml_pred: MicroSignalPrediction,
    ) -> MicroDecisionResult {
        let mut res = MicroDecisionResult {
            target_qty: slice_qty,
            ..Default::default()
        };
        if slice_qty <= 0.0 || book.bid_px[0] <= 0.0 || book.ask_px[0] <= 0.0 {
            res.action = MicroAction::Hold;
            return res;
        }

        let mid = book.mid_price();
        let half_spread = book.half_spread();
        let obi = self.compute_obi(book);
        let p_fill = self.estimate_queue_fill_prob(book, side, slice_qty, remaining_slice_ns, obi);
        let crumbling = self.detect_crumbling_quote(book, side, obi, &ml_pred);

        res.obi = obi;
        res.p_fill = p_fill;
        res.crumbling_quote_triggered = crumbling;

        let base_miss_cost = mid * (self.config.default_miss_cost_bps * 1e-4);
        let base_adv_move = mid * (self.config.default_adverse_move_bps * 1e-4);
        let adverse_move = if ml_pred.valid {
            ml_pred.predicted_adverse_move.max(0.0)
        } else if crumbling {
            2.5 * base_adv_move
        } else {
            base_adv_move
        };

        let urgency_mult = if remaining_slice_ns <= self.config.force_cross_remaining_ns {
            4.0
        } else if crumbling {
            2.0
        } else {
            1.0
        };
        let miss_cost = base_miss_cost * urgency_mult;

        let passive_ev = p_fill * (half_spread - adverse_move) - (1.0 - p_fill) * miss_cost;
        let cross_ev = -half_spread;
        res.passive_ev = passive_ev;
        res.cross_ev = cross_ev;

        let force_cross = remaining_slice_ns <= self.config.force_cross_remaining_ns || crumbling;
        if !force_cross && (passive_ev - cross_ev) > self.config.passive_edge_threshold {
            res.action = MicroAction::PostPassive;
            res.limit_price = match side {
                Side::Buy => book.bid_px[0],
                Side::Sell => book.ask_px[0],
            };
        } else {
            res.action = MicroAction::RouteSOR;
            res.limit_price = match side {
                Side::Buy => book.ask_px[0],
                Side::Sell => book.bid_px[0],
            };
        }
        res
    }
}

#![forbid(unsafe_code)]

pub const MAX_BOOK_LEVELS: usize = 5;
pub const MAX_DARK_POOLS: usize = 6;
pub const MAX_LIT_VENUES: usize = 8;

#[repr(i8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Buy = 1,
    Sell = -1,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MicroAction {
    PostPassive = 0,
    RouteSOR = 1,
    Hold = 2,
}

#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
pub struct BookSnapshot {
    pub timestamp_ns: u64,
    pub quote_age_ns: u64,
    pub bid_px: [f64; MAX_BOOK_LEVELS],
    pub bid_sz: [f64; MAX_BOOK_LEVELS],
    pub ask_px: [f64; MAX_BOOK_LEVELS],
    pub ask_sz: [f64; MAX_BOOK_LEVELS],
    pub recent_buy_vol: f64,
    pub recent_sell_vol: f64,
    pub queue_ahead: f64,
    pub bid_cancel_rate: f64,
    pub ask_cancel_rate: f64,
}

impl Default for BookSnapshot {
    fn default() -> Self {
        Self {
            timestamp_ns: 0,
            quote_age_ns: 0,
            bid_px: [0.0; MAX_BOOK_LEVELS],
            bid_sz: [0.0; MAX_BOOK_LEVELS],
            ask_px: [0.0; MAX_BOOK_LEVELS],
            ask_sz: [0.0; MAX_BOOK_LEVELS],
            recent_buy_vol: 0.0,
            recent_sell_vol: 0.0,
            queue_ahead: 0.0,
            bid_cancel_rate: 0.0,
            ask_cancel_rate: 0.0,
        }
    }
}

impl BookSnapshot {
    #[inline]
    pub fn mid_price(&self) -> f64 {
        0.5 * (self.bid_px[0] + self.ask_px[0])
    }

    #[inline]
    pub fn half_spread(&self) -> f64 {
        (0.5 * (self.ask_px[0] - self.bid_px[0])).max(0.0)
    }

    #[inline]
    pub fn spread_bps(&self) -> f64 {
        let mid = self.mid_price();
        if mid > 0.0 {
            ((self.ask_px[0] - self.bid_px[0]) / mid) * 10_000.0
        } else {
            0.0
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MicroSignalPrediction {
    pub adverse_prob: f64,
    pub predicted_adverse_move: f64,
    pub valid: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct MicroDecisionConfig {
    pub obi_decay_alpha: f64,
    pub obi_queue_sensitivity: f64,
    pub crumbling_obi_threshold: f64,
    pub crumbling_bbo_ratio: f64,
    pub crumbling_cancel_ratio: f64,
    pub default_miss_cost_bps: f64,
    pub default_adverse_move_bps: f64,
    pub adverse_prob_trigger: f64,
    pub passive_edge_threshold: f64,
    pub force_cross_remaining_ns: u64,
}

impl Default for MicroDecisionConfig {
    fn default() -> Self {
        Self {
            obi_decay_alpha: 0.55,
            obi_queue_sensitivity: 1.25,
            crumbling_obi_threshold: 0.45,
            crumbling_bbo_ratio: 0.25,
            crumbling_cancel_ratio: 2.5,
            default_miss_cost_bps: 3.0,
            default_adverse_move_bps: 1.5,
            adverse_prob_trigger: 0.62,
            passive_edge_threshold: 0.0,
            force_cross_remaining_ns: 1_000_000,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MicroDecisionResult {
    pub action: MicroAction,
    pub limit_price: f64,
    pub target_qty: f64,
    pub obi: f64,
    pub p_fill: f64,
    pub passive_ev: f64,
    pub cross_ev: f64,
    pub crumbling_quote_triggered: bool,
}

impl Default for MicroDecisionResult {
    fn default() -> Self {
        Self {
            action: MicroAction::Hold,
            limit_price: 0.0,
            target_qty: 0.0,
            obi: 0.0,
            p_fill: 0.0,
            passive_ev: 0.0,
            cross_ev: 0.0,
            crumbling_quote_triggered: false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct DarkPoolConfig {
    pub ucb_exploration_c: f64,
    pub context_toxicity_weight: f64,
    pub default_min_fill_qty: f64,
    pub max_single_pool_frac: f64,
}

impl Default for DarkPoolConfig {
    fn default() -> Self {
        Self {
            ucb_exploration_c: 0.35,
            context_toxicity_weight: 0.50,
            default_min_fill_qty: 100.0,
            max_single_pool_frac: 0.60,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct DarkPoolState {
    pub venue_id: u16,
    pub active: bool,
    pub ewma_fill_prob: f64,
    pub ewma_toxicity: f64,
    pub fee_per_share: f64,
    pub min_fill_qty: f64,
    pub pull_count: u64,
    pub sim_true_fill_prob: f64,
}

impl Default for DarkPoolState {
    fn default() -> Self {
        Self {
            venue_id: 0,
            active: false,
            ewma_fill_prob: 0.35,
            ewma_toxicity: 0.0,
            fee_per_share: 0.0,
            min_fill_qty: 100.0,
            pull_count: 1,
            sim_true_fill_prob: -1.0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct DarkPoolPlanItem {
    pub venue_id: u16,
    pub pool_index: u8,
    pub alloc_qty: f64,
    pub min_fill_qty: f64,
    pub score: f64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct DarkPoolPlan {
    pub allocations: [DarkPoolPlanItem; MAX_DARK_POOLS],
    pub count: usize,
    pub total_routed_qty: f64,
    pub residual_qty: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct LitVenueQuote {
    pub venue_id: u16,
    pub active: bool,
    pub bid_px: f64,
    pub bid_sz: f64,
    pub ask_px: f64,
    pub ask_sz: f64,
    pub taker_fee: f64,
    pub ewma_latency_ns: f64,
}

impl Default for LitVenueQuote {
    fn default() -> Self {
        Self {
            venue_id: 0,
            active: false,
            bid_px: 0.0,
            bid_sz: 0.0,
            ask_px: 0.0,
            ask_sz: 0.0,
            taker_fee: 0.0,
            ewma_latency_ns: 50_000.0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct LitAllocationItem {
    pub venue_id: u16,
    pub venue_index: u8,
    pub alloc_qty: f64,
    pub gross_price: f64,
    pub net_price: f64,
    pub taker_fee: f64,
    pub ewma_latency_ns: f64,
    pub release_delay_ns: f64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct LitAllocationPlan {
    pub allocations: [LitAllocationItem; MAX_LIT_VENUES],
    pub count: usize,
    pub total_allocated_qty: f64,
    pub unfilled_qty: f64,
    pub max_latency_ns: f64,
    pub expected_vwap: f64,
    pub expected_net_vwap: f64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct OrderDecision {
    pub micro: MicroDecisionResult,
    pub dark_plan: DarkPoolPlan,
    pub lit_plan: LitAllocationPlan,
}

#[derive(Debug, Clone, Copy)]
pub struct FillEvent {
    pub venue_id: u16,
    pub is_dark: bool,
    pub is_passive: bool,
    pub rejected: bool,
    pub side: Side,
    pub sent_qty: f64,
    pub filled_qty: f64,
    pub fill_price: f64,
    pub mid_at_fill: f64,
    pub mid_after_markout: f64,
    pub observed_latency_ns: f64,
    pub timestamp_ns: u64,
}

impl Default for FillEvent {
    fn default() -> Self {
        Self {
            venue_id: 0,
            is_dark: false,
            is_passive: false,
            rejected: false,
            side: Side::Buy,
            sent_qty: 0.0,
            filled_qty: 0.0,
            fill_price: 0.0,
            mid_at_fill: 0.0,
            mid_after_markout: 0.0,
            observed_latency_ns: 0.0,
            timestamp_ns: 0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct EwmaConfig {
    pub alpha_latency: f64,
    pub alpha_fill_prob: f64,
    pub alpha_toxicity: f64,
}

impl Default for EwmaConfig {
    fn default() -> Self {
        Self {
            alpha_latency: 0.20,
            alpha_fill_prob: 0.15,
            alpha_toxicity: 0.20,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TelemetrySnapshot {
    pub initial_parent_qty: f64,
    pub remaining_qty: f64,
    pub total_filled_qty: f64,
    pub passive_filled_qty: f64,
    pub dark_filled_qty: f64,
    pub lit_filled_qty: f64,
    pub notional_filled: f64,
    pub avg_fill_price: f64,
    pub total_decisions: u64,
    pub total_passive_posts: u64,
    pub total_dark_routes: u64,
    pub total_lit_routes: u64,
    pub total_crumbling_triggers: u64,
    pub dark_fill_probs: [f64; MAX_DARK_POOLS],
    pub dark_toxicities: [f64; MAX_DARK_POOLS],
    pub lit_latencies_ns: [f64; MAX_LIT_VENUES],
}

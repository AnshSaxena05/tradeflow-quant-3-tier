#![forbid(unsafe_code)]

use crate::types::{DarkPoolConfig, DarkPoolPlan, DarkPoolPlanItem, DarkPoolState, MAX_DARK_POOLS};

/// Algo 2.2: Dark-Pool Toxicity Scorer / Contextual Multi-Armed Bandit in zero-alloc Rust.
#[derive(Debug, Clone, Copy, Default)]
pub struct DarkPoolScorer {
    config: DarkPoolConfig,
}

impl DarkPoolScorer {
    pub fn new(config: DarkPoolConfig) -> Self {
        Self { config }
    }

    #[inline]
    pub fn score_pool(
        &self,
        pool: &DarkPoolState,
        half_spread: f64,
        total_pulls: u64,
        adverse_prob: f64,
    ) -> f64 {
        if !pool.active || half_spread <= 0.0 {
            return -1e9;
        }
        let ctx_scale = 1.0 + self.config.context_toxicity_weight * adverse_prob.clamp(0.0, 1.0);
        let net_midpoint_edge = half_spread - (ctx_scale * pool.ewma_toxicity.max(0.0));
        let expected_gain = pool.ewma_fill_prob.clamp(0.0, 1.0) * net_midpoint_edge - pool.fee_per_share;

        let n_tot = (total_pulls.max(2)) as f64;
        let n_pool = (pool.pull_count.max(1)) as f64;
        let ucb_bonus = self.config.ucb_exploration_c * half_spread * (n_tot.ln() / n_pool).sqrt();
        expected_gain + ucb_bonus
    }

    #[inline]
    pub fn score_and_allocate(
        &self,
        aggressive_qty: f64,
        half_spread: f64,
        pools: &[DarkPoolState; MAX_DARK_POOLS],
        active_pool_count: usize,
        adverse_prob: f64,
    ) -> DarkPoolPlan {
        let mut plan = DarkPoolPlan::default();
        if aggressive_qty <= 0.0 || active_pool_count == 0 {
            plan.residual_qty = aggressive_qty.max(0.0);
            return plan;
        }

        let n_pools = active_pool_count.min(MAX_DARK_POOLS);
        let mut total_pulls: u64 = 0;
        for pool in pools.iter().take(n_pools) {
            if pool.active {
                total_pulls += pool.pull_count.max(1);
            }
        }

        #[derive(Clone, Copy, Default)]
        struct Candidate {
            idx: u8,
            score: f64,
        }
        let mut positive = [Candidate::default(); MAX_DARK_POOLS];
        let mut pos_count = 0usize;
        let mut score_sum = 0.0;

        for (i, pool) in pools.iter().take(n_pools).enumerate() {
            let s = self.score_pool(pool, half_spread, total_pulls, adverse_prob);
            if s > 0.0 {
                positive[pos_count] = Candidate {
                    idx: i as u8,
                    score: s,
                };
                pos_count += 1;
                score_sum += s;
            }
        }

        if pos_count == 0 || score_sum <= 1e-12 {
            plan.residual_qty = aggressive_qty;
            return plan;
        }

        // Insertion sort descending on stack array (n <= 6)
        for i in 1..pos_count {
            let key = positive[i];
            let mut j = i;
            while j > 0 && positive[j - 1].score < key.score {
                positive[j] = positive[j - 1];
                j -= 1;
            }
            positive[j] = key;
        }

        let mut remaining = aggressive_qty;
        for cand in positive.iter().take(pos_count) {
            if remaining <= 1e-9 {
                break;
            }
            let idx = cand.idx as usize;
            let pool = &pools[idx];
            let mfq = if pool.min_fill_qty > 0.0 {
                pool.min_fill_qty
            } else {
                self.config.default_min_fill_qty
            }
            .max(1.0);
            if remaining < mfq {
                continue;
            }

            let weight = cand.score / score_sum;
            let mut desired = (aggressive_qty * weight).floor();
            let max_cap = (aggressive_qty * self.config.max_single_pool_frac).floor();
            if max_cap >= mfq {
                desired = desired.min(max_cap);
            }
            desired = desired.max(mfq).min(remaining.floor());
            if desired < mfq {
                continue;
            }

            plan.allocations[plan.count] = DarkPoolPlanItem {
                venue_id: pool.venue_id,
                pool_index: cand.idx,
                alloc_qty: desired,
                min_fill_qty: mfq,
                score: cand.score,
            };
            plan.count += 1;
            plan.total_routed_qty += desired;
            remaining -= desired;
        }

        plan.residual_qty = remaining.max(0.0);
        plan
    }
}

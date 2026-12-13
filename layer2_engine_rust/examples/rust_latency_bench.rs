use std::hint::black_box;
use std::time::Instant;

use micro_exec_rust::engine::RustExecutionEngine;
use micro_exec_rust::types::{
    BookSnapshot, DarkPoolConfig, DarkPoolState, EwmaConfig, LitVenueQuote, MicroDecisionConfig,
    MicroSignalPrediction, Side, MAX_BOOK_LEVELS,
};

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = p * ((sorted.len() - 1) as f64);
    let lo = idx as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = idx - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn main() {
    let mut engine = RustExecutionEngine::new(
        10_000_000.0,
        MicroDecisionConfig::default(),
        DarkPoolConfig::default(),
        EwmaConfig::default(),
    );
    engine.configure_dark_pools(&[
        DarkPoolState {
            venue_id: 101,
            active: true,
            ewma_fill_prob: 0.45,
            ewma_toxicity: 0.002,
            fee_per_share: 0.0002,
            min_fill_qty: 100.0,
            pull_count: 100,
            sim_true_fill_prob: -1.0,
        },
        DarkPoolState {
            venue_id: 102,
            active: true,
            ewma_fill_prob: 0.35,
            ewma_toxicity: 0.005,
            fee_per_share: 0.0003,
            min_fill_qty: 100.0,
            pull_count: 100,
            sim_true_fill_prob: -1.0,
        },
        DarkPoolState {
            venue_id: 103,
            active: true,
            ewma_fill_prob: 0.28,
            ewma_toxicity: 0.012,
            fee_per_share: 0.0002,
            min_fill_qty: 150.0,
            pull_count: 100,
            sim_true_fill_prob: -1.0,
        },
    ]);
    engine.configure_lit_venues(&[
        LitVenueQuote {
            venue_id: 1,
            active: true,
            bid_px: 99.98,
            bid_sz: 600.0,
            ask_px: 100.02,
            ask_sz: 600.0,
            taker_fee: 0.0025,
            ewma_latency_ns: 45_000.0,
        },
        LitVenueQuote {
            venue_id: 2,
            active: true,
            bid_px: 99.98,
            bid_sz: 400.0,
            ask_px: 100.02,
            ask_sz: 400.0,
            taker_fee: -0.0010,
            ewma_latency_ns: 95_000.0,
        },
        LitVenueQuote {
            venue_id: 3,
            active: true,
            bid_px: 99.98,
            bid_sz: 800.0,
            ask_px: 100.02,
            ask_sz: 800.0,
            taker_fee: 0.0015,
            ewma_latency_ns: 65_000.0,
        },
        LitVenueQuote {
            venue_id: 4,
            active: true,
            bid_px: 99.98,
            bid_sz: 500.0,
            ask_px: 100.02,
            ask_sz: 500.0,
            taker_fee: 0.0005,
            ewma_latency_ns: 120_000.0,
        },
    ]);

    const WARMUP: usize = 10_000;
    const ITERS: usize = 200_000;
    let mut books = Vec::with_capacity(ITERS);
    for i in 0..ITERS {
        let mut b = BookSnapshot {
            timestamp_ns: 1_000_000_000 + (i as u64) * 100_000,
            quote_age_ns: 150_000 + ((i % 10) as u64) * 50_000,
            recent_buy_vol: 1200.0 + ((i * 53) % 3000) as f64,
            recent_sell_vol: 1200.0 + ((i * 37) % 3000) as f64,
            queue_ahead: 250.0,
            bid_cancel_rate: 40.0 + ((i * 19) % 400) as f64,
            ask_cancel_rate: 40.0 + ((i * 23) % 400) as f64,
            ..Default::default()
        };
        let mid = 100.0 + 0.001 * ((i % 20) as f64);
        for lvl in 0..MAX_BOOK_LEVELS {
            b.bid_px[lvl] = mid - 0.02 - 0.01 * (lvl as f64);
            b.ask_px[lvl] = mid + 0.02 + 0.01 * (lvl as f64);
            b.bid_sz[lvl] = 400.0 + ((i * 17 + lvl * 31) % 700) as f64;
            b.ask_sz[lvl] = 400.0 + ((i * 29 + lvl * 13) % 700) as f64;
        }
        books.push(b);
    }

    let mut sink = 0.0_f64;
    for b in books.iter().take(WARMUP) {
        let dec = engine.on_tick(b, Side::Buy, 500.0, 1_000_000_000, MicroSignalPrediction::default());
        sink += dec.micro.limit_price;
    }

    let mut latencies_ns = Vec::with_capacity(ITERS);
    let batch_t0 = Instant::now();
    for b in &books {
        let t0 = Instant::now();
        let dec = black_box(engine.on_tick(
            black_box(b),
            Side::Buy,
            500.0,
            500_000_000,
            MicroSignalPrediction::default(),
        ));
        let dt = t0.elapsed().as_nanos() as f64;
        sink += dec.micro.obi + dec.dark_plan.total_routed_qty + dec.lit_plan.total_allocated_qty;
        latencies_ns.push(dt);
    }
    let total_s = batch_t0.elapsed().as_secs_f64();
    latencies_ns.sort_by(|a, b| a.partial_cmp(b).unwrap());

    println!("=== Rust Layer 2 Micro-Execution Latency Benchmark ===");
    println!("Iterations     : {}", ITERS);
    println!("Throughput     : {:.2} M ticks/sec", (ITERS as f64 / total_s) / 1e6);
    println!("p50 latency    : {:.1} ns", percentile(&latencies_ns, 0.50));
    println!("p95 latency    : {:.1} ns", percentile(&latencies_ns, 0.95));
    println!("p99 latency    : {:.1} ns", percentile(&latencies_ns, 0.99));
    println!("p99.9 latency  : {:.1} ns", percentile(&latencies_ns, 0.999));
    println!("(sink={:.1})", sink);
}

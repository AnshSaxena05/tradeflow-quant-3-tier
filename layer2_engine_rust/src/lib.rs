pub mod dark_scorer;
pub mod engine;
pub mod lit_sor;
pub mod micro_decision;
pub mod telemetry_ewma;
pub mod types;

#[cfg(feature = "python")]
mod py_bindings {
    use pyo3::prelude::*;

    use crate::engine::RustExecutionEngine;
    use crate::types::{
        BookSnapshot, DarkPoolConfig, DarkPoolState, EwmaConfig, FillEvent, LitVenueQuote,
        MicroAction, MicroDecisionConfig, MicroSignalPrediction, Side, MAX_BOOK_LEVELS,
    };

    #[pyclass(name = "Side", eq, eq_int)]
    #[derive(Clone, Copy, PartialEq, Eq)]
    pub enum PySide {
        Buy = 1,
        Sell = -1,
    }

    impl From<PySide> for Side {
        fn from(s: PySide) -> Self {
            match s {
                PySide::Buy => Side::Buy,
                PySide::Sell => Side::Sell,
            }
        }
    }

    #[pyclass(name = "MicroAction", eq, eq_int)]
    #[derive(Clone, Copy, PartialEq, Eq)]
    pub enum PyMicroAction {
        PostPassive = 0,
        RouteSOR = 1,
        Hold = 2,
    }

    impl From<MicroAction> for PyMicroAction {
        fn from(a: MicroAction) -> Self {
            match a {
                MicroAction::PostPassive => PyMicroAction::PostPassive,
                MicroAction::RouteSOR => PyMicroAction::RouteSOR,
                MicroAction::Hold => PyMicroAction::Hold,
            }
        }
    }

    #[pyclass(name = "BookSnapshot")]
    #[derive(Clone)]
    pub struct PyBookSnapshot {
        pub inner: BookSnapshot,
    }

    #[pymethods]
    impl PyBookSnapshot {
        #[new]
        #[pyo3(signature = (
            timestamp_ns=0,
            quote_age_ns=0,
            bid_px=vec![0.0; 5],
            bid_sz=vec![0.0; 5],
            ask_px=vec![0.0; 5],
            ask_sz=vec![0.0; 5],
            recent_buy_vol=0.0,
            recent_sell_vol=0.0,
            queue_ahead=0.0,
            bid_cancel_rate=0.0,
            ask_cancel_rate=0.0
        ))]
        #[allow(clippy::too_many_arguments)]
        fn new(
            timestamp_ns: u64,
            quote_age_ns: u64,
            bid_px: Vec<f64>,
            bid_sz: Vec<f64>,
            ask_px: Vec<f64>,
            ask_sz: Vec<f64>,
            recent_buy_vol: f64,
            recent_sell_vol: f64,
            queue_ahead: f64,
            bid_cancel_rate: f64,
            ask_cancel_rate: f64,
        ) -> Self {
            let mut inner = BookSnapshot {
                timestamp_ns,
                quote_age_ns,
                recent_buy_vol,
                recent_sell_vol,
                queue_ahead,
                bid_cancel_rate,
                ask_cancel_rate,
                ..Default::default()
            };
            for i in 0..MAX_BOOK_LEVELS {
                if i < bid_px.len() {
                    inner.bid_px[i] = bid_px[i];
                }
                if i < bid_sz.len() {
                    inner.bid_sz[i] = bid_sz[i];
                }
                if i < ask_px.len() {
                    inner.ask_px[i] = ask_px[i];
                }
                if i < ask_sz.len() {
                    inner.ask_sz[i] = ask_sz[i];
                }
            }
            Self { inner }
        }
    }

    #[pyclass(name = "DarkPoolState")]
    #[derive(Clone)]
    pub struct PyDarkPoolState {
        pub inner: DarkPoolState,
    }

    #[pymethods]
    impl PyDarkPoolState {
        #[new]
        #[pyo3(signature = (venue_id, active=true, ewma_fill_prob=0.35, ewma_toxicity=0.0, fee_per_share=0.0, min_fill_qty=100.0, pull_count=1))]
        fn new(
            venue_id: u16,
            active: bool,
            ewma_fill_prob: f64,
            ewma_toxicity: f64,
            fee_per_share: f64,
            min_fill_qty: f64,
            pull_count: u64,
        ) -> Self {
            Self {
                inner: DarkPoolState {
                    venue_id,
                    active,
                    ewma_fill_prob,
                    ewma_toxicity,
                    fee_per_share,
                    min_fill_qty,
                    pull_count,
                    sim_true_fill_prob: -1.0,
                },
            }
        }
    }

    #[pyclass(name = "LitVenueQuote")]
    #[derive(Clone)]
    pub struct PyLitVenueQuote {
        pub inner: LitVenueQuote,
    }

    #[pymethods]
    impl PyLitVenueQuote {
        #[new]
        #[pyo3(signature = (venue_id, active=true, bid_px=0.0, bid_sz=0.0, ask_px=0.0, ask_sz=0.0, taker_fee=0.0, ewma_latency_ns=50000.0))]
        #[allow(clippy::too_many_arguments)]
        fn new(
            venue_id: u16,
            active: bool,
            bid_px: f64,
            bid_sz: f64,
            ask_px: f64,
            ask_sz: f64,
            taker_fee: f64,
            ewma_latency_ns: f64,
        ) -> Self {
            Self {
                inner: LitVenueQuote {
                    venue_id,
                    active,
                    bid_px,
                    bid_sz,
                    ask_px,
                    ask_sz,
                    taker_fee,
                    ewma_latency_ns,
                },
            }
        }
    }

    #[pyclass(name = "OrderDecision")]
    #[derive(Clone)]
    pub struct PyOrderDecision {
        #[pyo3(get)]
        pub action: PyMicroAction,
        #[pyo3(get)]
        pub limit_price: f64,
        #[pyo3(get)]
        pub obi: f64,
        #[pyo3(get)]
        pub p_fill: f64,
        #[pyo3(get)]
        pub passive_ev: f64,
        #[pyo3(get)]
        pub cross_ev: f64,
        #[pyo3(get)]
        pub crumbling_quote_triggered: bool,
        #[pyo3(get)]
        pub dark_routed_qty: f64,
        #[pyo3(get)]
        pub dark_venue_allocs: Vec<(u16, f64, f64)>,
        #[pyo3(get)]
        pub lit_allocated_qty: f64,
        #[pyo3(get)]
        pub lit_max_latency_ns: f64,
        #[pyo3(get)]
        pub lit_venue_allocs: Vec<(u16, f64, f64, f64)>,
    }

    #[pyclass(name = "ExecutionEngine")]
    pub struct PyExecutionEngine {
        inner: RustExecutionEngine,
    }

    #[pymethods]
    impl PyExecutionEngine {
        #[new]
        #[pyo3(signature = (parent_qty=0.0))]
        fn new(parent_qty: f64) -> Self {
            Self {
                inner: RustExecutionEngine::new(
                    parent_qty,
                    MicroDecisionConfig::default(),
                    DarkPoolConfig::default(),
                    EwmaConfig::default(),
                ),
            }
        }

        fn reset(&mut self, parent_qty: f64) {
            self.inner.reset(parent_qty);
        }

        fn configure_dark_pools(&mut self, pools: Vec<PyDarkPoolState>) {
            let raw: Vec<DarkPoolState> = pools.into_iter().map(|p| p.inner).collect();
            self.inner.configure_dark_pools(&raw);
        }

        fn configure_lit_venues(&mut self, venues: Vec<PyLitVenueQuote>) {
            let raw: Vec<LitVenueQuote> = venues.into_iter().map(|v| v.inner).collect();
            self.inner.configure_lit_venues(&raw);
        }

        #[pyo3(signature = (book, side, slice_qty, remaining_slice_ns, adverse_prob=0.0, predicted_adverse_move=0.0, ml_valid=false))]
        #[allow(clippy::too_many_arguments)]
        fn on_tick(
            &mut self,
            book: &PyBookSnapshot,
            side: PySide,
            slice_qty: f64,
            remaining_slice_ns: u64,
            adverse_prob: f64,
            predicted_adverse_move: f64,
            ml_valid: bool,
        ) -> PyOrderDecision {
            let ml = MicroSignalPrediction {
                adverse_prob,
                predicted_adverse_move,
                valid: ml_valid,
            };
            let dec = self.inner.on_tick(&book.inner, side.into(), slice_qty, remaining_slice_ns, ml);
            let dark_allocs = (0..dec.dark_plan.count)
                .map(|i| {
                    let it = dec.dark_plan.allocations[i];
                    (it.venue_id, it.alloc_qty, it.score)
                })
                .collect();
            let lit_allocs = (0..dec.lit_plan.count)
                .map(|i| {
                    let it = dec.lit_plan.allocations[i];
                    (it.venue_id, it.alloc_qty, it.net_price, it.release_delay_ns)
                })
                .collect();
            PyOrderDecision {
                action: dec.micro.action.into(),
                limit_price: dec.micro.limit_price,
                obi: dec.micro.obi,
                p_fill: dec.micro.p_fill,
                passive_ev: dec.micro.passive_ev,
                cross_ev: dec.micro.cross_ev,
                crumbling_quote_triggered: dec.micro.crumbling_quote_triggered,
                dark_routed_qty: dec.dark_plan.total_routed_qty,
                dark_venue_allocs: dark_allocs,
                lit_allocated_qty: dec.lit_plan.total_allocated_qty,
                lit_max_latency_ns: dec.lit_plan.max_latency_ns,
                lit_venue_allocs: lit_allocs,
            }
        }

        #[pyo3(signature = (venue_id, is_dark, is_passive, rejected, side, sent_qty, filled_qty, fill_price, mid_at_fill, mid_after_markout, observed_latency_ns, timestamp_ns))]
        #[allow(clippy::too_many_arguments)]
        fn on_fill(
            &mut self,
            venue_id: u16,
            is_dark: bool,
            is_passive: bool,
            rejected: bool,
            side: PySide,
            sent_qty: f64,
            filled_qty: f64,
            fill_price: f64,
            mid_at_fill: f64,
            mid_after_markout: f64,
            observed_latency_ns: f64,
            timestamp_ns: u64,
        ) {
            let ev = FillEvent {
                venue_id,
                is_dark,
                is_passive,
                rejected,
                side: side.into(),
                sent_qty,
                filled_qty,
                fill_price,
                mid_at_fill,
                mid_after_markout,
                observed_latency_ns,
                timestamp_ns,
            };
            self.inner.on_fill(&ev);
        }

        fn remaining_qty(&self) -> f64 {
            self.inner.telemetry().remaining_qty
        }

        fn total_filled_qty(&self) -> f64 {
            self.inner.telemetry().total_filled_qty
        }

        fn benchmark_ticks_gil_released(&mut self, py: Python<'_>, n_ticks: usize) -> f64 {
            let mut book = BookSnapshot {
                timestamp_ns: 1_000_000_000,
                quote_age_ns: 150_000,
                recent_buy_vol: 1400.0,
                recent_sell_vol: 1600.0,
                queue_ahead: 250.0,
                bid_cancel_rate: 80.0,
                ask_cancel_rate: 60.0,
                ..Default::default()
            };
            for i in 0..MAX_BOOK_LEVELS {
                book.bid_px[i] = 99.98 - 0.01 * (i as f64);
                book.ask_px[i] = 100.02 + 0.01 * (i as f64);
                book.bid_sz[i] = 600.0;
                book.ask_sz[i] = 600.0;
            }
            py.allow_threads(|| {
                let mut checksum = 0.0;
                for i in 0..n_ticks {
                    book.bid_sz[0] = 400.0 + ((i * 17) % 500) as f64;
                    book.ask_sz[0] = 400.0 + ((i * 29) % 500) as f64;
                    let dec = self.inner.on_tick(
                        &book,
                        Side::Buy,
                        500.0,
                        500_000_000,
                        MicroSignalPrediction::default(),
                    );
                    checksum += dec.micro.limit_price + dec.dark_plan.total_routed_qty;
                }
                checksum
            })
        }
    }

    #[pymodule]
    pub fn micro_exec_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_class::<PySide>()?;
        m.add_class::<PyMicroAction>()?;
        m.add_class::<PyBookSnapshot>()?;
        m.add_class::<PyDarkPoolState>()?;
        m.add_class::<PyLitVenueQuote>()?;
        m.add_class::<PyOrderDecision>()?;
        m.add_class::<PyExecutionEngine>()?;
        Ok(())
    }
}

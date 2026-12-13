#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "../layer2_engine_cpp/execution_engine.hpp"
#include "../layer3_ml_overlay/ml_inference.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using namespace micro_exec;

namespace {

/**
 * Native contiguous C++ buffer of BookSnapshot ticks so Python Layer 1 can drive
 * millions of ticks into ExecutionEngine with zero per-tick Python boxing and py::gil_scoped_release.
 */
struct BookBatch {
    std::vector<BookSnapshot> snapshots;

    static BookBatch from_numpy(
        py::array_t<uint64_t, py::array::c_style | py::array::forcecast> timestamps_ns,
        py::array_t<uint64_t, py::array::c_style | py::array::forcecast> quote_ages_ns,
        py::array_t<double, py::array::c_style | py::array::forcecast> bid_px,
        py::array_t<double, py::array::c_style | py::array::forcecast> bid_sz,
        py::array_t<double, py::array::c_style | py::array::forcecast> ask_px,
        py::array_t<double, py::array::c_style | py::array::forcecast> ask_sz,
        py::array_t<double, py::array::c_style | py::array::forcecast> recent_buy_vol,
        py::array_t<double, py::array::c_style | py::array::forcecast> recent_sell_vol,
        py::array_t<double, py::array::c_style | py::array::forcecast> queue_ahead,
        py::array_t<double, py::array::c_style | py::array::forcecast> bid_cancel_rate,
        py::array_t<double, py::array::c_style | py::array::forcecast> ask_cancel_rate) {
        const auto n = static_cast<std::size_t>(timestamps_ns.shape(0));
        auto check_1d = [n](const py::buffer_info& info, const char* name) {
            if (info.ndim != 1 || static_cast<std::size_t>(info.shape[0]) != n) {
                throw std::invalid_argument(std::string(name) + " must be 1D of length N");
            }
        };
        auto check_2d = [n](const py::buffer_info& info, const char* name) {
            if (info.ndim != 2 || static_cast<std::size_t>(info.shape[0]) != n ||
                static_cast<std::size_t>(info.shape[1]) != MAX_BOOK_LEVELS) {
                throw std::invalid_argument(std::string(name) + " must be 2D of shape (N, 5)");
            }
        };

        const auto ts_buf = timestamps_ns.request();
        const auto qa_buf = quote_ages_ns.request();
        const auto bp_buf = bid_px.request();
        const auto bs_buf = bid_sz.request();
        const auto ap_buf = ask_px.request();
        const auto as_buf = ask_sz.request();
        const auto rb_buf = recent_buy_vol.request();
        const auto rs_buf = recent_sell_vol.request();
        const auto qh_buf = queue_ahead.request();
        const auto bc_buf = bid_cancel_rate.request();
        const auto ac_buf = ask_cancel_rate.request();

        check_1d(ts_buf, "timestamps_ns");
        check_1d(qa_buf, "quote_ages_ns");
        check_2d(bp_buf, "bid_px");
        check_2d(bs_buf, "bid_sz");
        check_2d(ap_buf, "ask_px");
        check_2d(as_buf, "ask_sz");
        check_1d(rb_buf, "recent_buy_vol");
        check_1d(rs_buf, "recent_sell_vol");
        check_1d(qh_buf, "queue_ahead");
        check_1d(bc_buf, "bid_cancel_rate");
        check_1d(ac_buf, "ask_cancel_rate");

        const auto* ts_p = static_cast<const uint64_t*>(ts_buf.ptr);
        const auto* qa_p = static_cast<const uint64_t*>(qa_buf.ptr);
        const auto* bp_p = static_cast<const double*>(bp_buf.ptr);
        const auto* bs_p = static_cast<const double*>(bs_buf.ptr);
        const auto* ap_p = static_cast<const double*>(ap_buf.ptr);
        const auto* as_p = static_cast<const double*>(as_buf.ptr);
        const auto* rb_p = static_cast<const double*>(rb_buf.ptr);
        const auto* rs_p = static_cast<const double*>(rs_buf.ptr);
        const auto* qh_p = static_cast<const double*>(qh_buf.ptr);
        const auto* bc_p = static_cast<const double*>(bc_buf.ptr);
        const auto* ac_p = static_cast<const double*>(ac_buf.ptr);

        BookBatch batch;
        batch.snapshots.resize(n);
        {
            py::gil_scoped_release release;
            for (std::size_t i = 0; i < n; ++i) {
                BookSnapshot& b = batch.snapshots[i];
                b.timestamp_ns = ts_p[i];
                b.quote_age_ns = qa_p[i];
                for (std::size_t lvl = 0; lvl < MAX_BOOK_LEVELS; ++lvl) {
                    const std::size_t off = i * MAX_BOOK_LEVELS + lvl;
                    b.bid_px[lvl] = bp_p[off];
                    b.bid_sz[lvl] = bs_p[off];
                    b.ask_px[lvl] = ap_p[off];
                    b.ask_sz[lvl] = as_p[off];
                }
                b.recent_buy_vol = rb_p[i];
                b.recent_sell_vol = rs_p[i];
                b.queue_ahead = qh_p[i];
                b.bid_cancel_rate = bc_p[i];
                b.ask_cancel_rate = ac_p[i];
            }
        }
        return batch;
    }

    static BookBatch generate_synthetic(std::size_t n_ticks, double start_mid, double half_spread, uint64_t seed) {
        BookBatch batch;
        batch.snapshots.resize(n_ticks);
        py::gil_scoped_release release;
        uint64_t state = seed ^ 0x9E3779B97F4A7C15ULL;
        auto next_u01 = [&state]() noexcept -> double {
            state += 0x9E3779B97F4A7C15ULL;
            uint64_t z = state;
            z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
            z = z ^ (z >> 31U);
            return static_cast<double>(z >> 11U) * (1.0 / 9007199254740992.0);
        };

        double mid = start_mid;
        for (std::size_t i = 0; i < n_ticks; ++i) {
            mid += (next_u01() - 0.5) * 0.008;
            BookSnapshot& b = batch.snapshots[i];
            b.timestamp_ns = 1'000'000'000ULL + i * 1'000'000ULL;
            b.quote_age_ns = 100'000ULL + (i % 8) * 75'000ULL;
            const bool toxic = (i % 9 == 0);
            for (std::size_t lvl = 0; lvl < MAX_BOOK_LEVELS; ++lvl) {
                b.bid_px[lvl] = mid - half_spread - 0.01 * static_cast<double>(lvl);
                b.ask_px[lvl] = mid + half_spread + 0.01 * static_cast<double>(lvl);
                b.bid_sz[lvl] = 450.0 + 500.0 * next_u01();
                b.ask_sz[lvl] = 450.0 + 500.0 * next_u01();
            }
            if (toxic) {
                b.bid_sz[0] = 25.0 + 30.0 * next_u01();
                b.bid_cancel_rate = 700.0 + 400.0 * next_u01();
                b.recent_sell_vol = 5500.0 + 3000.0 * next_u01();
                b.recent_buy_vol = 400.0;
            } else {
                b.bid_cancel_rate = 40.0 + 40.0 * next_u01();
                b.recent_sell_vol = 1500.0 + 1000.0 * next_u01();
                b.recent_buy_vol = 1500.0 + 1000.0 * next_u01();
            }
            b.ask_cancel_rate = 40.0 + 40.0 * next_u01();
            b.queue_ahead = 150.0 + 200.0 * next_u01();
        }
        return batch;
    }

    [[nodiscard]] std::size_t size() const noexcept { return snapshots.size(); }
    [[nodiscard]] const BookSnapshot& get(std::size_t idx) const {
        if (idx >= snapshots.size()) {
            throw std::out_of_range("BookBatch index out of range");
        }
        return snapshots[idx];
    }
};

}  // namespace

PYBIND11_MODULE(micro_exec_cpp_ext, m) {
    m.doc() = "Zero-allocation C++20 Micro-Execution, Smart Order Router & ML Inference pybind11 bridge";

    py::enum_<Side>(m, "Side")
        .value("Buy", Side::Buy)
        .value("Sell", Side::Sell);

    py::enum_<MicroAction>(m, "MicroAction")
        .value("PostPassive", MicroAction::PostPassive)
        .value("RouteSOR", MicroAction::RouteSOR)
        .value("Hold", MicroAction::Hold);

    py::class_<BookSnapshot>(m, "BookSnapshot")
        .def(py::init<>())
        .def_readwrite("timestamp_ns", &BookSnapshot::timestamp_ns)
        .def_readwrite("quote_age_ns", &BookSnapshot::quote_age_ns)
        .def_readwrite("bid_px", &BookSnapshot::bid_px)
        .def_readwrite("bid_sz", &BookSnapshot::bid_sz)
        .def_readwrite("ask_px", &BookSnapshot::ask_px)
        .def_readwrite("ask_sz", &BookSnapshot::ask_sz)
        .def_readwrite("recent_buy_vol", &BookSnapshot::recent_buy_vol)
        .def_readwrite("recent_sell_vol", &BookSnapshot::recent_sell_vol)
        .def_readwrite("queue_ahead", &BookSnapshot::queue_ahead)
        .def_readwrite("bid_cancel_rate", &BookSnapshot::bid_cancel_rate)
        .def_readwrite("ask_cancel_rate", &BookSnapshot::ask_cancel_rate)
        .def("mid_price", &BookSnapshot::mid_price)
        .def("half_spread", &BookSnapshot::half_spread)
        .def("spread_bps", &BookSnapshot::spread_bps)
        .def("microprice", &BookSnapshot::microprice);

    py::class_<BookBatch>(m, "BookBatch")
        .def_static("from_numpy", &BookBatch::from_numpy)
        .def_static("generate_synthetic", &BookBatch::generate_synthetic,
                    py::arg("n_ticks"), py::arg("start_mid") = 100.0,
                    py::arg("half_spread") = 0.02, py::arg("seed") = 42ULL)
        .def("__len__", &BookBatch::size)
        .def("__getitem__", &BookBatch::get);

    py::class_<MicroSignalPrediction>(m, "MicroSignalPrediction")
        .def(py::init<>())
        .def(py::init([](double prob, double move, bool valid) {
            return MicroSignalPrediction{prob, move, valid};
        }), py::arg("adverse_prob"), py::arg("predicted_adverse_move"), py::arg("valid") = true)
        .def_readwrite("adverse_prob", &MicroSignalPrediction::adverse_prob)
        .def_readwrite("predicted_adverse_move", &MicroSignalPrediction::predicted_adverse_move)
        .def_readwrite("valid", &MicroSignalPrediction::valid);

    py::class_<MicroDecisionConfig>(m, "MicroDecisionConfig")
        .def(py::init<>())
        .def_readwrite("obi_decay_alpha", &MicroDecisionConfig::obi_decay_alpha)
        .def_readwrite("obi_queue_sensitivity", &MicroDecisionConfig::obi_queue_sensitivity)
        .def_readwrite("crumbling_obi_threshold", &MicroDecisionConfig::crumbling_obi_threshold)
        .def_readwrite("crumbling_bbo_ratio", &MicroDecisionConfig::crumbling_bbo_ratio)
        .def_readwrite("crumbling_cancel_ratio", &MicroDecisionConfig::crumbling_cancel_ratio)
        .def_readwrite("default_miss_cost_bps", &MicroDecisionConfig::default_miss_cost_bps)
        .def_readwrite("default_adverse_move_bps", &MicroDecisionConfig::default_adverse_move_bps)
        .def_readwrite("adverse_prob_trigger", &MicroDecisionConfig::adverse_prob_trigger)
        .def_readwrite("passive_edge_threshold", &MicroDecisionConfig::passive_edge_threshold)
        .def_readwrite("force_cross_remaining_ns", &MicroDecisionConfig::force_cross_remaining_ns);

    py::class_<MicroDecisionResult>(m, "MicroDecisionResult")
        .def_readonly("action", &MicroDecisionResult::action)
        .def_readonly("limit_price", &MicroDecisionResult::limit_price)
        .def_readonly("target_qty", &MicroDecisionResult::target_qty)
        .def_readonly("obi", &MicroDecisionResult::obi)
        .def_readonly("p_fill", &MicroDecisionResult::p_fill)
        .def_readonly("passive_ev", &MicroDecisionResult::passive_ev)
        .def_readonly("cross_ev", &MicroDecisionResult::cross_ev)
        .def_readonly("crumbling_quote_triggered", &MicroDecisionResult::crumbling_quote_triggered);

    py::class_<DarkPoolConfig>(m, "DarkPoolConfig")
        .def(py::init<>())
        .def_readwrite("ucb_exploration_c", &DarkPoolConfig::ucb_exploration_c)
        .def_readwrite("context_toxicity_weight", &DarkPoolConfig::context_toxicity_weight)
        .def_readwrite("default_min_fill_qty", &DarkPoolConfig::default_min_fill_qty)
        .def_readwrite("max_single_pool_frac", &DarkPoolConfig::max_single_pool_frac);

    py::class_<DarkPoolState>(m, "DarkPoolState")
        .def(py::init<>())
        .def(py::init([](uint16_t id, bool active, double p, double tau, double fee, double mfq, uint64_t pulls, double sim_p) {
            return DarkPoolState{id, active, p, tau, fee, mfq, pulls, sim_p};
        }), py::arg("venue_id"), py::arg("active") = true, py::arg("ewma_fill_prob") = 0.35,
           py::arg("ewma_toxicity") = 0.0, py::arg("fee_per_share") = 0.0,
           py::arg("min_fill_qty") = 100.0, py::arg("pull_count") = 1,
           py::arg("sim_true_fill_prob") = -1.0)
        .def_readwrite("venue_id", &DarkPoolState::venue_id)
        .def_readwrite("active", &DarkPoolState::active)
        .def_readwrite("ewma_fill_prob", &DarkPoolState::ewma_fill_prob)
        .def_readwrite("ewma_toxicity", &DarkPoolState::ewma_toxicity)
        .def_readwrite("fee_per_share", &DarkPoolState::fee_per_share)
        .def_readwrite("min_fill_qty", &DarkPoolState::min_fill_qty)
        .def_readwrite("pull_count", &DarkPoolState::pull_count)
        .def_readwrite("sim_true_fill_prob", &DarkPoolState::sim_true_fill_prob);

    py::class_<DarkPoolPlanItem>(m, "DarkPoolPlanItem")
        .def_readonly("venue_id", &DarkPoolPlanItem::venue_id)
        .def_readonly("pool_index", &DarkPoolPlanItem::pool_index)
        .def_readonly("alloc_qty", &DarkPoolPlanItem::alloc_qty)
        .def_readonly("min_fill_qty", &DarkPoolPlanItem::min_fill_qty)
        .def_readonly("score", &DarkPoolPlanItem::score);

    py::class_<DarkPoolPlan>(m, "DarkPoolPlan")
        .def_readonly("count", &DarkPoolPlan::count)
        .def_readonly("total_routed_qty", &DarkPoolPlan::total_routed_qty)
        .def_readonly("residual_qty", &DarkPoolPlan::residual_qty)
        .def("items", [](const DarkPoolPlan& p) {
            std::vector<DarkPoolPlanItem> out;
            out.reserve(p.count);
            for (uint8_t i = 0; i < p.count; ++i) out.push_back(p.allocations[i]);
            return out;
        });

    py::class_<LitVenueQuote>(m, "LitVenueQuote")
        .def(py::init<>())
        .def(py::init([](uint16_t id, bool active, double bpx, double bsz, double apx, double asz, double fee, double lat) {
            return LitVenueQuote{id, active, bpx, bsz, apx, asz, fee, lat};
        }), py::arg("venue_id"), py::arg("active") = true, py::arg("bid_px") = 0.0,
           py::arg("bid_sz") = 0.0, py::arg("ask_px") = 0.0, py::arg("ask_sz") = 0.0,
           py::arg("taker_fee") = 0.0, py::arg("ewma_latency_ns") = 50'000.0)
        .def_readwrite("venue_id", &LitVenueQuote::venue_id)
        .def_readwrite("active", &LitVenueQuote::active)
        .def_readwrite("bid_px", &LitVenueQuote::bid_px)
        .def_readwrite("bid_sz", &LitVenueQuote::bid_sz)
        .def_readwrite("ask_px", &LitVenueQuote::ask_px)
        .def_readwrite("ask_sz", &LitVenueQuote::ask_sz)
        .def_readwrite("taker_fee", &LitVenueQuote::taker_fee)
        .def_readwrite("ewma_latency_ns", &LitVenueQuote::ewma_latency_ns);

    py::class_<LitAllocationItem>(m, "LitAllocationItem")
        .def_readonly("venue_id", &LitAllocationItem::venue_id)
        .def_readonly("venue_index", &LitAllocationItem::venue_index)
        .def_readonly("alloc_qty", &LitAllocationItem::alloc_qty)
        .def_readonly("gross_price", &LitAllocationItem::gross_price)
        .def_readonly("net_price", &LitAllocationItem::net_price)
        .def_readonly("taker_fee", &LitAllocationItem::taker_fee)
        .def_readonly("ewma_latency_ns", &LitAllocationItem::ewma_latency_ns)
        .def_readonly("release_delay_ns", &LitAllocationItem::release_delay_ns);

    py::class_<LitAllocationPlan>(m, "LitAllocationPlan")
        .def_readonly("count", &LitAllocationPlan::count)
        .def_readonly("total_allocated_qty", &LitAllocationPlan::total_allocated_qty)
        .def_readonly("unfilled_qty", &LitAllocationPlan::unfilled_qty)
        .def_readonly("max_latency_ns", &LitAllocationPlan::max_latency_ns)
        .def_readonly("expected_vwap", &LitAllocationPlan::expected_vwap)
        .def_readonly("expected_net_vwap", &LitAllocationPlan::expected_net_vwap)
        .def("items", [](const LitAllocationPlan& p) {
            std::vector<LitAllocationItem> out;
            out.reserve(p.count);
            for (uint8_t i = 0; i < p.count; ++i) out.push_back(p.allocations[i]);
            return out;
        });

    py::class_<OrderDecision>(m, "OrderDecision")
        .def_readonly("micro", &OrderDecision::micro)
        .def_readonly("dark_plan", &OrderDecision::dark_plan)
        .def_readonly("lit_plan", &OrderDecision::lit_plan)
        .def_readonly("predicted_adverse_prob", &OrderDecision::predicted_adverse_prob)
        .def_readonly("predicted_adverse_move", &OrderDecision::predicted_adverse_move);

    py::class_<FillEvent>(m, "FillEvent")
        .def(py::init<>())
        .def_readwrite("venue_id", &FillEvent::venue_id)
        .def_readwrite("is_dark", &FillEvent::is_dark)
        .def_readwrite("is_passive", &FillEvent::is_passive)
        .def_readwrite("rejected", &FillEvent::rejected)
        .def_readwrite("side", &FillEvent::side)
        .def_readwrite("sent_qty", &FillEvent::sent_qty)
        .def_readwrite("filled_qty", &FillEvent::filled_qty)
        .def_readwrite("fill_price", &FillEvent::fill_price)
        .def_readwrite("mid_at_fill", &FillEvent::mid_at_fill)
        .def_readwrite("mid_after_markout", &FillEvent::mid_after_markout)
        .def_readwrite("observed_latency_ns", &FillEvent::observed_latency_ns)
        .def_readwrite("timestamp_ns", &FillEvent::timestamp_ns);

    py::class_<EwmaConfig>(m, "EwmaConfig")
        .def(py::init<>())
        .def_readwrite("alpha_latency", &EwmaConfig::alpha_latency)
        .def_readwrite("alpha_fill_prob", &EwmaConfig::alpha_fill_prob)
        .def_readwrite("alpha_toxicity", &EwmaConfig::alpha_toxicity);

    py::class_<TelemetrySnapshot>(m, "TelemetrySnapshot")
        .def_readonly("initial_parent_qty", &TelemetrySnapshot::initial_parent_qty)
        .def_readonly("remaining_qty", &TelemetrySnapshot::remaining_qty)
        .def_readonly("total_filled_qty", &TelemetrySnapshot::total_filled_qty)
        .def_readonly("passive_filled_qty", &TelemetrySnapshot::passive_filled_qty)
        .def_readonly("dark_filled_qty", &TelemetrySnapshot::dark_filled_qty)
        .def_readonly("lit_filled_qty", &TelemetrySnapshot::lit_filled_qty)
        .def_readonly("notional_filled", &TelemetrySnapshot::notional_filled)
        .def_readonly("avg_fill_price", &TelemetrySnapshot::avg_fill_price)
        .def_readonly("total_decisions", &TelemetrySnapshot::total_decisions)
        .def_readonly("total_passive_posts", &TelemetrySnapshot::total_passive_posts)
        .def_readonly("total_dark_routes", &TelemetrySnapshot::total_dark_routes)
        .def_readonly("total_lit_routes", &TelemetrySnapshot::total_lit_routes)
        .def_readonly("total_crumbling_triggers", &TelemetrySnapshot::total_crumbling_triggers)
        .def_readonly("dark_fill_probs", &TelemetrySnapshot::dark_fill_probs)
        .def_readonly("dark_toxicities", &TelemetrySnapshot::dark_toxicities)
        .def_readonly("lit_latencies_ns", &TelemetrySnapshot::lit_latencies_ns);

    py::class_<EngineConfig>(m, "EngineConfig")
        .def(py::init<>())
        .def_readwrite("micro_cfg", &EngineConfig::micro_cfg)
        .def_readwrite("dark_cfg", &EngineConfig::dark_cfg)
        .def_readwrite("ewma_cfg", &EngineConfig::ewma_cfg)
        .def_readwrite("enable_ml_overlay", &EngineConfig::enable_ml_overlay);

    py::class_<ExecutionEngine::BatchSimResult>(m, "BatchSimResult")
        .def_readonly("slice_filled_qty", &ExecutionEngine::BatchSimResult::slice_filled_qty)
        .def_readonly("slice_notional", &ExecutionEngine::BatchSimResult::slice_notional)
        .def_readonly("passive_filled_qty", &ExecutionEngine::BatchSimResult::passive_filled_qty)
        .def_readonly("dark_filled_qty", &ExecutionEngine::BatchSimResult::dark_filled_qty)
        .def_readonly("lit_filled_qty", &ExecutionEngine::BatchSimResult::lit_filled_qty)
        .def_readonly("ticks_processed", &ExecutionEngine::BatchSimResult::ticks_processed)
        .def_readonly("passive_posts", &ExecutionEngine::BatchSimResult::passive_posts)
        .def_readonly("sor_routes", &ExecutionEngine::BatchSimResult::sor_routes)
        .def_readonly("crumbling_triggers", &ExecutionEngine::BatchSimResult::crumbling_triggers);

    py::class_<AdverseSelectionModel>(m, "AdverseSelectionModel")
        .def(py::init<>())
        .def("init_default_linear", &AdverseSelectionModel::init_default_linear)
        .def("set_linear_weights", &AdverseSelectionModel::set_linear_weights,
             py::arg("weights"), py::arg("bias"), py::arg("move_scale_bps") = 4.0)
        .def("load_tree_ensemble",
             [](AdverseSelectionModel& self,
                const std::vector<int32_t>& feature_idx,
                const std::vector<int32_t>& left_child,
                const std::vector<int32_t>& right_child,
                const std::vector<double>& threshold_or_val,
                const std::vector<uint32_t>& tree_roots,
                double base_score,
                double expected_move_scale_bps) {
                 const std::size_t n = feature_idx.size();
                 if (left_child.size() != n || right_child.size() != n || threshold_or_val.size() != n) {
                     throw std::invalid_argument("All flat node arrays must have equal length");
                 }
                 std::vector<FlatTreeNode> nodes(n);
                 for (std::size_t i = 0; i < n; ++i) {
                     nodes[i] = FlatTreeNode{
                         feature_idx[i], left_child[i], right_child[i], threshold_or_val[i]};
                 }
                 self.load_tree_ensemble(nodes, tree_roots, base_score, expected_move_scale_bps);
             })
        .def("predict_prob_from_features", &AdverseSelectionModel::predict_prob_from_features)
        .def("predict", &AdverseSelectionModel::predict)
        .def("predict_batch",
             [](const AdverseSelectionModel& self,
                py::array_t<double, py::array::c_style | py::array::forcecast> X) {
                 const auto buf = X.request();
                 if (buf.ndim != 2 || static_cast<std::size_t>(buf.shape[1]) != NUM_ML_FEATURES) {
                     throw std::invalid_argument("X must have shape (N, 10)");
                 }
                 const auto n = static_cast<std::size_t>(buf.shape[0]);
                 const auto* xp = static_cast<const double*>(buf.ptr);
                 py::array_t<double> probs(n);
                 auto* pp = static_cast<double*>(probs.request().ptr);
                 {
                     py::gil_scoped_release release;
                     std::array<double, NUM_ML_FEATURES> feat{};
                     for (std::size_t i = 0; i < n; ++i) {
                         std::memcpy(feat.data(), xp + i * NUM_ML_FEATURES, NUM_ML_FEATURES * sizeof(double));
                         pp[i] = self.predict_prob_from_features(feat);
                     }
                 }
                 return probs;
             })
        .def("using_tree_ensemble", &AdverseSelectionModel::using_tree_ensemble)
        .def("num_trees", &AdverseSelectionModel::num_trees)
        .def("num_nodes", &AdverseSelectionModel::num_nodes);

    py::class_<MicroDecisionEngine>(m, "MicroDecisionEngine")
        .def(py::init<MicroDecisionConfig>(), py::arg("config") = MicroDecisionConfig{})
        .def("compute_obi", &MicroDecisionEngine::compute_obi)
        .def("evaluate", &MicroDecisionEngine::evaluate,
             py::arg("book"), py::arg("side"), py::arg("slice_qty"),
             py::arg("remaining_slice_ns"), py::arg("ml_pred") = MicroSignalPrediction{});

    py::class_<DarkPoolScorer>(m, "DarkPoolScorer")
        .def(py::init<DarkPoolConfig>(), py::arg("config") = DarkPoolConfig{})
        .def("score_and_allocate",
             [](const DarkPoolScorer& self,
                double aggressive_qty,
                double half_spread,
                const std::vector<DarkPoolState>& pools,
                double adverse_prob) {
                 std::array<DarkPoolState, MAX_DARK_POOLS> arr{};
                 const std::size_t n = std::min(pools.size(), MAX_DARK_POOLS);
                 for (std::size_t i = 0; i < n; ++i) arr[i] = pools[i];
                 return self.score_and_allocate(aggressive_qty, half_spread, arr, n, adverse_prob);
             },
             py::arg("aggressive_qty"), py::arg("half_spread"), py::arg("pools"),
             py::arg("adverse_prob") = 0.0);

    py::class_<LitSmartOrderRouter>(m, "LitSmartOrderRouter")
        .def(py::init<>())
        .def("allocate",
             [](const LitSmartOrderRouter& self,
                double remaining_qty,
                Side side,
                const std::vector<LitVenueQuote>& venues) {
                 std::array<LitVenueQuote, MAX_LIT_VENUES> arr{};
                 const std::size_t n = std::min(venues.size(), MAX_LIT_VENUES);
                 for (std::size_t i = 0; i < n; ++i) arr[i] = venues[i];
                 return self.allocate(remaining_qty, side, arr, n);
             });

    py::class_<ExecutionEngine>(m, "ExecutionEngine")
        .def(py::init<double, EngineConfig>(),
             py::arg("parent_qty") = 0.0, py::arg("config") = EngineConfig{})
        .def("reset", &ExecutionEngine::reset)
        .def("configure_dark_pools",
             [](ExecutionEngine& self, const std::vector<DarkPoolState>& pools) {
                 std::array<DarkPoolState, MAX_DARK_POOLS> arr{};
                 const std::size_t n = std::min(pools.size(), MAX_DARK_POOLS);
                 for (std::size_t i = 0; i < n; ++i) arr[i] = pools[i];
                 self.configure_dark_pools(arr, n);
             })
        .def("configure_lit_venues",
             [](ExecutionEngine& self, const std::vector<LitVenueQuote>& venues) {
                 std::array<LitVenueQuote, MAX_LIT_VENUES> arr{};
                 const std::size_t n = std::min(venues.size(), MAX_LIT_VENUES);
                 for (std::size_t i = 0; i < n; ++i) arr[i] = venues[i];
                 self.configure_lit_venues(arr, n);
             })
        .def("set_ml_enabled", &ExecutionEngine::set_ml_enabled)
        .def("ml_enabled", &ExecutionEngine::ml_enabled)
        .def("ml_model", py::overload_cast<>(&ExecutionEngine::ml_model),
             py::return_value_policy::reference_internal)
        .def("on_tick", &ExecutionEngine::on_tick)
        .def("route_lit_remainder", &ExecutionEngine::route_lit_remainder)
        .def("on_fill", &ExecutionEngine::on_fill)
        .def("telemetry", &ExecutionEngine::telemetry)
        .def("execute_slice_from_batch",
             [](ExecutionEngine& self,
                const BookBatch& batch,
                std::size_t start_idx,
                std::size_t count,
                Side side,
                double slice_qty,
                uint64_t slice_duration_ns,
                uint64_t rng_seed,
                bool record_fills,
                bool sync_lit_bbo_from_book) {
                 if (start_idx >= batch.snapshots.size()) {
                     return std::make_pair(ExecutionEngine::BatchSimResult{}, std::vector<FillEvent>{});
                 }
                 const std::size_t avail = std::min(count, batch.snapshots.size() - start_idx);
                 std::vector<FillEvent> fill_buf;
                 std::size_t fill_count = 0;
                 if (record_fills) {
                     fill_buf.resize(avail * 4 + 16);
                 }
                 ExecutionEngine::BatchSimResult res;
                 {
                     py::gil_scoped_release release;
                     res = self.execute_slice_ticks(
                         batch.snapshots.data() + start_idx,
                         avail,
                         side,
                         slice_qty,
                         slice_duration_ns,
                         rng_seed,
                         record_fills ? fill_buf.data() : nullptr,
                         fill_buf.size(),
                         &fill_count,
                         sync_lit_bbo_from_book);
                 }
                 if (record_fills) {
                     fill_buf.resize(fill_count);
                 }
                 return std::make_pair(res, std::move(fill_buf));
             },
             py::arg("batch"), py::arg("start_idx"), py::arg("count"),
             py::arg("side"), py::arg("slice_qty"), py::arg("slice_duration_ns"),
             py::arg("rng_seed") = 42ULL, py::arg("record_fills") = true,
             py::arg("sync_lit_bbo_from_book") = true)
        .def("benchmark_ticks_gil_released",
             [](ExecutionEngine& self,
                const BookBatch& batch,
                Side side,
                double slice_qty,
                uint64_t remaining_slice_ns) {
                 const std::size_t n = batch.snapshots.size();
                 double checksum = 0.0;
                 {
                     py::gil_scoped_release release;
                     for (std::size_t i = 0; i < n; ++i) {
                         const OrderDecision dec = self.on_tick(
                             batch.snapshots[i], side, slice_qty, remaining_slice_ns);
                         checksum += dec.micro.limit_price + dec.dark_plan.total_routed_qty;
                     }
                 }
                 return checksum;
             },
             py::arg("batch"), py::arg("side") = Side::Buy,
             py::arg("slice_qty") = 500.0, py::arg("remaining_slice_ns") = 500'000'000ULL);
}

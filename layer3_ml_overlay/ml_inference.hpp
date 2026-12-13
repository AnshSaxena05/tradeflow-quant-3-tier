#pragma once

#include "../layer2_engine_cpp/common_types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace micro_exec {

inline constexpr std::size_t MAX_ML_TREES = 64;
inline constexpr std::size_t MAX_ML_NODES = 2048;

/**
 * Extracts 10 scale-invariant, side-symmetric microstructure features from BookSnapshot
 * with zero heap allocations. Must stay bit-exact with layer3_ml_overlay/adverse_model.py.
 */
inline void extract_ml_features(
    const BookSnapshot& book,
    Side side,
    std::array<double, NUM_ML_FEATURES>& out) noexcept {
    const double sgn = (side == Side::Buy) ? 1.0 : -1.0;

    const double b0 = std::max(0.0, book.bid_sz[0]);
    const double a0 = std::max(0.0, book.ask_sz[0]);
    const double obi_l1 = (b0 - a0) / (b0 + a0 + 1e-12);

    auto compute_obi_n = [&](std::size_t levels) noexcept -> double {
        double bw = 0.0;
        double aw = 0.0;
        double w = 1.0;
        const double decay = std::exp(-0.55);
        for (std::size_t i = 0; i < levels; ++i) {
            bw += w * std::max(0.0, book.bid_sz[i]);
            aw += w * std::max(0.0, book.ask_sz[i]);
            w *= decay;
        }
        return (bw - aw) / (bw + aw + 1e-12);
    };

    const double obi_l3 = compute_obi_n(3);
    const double obi_l5 = compute_obi_n(MAX_BOOK_LEVELS);

    const double buy_v = std::max(0.0, book.recent_buy_vol);
    const double sell_v = std::max(0.0, book.recent_sell_vol);
    const double trade_imb = (buy_v - sell_v) / (buy_v + sell_v + 1.0);

    const double mid = book.mid_price();
    const double spread_bps = book.spread_bps();

    double bid_sum = 0.0;
    double ask_sum = 0.0;
    for (std::size_t i = 0; i < MAX_BOOK_LEVELS; ++i) {
        bid_sum += std::max(0.0, book.bid_sz[i]);
        ask_sum += std::max(0.0, book.ask_sz[i]);
    }
    const double own_bbo_ratio = (side == Side::Buy)
        ? (b0 / (bid_sum + 1e-12))
        : (a0 / (ask_sum + 1e-12));
    const double opp_bbo_ratio = (side == Side::Buy)
        ? (a0 / (ask_sum + 1e-12))
        : (b0 / (bid_sum + 1e-12));

    const double own_cancel = std::max(0.0, (side == Side::Buy) ? book.bid_cancel_rate : book.ask_cancel_rate);
    const double opp_cancel = std::max(0.0, (side == Side::Buy) ? book.ask_cancel_rate : book.bid_cancel_rate);
    const double cancel_imb = (own_cancel - opp_cancel) / (own_cancel + opp_cancel + 1.0);

    const double micro_skew_bps = (mid > 0.0)
        ? (((book.microprice() - mid) / mid) * 10000.0)
        : 0.0;

    const double quote_age_ms = static_cast<double>(book.quote_age_ns) * 1e-6;

    out[0] = sgn * obi_l1;
    out[1] = sgn * obi_l3;
    out[2] = sgn * obi_l5;
    out[3] = sgn * trade_imb;
    out[4] = spread_bps;
    out[5] = own_bbo_ratio;
    out[6] = opp_bbo_ratio;
    out[7] = cancel_imb;
    out[8] = sgn * micro_skew_bps;
    out[9] = std::log1p(std::max(0.0, quote_age_ms));
}

struct FlatTreeNode {
    int32_t feature_idx{-1};   // -1 indicates leaf node
    int32_t left_child{-1};    // <= threshold (or default_left)
    int32_t right_child{-1};   // > threshold
    double threshold_or_val{0.0};
};

/**
 * Zero-allocation GBDT / LightGBM tree ensemble evaluator + linear fallback.
 * Loaded offline from Python-exported LightGBM trees; hot path predict() uses stack arrays only.
 */
class AdverseSelectionModel {
public:
    AdverseSelectionModel() noexcept { init_default_linear(); }

    void init_default_linear() noexcept {
        use_trees_ = false;
        num_trees_ = 0;
        num_nodes_ = 0;
        base_score_ = -1.35;
        expected_move_scale_bps_ = 4.0;
        // Domain-calibrated default weights before LightGBM export override:
        // Adverse risk rises with toxic cancel imbalance, thin own BBO, aggressive trade flow, and wide spreads.
        linear_weights_ = {
            -0.35,  // f0: side-signed OBI L1
            -0.55,  // f1: side-signed OBI L3
            -0.45,  // f2: side-signed OBI L5
            -0.75,  // f3: side-signed trade imbalance
             0.18,  // f4: spread bps
            -1.40,  // f5: own BBO ratio (thin top-of-book -> higher risk)
             0.35,  // f6: opp BBO ratio
             1.35,  // f7: cancel imbalance (own cancels surging)
            -0.22,  // f8: microprice skew bps
             0.08   // f9: log1p(quote age ms)
        };
    }

    void set_linear_weights(
        const std::array<double, NUM_ML_FEATURES>& weights,
        double bias,
        double move_scale_bps = 4.0) noexcept {
        use_trees_ = false;
        linear_weights_ = weights;
        base_score_ = bias;
        expected_move_scale_bps_ = std::max(0.0, move_scale_bps);
    }

    /**
     * Load flattened LightGBM tree nodes exported from Python (setup-time only).
     */
    void load_tree_ensemble(
        const std::vector<FlatTreeNode>& nodes,
        const std::vector<uint32_t>& tree_roots,
        double base_score,
        double expected_move_scale_bps) {
        if (nodes.size() > MAX_ML_NODES) {
            throw std::invalid_argument("Tree ensemble exceeds MAX_ML_NODES");
        }
        if (tree_roots.size() > MAX_ML_TREES) {
            throw std::invalid_argument("Tree ensemble exceeds MAX_ML_TREES");
        }
        std::copy(nodes.begin(), nodes.end(), nodes_.begin());
        std::copy(tree_roots.begin(), tree_roots.end(), tree_roots_.begin());
        num_nodes_ = static_cast<uint32_t>(nodes.size());
        num_trees_ = static_cast<uint32_t>(tree_roots.size());
        base_score_ = base_score;
        expected_move_scale_bps_ = std::max(0.0, expected_move_scale_bps);
        use_trees_ = (num_trees_ > 0 && num_nodes_ > 0);
    }

    [[nodiscard]] double predict_margin_from_features(
        const std::array<double, NUM_ML_FEATURES>& features) const noexcept {
        if (!use_trees_) {
            double z = base_score_;
            for (std::size_t i = 0; i < NUM_ML_FEATURES; ++i) {
                z += linear_weights_[i] * features[i];
            }
            return z;
        }

        double z = base_score_;
        for (uint32_t t = 0; t < num_trees_; ++t) {
            int32_t idx = static_cast<int32_t>(tree_roots_[t]);
            while (idx >= 0 && static_cast<uint32_t>(idx) < num_nodes_) {
                const auto& node = nodes_[static_cast<std::size_t>(idx)];
                if (node.feature_idx < 0) {
                    z += node.threshold_or_val;
                    break;
                }
                const double val = features[static_cast<std::size_t>(node.feature_idx)];
                idx = (val <= node.threshold_or_val) ? node.left_child : node.right_child;
            }
        }
        return z;
    }

    [[nodiscard]] double predict_prob_from_features(
        const std::array<double, NUM_ML_FEATURES>& features) const noexcept {
        const double z = std::clamp(predict_margin_from_features(features), -30.0, 30.0);
        return 1.0 / (1.0 + std::exp(-z));
    }

    [[nodiscard]] MicroSignalPrediction predict(
        const BookSnapshot& book,
        Side side) const noexcept {
        std::array<double, NUM_ML_FEATURES> features{};
        extract_ml_features(book, side, features);

        const double prob = predict_prob_from_features(features);
        const double mid = book.mid_price();
        const double adv_move = prob * (expected_move_scale_bps_ * 1e-4) * mid;

        return MicroSignalPrediction{prob, adv_move, true};
    }

    [[nodiscard]] bool using_tree_ensemble() const noexcept { return use_trees_; }
    [[nodiscard]] uint32_t num_trees() const noexcept { return num_trees_; }
    [[nodiscard]] uint32_t num_nodes() const noexcept { return num_nodes_; }
    [[nodiscard]] double expected_move_scale_bps() const noexcept { return expected_move_scale_bps_; }

private:
    bool use_trees_{false};
    uint32_t num_trees_{0};
    uint32_t num_nodes_{0};
    double base_score_{0.0};
    double expected_move_scale_bps_{4.0};
    std::array<double, NUM_ML_FEATURES> linear_weights_{};
    std::array<FlatTreeNode, MAX_ML_NODES> nodes_{};
    std::array<uint32_t, MAX_ML_TREES> tree_roots_{};
};

}  // namespace micro_exec

"""Algo 3.1: Short-Horizon Adverse-Selection Classifier (LightGBM Training -> C++20 Flat Export)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

FEATURE_NAMES: tuple[str, ...] = (
    "side_obi_l1",
    "side_obi_l3",
    "side_obi_l5",
    "side_trade_imbalance",
    "spread_bps",
    "own_bbo_ratio",
    "opp_bbo_ratio",
    "cancel_imbalance",
    "side_microprice_skew_bps",
    "log1p_quote_age_ms",
)


def extract_features_matrix(
    bid_px: np.ndarray,
    bid_sz: np.ndarray,
    ask_px: np.ndarray,
    ask_sz: np.ndarray,
    recent_buy_vol: np.ndarray,
    recent_sell_vol: np.ndarray,
    bid_cancel_rate: np.ndarray,
    ask_cancel_rate: np.ndarray,
    quote_age_ns: np.ndarray,
    sides: np.ndarray,
) -> np.ndarray:
    """
    Vectorized feature extraction matching layer3_ml_overlay/ml_inference.hpp::extract_ml_features
    to machine precision.
    """
    n = len(sides)
    sgn = np.where(sides >= 0, 1.0, -1.0)
    b0 = np.maximum(0.0, bid_sz[:, 0])
    a0 = np.maximum(0.0, ask_sz[:, 0])
    obi_l1 = (b0 - a0) / (b0 + a0 + 1e-12)

    decay = math.exp(-0.55)
    weights3 = np.array([1.0, decay, decay ** 2], dtype=np.float64)
    weights5 = np.array([decay ** k for k in range(5)], dtype=np.float64)

    b_pos = np.maximum(0.0, bid_sz)
    a_pos = np.maximum(0.0, ask_sz)
    bw3 = b_pos[:, :3] @ weights3
    aw3 = a_pos[:, :3] @ weights3
    obi_l3 = (bw3 - aw3) / (bw3 + aw3 + 1e-12)

    bw5 = b_pos[:, :5] @ weights5
    aw5 = a_pos[:, :5] @ weights5
    obi_l5 = (bw5 - aw5) / (bw5 + aw5 + 1e-12)

    buy_v = np.maximum(0.0, recent_buy_vol)
    sell_v = np.maximum(0.0, recent_sell_vol)
    trade_imb = (buy_v - sell_v) / (buy_v + sell_v + 1.0)

    mid = 0.5 * (bid_px[:, 0] + ask_px[:, 0])
    spread_bps = np.where(mid > 0.0, ((ask_px[:, 0] - bid_px[:, 0]) / mid) * 1e4, 0.0)

    bid_sum = np.sum(b_pos[:, :5], axis=1)
    ask_sum = np.sum(a_pos[:, :5], axis=1)
    is_buy = sides >= 0
    own_bbo = np.where(is_buy, b0 / (bid_sum + 1e-12), a0 / (ask_sum + 1e-12))
    opp_bbo = np.where(is_buy, a0 / (ask_sum + 1e-12), b0 / (bid_sum + 1e-12))

    own_c = np.maximum(0.0, np.where(is_buy, bid_cancel_rate, ask_cancel_rate))
    opp_c = np.maximum(0.0, np.where(is_buy, ask_cancel_rate, bid_cancel_rate))
    cancel_imb = (own_c - opp_c) / (own_c + opp_c + 1.0)

    denom_micro = b0 + a0
    micro = np.where(denom_micro > 0.0, (bid_px[:, 0] * a0 + ask_px[:, 0] * b0) / np.maximum(denom_micro, 1e-12), mid)
    micro_skew_bps = np.where(mid > 0.0, ((micro - mid) / mid) * 1e4, 0.0)

    quote_age_ms = np.maximum(0.0, quote_age_ns.astype(np.float64) * 1e-6)

    X = np.empty((n, len(FEATURE_NAMES)), dtype=np.float64)
    X[:, 0] = sgn * obi_l1
    X[:, 1] = sgn * obi_l3
    X[:, 2] = sgn * obi_l5
    X[:, 3] = sgn * trade_imb
    X[:, 4] = spread_bps
    X[:, 5] = own_bbo
    X[:, 6] = opp_bbo
    X[:, 7] = cancel_imb
    X[:, 8] = sgn * micro_skew_bps
    X[:, 9] = np.log1p(quote_age_ms)
    return X


def generate_microstructure_training_data(
    n_samples: int = 25_000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate synthetic multi-regime L2 LOB snapshots & short-horizon adverse-selection targets.
    Returns (X_features, y_adverse_binary, adverse_move_bps).
    """
    rng = np.random.default_rng(seed)
    mid = rng.uniform(50.0, 250.0, size=n_samples)
    half_spread = mid * rng.uniform(1.0e-4, 4.5e-4, size=n_samples)

    bid_px = np.zeros((n_samples, 5), dtype=np.float64)
    ask_px = np.zeros((n_samples, 5), dtype=np.float64)
    for lvl in range(5):
        bid_px[:, lvl] = mid - half_spread - 0.01 * lvl
        ask_px[:, lvl] = mid + half_spread + 0.01 * lvl

    bid_sz = rng.lognormal(mean=6.3, sigma=0.65, size=(n_samples, 5))
    ask_sz = rng.lognormal(mean=6.3, sigma=0.65, size=(n_samples, 5))
    recent_buy_vol = rng.lognormal(mean=7.2, sigma=0.9, size=n_samples)
    recent_sell_vol = rng.lognormal(mean=7.2, sigma=0.9, size=n_samples)
    bid_cancel = rng.lognormal(mean=3.8, sigma=0.9, size=n_samples)
    ask_cancel = rng.lognormal(mean=3.8, sigma=0.9, size=n_samples)
    quote_age_ns = rng.exponential(scale=400_000.0, size=n_samples).astype(np.uint64)
    sides = rng.choice([-1, 1], size=n_samples)

    # Inject realistic crumbling-quote & runaway-book toxic regimes (~25% of ticks)
    toxic_mask = rng.random(n_samples) < 0.25
    is_buy = sides >= 0
    buy_toxic = toxic_mask & is_buy
    sell_toxic = toxic_mask & (~is_buy)

    bid_sz[buy_toxic, 0] *= rng.uniform(0.03, 0.20, size=int(np.sum(buy_toxic)))
    ask_sz[buy_toxic, :3] *= rng.uniform(1.8, 4.5, size=(int(np.sum(buy_toxic)), 3))
    bid_cancel[buy_toxic] *= rng.uniform(4.0, 12.0, size=int(np.sum(buy_toxic)))
    recent_sell_vol[buy_toxic] *= rng.uniform(2.5, 7.0, size=int(np.sum(buy_toxic)))

    ask_sz[sell_toxic, 0] *= rng.uniform(0.03, 0.20, size=int(np.sum(sell_toxic)))
    bid_sz[sell_toxic, :3] *= rng.uniform(1.8, 4.5, size=(int(np.sum(sell_toxic)), 3))
    ask_cancel[sell_toxic] *= rng.uniform(4.0, 12.0, size=int(np.sum(sell_toxic)))
    recent_buy_vol[sell_toxic] *= rng.uniform(2.5, 7.0, size=int(np.sum(sell_toxic)))

    X = extract_features_matrix(
        bid_px, bid_sz, ask_px, ask_sz,
        recent_buy_vol, recent_sell_vol,
        bid_cancel, ask_cancel,
        quote_age_ns, sides,
    )

    # Structural adverse selection score in bps (non-linear interaction of thin BBO, cancel surge, OBI)
    latent_logit = (
        -1.35
        - 1.45 * X[:, 1]                            # negative side_obi_l3 -> pressure against passive side
        - 1.10 * X[:, 3]                            # adverse trade flow
        + 1.65 * X[:, 7]                            # cancel burst on passive side
        + 11.0 * np.maximum(0.0, 0.20 - X[:, 5])    # non-linear thin BBO penalty
        + 0.22 * (X[:, 4] - 2.0)                    # wider spread risk
        + 0.45 * np.tanh(-X[:, 1] * (X[:, 7] + 0.5))
        + rng.normal(0.0, 0.45, size=n_samples)
    )
    prob_true = 1.0 / (1.0 + np.exp(-latent_logit))
    y_adverse = (rng.random(n_samples) < prob_true).astype(np.int32)
    adverse_move_bps = np.where(
        y_adverse == 1,
        np.maximum(0.5, 2.5 + 1.8 * prob_true + rng.normal(0.0, 0.6, size=n_samples)),
        np.maximum(0.0, 0.4 + rng.normal(0.0, 0.2, size=n_samples)),
    )
    return X, y_adverse, adverse_move_bps


@dataclass(frozen=True)
class TrainedAdverseModel:
    """Trained LightGBM classifier + flat-array export ready for zero-alloc C++20 inference."""

    classifier: lgb.LGBMClassifier
    val_auc: float
    expected_move_scale_bps: float
    nodes: list[dict[str, Any]]
    tree_roots: list[int]
    base_score: float = 0.0

    def export_flat_payload(self) -> dict[str, Any]:
        return {
            "feature_names": list(FEATURE_NAMES),
            "base_score": float(self.base_score),
            "expected_move_scale_bps": float(self.expected_move_scale_bps),
            "val_auc": float(self.val_auc),
            "tree_roots": list(self.tree_roots),
            "nodes": list(self.nodes),
        }

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.export_flat_payload(), indent=2), encoding="utf-8")
        return out

    def load_into_cpp_engine(self, cpp_engine: Any) -> None:
        """Hot-swap trained tree ensemble directly into a bound C++20 ExecutionEngine or AdverseSelectionModel."""
        target = cpp_engine.ml_model() if hasattr(cpp_engine, "ml_model") else cpp_engine
        feature_idx = [int(n["feature_idx"]) for n in self.nodes]
        left_child = [int(n["left_child"]) for n in self.nodes]
        right_child = [int(n["right_child"]) for n in self.nodes]
        threshold_or_val = [float(n["threshold_or_val"]) for n in self.nodes]
        target.load_tree_ensemble(
            feature_idx,
            left_child,
            right_child,
            threshold_or_val,
            self.tree_roots,
            float(self.base_score),
            float(self.expected_move_scale_bps),
        )


def _flatten_lgbm_trees(booster: lgb.Booster) -> tuple[list[dict[str, Any]], list[int]]:
    dump = booster.dump_model()
    nodes: list[dict[str, Any]] = []
    tree_roots: list[int] = []

    def _emit_node(node: dict[str, Any]) -> int:
        cur_idx = len(nodes)
        if "leaf_value" in node:
            nodes.append(
                {
                    "feature_idx": -1,
                    "left_child": -1,
                    "right_child": -1,
                    "threshold_or_val": float(node["leaf_value"]),
                }
            )
            return cur_idx

        nodes.append(
            {
                "feature_idx": int(node["split_feature"]),
                "left_child": -1,
                "right_child": -1,
                "threshold_or_val": float(node["threshold"]),
            }
        )
        left_idx = _emit_node(node["left_child"])
        right_idx = _emit_node(node["right_child"])
        nodes[cur_idx]["left_child"] = left_idx
        nodes[cur_idx]["right_child"] = right_idx
        return cur_idx

    for tree_entry in dump["tree_info"]:
        root_idx = _emit_node(tree_entry["tree_structure"])
        tree_roots.append(root_idx)

    return nodes, tree_roots


class AdverseSelectionTrainer:
    """Offline trainer for Algo 3.1 LightGBM classifier with C++20 flat-tree export."""

    def train(
        self,
        X: np.ndarray | None = None,
        y: np.ndarray | None = None,
        adverse_move_bps: np.ndarray | None = None,
        n_estimators: int = 40,
        max_depth: int = 4,
        num_leaves: int = 15,
        learning_rate: float = 0.08,
        seed: int = 42,
    ) -> TrainedAdverseModel:
        if X is None or y is None or adverse_move_bps is None:
            X, y, adverse_move_bps = generate_microstructure_training_data(seed=seed)

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=seed, stratify=y
        )

        clf = lgb.LGBMClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            num_leaves=num_leaves,
            learning_rate=learning_rate,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=seed,
            verbose=-1,
        )
        clf.fit(X_train, y_train)
        val_probs = clf.predict_proba(X_val)[:, 1]
        auc = float(roc_auc_score(y_val, val_probs))

        pos_moves = adverse_move_bps[y == 1]
        move_scale = float(np.mean(pos_moves)) if len(pos_moves) > 0 else 4.0

        nodes, tree_roots = _flatten_lgbm_trees(clf.booster_)
        return TrainedAdverseModel(
            classifier=clf,
            val_auc=auc,
            expected_move_scale_bps=move_scale,
            nodes=nodes,
            tree_roots=tree_roots,
            base_score=0.0,
        )

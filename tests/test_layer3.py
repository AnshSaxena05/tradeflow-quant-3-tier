"""Unit tests for Layer 3: LightGBM C++20 Tree Inference Parity & Intraday Volume Forecaster."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import micro_exec_cpp_ext as cpp
from layer3_ml_overlay import AdverseSelectionTrainer, IntradayVolumeForecaster
from layer3_ml_overlay.adverse_model import extract_features_matrix, generate_microstructure_training_data


def test_lightgbm_python_vs_cpp20_exact_parity(tmp_path: Path) -> None:
    X, y, adv_bps = generate_microstructure_training_data(n_samples=8_000, seed=7)
    trainer = AdverseSelectionTrainer()
    model = trainer.train(X, y, adv_bps, n_estimators=32, max_depth=4, num_leaves=15, seed=7)
    assert model.val_auc > 0.78

    saved = model.save_json(tmp_path / "adverse_lgbm.json")
    assert saved.exists()

    cpp_ml = cpp.AdverseSelectionModel()
    model.load_into_cpp_engine(cpp_ml)
    assert cpp_ml.using_tree_ensemble()
    assert cpp_ml.num_trees() == len(model.tree_roots)

    X_test = X[:500]
    py_probs = model.classifier.predict_proba(X_test)[:, 1]
    cpp_probs = cpp_ml.predict_batch(X_test)
    max_diff = float(np.max(np.abs(py_probs - cpp_probs)))
    assert max_diff < 1e-6, f"Python LightGBM vs C++20 tree traversal mismatch: {max_diff}"


def test_feature_extraction_parity_book_snapshot() -> None:
    rng = np.random.default_rng(19)
    bid_px = np.array([[99.98, 99.97, 99.96, 99.95, 99.94]], dtype=np.float64)
    ask_px = np.array([[100.02, 100.03, 100.04, 100.05, 100.06]], dtype=np.float64)
    bid_sz = rng.uniform(100.0, 900.0, size=(1, 5))
    ask_sz = rng.uniform(100.0, 900.0, size=(1, 5))
    buy_v = np.array([2500.0])
    sell_v = np.array([1800.0])
    b_canc = np.array([140.0])
    a_canc = np.array([65.0])
    qa = np.array([350_000], dtype=np.uint64)

    for side_int, cpp_side in [(1, cpp.Side.Buy), (-1, cpp.Side.Sell)]:
        X_py = extract_features_matrix(
            bid_px, bid_sz, ask_px, ask_sz, buy_v, sell_v, b_canc, a_canc, qa, np.array([side_int])
        )
        book = cpp.BookSnapshot()
        book.quote_age_ns = 350_000
        book.bid_px = bid_px[0].tolist()
        book.bid_sz = bid_sz[0].tolist()
        book.ask_px = ask_px[0].tolist()
        book.ask_sz = ask_sz[0].tolist()
        book.recent_buy_vol = float(buy_v[0])
        book.recent_sell_vol = float(sell_v[0])
        book.bid_cancel_rate = float(b_canc[0])
        book.ask_cancel_rate = float(a_canc[0])

        cpp_ml = cpp.AdverseSelectionModel()
        p_from_feats = cpp_ml.predict_prob_from_features(X_py[0].tolist())
        pred_from_book = cpp_ml.predict(book, cpp_side)
        assert math.isclose(p_from_feats, pred_from_book.adverse_prob, rel_tol=0.0, abs_tol=1e-12)


def test_intraday_volume_forecaster_u_shape_and_urgency() -> None:
    vf = IntradayVolumeForecaster(num_buckets=24)
    w = vf.baseline_weights
    assert math.isclose(float(np.sum(w)), 1.0, rel_tol=1e-9)
    assert w[0] > w[12] and w[-1] > w[12]  # Classic U-shape

    # Behind schedule + high volatility -> lambda_adj rises above base_lambda
    st_urgent = vf.forecast(
        step_idx=8, total_steps=24, realized_cum_volume=80_000.0,
        expected_total_adv_in_window=300_000.0, actual_remaining_qty=35_000.0,
        planned_remaining_qty=28_000.0, parent_qty=45_000.0,
        base_lambda=1e-4, realized_vol=0.032, baseline_vol=0.02,
    )
    assert st_urgent.lambda_adj > 1e-4
    assert math.isclose(float(np.sum(st_urgent.remaining_volume_weights)), 1.0, rel_tol=1e-9)

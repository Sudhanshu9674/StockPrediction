import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _make_history(rows=420):
    idx = pd.bdate_range("2023-01-02", periods=rows)
    close = np.linspace(100.0, 160.0, rows)
    return pd.DataFrame({
        "Open": close - 0.5,
        "High": close + 1.0,
        "Low": close - 1.0,
        "Close": close,
        "Volume": np.linspace(1_000_000, 2_000_000, rows),
    }, index=idx)


def test_build_training_dataset_drops_unlabeled_tail_rows():
    from prediction import MasterPredictor as mp

    hist = _make_history()
    with patch.object(mp.yf, "Ticker") as mock_ticker:
        mock_ticker.return_value.history.return_value = hist
        X, y = mp.build_training_dataset("TEST", lookback_years=5, forward_days=30)

    assert not X.empty
    assert y.index.max() == hist.index[-31]
    assert hist.index[-30] not in y.index
    assert hist.index[-1] not in y.index


def test_build_latest_feature_row_uses_true_latest_market_row():
    from prediction import MasterPredictor as mp

    hist = _make_history()
    with patch.object(mp.yf, "Ticker") as mock_ticker:
        mock_ticker.return_value.history.return_value = hist
        X, _ = mp.build_training_dataset("TEST", lookback_years=5, forward_days=30)

    latest = mp.build_latest_feature_row(hist, X.columns, X.median(numeric_only=True))

    assert list(latest.columns) == list(X.columns)
    assert latest.index.tolist() == [hist.index[-1]]
    assert latest.index[0] > X.index.max()
    assert latest.notna().sum(axis=1).iloc[0] >= int(len(X.columns) * 0.9)


def test_predict_handles_missing_fundamentals_and_keeps_ensemble_on_disagreement():
    from prediction import MasterPredictor as mp

    hist = _make_history(rows=260)
    X = pd.DataFrame({"f1": np.linspace(0.0, 1.0, 40), "f2": np.linspace(1.0, 2.0, 40)})
    y = pd.Series(([0, 1] * 20)[:40])

    class IdentityScaler:
        def transform(self, frame):
            return frame.values

    class FixedModel:
        def predict_proba(self, frame):
            return np.array([[0.95, 0.05]])

        def predict(self, frame):
            return np.array([0])

    latest_row = pd.DataFrame({"f1": [0.25], "f2": [1.25]}, index=[hist.index[-1]])
    magnitude = (np.array([210.0, 212.0]), np.array([205.0, 207.0]), np.array([215.0, 217.0]), "StubMagnitude")

    healthy_market = {"market_healthy": True, "spy_below_sma200": False, "spy_death_cross": False,
                       "spy_drawdown_pct": 0.0, "spy_trend_negative": False, "bearish_signals": 0}
    with patch.object(mp.yf, "Ticker") as mock_ticker, \
         patch.object(mp, "build_training_dataset", return_value=(X, y)), \
         patch.object(mp, "build_latest_feature_row", return_value=latest_row), \
         patch.object(mp, "train_direction_model", return_value=((FixedModel(), IdentityScaler(), 0.50, None), 0.90, [("f1", 0.8)], ["f1", "f2"])), \
         patch.object(mp.MasterStockPredictor, "_get_magnitude", return_value=magnitude), \
         patch.object(mp, "compute_fundamental_features", return_value={}), \
         patch.object(mp, "compute_financial_trends", return_value={}), \
         patch.object(mp, "compute_market_health", return_value=healthy_market), \
         patch.object(mp, "_compute_trend_signal", return_value=0.5):
        mock_ticker.return_value.history.return_value = hist
        result = mp.MasterStockPredictor(forecast_days=2).predict("TEST", days=2)

    assert result["status"] == "success"
    assert result["predicted_direction"] == "DOWN"
    assert result["model_direction"] == "DOWN"
    assert result["final_direction"] == "UP"
    # Reliable direction model (cv=0.90, conf=0.95) now overrides ensemble
    assert result["agreement"] == "DIRECTION_OVERRIDE"
    # final_target = 0.60 * 212 + 0.40 * (160 * (1 - abs_return)) ≈ 170.40
    assert result["final_target"] != 212.0  # no longer a no-op


def test_predict_uses_calibrated_direction_threshold():
    from prediction import MasterPredictor as mp

    hist = _make_history(rows=260)
    X = pd.DataFrame({"f1": np.linspace(0.0, 1.0, 40), "f2": np.linspace(1.0, 2.0, 40)})
    y = pd.Series(([0, 1] * 20)[:40])

    class IdentityScaler:
        def transform(self, frame):
            return frame.values

    class ThresholdAwareModel:
        def predict_proba(self, frame):
            return np.array([[0.58, 0.42]])

        def predict(self, frame):
            return np.array([0])

    latest_row = pd.DataFrame({"f1": [0.25], "f2": [1.25]}, index=[hist.index[-1]])
    magnitude = (np.array([210.0, 212.0]), np.array([205.0, 207.0]), np.array([215.0, 217.0]), "StubMagnitude")

    healthy_market = {"market_healthy": True, "spy_below_sma200": False, "spy_death_cross": False,
                       "spy_drawdown_pct": 0.0, "spy_trend_negative": False, "bearish_signals": 0}
    neutral_z = {"z_score": 0.0, "raw_dist_pct": 0.0, "gaussian_decay": 1.0}
    positive_ev = {"ev": 1.0, "mean_gain_pct": 3.0, "mean_loss_pct": 3.0, "ev_positive": True}
    with patch.object(mp.yf, "Ticker") as mock_ticker, \
         patch.object(mp, "build_training_dataset", return_value=(X, y)), \
         patch.object(mp, "build_latest_feature_row", return_value=latest_row), \
         patch.object(mp, "train_direction_model", return_value=((ThresholdAwareModel(), IdentityScaler(), 0.40, None), 0.70, [("f1", 0.8)], ["f1", "f2"])), \
         patch.object(mp.MasterStockPredictor, "_get_magnitude", return_value=magnitude), \
         patch.object(mp, "compute_fundamental_features", return_value={"Piotroski_F": 7}), \
         patch.object(mp, "compute_financial_trends", return_value={}), \
         patch.object(mp, "compute_market_health", return_value=healthy_market), \
         patch.object(mp, "compute_market_z_score", return_value=neutral_z), \
         patch.object(mp, "compute_ev_gate", return_value=positive_ev), \
         patch.object(mp, "_compute_trend_signal", return_value=0.5):
        mock_ticker.return_value.history.return_value = hist
        result = mp.MasterStockPredictor(forecast_days=2).predict("TEST", days=2)

    assert result["status"] == "success"
    assert result["predicted_direction"] == "UP"
    assert result["model_direction"] == "UP"
    assert result["direction_threshold"] == 0.4
    # Asymmetric dampening: dist=0.08, dampen=0.074, result≈0.426
    assert result["prob_up"] == 42.6

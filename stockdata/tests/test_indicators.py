"""Tests for the intraday technical indicators used by the Live view."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import indicators as I


def _frame(close):
    close = pd.Series(close, dtype=float)
    return pd.DataFrame({
        "Open": close, "High": close + 0.1, "Low": close - 0.1,
        "Close": close, "Volume": np.full(len(close), 1000.0),
    })


class TestIndicators:
    def test_ema_tracks_and_smooths(self):
        s = pd.Series(range(1, 51), dtype=float)
        e = I.ema(s, 10)
        assert len(e) == len(s)
        assert e.iloc[-1] < s.iloc[-1]  # lags a rising series

    def test_rsi_bounds_and_extremes(self):
        up = I.rsi(pd.Series(np.linspace(1, 100, 100)))
        down = I.rsi(pd.Series(np.linspace(100, 1, 100)))
        assert (up.between(0, 100)).all()
        assert up.iloc[-1] > 70   # steady rise -> overbought
        assert down.iloc[-1] < 30  # steady fall -> oversold

    def test_macd_shapes(self):
        s = pd.Series(np.sin(np.linspace(0, 10, 200)) * 5 + 100)
        line, sig, hist = I.macd(s)
        assert len(line) == len(sig) == len(hist) == len(s)
        assert np.allclose((line - sig).values, hist.values, equal_nan=True)

    def test_vwap_between_low_and_high(self):
        df = _frame(np.linspace(100, 110, 40))
        v = I.vwap(df)
        assert (v >= df["Low"].min() - 1e-6).all()
        assert (v <= df["High"].max() + 1e-6).all()

    def test_pivot_points_ordering(self):
        p = I.pivot_points(110, 90, 105)
        assert p["S2"] < p["S1"] < p["P"] < p["R1"] < p["R2"]

    def test_signal_buy_on_uptrend(self):
        df = _frame(np.linspace(100, 108, 60))
        out = I.signal_summary(df)
        assert out["label"] == "BUY" and out["score"] >= 2

    def test_signal_sell_on_downtrend(self):
        df = _frame(np.linspace(108, 100, 60))
        out = I.signal_summary(df)
        assert out["label"] == "SELL" and out["score"] <= -2

    def test_signal_wait_when_insufficient_data(self):
        df = _frame(np.linspace(100, 101, 10))
        assert I.signal_summary(df)["label"] == "WAIT"

"""Lightweight intraday technical indicators for the day-trading view.

Pure pandas/numpy — no network. Each function takes/returns plain Series so it's
easy to unit-test and reuse.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def ema(series: pd.Series, span: int) -> pd.Series:
    """Exponential moving average."""
    return series.ewm(span=span, adjust=False).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's Relative Strength Index in [0, 100].

    When there are no losses in the window RSI is 100 (all-up), no gains → 0
    (all-down), and a flat series → neutral 50.
    """
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    # loss == 0: fully up → 100 if there was any gain, else neutral 50.
    out = out.where(loss != 0, other=np.where(gain > 0, 100.0, 50.0))
    return out.fillna(50.0)


def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    """Return (macd_line, signal_line, histogram)."""
    macd_line = ema(series, fast) - ema(series, slow)
    signal_line = ema(macd_line, signal)
    return macd_line, signal_line, macd_line - signal_line


def vwap(df: pd.DataFrame) -> pd.Series:
    """Volume-weighted average price (cumulative over the frame's session)."""
    typical = (df["High"] + df["Low"] + df["Close"]) / 3
    vol = df["Volume"].fillna(0)
    cum_vol = vol.cumsum().replace(0, np.nan)
    return (typical * vol).cumsum() / cum_vol


def pivot_points(prev_high: float, prev_low: float, prev_close: float) -> dict[str, float]:
    """Classic floor-trader pivots from the prior session's H/L/C."""
    p = (prev_high + prev_low + prev_close) / 3
    rng = prev_high - prev_low
    return {
        "P": p,
        "R1": 2 * p - prev_low,
        "S1": 2 * p - prev_high,
        "R2": p + rng,
        "S2": p - rng,
    }


def signal_summary(df: pd.DataFrame) -> dict:
    """Combine intraday indicators into a simple Buy / Sell / Wait read.

    Returns a dict with ``label`` (BUY/SELL/WAIT), ``score`` (-4..+4), the latest
    indicator values, and human-readable ``reasons``.
    """
    close = df["Close"].dropna()
    if len(close) < 30:
        return {"label": "WAIT", "score": 0, "reasons": ["Not enough intraday data yet."]}

    ema9 = ema(close, 9)
    ema20 = ema(close, 20)
    r = rsi(close, 14)
    _, _, hist = macd(close)
    vw = vwap(df).reindex(close.index)

    price = float(close.iloc[-1])
    last = {
        "price": price,
        "vwap": float(vw.iloc[-1]) if vw.notna().any() else np.nan,
        "ema9": float(ema9.iloc[-1]),
        "ema20": float(ema20.iloc[-1]),
        "rsi": float(r.iloc[-1]),
        "macd_hist": float(hist.iloc[-1]),
    }

    score = 0
    reasons: list[str] = []

    # 1) Price vs VWAP — the day-trader's fair-value line
    if np.isfinite(last["vwap"]):
        if price > last["vwap"]:
            score += 1; reasons.append("Price is above VWAP (buyers in control).")
        else:
            score -= 1; reasons.append("Price is below VWAP (sellers in control).")

    # 2) Fast/slow EMA trend
    if last["ema9"] > last["ema20"]:
        score += 1; reasons.append("EMA9 > EMA20 (short-term uptrend).")
    else:
        score -= 1; reasons.append("EMA9 < EMA20 (short-term downtrend).")

    # 3) RSI momentum (reward healthy momentum, flag extremes)
    if last["rsi"] >= 70:
        score -= 1; reasons.append(f"RSI {last['rsi']:.0f} — overbought, pullback risk.")
    elif last["rsi"] <= 30:
        score += 1; reasons.append(f"RSI {last['rsi']:.0f} — oversold, bounce potential.")
    elif last["rsi"] >= 55:
        score += 1; reasons.append(f"RSI {last['rsi']:.0f} — momentum leaning bullish.")
    elif last["rsi"] <= 45:
        score -= 1; reasons.append(f"RSI {last['rsi']:.0f} — momentum leaning bearish.")

    # 4) MACD histogram
    if last["macd_hist"] > 0:
        score += 1; reasons.append("MACD histogram positive (upward momentum).")
    else:
        score -= 1; reasons.append("MACD histogram negative (downward momentum).")

    if score >= 2:
        label = "BUY"
    elif score <= -2:
        label = "SELL"
    else:
        label = "WAIT"

    return {"label": label, "score": score, "last": last, "reasons": reasons}

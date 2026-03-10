"""Candlestick behavior analysis helpers for short-term chart interpretation."""

import numpy as np
import pandas as pd


def _neutral_result(reason: str = "Not enough OHLC data to classify candle behavior.") -> dict:
    return {
        "prediction": "Range / Sideways",
        "bias": "neutral",
        "confidence": 0.5,
        "summary": reason,
        "short_return_pct": 0.0,
        "breakout_level": None,
        "breakdown_level": None,
        "range_ratio": 1.0,
    }


def analyze_candle_behavior(history: pd.DataFrame, breakout_lookback: int = 20) -> dict:
    needed = ["Open", "High", "Low", "Close"]
    if history is None or history.empty or any(col not in history.columns for col in needed):
        return _neutral_result()

    df = history[needed].dropna().copy()
    if len(df) < max(25, breakout_lookback + 2):
        return _neutral_result()

    close = df["Close"]
    recent = df.tail(5)
    prev_window = df.iloc[-(breakout_lookback + 1):-1]
    last = df.iloc[-1]

    candle_range = max(float(last["High"] - last["Low"]), 1e-9)
    body = abs(float(last["Close"] - last["Open"]))
    upper_wick = float(last["High"] - max(last["Open"], last["Close"]))
    lower_wick = float(min(last["Open"], last["Close"]) - last["Low"])
    bullish_candle = float(last["Close"]) > float(last["Open"])
    bearish_candle = float(last["Close"]) < float(last["Open"])

    short_sma = float(close.tail(5).mean())
    medium_sma = float(close.tail(20).mean())
    short_return_pct = float((close.iloc[-1] - close.iloc[-5]) / close.iloc[-5] * 100.0) if close.iloc[-5] else 0.0
    breakout_level = float(prev_window["High"].max())
    breakdown_level = float(prev_window["Low"].min())

    avg_recent_range = float((recent["High"] - recent["Low"]).mean())
    avg_medium_range = float((df.tail(20)["High"] - df.tail(20)["Low"]).mean()) or 1e-9
    range_ratio = avg_recent_range / avg_medium_range

    if float(last["Close"]) > breakout_level * 1.002 and short_sma >= medium_sma:
        return {
            "prediction": "Bullish Breakout",
            "bias": "bullish",
            "confidence": 0.84,
            "summary": "Price closed above recent resistance with trend support, suggesting bullish continuation.",
            "short_return_pct": short_return_pct,
            "breakout_level": breakout_level,
            "breakdown_level": breakdown_level,
            "range_ratio": range_ratio,
        }

    if float(last["Close"]) < breakdown_level * 0.998 and short_sma <= medium_sma:
        return {
            "prediction": "Bearish Breakdown",
            "bias": "bearish",
            "confidence": 0.84,
            "summary": "Price closed below recent support with weakening trend, suggesting bearish continuation.",
            "short_return_pct": short_return_pct,
            "breakout_level": breakout_level,
            "breakdown_level": breakdown_level,
            "range_ratio": range_ratio,
        }

    if short_return_pct < -2.0 and bullish_candle and lower_wick > body * 1.2 and float(last["Close"]) > float(last["Low"]) + candle_range * 0.55:
        return {
            "prediction": "Bullish Reversal",
            "bias": "bullish",
            "confidence": 0.73,
            "summary": "Recent selling pressure met lower-wick buying support, so the chart is trying to reverse up.",
            "short_return_pct": short_return_pct,
            "breakout_level": breakout_level,
            "breakdown_level": breakdown_level,
            "range_ratio": range_ratio,
        }

    if short_return_pct > 2.0 and bearish_candle and upper_wick > body * 1.2 and float(last["Close"]) < float(last["Low"]) + candle_range * 0.45:
        return {
            "prediction": "Bearish Reversal",
            "bias": "bearish",
            "confidence": 0.73,
            "summary": "Recent upside momentum stalled under upper-wick rejection, so the chart is trying to reverse down.",
            "short_return_pct": short_return_pct,
            "breakout_level": breakout_level,
            "breakdown_level": breakdown_level,
            "range_ratio": range_ratio,
        }

    if range_ratio < 0.8:
        bullish_bias = short_sma >= medium_sma and float(last["Close"]) >= breakout_level * 0.985
        bearish_bias = short_sma < medium_sma and float(last["Close"]) <= breakdown_level * 1.015
        if bullish_bias:
            prediction, bias = "Bullish Breakout Setup", "bullish"
        elif bearish_bias:
            prediction, bias = "Bearish Breakdown Risk", "bearish"
        else:
            prediction, bias = "Range Compression", "neutral"
        return {
            "prediction": prediction,
            "bias": bias,
            "confidence": 0.66,
            "summary": "Recent candles are compressing versus the broader range, suggesting a setup phase before expansion.",
            "short_return_pct": short_return_pct,
            "breakout_level": breakout_level,
            "breakdown_level": breakdown_level,
            "range_ratio": range_ratio,
        }

    if short_sma > medium_sma and short_return_pct > 1.0:
        prediction, bias = "Uptrend Continuation", "bullish"
        summary = "Short-term candles remain above the medium trend and still favor continuation higher."
    elif short_sma < medium_sma and short_return_pct < -1.0:
        prediction, bias = "Downtrend Continuation", "bearish"
        summary = "Short-term candles remain below the medium trend and still favor continuation lower."
    else:
        prediction, bias = "Range / Sideways", "neutral"
        summary = "Candles are moving inside a mixed range, so no strong candle-direction edge is present yet."

    confidence = 0.69 if bias != "neutral" else 0.56
    return {
        "prediction": prediction,
        "bias": bias,
        "confidence": confidence,
        "summary": summary,
        "short_return_pct": short_return_pct,
        "breakout_level": breakout_level,
        "breakdown_level": breakdown_level,
        "range_ratio": range_ratio,
    }
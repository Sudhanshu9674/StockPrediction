"""Shared low-level utilities for the prediction subsystem.

Centralises three things that were previously copy-pasted across 4+ modules:
  * `compute_momentum` — RSI + EMA crossover + 50-day trend → [-1, +1]
  * `apply_momentum_overlay` — turn a momentum scalar into a per-step return tilt
  * `yf_history_retry` — yfinance history fetch with 429-aware exponential backoff
"""
from __future__ import annotations

import random
import time
import warnings

import numpy as np
import pandas as pd

_YF_MIN_INTERVAL = 0.35
_YF_MAX_RETRIES = 3
_YF_BACKOFF_BASE = 2.0


def yf_history_retry(ticker_str: str, **kwargs):
    """Fetch ``yf.Ticker(ticker).history(**kwargs)`` with retry on 429 / transient errors.

    Returns ``(yf_ticker, history_df)``. The yfinance import is local so this
    module stays cheap to import.
    """
    import yfinance as yf

    last_exc: Exception | None = None
    for attempt in range(_YF_MAX_RETRIES):
        try:
            time.sleep(_YF_MIN_INTERVAL + random.uniform(0, 0.25))
            tk = yf.Ticker(ticker_str)
            data = tk.history(**kwargs)
            return tk, data
        except Exception as exc:
            last_exc = exc
            msg = str(exc).lower()
            if "429" in msg or "too many" in msg or "rate" in msg:
                wait = _YF_BACKOFF_BASE ** (attempt + 1) + random.uniform(0, 1)
                time.sleep(wait)
            else:
                raise
    if last_exc is not None:
        raise last_exc
    tk = yf.Ticker(ticker_str)
    return tk, tk.history(**kwargs)


def compute_momentum(close: pd.Series) -> float:
    """RSI + EMA12/26 crossover + 50-day trend → combined score in [-1, +1]."""
    if len(close) < 50:
        return 0.0
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi_val = float(rsi.iloc[-1]) if np.isfinite(rsi.iloc[-1]) else 50.0
    rsi_sig = float(np.clip((rsi_val - 50) / 20, -1, 1))
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_pct = float((ema12.iloc[-1] - ema26.iloc[-1]) / close.iloc[-1])
    ema_sig = float(np.clip(macd_pct * 20, -1, 1))
    ema50 = close.ewm(span=50, adjust=False).mean()
    trend_sig = 1.0 if float(close.iloc[-1]) > float(ema50.iloc[-1]) else -1.0
    return float(np.clip(0.35 * rsi_sig + 0.35 * ema_sig + 0.30 * trend_sig, -1, 1))


def momentum_adjustment(close: pd.Series, days: int) -> tuple[float, np.ndarray]:
    """Compute the (mom_adj, ramp) pair used to tilt forecasts.

    ``mom_adj`` is bounded to ±10% so a wild momentum signal cannot blow up a
    forecast. ``ramp`` is a ``len(days)`` curve from 0 → 1 with a ``^1.5`` shape
    so the tilt grows over the horizon rather than appearing as a step at t=1.
    """
    mom = compute_momentum(close)
    daily_vol = float(close.pct_change().dropna().std())
    if not np.isfinite(daily_vol):
        daily_vol = 0.0
    ann_vol = daily_vol * np.sqrt(252)
    mom_adj = mom * 0.4 * ann_vol * np.sqrt(days / 252)
    mom_adj = float(np.clip(mom_adj, -0.10, 0.10))
    ramp = np.power(np.linspace(0, 1, days), 1.5)
    return mom_adj, ramp


def apply_momentum_overlay(
    forecast_values: np.ndarray | pd.Series,
    close: pd.Series,
    days: int,
    *,
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Apply the same momentum tilt to point forecast and optional CI bounds."""
    mom_adj, ramp = momentum_adjustment(close, days)
    tilt = 1 + mom_adj * ramp

    vals = np.asarray(forecast_values) * tilt
    lo = (np.asarray(lower) * tilt) if lower is not None else None
    hi = (np.asarray(upper) * tilt) if upper is not None else None
    return vals, lo, hi


# Auto-ARIMA helpers ----------------------------------------------------------

# Small grid; covers the orders that dominate daily equity log-price series
# without paying for a 100-model search.
_DEFAULT_ARIMA_GRID: tuple[tuple[int, int, int], ...] = (
    (1, 1, 0),
    (1, 1, 1),
    (2, 1, 1),
    (2, 1, 2),
    (3, 1, 2),
    (5, 1, 2),
)


def auto_arima_order(
    log_close: pd.Series,
    fallback: tuple[int, int, int] = (5, 1, 2),
    grid: tuple[tuple[int, int, int], ...] = _DEFAULT_ARIMA_GRID,
) -> tuple[int, int, int]:
    """Return the (p,d,q) with the lowest AIC on ``log_close``.

    Falls back to ``fallback`` if every fit fails. Each candidate fit is wrapped
    in a try/except so one bad order doesn't poison the rest.
    """
    from statsmodels.tsa.arima.model import ARIMA

    best_order = fallback
    best_aic = np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for order in grid:
            try:
                aic = ARIMA(log_close, order=order, trend="t").fit().aic
                if np.isfinite(aic) and aic < best_aic:
                    best_aic = aic
                    best_order = order
            except Exception:
                continue
    return best_order

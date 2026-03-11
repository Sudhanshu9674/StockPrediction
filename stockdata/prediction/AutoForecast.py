"""Helpers for selecting and generating the strongest short-term forecast."""
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from statsmodels.tsa.arima.model import ARIMA

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from prediction.Backtester import StockBacktester
from prediction.prophet_utils import run_prophet_forecast, _fit_prophet, PROPHET_CANDIDATE_CONFIGS


def _load_close(ticker: str, period: str) -> pd.Series | None:
    """Load and normalize close prices for a ticker."""
    try:
        data = yf.Ticker(ticker).history(period=period)
        if data.empty or "Close" not in data:
            return None
        close = data["Close"].dropna()
        if close.empty:
            return None
        if getattr(close.index, "tz", None) is not None:
            close.index = close.index.tz_localize(None)
        return close
    except Exception:
        return None


def _compute_momentum(close: pd.Series) -> float:
    """RSI + EMA crossover + trend → combined momentum score in [-1, +1]."""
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


def _forecast_arima_from_close(
    close: pd.Series,
    days: int,
    order: tuple = (5, 1, 2),
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """ARIMA on log-prices with linear trend + momentum overlay."""
    log_close = np.log(close)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = ARIMA(log_close, order=order, trend="t").fit()
        forecast_result = fitted.get_forecast(steps=days)

    values = np.exp(forecast_result.predicted_mean)
    conf = forecast_result.conf_int(alpha=0.10)
    lo = np.exp(conf.iloc[:, 0].values)
    hi = np.exp(conf.iloc[:, 1].values)

    # Momentum overlay
    mom = _compute_momentum(close)
    daily_vol = float(close.pct_change().dropna().std())
    ann_vol = daily_vol * np.sqrt(252)
    mom_adj = mom * 0.4 * ann_vol * np.sqrt(days / 252)
    mom_adj = float(np.clip(mom_adj, -0.10, 0.10))
    ramp = np.power(np.linspace(0, 1, days), 1.5)
    values = values * (1 + mom_adj * ramp)
    lo = lo * (1 + mom_adj * ramp)
    hi = hi * (1 + mom_adj * ramp)

    dates = pd.bdate_range(start=close.index[-1] + pd.Timedelta(days=1), periods=days)
    return (
        pd.Series(values.values, index=dates).round(2),
        pd.Series(lo, index=dates).round(2),
        pd.Series(hi, index=dates).round(2),
    )


def _forecast_prophet_from_close(
    close: pd.Series,
    days: int,
    fast: bool = False,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Prophet forecast. fast=True skips config selection (baseline only) for ~4x speedup."""
    if fast:
        # Skip select_prophet_config which fits Prophet 3-4 times for validation.
        # Use baseline config directly — single fit instead of up to 5 fits.
        baseline_params = PROPHET_CANDIDATE_CONFIGS[0]["params"]
        _, _, forecast_frame = _fit_prophet(close, days, "B", baseline_params)
    else:
        prophet_result = run_prophet_forecast(close, periods=days, freq="B")
        forecast_frame = prophet_result["forecast_future"].copy()
    idx = pd.DatetimeIndex(forecast_frame["ds"].values)
    return (
        pd.Series(forecast_frame["yhat"].values, index=idx).round(2),
        pd.Series(forecast_frame["yhat_lower"].values, index=idx).round(2),
        pd.Series(forecast_frame["yhat_upper"].values, index=idx).round(2),
    )


def forecast_auto_best(
    ticker: str,
    days: int = 30,
    cutoff_days_ago: int = 90,
    arima_order: tuple = (5, 1, 2),
    close: pd.Series | None = None,
    fast: bool = True,
) -> dict:
    """
    Ensemble: run both ARIMA and Prophet, then blend with volatility-adaptive weights.
    High-volatility stocks → more ARIMA weight (better short-term).
    Low-volatility stocks → more Prophet weight (better trend capture).

    Optimizations (when called from dashboard):
      - close: pass pre-loaded data to skip redundant Yahoo fetch (~1-2s saved)
      - fast: skip Prophet config selection, use baseline only (~8-10s saved)
      - ARIMA + Prophet run in parallel threads (~50% time saved on remainder)
    """
    if close is None:
        close = _load_close(ticker, "max")
    if close is None or len(close) < max(days, 60):
        return {}

    # Compute volatility to determine weights
    daily_vol = float(close.pct_change().dropna().std())
    ann_vol = daily_vol * np.sqrt(252)

    # Adaptive weights: high vol → ARIMA heavier, low vol → Prophet heavier
    arima_weight = float(np.clip(0.5 + (ann_vol - 0.30) * 0.67, 0.30, 0.70))
    prophet_weight = 1.0 - arima_weight

    arima_ok, prophet_ok = False, False
    fc_a = lo_a = hi_a = None
    fc_p = lo_p = hi_p = None

    # Run ARIMA and Prophet in parallel
    def _run_arima():
        return _forecast_arima_from_close(close, days, arima_order)

    def _run_prophet():
        return _forecast_prophet_from_close(close, days, fast=fast)

    with ThreadPoolExecutor(max_workers=2) as ex:
        fut_a = ex.submit(_run_arima)
        fut_p = ex.submit(_run_prophet)

        try:
            fc_a, lo_a, hi_a = fut_a.result()
            arima_ok = True
        except Exception:
            pass

        try:
            fc_p, lo_p, hi_p = fut_p.result()
            prophet_ok = True
        except Exception:
            pass

    if arima_ok and prophet_ok:
        common_idx = fc_a.index
        forecast = (arima_weight * fc_a + prophet_weight * fc_p.reindex(common_idx, method="nearest")).round(2)
        lower = (arima_weight * lo_a + prophet_weight * lo_p.reindex(common_idx, method="nearest")).round(2)
        upper = (arima_weight * hi_a + prophet_weight * hi_p.reindex(common_idx, method="nearest")).round(2)
        model_name = f"Ensemble(ARIMA:{arima_weight:.0%}+Prophet:{prophet_weight:.0%})"
    elif arima_ok:
        forecast, lower, upper = fc_a, lo_a, hi_a
        model_name = "ARIMA"
    elif prophet_ok:
        forecast, lower, upper = fc_p, lo_p, hi_p
        model_name = "Prophet"
    else:
        return {}

    return {
        "ticker": ticker,
        "model": model_name,
        "current": round(float(close.iloc[-1]), 2),
        "forecast": forecast,
        "forecast_lower": lower,
        "forecast_upper": upper,
        "metrics": {"ann_vol": round(ann_vol, 4), "arima_weight": round(arima_weight, 2)},
        "selection_basis": f"vol-weighted ensemble (ann_vol={ann_vol:.2%})",
    }
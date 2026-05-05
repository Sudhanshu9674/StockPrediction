"""
Backtester for ARIMA and Prophet stock price predictions.

Strategy:
  - Set a cutoff date N days ago (default 90 days)
  - Train model on all data BEFORE the cutoff
  - Forecast 30 business days from the cutoff
  - Compare forecast vs actual prices (which now exist)
  - Report MAE, RMSE, MAPE, and Directional Accuracy
"""
import random
import time
import warnings
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from statsmodels.tsa.arima.model import ARIMA

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from logging_config import get_logger
from prediction._shared import apply_momentum_overlay, compute_momentum
from prediction.prophet_utils import run_prophet_forecast

logger = get_logger(__name__)
MODEL_PRIORITY = {"ARIMA": 0, "Prophet": 1}


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def _mae(actual: np.ndarray, forecast: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - forecast)))


def _rmse(actual: np.ndarray, forecast: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - forecast) ** 2)))


def _mape(actual: np.ndarray, forecast: np.ndarray) -> float:
    mask = actual != 0
    return float(np.mean(np.abs((actual[mask] - forecast[mask]) / actual[mask])) * 100)


def _directional_accuracy(actual: np.ndarray, forecast: np.ndarray) -> float:
    """% of days where forecast direction matches actual direction vs previous day."""
    actual_dir = np.diff(actual) > 0
    forecast_dir = np.diff(forecast) > 0
    return float(np.mean(actual_dir == forecast_dir) * 100)


def compute_metrics(actual: pd.Series, forecast: pd.Series) -> dict:
    """Align by index intersection and compute all metrics."""
    common = actual.index.intersection(forecast.index)
    if len(common) < 2:
        return {}
    a = actual.loc[common].values.astype(float)
    f = forecast.loc[common].values.astype(float)
    return {
        "Days Compared": len(common),
        "MAE ($)": round(_mae(a, f), 2),
        "RMSE ($)": round(_rmse(a, f), 2),
        "MAPE (%)": round(_mape(a, f), 2),
        "Directional Accuracy (%)": round(_directional_accuracy(a, f), 1),
    }


def select_best_result(results: list[dict]) -> dict:
    """Pick the strongest result using MAPE, then RMSE, then directional accuracy."""
    candidates = [r for r in results if r and r.get("metrics")]
    if not candidates:
        return {}

    def _score(result: dict):
        metrics = result.get("metrics", {})
        return (
            float(metrics.get("MAPE (%)", float("inf"))),
            float(metrics.get("RMSE ($)", float("inf"))),
            -float(metrics.get("Directional Accuracy (%)", float("-inf"))),
            MODEL_PRIORITY.get(result.get("model"), 99),
        )

    best = min(candidates, key=_score)
    picked = dict(best)
    picked["selection_basis"] = "Lowest MAPE, then RMSE, then highest directional accuracy"
    return picked


# ---------------------------------------------------------------------------
# Main backtester
# ---------------------------------------------------------------------------

class StockBacktester:
    """
    Backtests ARIMA and Prophet forecasts using a historical cutoff window.

    Parameters
    ----------
    tickers : list[str]
    cutoff_days_ago : int
        How many calendar days ago to set the training cutoff (default 90).
    forecast_days : int
        Business days to forecast forward from the cutoff (default 30).
    arima_order : tuple
        ARIMA (p, d, q) order (default (5, 1, 0)).
    """

    def __init__(
        self,
        tickers: list,
        cutoff_days_ago: int = 90,
        forecast_days: int = 30,
        arima_order: tuple = (5, 1, 2),
    ):
        self.tickers = tickers
        self.cutoff_days_ago = cutoff_days_ago
        self.forecast_days = forecast_days
        self.arima_order = arima_order

    # ------------------------------------------------------------------
    # Internal: fetch & split data
    # ------------------------------------------------------------------

    def _fetch_and_split(self, ticker: str):
        """
        Returns (train_close, actual_close, cutoff_date) or (None, None, None).
        train_close : daily Close prices BEFORE the cutoff
        actual_close: daily Close prices AFTER the cutoff (ground truth)
        """
        try:
            data = pd.DataFrame()
            for _attempt in range(3):
                try:
                    time.sleep(0.35 + random.uniform(0, 0.25))
                    data = yf.Ticker(ticker).history(period="max")
                    break
                except Exception as _exc:
                    msg = str(_exc).lower()
                    if "429" in msg or "too many" in msg or "rate" in msg:
                        time.sleep(2 ** (_attempt + 1) + random.uniform(0, 1))
                    else:
                        raise
            if data.empty:
                logger.warning(f"No data for {ticker}")
                return None, None, None

            close = data["Close"].dropna()
            close.index = close.index.tz_localize(None) if close.index.tz else close.index

            cutoff = pd.Timestamp.today().normalize() - pd.Timedelta(days=self.cutoff_days_ago)
            train = close[close.index < cutoff]
            actual = close[close.index >= cutoff]

            # Auto-adjust cutoff for newer stocks: keep at least 60
            # training rows and 5 actual rows by sliding the cutoff forward.
            min_train = 60
            min_actual = 5
            if len(train) < min_train and len(close) >= min_train + min_actual:
                split_idx = min_train
                cutoff = close.index[split_idx]
                train = close.iloc[:split_idx]
                actual = close.iloc[split_idx:]
                logger.info(
                    f"{ticker}: auto-adjusted cutoff to {cutoff.date()} "
                    f"({len(train)} train / {len(actual)} test rows)."
                )

            if len(train) < min_train:
                logger.warning(f"{ticker}: not enough training data ({len(train)} rows).")
                return None, None, None
            if len(actual) < min_actual:
                logger.warning(f"{ticker}: not enough actual data after cutoff.")
                return None, None, None

            return train, actual, cutoff
        except Exception as e:
            logger.error(f"Fetch error for {ticker}: {e}")
            return None, None, None

    # ------------------------------------------------------------------
    # ARIMA backtest
    # ------------------------------------------------------------------

    _compute_momentum = staticmethod(compute_momentum)

    def backtest_arima(self, ticker: str) -> dict:
        """Run ARIMA backtest for a single ticker. Returns result dict or {}."""
        train, actual, cutoff = self._fetch_and_split(ticker)
        if train is None:
            return {}

        try:
            log_train = np.log(train)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = ARIMA(log_train, order=self.arima_order, trend="t")
                fitted = model.fit()

            forecast_log = fitted.forecast(steps=self.forecast_days)
            forecast_values = np.exp(forecast_log).values

            forecast_values, _, _ = apply_momentum_overlay(
                forecast_values, train, self.forecast_days,
            )

            future_dates = pd.bdate_range(
                start=train.index[-1] + pd.Timedelta(days=1),
                periods=self.forecast_days,
            )
            forecast = pd.Series(forecast_values, index=future_dates, name=ticker)

            metrics = compute_metrics(actual, forecast)
            return {
                "ticker": ticker,
                "model": "ARIMA",
                "cutoff": cutoff,
                "train": train,
                "actual": actual,
                "forecast": forecast,
                "metrics": metrics,
            }
        except Exception as e:
            logger.error(f"ARIMA backtest error for {ticker}: {e}")
            return {}

    # ------------------------------------------------------------------
    # Prophet backtest
    # ------------------------------------------------------------------

    def backtest_prophet(self, ticker: str) -> dict:
        """Run Prophet backtest for a single ticker. Returns result dict or {}."""
        train, actual, cutoff = self._fetch_and_split(ticker)
        if train is None:
            return {}

        try:
            prophet_result = run_prophet_forecast(train, periods=self.forecast_days, freq="B")
            fc_future = prophet_result["forecast_future"]
            forecast = pd.Series(
                fc_future["yhat"].values,
                index=pd.DatetimeIndex(fc_future["ds"].values),
                name=ticker,
            )
            forecast_lower = pd.Series(
                fc_future["yhat_lower"].values,
                index=pd.DatetimeIndex(fc_future["ds"].values),
            )
            forecast_upper = pd.Series(
                fc_future["yhat_upper"].values,
                index=pd.DatetimeIndex(fc_future["ds"].values),
            )

            metrics = compute_metrics(actual, forecast)
            return {
                "ticker": ticker,
                "model": "Prophet",
                "cutoff": cutoff,
                "train": train,
                "actual": actual,
                "forecast": forecast,
                "forecast_lower": forecast_lower,
                "forecast_upper": forecast_upper,
                "selected_config": prophet_result["selected_config_name"],
                "metrics": metrics,
            }
        except Exception as e:
            logger.error(f"Prophet backtest error for {ticker}: {e}")
            return {}

    # ------------------------------------------------------------------
    # Batch run
    # ------------------------------------------------------------------

    def backtest_best(self, ticker: str) -> dict:
        """Run both models for one ticker and return the stronger backtest result."""
        return select_best_result([
            self.backtest_arima(ticker),
            self.backtest_prophet(ticker),
        ])

    def run_all(self, model: str = "arima") -> list[dict]:
        """
        Run backtest for all tickers.
        model: "arima" | "prophet" | "both" | "best"
        Returns list of result dicts.
        """
        results = []
        for ticker in self.tickers:
            logger.info(f"Backtesting {model.upper()} for {ticker}...")
            if model in ("arima", "both"):
                r = self.backtest_arima(ticker)
                if r:
                    results.append(r)
            if model in ("prophet", "both"):
                r = self.backtest_prophet(ticker)
                if r:
                    results.append(r)
            if model in ("best", "auto", "auto_best"):
                r = self.backtest_best(ticker)
                if r:
                    results.append(r)
        return results

    def best_results_by_ticker(self, results: list[dict]) -> list[dict]:
        """Reduce a mixed result list to one best-performing model per ticker."""
        grouped: dict[str, list[dict]] = {}
        for result in results:
            ticker = result.get("ticker") if result else None
            if not ticker:
                continue
            grouped.setdefault(ticker, []).append(result)

        best_results = []
        for ticker in sorted(grouped):
            best = select_best_result(grouped[ticker])
            if best:
                best_results.append(best)
        return best_results

    def best_model_table(self, results: list[dict]) -> pd.DataFrame:
        """Return one recommended backtested model row per ticker."""
        rows = []
        for result in self.best_results_by_ticker(results):
            row = {"Ticker": result["ticker"], "Selected Model": result["model"]}
            row.update(result["metrics"])
            rows.append(row)
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        return df.sort_values(["MAPE (%)", "RMSE ($)"], ascending=[True, True]).reset_index(drop=True)

    def summary_table(self, results: list[dict]) -> pd.DataFrame:
        """Convert list of result dicts into a summary DataFrame."""
        rows = []
        for r in results:
            if not r or not r.get("metrics"):
                continue
            row = {"Ticker": r["ticker"], "Model": r["model"]}
            row.update(r["metrics"])
            rows.append(row)
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        df = df.sort_values(["Model", "MAPE (%)"], ascending=[True, True])
        return df.reset_index(drop=True)

    # ------------------------------------------------------------------
    # Sentiment-adjusted combined signal
    # ------------------------------------------------------------------

    def sentiment_signal(self, result: dict, sentiment_score: float) -> dict:
        """
        Combine model price direction with news sentiment to produce a
        final trade signal.

        Parameters
        ----------
        result : dict
            Single backtest result dict (from backtest_arima or backtest_prophet).
        sentiment_score : float
            Average VADER sentiment score [-1, +1] for this ticker.

        Returns
        -------
        dict with keys: model_direction, sentiment_direction, combined_signal, confidence
        """
        if not result or result.get("forecast") is None:
            return {}

        forecast = result["forecast"]
        train = result["train"]
        last_train_price = float(train.iloc[-1])
        day30_forecast = float(forecast.iloc[-1])

        # Model says up or down
        model_pct = (day30_forecast - last_train_price) / last_train_price * 100
        model_dir = "UP" if model_pct > 0 else "DOWN"

        # Sentiment direction
        if sentiment_score >= 0.05:
            sent_dir = "UP"
        elif sentiment_score <= -0.05:
            sent_dir = "DOWN"
        else:
            sent_dir = "NEUTRAL"

        # Combined signal
        if model_dir == "UP" and sent_dir == "UP":
            signal, confidence = "STRONG BUY", "High"
        elif model_dir == "DOWN" and sent_dir == "DOWN":
            signal, confidence = "STRONG SELL", "High"
        elif model_dir == "UP" and sent_dir == "NEUTRAL":
            signal, confidence = "BUY", "Medium"
        elif model_dir == "DOWN" and sent_dir == "NEUTRAL":
            signal, confidence = "SELL", "Medium"
        elif sent_dir == "NEUTRAL" and model_dir == "DOWN":
            signal, confidence = "SELL", "Low"
        elif model_dir != sent_dir and sent_dir != "NEUTRAL":
            signal, confidence = "HOLD", "Low — conflicting signals"
        else:
            signal, confidence = "HOLD", "Medium"

        return {
            "Model Direction": f"{model_dir} ({model_pct:+.1f}%)",
            "News Sentiment": f"{sent_dir} ({sentiment_score:+.3f})",
            "Combined Signal": signal,
            "Confidence": confidence,
        }

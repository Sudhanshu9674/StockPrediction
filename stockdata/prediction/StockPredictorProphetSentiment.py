"""
Prophet forecaster with news sentiment + momentum overlay.

How it works:
  1. Prophet fits the price trend + seasonality from 3yr history
  2. Sentiment score (VADER, -1 to +1) is fetched from live news
  3. Technical momentum (RSI + EMA crossover) provides directional bias
  4. A volatility-weighted adjustment factor is computed:
       adjustment = (w_sent × sentiment + w_mom × momentum) × beta × ann_vol × horizon_scale
  5. The forecast is scaled: adjusted = plain × (1 + adjustment)

Result: bullish news + upward momentum push the forecast UP,
bearish news + downward momentum pull it DOWN.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from logging_config import get_logger
from prediction.NewsSentiment import NewsSentimentAnalyzer
from prediction.prophet_utils import run_prophet_forecast

logger = get_logger(__name__)


class StockPredictorProphetSentiment:
    """
    30-day Prophet forecast with live sentiment overlay.

    Parameters
    ----------
    forecast_days : int   — business days to forecast (default 30)
    history_years : int   — years of price history for training (default 3)
    sentiment_cap : float — max sentiment adjustment ±% (default 0.08 = 8%)
    """

    def __init__(
        self,
        forecast_days: int = 30,
        history_years: int = 3,
        sentiment_cap: float = 0.15,
    ):
        self.forecast_days = forecast_days
        self.history_years = history_years
        self.sentiment_cap = sentiment_cap

    # ------------------------------------------------------------------
    # Core forecast
    # ------------------------------------------------------------------

    def forecast(self, ticker: str) -> dict | None:
        """
        Returns dict with plain and sentiment-adjusted forecasts, plus metrics.
        """
        logger.info(f"[ProphetSentiment] {ticker}...")

        # 1. Price history
        raw = yf.Ticker(ticker).history(period=f"{self.history_years}y")
        if raw.empty:
            logger.warning(f"No data for {ticker}")
            return None

        close = raw["Close"].dropna()
        close.index = close.index.tz_localize(None) if close.index.tz else close.index
        current_price = float(close.iloc[-1])

        # 2. Fit Prophet with conservative validation-based config selection
        prophet_result = run_prophet_forecast(close, periods=self.forecast_days, freq="B")
        df_p = prophet_result["history_frame"]
        fc = prophet_result["forecast_all"]
        last_date = df_p["ds"].iloc[-1]
        fc_future = prophet_result["forecast_future"].copy()
        fc_hist = fc[fc["ds"] <= last_date].copy()

        # 3. Compute sentiment score from live news
        analyzer = NewsSentimentAnalyzer([ticker])
        sent_df = analyzer.get_sentiment_df(ticker)
        if not sent_df.empty:
            sentiment_score = float(sent_df["sentiment"].mean())
        else:
            sentiment_score = 0.0

        # 4. Stock risk parameters
        try:
            info = yf.Ticker(ticker).info
            beta = float(info.get("beta") or 1.0)
        except Exception:
            beta = 1.0
        beta = max(0.5, min(beta, 3.0))  # clamp outliers

        daily_vol = float(close.pct_change().dropna().std())
        ann_vol = daily_vol * np.sqrt(252)  # annualize for meaningful scale

        # 5. Technical momentum signal (-1 to +1)
        momentum_score = self._compute_momentum(close)

        # 6. Combined adjustment: sentiment (60%) + momentum (40%)
        w_sent, w_mom = 0.6, 0.4
        combined_signal = w_sent * sentiment_score + w_mom * momentum_score

        # Scale by beta × annualized vol × horizon factor
        horizon_scale = np.sqrt(self.forecast_days / 252)
        raw_adj = combined_signal * beta * ann_vol * horizon_scale
        # Cap at ±sentiment_cap so extreme signals don't blow up the forecast
        adjustment = float(np.clip(raw_adj, -self.sentiment_cap, self.sentiment_cap))

        # 7. Apply adjustment — exponential ramp (slow start, accelerating)
        n = len(fc_future)
        ramp = np.power(np.linspace(0, 1, n), 1.5)  # concave-up ramp
        plain_yhat = fc_future["yhat"].values
        adjusted_yhat = plain_yhat * (1 + adjustment * ramp)

        fc_future = fc_future.copy()
        fc_future["yhat_sentiment"] = adjusted_yhat.round(2)

        return {
            "ticker": ticker,
            "current_price": current_price,
            "sentiment_score": round(sentiment_score, 4),
            "momentum_score": round(momentum_score, 4),
            "beta": round(beta, 2),
            "daily_vol": round(daily_vol, 4),
            "ann_vol": round(ann_vol, 4),
            "adjustment_pct": round(adjustment * 100, 2),
            "selected_config": prophet_result["selected_config_name"],
            # Historical fit
            "ds_history": df_p["ds"].values,
            "y_history": df_p["y"].values,
            "yhat_history": fc_hist["yhat"].values,
            # Forecast
            "ds_forecast": fc_future["ds"].values,
            "yhat_plain": fc_future["yhat"].values.round(2),
            "yhat_sentiment": fc_future["yhat_sentiment"].values,
            "yhat_lower": fc_future["yhat_lower"].values.round(2),
            "yhat_upper": fc_future["yhat_upper"].values.round(2),
        }

    # ------------------------------------------------------------------
    # Technical momentum signal
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_momentum(close: pd.Series, rsi_period: int = 14) -> float:
        """
        Compute a combined momentum score in [-1, +1].
        Uses RSI (0-100 → mapped to [-1,+1]) and EMA crossover signal.
        """
        if len(close) < 50:
            return 0.0

        # RSI
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0).rolling(rsi_period).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(rsi_period).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        current_rsi = float(rsi.iloc[-1]) if np.isfinite(rsi.iloc[-1]) else 50.0
        # Map RSI: 30→-1, 50→0, 70→+1
        rsi_signal = float(np.clip((current_rsi - 50) / 20, -1.0, 1.0))

        # EMA crossover: EMA12 vs EMA26
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        # Normalize by price level
        macd_pct = float(macd.iloc[-1] / close.iloc[-1])
        ema_signal = float(np.clip(macd_pct * 20, -1.0, 1.0))  # ±5% MACD → ±1

        # EMA trend direction: is price above/below 50-day EMA?
        ema50 = close.ewm(span=50, adjust=False).mean()
        trend_signal = 1.0 if float(close.iloc[-1]) > float(ema50.iloc[-1]) else -1.0

        # Weighted combination
        return float(np.clip(
            0.35 * rsi_signal + 0.35 * ema_signal + 0.30 * trend_signal,
            -1.0, 1.0
        ))

    # ------------------------------------------------------------------
    # Metrics comparison
    # ------------------------------------------------------------------

    def compare_metrics(self, result: dict) -> dict:
        if not result:
            return {}

        current = result["current_price"]
        plain30 = float(result["yhat_plain"][-1])
        sent30 = float(result["yhat_sentiment"][-1])
        lift = sent30 - plain30
        adj = result["adjustment_pct"]
        score = result["sentiment_score"]

        plain_pct = (plain30 - current) / current * 100
        sent_pct = (sent30 - current) / current * 100

        if abs(adj) < 0.5:
            signal = "Neutral — signals have minimal price impact"
        elif adj > 0:
            signal = f"BULLISH — sentiment+momentum lifting forecast by ${lift:+.2f} (+{adj:.1f}%)"
        else:
            signal = f"BEARISH — sentiment+momentum dragging forecast by ${lift:+.2f} ({adj:.1f}%)"

        return {
            "Ticker": result["ticker"],
            "Current Price": f"${current:.2f}",
            "Plain Prophet (30d)": f"${plain30:.2f} ({plain_pct:+.1f}%)",
            "Sentiment-Adjusted (30d)": f"${sent30:.2f} ({sent_pct:+.1f}%)",
            "News Sentiment Score": f"{score:+.3f}",
            "Beta": result["beta"],
            "Sentiment Lift ($)": f"${lift:+.2f}",
            "Adjustment Applied": f"{adj:+.1f}%",
            "Signal": signal,
        }

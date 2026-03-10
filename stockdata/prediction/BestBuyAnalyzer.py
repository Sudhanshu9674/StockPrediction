"""
Best Buy Day Analyzer

Two things:
1. SEASONAL ANALYSIS — Which month of the year is historically the cheapest
   to buy this stock? (normalized per-year so trend doesn't distort the result)

2. TODAY SIGNAL — Is today a good day to buy?
   Scores 6 independent signals and gives a composite recommendation:
     - Seasonal: Is today in the historically cheap window?
     - Distance from 52-week low: How far above the yearly floor?
     - Prophet upside: Does the 30-day forecast predict a price increase?
     - News sentiment: Is news bullish or bearish?
     - Congress signal: Are politicians net buyers or sellers?
     - Momentum: Is the stock in a short-term dip (buy the dip)?
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from logging_config import get_logger

logger = get_logger(__name__)

MONTH_NAMES = [
    "", "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
]


class BestBuyAnalyzer:
    """
    Seasonal + multi-signal buy analysis for a stock.

    Parameters
    ----------
    ticker : str
    years  : int  — years of history to use for seasonality (default 5)
    """

    def __init__(self, ticker: str, years: int = 5):
        self.ticker = ticker
        self.years = years
        self._close: pd.Series | None = None

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------

    def _load(self) -> pd.Series:
        if self._close is None:
            raw = yf.Ticker(self.ticker).history(period=f"{self.years}y")
            close = raw["Close"].dropna()
            close.index = close.index.tz_localize(None) if close.index.tz else close.index
            self._close = close
        return self._close

    # ------------------------------------------------------------------
    # 1. Seasonal — best month to buy
    # ------------------------------------------------------------------

    def seasonal_profile(self) -> pd.DataFrame:
        """
        Returns a DataFrame indexed by month (1–12) with columns:
          month_name, avg_normalized_price, rank (1=cheapest), is_best_month

        Method: for each calendar year, divide daily price by that year's mean
        to get a detrended 'level'. Then average by month across all years.
        The cheapest month = best time to buy.
        """
        close = self._load()
        df = pd.DataFrame({"price": close, "year": close.index.year, "month": close.index.month})

        # Normalize per year: remove trend
        yearly_mean = df.groupby("year")["price"].transform("mean")
        df["norm"] = df["price"] / yearly_mean

        monthly = df.groupby("month")["norm"].mean().reset_index()
        monthly.columns = ["month", "avg_norm_price"]
        monthly["month_name"] = monthly["month"].map(lambda m: MONTH_NAMES[m])
        monthly["rank"] = monthly["avg_norm_price"].rank(method="min").astype(int)
        monthly["is_best_month"] = monthly["rank"] == 1
        monthly["vs_avg_%"] = ((monthly["avg_norm_price"] - 1) * 100).round(2)

        return monthly.sort_values("month").reset_index(drop=True)

    def best_month(self) -> dict:
        """Return the single best month to buy."""
        profile = self.seasonal_profile()
        best = profile.loc[profile["rank"] == 1].iloc[0]
        worst = profile.loc[profile["avg_norm_price"].idxmax()]
        return {
            "best_month_num": int(best["month"]),
            "best_month_name": best["month_name"],
            "best_vs_avg": float(best["vs_avg_%"]),
            "worst_month_name": worst["month_name"],
            "worst_vs_avg": float(worst["vs_avg_%"]),
        }

    def current_month_rank(self) -> int:
        """Rank of the current month (1=cheapest, 12=most expensive)."""
        profile = self.seasonal_profile()
        cur = pd.Timestamp.now().month
        row = profile[profile["month"] == cur]
        return int(row["rank"].iloc[0]) if not row.empty else 6

    # ------------------------------------------------------------------
    # 2. Today's signals
    # ------------------------------------------------------------------

    def _signal_seasonal(self) -> tuple[float, str]:
        """Score 0–1: 1 = in the cheapest 3 months."""
        rank = self.current_month_rank()
        score = max(0, (13 - rank) / 12)
        name = MONTH_NAMES[pd.Timestamp.now().month]
        if rank <= 3:
            note = f"Current month ({name}) is historically cheap (rank #{rank}/12)"
        elif rank <= 6:
            note = f"Current month ({name}) is below average (rank #{rank}/12)"
        else:
            note = f"Current month ({name}) is historically expensive (rank #{rank}/12)"
        return round(score, 3), note

    def _signal_distance_from_low(self) -> tuple[float, str]:
        """
        Score 0–1: 1 = price is at 52-week low, 0 = price is at 52-week high.
        Lower price relative to yearly range = better buying opportunity.
        """
        close = self._load()
        cutoff = close.index[-1] - pd.DateOffset(years=1)
        year_data = close.loc[close.index >= cutoff]
        low52 = float(year_data.min())
        high52 = float(year_data.max())
        current = float(close.iloc[-1])
        rng = high52 - low52
        if rng == 0:
            return 0.5, "Price range too narrow to assess."
        pct_from_low = (current - low52) / rng  # 0=at low, 1=at high
        score = 1 - pct_from_low  # invert: lower price = higher score
        pct_below_high = ((high52 - current) / high52) * 100
        pct_above_low = ((current - low52) / low52) * 100
        note = (
            f"Price ${current:.2f} is {pct_above_low:.1f}% above 52-wk low "
            f"(${low52:.2f}) and {pct_below_high:.1f}% below 52-wk high (${high52:.2f})"
        )
        return round(score, 3), note

    def _signal_momentum_dip(self) -> tuple[float, str]:
        """
        Score 0–1: 1 = stock is in a short-term dip vs its 20-day moving avg.
        Buy the dip: current price below 20MA = better opportunity.
        """
        close = self._load()
        ma20 = close.rolling(20).mean().iloc[-1]
        current = float(close.iloc[-1])
        diff_pct = (current - ma20) / ma20 * 100

        if diff_pct <= -5:
            score, note = 1.0, f"Strong dip: price is {abs(diff_pct):.1f}% BELOW 20-day MA (${ma20:.2f})"
        elif diff_pct <= -1:
            score, note = 0.7, f"Mild dip: price is {abs(diff_pct):.1f}% below 20-day MA"
        elif diff_pct <= 2:
            score, note = 0.5, f"Near MA: price is {diff_pct:+.1f}% vs 20-day MA"
        else:
            score, note = 0.2, f"Overextended: price is {diff_pct:.1f}% ABOVE 20-day MA — wait for pullback"
        return round(score, 3), note

    def _signal_prophet_upside(self, p30: float | None) -> tuple[float, str]:
        """Score 0–1 based on 30-day Prophet forecast vs current price."""
        close = self._load()
        current = float(close.iloc[-1])
        if p30 is None:
            return 0.5, "Prophet forecast not available."
        upside = (p30 - current) / current * 100
        if upside >= 5:
            score, note = 1.0, f"Strong upside: model forecasts +{upside:.1f}% in 30 days (${p30:.2f})"
        elif upside >= 1:
            score, note = 0.7, f"Mild upside: model forecasts +{upside:.1f}% in 30 days"
        elif upside >= -1:
            score, note = 0.5, f"Flat: model forecasts {upside:+.1f}% in 30 days"
        else:
            score, note = 0.1, f"Downside risk: model forecasts {upside:.1f}% in 30 days"
        return round(score, 3), note

    def _signal_sentiment(self, sentiment_score: float) -> tuple[float, str]:
        """Score 0–1 from VADER sentiment score [-1, +1]."""
        score = (sentiment_score + 1) / 2  # map [-1,+1] → [0,1]
        if sentiment_score >= 0.15:
            note = f"Strong bullish news sentiment (+{sentiment_score:.3f})"
        elif sentiment_score >= 0.05:
            note = f"Mild bullish news sentiment (+{sentiment_score:.3f})"
        elif sentiment_score <= -0.15:
            note = f"Strong bearish news sentiment ({sentiment_score:.3f})"
        elif sentiment_score <= -0.05:
            note = f"Mild bearish news sentiment ({sentiment_score:.3f})"
        else:
            note = f"Neutral news sentiment ({sentiment_score:.3f})"
        return round(score, 3), note

    def _signal_congress(self, buys: int, sells: int) -> tuple[float, str]:
        """Score 0–1 from congressional buy/sell activity."""
        total = buys + sells
        if total == 0:
            return 0.5, "No recent congressional trading data."
        net = buys - sells
        ratio = net / total  # -1 (all sells) to +1 (all buys)
        score = (ratio + 1) / 2  # map to [0,1]
        note = (
            f"Politicians: {buys} buys, {sells} sells (net {net:+d}) — "
            + ("net buyers" if net > 0 else "net sellers" if net < 0 else "neutral")
        )
        return round(score, 3), note

    # ------------------------------------------------------------------
    # 3. Composite today signal
    # ------------------------------------------------------------------

    def today_signal(
        self,
        p30: float | None = None,
        sentiment_score: float = 0.0,
        congress_buys: int = 0,
        congress_sells: int = 0,
    ) -> dict:
        """
        Compute composite buy recommendation for today.

        Weights (tuned for fundamentals-first approach):
          Seasonal         10%
          Distance low     25%  ← most important: buy low
          Momentum dip     20%
          Prophet upside   25%  ← most important: confirm upside
          News sentiment   10%
          Congress         10%

        Returns dict with scores, notes, composite score, and recommendation.
        """
        weights = {
            "Seasonal":        0.10,
            "Price vs Low":    0.25,
            "Momentum (Dip)":  0.20,
            "Prophet Upside":  0.25,
            "News Sentiment":  0.10,
            "Congress":        0.10,
        }

        s_seasonal,  n_seasonal   = self._signal_seasonal()
        s_low,       n_low        = self._signal_distance_from_low()
        s_dip,       n_dip        = self._signal_momentum_dip()
        s_prophet,   n_prophet    = self._signal_prophet_upside(p30)
        s_sentiment, n_sentiment  = self._signal_sentiment(sentiment_score)
        s_congress,  n_congress   = self._signal_congress(congress_buys, congress_sells)

        scores = {
            "Seasonal":        s_seasonal,
            "Price vs Low":    s_low,
            "Momentum (Dip)":  s_dip,
            "Prophet Upside":  s_prophet,
            "News Sentiment":  s_sentiment,
            "Congress":        s_congress,
        }
        notes = {
            "Seasonal":        n_seasonal,
            "Price vs Low":    n_low,
            "Momentum (Dip)":  n_dip,
            "Prophet Upside":  n_prophet,
            "News Sentiment":  n_sentiment,
            "Congress":        n_congress,
        }

        composite = sum(scores[k] * weights[k] for k in scores)

        if composite >= 0.70:
            recommendation = "STRONG BUY"
            color = "green"
        elif composite >= 0.58:
            recommendation = "BUY"
            color = "lightgreen"
        elif composite >= 0.45:
            recommendation = "HOLD / WATCH"
            color = "orange"
        elif composite >= 0.33:
            recommendation = "WAIT"
            color = "salmon"
        else:
            recommendation = "AVOID TODAY"
            color = "red"

        close = self._load()
        current = float(close.iloc[-1])

        return {
            "ticker": self.ticker,
            "current_price": round(current, 2),
            "composite_score": round(composite, 3),
            "recommendation": recommendation,
            "color": color,
            "scores": scores,
            "notes": notes,
            "weights": weights,
            "p30_forecast": p30,
        }

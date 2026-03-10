"""
News sentiment analysis for stock tickers.

- Fetches recent headlines via yfinance (free, no API key needed)
- Scores each headline with VADER (finance-tuned lexicon)
- Aggregates into a daily sentiment Series that can be used as a
  feature in forecasting models (Prophet regressor, ARIMA residual adjustment)
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from logging_config import get_logger

logger = get_logger(__name__)

_FINANCE_PHRASE_WEIGHTS = {
    "all-time high": 0.18,
    "beats estimates": 0.16,
    "bullish": 0.14,
    "crashes": -0.22,
    "cuts guidance": -0.16,
    "downgrade": -0.14,
    "misses estimates": -0.16,
    "massive losses": -0.22,
    "record earnings": 0.2,
    "record revenue": 0.18,
    "surges": 0.18,
    "upgrade": 0.14,
    "bankruptcy": -0.3,
}


def _finance_phrase_adjustment(text: str) -> float:
    lowered = text.lower()
    adjustment = sum(
        weight for phrase, weight in _FINANCE_PHRASE_WEIGHTS.items()
        if phrase in lowered
    )
    return float(max(min(adjustment, 0.45), -0.45))

# ---------------------------------------------------------------------------
# VADER setup (lazy import so dashboard doesn't break if nltk missing)
# ---------------------------------------------------------------------------

def _get_vader():
    try:
        from nltk.sentiment.vader import SentimentIntensityAnalyzer
        import nltk
        try:
            return SentimentIntensityAnalyzer()
        except LookupError:
            nltk.download("vader_lexicon", quiet=True)
            return SentimentIntensityAnalyzer()
    except ImportError:
        raise ImportError("Run: pip install nltk  then  python -m nltk.downloader vader_lexicon")


# ---------------------------------------------------------------------------
# Core class
# ---------------------------------------------------------------------------

class NewsSentimentAnalyzer:
    """
    Fetch and score news headlines for a list of tickers.

    Usage
    -----
    analyzer = NewsSentimentAnalyzer(["AAPL", "MSFT"])
    df       = analyzer.get_sentiment_df("AAPL")   # daily sentiment scores
    summary  = analyzer.get_all_latest()            # one-row-per-ticker summary
    """

    def __init__(self, tickers: list):
        self.tickers = tickers
        self._sia = None  # lazy-loaded

    @property
    def sia(self):
        if self._sia is None:
            self._sia = _get_vader()
        return self._sia

    # ------------------------------------------------------------------
    # Fetch raw news
    # ------------------------------------------------------------------

    def fetch_news(self, ticker: str) -> list[dict]:
        """
        Return list of news dicts from yfinance.
        Each dict has at minimum: 'title', 'providerPublishTime' (unix ts).
        """
        try:
            news = yf.Ticker(ticker).news
            if not news:
                logger.warning(f"No news returned for {ticker}.")
            return news or []
        except Exception as e:
            logger.error(f"News fetch error for {ticker}: {e}")
            return []

    # ------------------------------------------------------------------
    # Score a single headline
    # ------------------------------------------------------------------

    def score_headline(self, text: str) -> float:
        """Return a finance-aware compound score in [-1, +1]."""
        if not text:
            return 0.0

        base_score = float(self.sia.polarity_scores(text)["compound"])
        adjusted_score = base_score + _finance_phrase_adjustment(text)
        return round(float(max(min(adjusted_score, 1.0), -1.0)), 4)

    # ------------------------------------------------------------------
    # Build daily sentiment Series for one ticker
    # ------------------------------------------------------------------

    def get_sentiment_df(self, ticker: str) -> pd.DataFrame:
        """
        Returns a DataFrame with columns:
          date, title, sentiment, url
        Sorted newest first.
        """
        news = self.fetch_news(ticker)
        rows = []
        for item in news:
            # yfinance >=0.2.5x uses nested 'content' dict
            content = item.get("content") or item
            title = content.get("title", "") or item.get("title", "")

            # Date: try pubDate string first, then unix timestamp
            pub_date = content.get("pubDate") or content.get("displayTime")
            ts = item.get("providerPublishTime")
            if pub_date:
                try:
                    date = pd.to_datetime(pub_date, utc=True).date()
                except Exception:
                    date = None
            elif ts:
                try:
                    date = datetime.utcfromtimestamp(int(ts)).date()
                except Exception:
                    date = None
            else:
                date = None

            # URL
            canonical = content.get("canonicalUrl") or {}
            url = canonical.get("url", "") or item.get("link", "")

            score = self.score_headline(title) if title else 0.0
            rows.append({
                "date": date,
                "title": title,
                "sentiment": round(score, 4),
                "url": url,
            })

        df = pd.DataFrame(rows)
        if df.empty:
            return df
        df["date"] = pd.to_datetime(df["date"])
        return df.sort_values("date", ascending=False).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Aggregate to daily mean sentiment Series (for use in Prophet)
    # ------------------------------------------------------------------

    def daily_sentiment_series(self, ticker: str) -> pd.Series:
        """
        Returns a pd.Series indexed by date with mean daily sentiment score.
        Useful as an external regressor in Prophet.
        """
        df = self.get_sentiment_df(ticker)
        if df.empty:
            return pd.Series(dtype=float)
        daily = df.groupby("date")["sentiment"].mean()
        daily.index = pd.DatetimeIndex(daily.index)
        return daily.sort_index()

    # ------------------------------------------------------------------
    # Latest summary across all tickers
    # ------------------------------------------------------------------

    def get_all_latest(self) -> pd.DataFrame:
        """
        Returns one row per ticker with:
          Ticker, Avg Sentiment, # Articles, Latest Headline, Signal
        """
        rows = []
        for ticker in self.tickers:
            df = self.get_sentiment_df(ticker)
            if df.empty:
                rows.append({
                    "Ticker": ticker,
                    "Avg Sentiment": None,
                    "# Articles": 0,
                    "Latest Headline": "No news found",
                    "Signal": "Neutral",
                })
                continue

            avg = round(df["sentiment"].mean(), 3)
            latest = df.iloc[0]["title"]

            if avg >= 0.05:
                signal = "Bullish"
            elif avg <= -0.05:
                signal = "Bearish"
            else:
                signal = "Neutral"

            rows.append({
                "Ticker": ticker,
                "Avg Sentiment": avg,
                "# Articles": len(df),
                "Latest Headline": latest,
                "Signal": signal,
            })

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Regressor series for Prophet (full date-range, zero-filled history)
    # ------------------------------------------------------------------

    def build_regressor_series(self, ticker: str, date_range: pd.DatetimeIndex) -> pd.Series:
        """
        Build a daily sentiment series aligned to `date_range` for use as a
        Prophet external regressor.

        Strategy (pro approach):
        - Historical dates with no news → 0.0 (neutral baseline)
        - Recent dates with actual news → mean daily VADER score
        - Future/forecast dates → carry forward last known sentiment

        This lets Prophet learn the coefficient between sentiment and price
        from the recent-news window, then apply it to the forecast.
        """
        recent = self.daily_sentiment_series(ticker)

        full = pd.Series(0.0, index=date_range, dtype=float)

        if not recent.empty:
            # Fill in actual scored days
            for dt, score in recent.items():
                dt_norm = pd.Timestamp(dt).normalize()
                if dt_norm in full.index:
                    full[dt_norm] = score

            # Carry last known sentiment forward into forecast dates
            last_score = float(recent.iloc[-1])
            last_known = recent.index[-1]
            future_mask = full.index > pd.Timestamp(last_known)
            full[future_mask] = last_score

        return full.round(4)

    # ------------------------------------------------------------------
    # Sentiment-adjusted price direction hint
    # ------------------------------------------------------------------

    def sentiment_hint(self, ticker: str) -> str:
        """
        Returns a short string explaining whether news sentiment
        is likely to push price up, down, or sideways.
        """
        df = self.get_sentiment_df(ticker)
        if df.empty:
            return "No recent news data."

        avg = df["sentiment"].mean()
        recent = df.head(3)["sentiment"].mean()  # last 3 articles weighted more

        if recent >= 0.15:
            return f"Strong positive news sentiment ({recent:.2f}) — may support upward price pressure."
        elif recent >= 0.05:
            return f"Mildly positive news sentiment ({recent:.2f}) — slight bullish lean."
        elif recent <= -0.15:
            return f"Strong negative news sentiment ({recent:.2f}) — may create downward price pressure."
        elif recent <= -0.05:
            return f"Mildly negative news sentiment ({recent:.2f}) — slight bearish lean."
        else:
            return f"Neutral news sentiment ({recent:.2f}) — no clear directional signal from news."

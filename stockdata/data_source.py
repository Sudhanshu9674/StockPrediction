"""Central market-data access layer.

Every price-history fetch in the project should go through :func:`get_history`
instead of calling ``yf.Ticker(...).history(...)`` directly. This gives us, in
one place:

* **yfinance as the primary source** (keyless), hardened with a ``curl_cffi``
  browser-impersonating session — the standard fix for Yahoo "Too Many
  Requests" — plus 429-aware exponential backoff.
* **A free-tier keyed API as automatic fallback**, used only when yfinance
  fails *and* an API key is configured. Supported (first key found wins):
  ``TWELVEDATA_API_KEY``, ``FMP_API_KEY``, ``ALPHAVANTAGE_API_KEY``. With no
  key set the layer stays fully keyless and just relies on yfinance.
* **A small on-disk TTL cache**, so re-runs within ``STOCK_CACHE_TTL`` seconds
  don't hit the network at all — the cheapest way to avoid rate limits.

The returned DataFrame is yfinance-compatible: a tz-naive ``DatetimeIndex``
named ``Date`` with ``Open, High, Low, Close, Volume`` columns, ascending by
date — a drop-in for ``yf.Ticker(t).history(period=...)``.

NOTE: the biggest cause of Yahoo 429s is *concurrency*. Keep the batch runner's
worker count low (``STOCK_RUNNER_WORKERS``); this layer paces and backs off but
cannot undo an IP that has already been penalised by a parallel stampede.
"""
from __future__ import annotations

import os
import random
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

try:
    from logging_config import get_logger
except ImportError:  # pragma: no cover - allows import outside the stockdata/ root
    import logging

    def get_logger(name: str) -> logging.Logger:
        return logging.getLogger(name)

logger = get_logger(__name__)

_OHLCV = ["Open", "High", "Low", "Close", "Volume"]

# --- Tunables (env-overridable) ---------------------------------------------
_MIN_INTERVAL = float(os.environ.get("STOCK_FETCH_MIN_INTERVAL", "0.35"))
_MAX_RETRIES = int(os.environ.get("STOCK_FETCH_RETRIES", "3"))
_BACKOFF_BASE = 2.0
_CACHE_TTL = int(os.environ.get("STOCK_CACHE_TTL", "3600"))  # seconds; 0 disables
_CACHE_DIR = Path(os.environ.get("STOCK_CACHE_DIR", str(Path(__file__).resolve().parent / ".cache")))


# --- Period helpers ----------------------------------------------------------
_PERIOD_DAYS = {
    "1d": 1, "5d": 5, "1mo": 31, "3mo": 93, "6mo": 186,
    "1y": 366, "2y": 731, "3y": 1096, "5y": 1827, "10y": 3653,
    "ytd": None, "max": None,
}


def _period_start(period: str | None) -> datetime | None:
    """Translate a yfinance-style period string into a naive UTC start datetime."""
    if not period or period == "max":
        return None
    now = datetime.now(UTC)
    if period == "ytd":
        return datetime(now.year, 1, 1)
    days = _PERIOD_DAYS.get(period)
    if days is None:
        return None
    return (now - timedelta(days=days)).replace(tzinfo=None)


# --- Normalisation -----------------------------------------------------------
def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce any source frame to the canonical OHLCV / tz-naive Date-index shape."""
    if df is None or df.empty:
        return pd.DataFrame(columns=_OHLCV)
    out = df.copy()
    if not isinstance(out.index, pd.DatetimeIndex):
        date_col = next((c for c in out.columns if str(c).lower() in ("date", "datetime")), None)
        if date_col is not None:
            out = out.set_index(pd.to_datetime(out[date_col])).drop(columns=[date_col])
    out.index = pd.to_datetime(out.index)
    if out.index.tz is not None:
        out.index = out.index.tz_localize(None)
    out.index.name = "Date"
    for col in _OHLCV:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    if "Volume" not in out.columns:
        out["Volume"] = 0
    keep = [c for c in _OHLCV if c in out.columns]
    return out[keep].sort_index()


def _slice_window(df: pd.DataFrame, period, start, end) -> pd.DataFrame:
    if df.empty:
        return df
    if start is None and end is None:
        win = _period_start(period)
        if win is not None:
            df = df[df.index >= win]
    else:
        if start is not None:
            df = df[df.index >= pd.to_datetime(start)]
        if end is not None:
            df = df[df.index <= pd.to_datetime(end)]
    return df


# --- yfinance (primary) ------------------------------------------------------
_yf_session = None


def _get_yf_session():
    """A shared curl_cffi session that impersonates Chrome (the Yahoo 429 fix)."""
    global _yf_session
    if _yf_session is None:
        try:
            from curl_cffi import requests as cffi

            _yf_session = cffi.Session(impersonate="chrome")
        except Exception:  # pragma: no cover - fall back to yfinance default session
            _yf_session = False  # sentinel: tried and unavailable
    return _yf_session or None


def _yf_history(ticker: str, *, period: str | None, start, end) -> pd.DataFrame:
    """yfinance history with browser session + 429-aware exponential backoff."""
    import yfinance as yf

    session = _get_yf_session()
    kwargs: dict = {}
    if start is not None or end is not None:
        kwargs["start"], kwargs["end"] = start, end
    else:
        kwargs["period"] = period or "5y"

    last_exc: Exception | None = None
    for attempt in range(_MAX_RETRIES):
        try:
            time.sleep(_MIN_INTERVAL + random.uniform(0, 0.25))
            tk = yf.Ticker(ticker, session=session) if session else yf.Ticker(ticker)
            return _normalise(tk.history(**kwargs))
        except Exception as exc:
            last_exc = exc
            msg = str(exc).lower()
            if "429" in msg or "too many" in msg or "rate" in msg:
                time.sleep(_BACKOFF_BASE ** (attempt + 1) + random.uniform(0, 1))
            else:
                raise
    if last_exc is not None:
        raise last_exc
    return pd.DataFrame(columns=_OHLCV)


# --- Keyed API (fallback) ----------------------------------------------------
def _active_api() -> tuple[str, str] | None:
    """Return (provider, api_key) for the first configured free-tier API, else None."""
    for env, provider in (
        ("TWELVEDATA_API_KEY", "twelvedata"),
        ("FMP_API_KEY", "fmp"),
        ("ALPHAVANTAGE_API_KEY", "alphavantage"),
    ):
        key = os.environ.get(env)
        if key:
            return provider, key
    return None


def _api_history(ticker: str) -> pd.DataFrame:
    """Fetch full available daily history from whichever keyed API is configured."""
    active = _active_api()
    if active is None:
        return pd.DataFrame(columns=_OHLCV)
    provider, key = active
    from curl_cffi import requests as cffi

    if provider == "twelvedata":
        url = ("https://api.twelvedata.com/time_series"
               f"?symbol={ticker}&interval=1day&outputsize=5000&apikey={key}")
        j = cffi.get(url, timeout=25).json()
        rows = j.get("values") if isinstance(j, dict) else None
        if not rows:
            logger.warning("twelvedata returned no data for %s: %s", ticker, j.get("message") if isinstance(j, dict) else j)
            return pd.DataFrame(columns=_OHLCV)
        df = pd.DataFrame(rows).rename(columns={
            "datetime": "Date", "open": "Open", "high": "High",
            "low": "Low", "close": "Close", "volume": "Volume"})
        return _normalise(df)

    if provider == "fmp":
        url = (f"https://financialmodelingprep.com/api/v3/historical-price-full/{ticker}"
               f"?apikey={key}")
        j = cffi.get(url, timeout=25).json()
        rows = j.get("historical") if isinstance(j, dict) else None
        if not rows:
            return pd.DataFrame(columns=_OHLCV)
        df = pd.DataFrame(rows).rename(columns={
            "date": "Date", "open": "Open", "high": "High",
            "low": "Low", "close": "Close", "volume": "Volume"})
        return _normalise(df)

    if provider == "alphavantage":
        url = ("https://www.alphavantage.co/query?function=TIME_SERIES_DAILY"
               f"&symbol={ticker}&outputsize=full&apikey={key}")
        j = cffi.get(url, timeout=25).json()
        series = j.get("Time Series (Daily)") if isinstance(j, dict) else None
        if not series:
            logger.warning("alphavantage returned no data for %s: %s", ticker,
                           j.get("Note") or j.get("Information") if isinstance(j, dict) else j)
            return pd.DataFrame(columns=_OHLCV)
        df = pd.DataFrame.from_dict(series, orient="index").rename(columns={
            "1. open": "Open", "2. high": "High", "3. low": "Low",
            "4. close": "Close", "5. volume": "Volume"})
        df.index.name = "Date"
        return _normalise(df)

    return pd.DataFrame(columns=_OHLCV)


# --- Disk cache --------------------------------------------------------------
def _cache_path(ticker: str, period: str | None, start, end) -> Path:
    key = f"{ticker.upper()}_{period}_{start}_{end}".replace("/", "-").replace(":", "-").replace(" ", "_")
    return _CACHE_DIR / f"{key}.pkl"


def _read_cache(path: Path) -> pd.DataFrame | None:
    if _CACHE_TTL <= 0 or not path.exists():
        return None
    if time.time() - path.stat().st_mtime > _CACHE_TTL:
        return None
    try:
        return pd.read_pickle(path)
    except Exception:
        return None


def _write_cache(path: Path, df: pd.DataFrame) -> None:
    if _CACHE_TTL <= 0 or df.empty:
        return
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        df.to_pickle(path)
    except Exception as exc:  # caching is best-effort
        logger.debug("Cache write failed for %s: %s", path.name, exc)


# --- Public API --------------------------------------------------------------
def get_history(
    ticker: str,
    *,
    period: str | None = "5y",
    start=None,
    end=None,
) -> pd.DataFrame:
    """Return daily OHLCV history for *ticker* as a yfinance-compatible DataFrame.

    Tries yfinance first (keyless, with a browser session + backoff), then falls
    back to a configured free-tier API (Twelve Data / FMP / Alpha Vantage) only
    if yfinance fails and a key is set. Results are cached on disk for
    ``STOCK_CACHE_TTL`` seconds. Returns an empty OHLCV frame if all sources fail.

    Pass ``start``/``end`` (datetime or ``YYYY-MM-DD``) for an explicit window;
    otherwise ``period`` is used.
    """
    cache_path = _cache_path(ticker, period, start, end)
    cached = _read_cache(cache_path)
    if cached is not None:
        return cached

    result = pd.DataFrame(columns=_OHLCV)
    # 1) yfinance (primary, keyless)
    try:
        df = _yf_history(ticker, period=period, start=start, end=end)
        if not df.empty:
            result = df
            logger.debug("get_history(%s): served by yfinance (%d rows)", ticker, len(df))
    except Exception as exc:
        logger.warning("get_history(%s): yfinance failed: %s", ticker, exc)

    # 2) keyed API fallback (only if yfinance produced nothing and a key exists)
    if result.empty and _active_api() is not None:
        try:
            df = _slice_window(_api_history(ticker), period, start, end)
            if not df.empty:
                result = df
                logger.info("get_history(%s): served by %s fallback (%d rows)",
                            ticker, _active_api()[0], len(df))
        except Exception as exc:
            logger.warning("get_history(%s): API fallback failed: %s", ticker, exc)

    _write_cache(cache_path, result)
    return result


def clear_cache() -> int:
    """Delete all cached history files. Returns the number of files removed."""
    if not _CACHE_DIR.exists():
        return 0
    n = 0
    for f in _CACHE_DIR.glob("*.pkl"):
        try:
            f.unlink()
            n += 1
        except OSError:
            pass
    return n

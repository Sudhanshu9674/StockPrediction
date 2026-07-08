"""Central fundamentals (snapshot metrics) access layer.

Like :mod:`data_source` is for price history, this module is the single place
every fundamentals lookup should go through. It is **API-primary with an
optional, opt-in scrape fallback**, tried in this order:

1. **yfinance ``.info``** — keyless, rich; the primary source.
2. **FMP** (Financial Modeling Prep) — used only if ``FMP_API_KEY`` is set and
   yfinance returned nothing useful.
3. **stockanalysis.com** overview JSON — a *last-resort* fallback used only when
   both APIs fail **and** scraping is explicitly enabled via
   ``STOCK_ALLOW_SCRAPE=1``. It is **off by default**: stockanalysis.com's terms
   disallow automated access, so this stays opt-in.

:func:`get_fundamentals` returns a normalised dict (keys below) or ``None`` if
every enabled source fails. Numeric fields are floats in absolute units
(e.g. ``market_cap`` in dollars); ``dividend`` / ``analyst_rating`` stay as the
human-readable strings the sources provide.
"""
from __future__ import annotations

import os
import re

try:
    from logging_config import get_logger
except ImportError:  # pragma: no cover - allows import outside the stockdata/ root
    import logging

    def get_logger(name: str) -> logging.Logger:
        return logging.getLogger(name)

logger = get_logger(__name__)

# Normalised field set returned by every adapter (None where a source lacks it).
_FIELDS = (
    "market_cap", "revenue", "net_income", "shares_out", "eps",
    "pe_ratio", "forward_pe", "beta", "dividend", "analyst_rating",
    "price_target", "description",
)

_ABBREV_MULT = {"T": 1e12, "B": 1e9, "M": 1e6, "K": 1e3}


def _scrape_allowed() -> bool:
    """Whether the stockanalysis.com scrape fallback is opted in (default off)."""
    return os.environ.get("STOCK_ALLOW_SCRAPE", "").strip().lower() in ("1", "true", "yes", "on")


def _num(val) -> float | None:
    """Parse a numeric value that may carry $/,/% noise or a T/B/M/K suffix.

    Examples: ``"5.25T"`` -> 5.25e12, ``"253.49B"`` -> 2.5349e11,
    ``"$1.00 (0.46%)"`` -> 1.0, ``"304.59 (+40.43%)"`` -> 304.59, ``6.53`` -> 6.53.
    Returns ``None`` for blanks / non-numeric input.
    """
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip().replace("$", "").replace(",", "")
    m = re.match(r"^(-?\d+(?:\.\d+)?)\s*([TBMK])?", s)
    if not m:
        return None
    num = float(m.group(1))
    if m.group(2):
        num *= _ABBREV_MULT[m.group(2)]
    return num


def _blank() -> dict:
    return dict.fromkeys(_FIELDS)


def _is_useful(d: dict | None) -> bool:
    """A result is worth returning if it carries at least a market cap or P/E."""
    return bool(d) and (d.get("market_cap") is not None or d.get("pe_ratio") is not None)


# --- yfinance (primary, keyless API) ----------------------------------------
def _from_yfinance(ticker: str) -> dict | None:
    import yfinance as yf

    try:
        info = yf.Ticker(ticker).info or {}
    except Exception as exc:
        logger.warning("fundamentals(%s): yfinance .info failed: %s", ticker, exc)
        return None
    if not info:
        return None
    div_rate, div_yield = info.get("dividendRate"), info.get("dividendYield")
    dividend = None
    if div_rate:
        dividend = f"${div_rate:.2f}" + (f" ({div_yield * 100:.2f}%)" if div_yield else "")
    d = _blank()
    d.update(
        market_cap=_num(info.get("marketCap")),
        revenue=_num(info.get("totalRevenue")),
        net_income=_num(info.get("netIncomeToCommon")),
        shares_out=_num(info.get("sharesOutstanding")),
        eps=_num(info.get("trailingEps")),
        pe_ratio=_num(info.get("trailingPE")),
        forward_pe=_num(info.get("forwardPE")),
        beta=_num(info.get("beta")),
        dividend=dividend,
        analyst_rating=info.get("recommendationKey"),
        price_target=_num(info.get("targetMeanPrice")),
        description=info.get("longBusinessSummary"),
    )
    return d


# --- FMP (secondary, keyed API) ---------------------------------------------
def _from_fmp(ticker: str) -> dict | None:
    key = os.environ.get("FMP_API_KEY")
    if not key:
        return None
    from curl_cffi import requests as http

    base = "https://financialmodelingprep.com/api/v3"
    try:
        quote = http.get(f"{base}/quote/{ticker}", params={"apikey": key}, timeout=20).json()
        profile = http.get(f"{base}/profile/{ticker}", params={"apikey": key}, timeout=20).json()
    except Exception as exc:
        logger.warning("fundamentals(%s): FMP request failed: %s", ticker, exc)
        return None
    q = quote[0] if isinstance(quote, list) and quote else {}
    p = profile[0] if isinstance(profile, list) and profile else {}
    if not q and not p:
        return None
    last_div = p.get("lastDiv")
    d = _blank()
    d.update(
        market_cap=_num(q.get("marketCap") or p.get("mktCap")),
        shares_out=_num(q.get("sharesOutstanding")),
        eps=_num(q.get("eps")),
        pe_ratio=_num(q.get("pe")),
        beta=_num(p.get("beta")),
        dividend=f"${last_div:.2f}" if isinstance(last_div, (int, float)) and last_div else None,
        price_target=_num(q.get("priceAvgTarget")),
        description=p.get("description"),
    )
    return d


# --- stockanalysis.com (last-resort scrape, opt-in) -------------------------
def _from_stockanalysis(ticker: str) -> dict | None:
    if not _scrape_allowed():
        return None
    from curl_cffi import requests as http

    url = f"https://stockanalysis.com/api/symbol/s/{ticker}/overview"
    try:
        payload = http.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20).json()
    except Exception as exc:
        logger.warning("fundamentals(%s): stockanalysis scrape failed: %s", ticker, exc)
        return None
    if not isinstance(payload, dict) or payload.get("status") != 200:
        logger.warning("fundamentals(%s): stockanalysis returned %s", ticker, payload)
        return None
    data = payload.get("data") or {}
    d = _blank()
    d.update(
        market_cap=_num(data.get("marketCap")),
        revenue=_num(data.get("revenue")),
        net_income=_num(data.get("netIncome")),
        shares_out=_num(data.get("sharesOut")),
        eps=_num(data.get("eps")),
        pe_ratio=_num(data.get("peRatio")),
        forward_pe=_num(data.get("forwardPE")),
        beta=_num(data.get("beta")),
        dividend=data.get("dividend"),
        analyst_rating=data.get("analysts"),
        price_target=_num(data.get("target")),
        description=data.get("description"),
    )
    return d


# --- Public API --------------------------------------------------------------
# (label, adapter attribute name) — resolved via globals() at call time so the
# chain honours monkeypatched adapters in tests.
_SOURCES = (
    ("yfinance", "_from_yfinance"),
    ("fmp", "_from_fmp"),
    ("stockanalysis (scrape)", "_from_stockanalysis"),
)


def get_fundamentals(ticker: str) -> dict | None:
    """Return a normalised fundamentals dict for *ticker*, or ``None``.

    Tries yfinance, then FMP (if ``FMP_API_KEY`` set), then — only when
    ``STOCK_ALLOW_SCRAPE=1`` — a stockanalysis.com scrape. The first source that
    yields a useful result (has at least a market cap or P/E) wins; its name is
    recorded in the returned dict's ``source`` key.
    """
    for name, fn_name in _SOURCES:
        fetch = globals()[fn_name]
        try:
            result = fetch(ticker)
        except Exception as exc:  # an adapter should never take the whole call down
            logger.warning("fundamentals(%s): %s adapter errored: %s", ticker, name, exc)
            continue
        if _is_useful(result):
            result["ticker"] = ticker.upper()
            result["source"] = name
            logger.info("fundamentals(%s): served by %s", ticker, name)
            return result
    logger.warning("fundamentals(%s): no source returned usable data", ticker)
    return None

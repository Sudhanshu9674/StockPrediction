"""Helpers for the S&P 500 elite-stock screening workflow."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import yfinance as yf
from config import STOCK_SYMBOLS

SP500_STOCKANALYSIS_URL = "https://stockanalysis.com/list/sp-500-stocks/"
SP500_WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
SP400_WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies"
_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0.0.0 Safari/537.36"
    )
}

REVENUE_ROWS = ["Total Revenue"]
NET_INCOME_ROWS = [
    "Net Income From Continuing Operation Net Minority Interest",
    "Net Income Common Stockholders",
    "Net Income",
]
EPS_ROWS = ["Diluted EPS", "Basic EPS", "Normalized Diluted EPS", "Reported EPS"]
EBIT_ROWS = ["EBIT", "Operating Income"]
FCF_ROWS = ["Free Cash Flow"]
TOTAL_DEBT_ROWS = ["Total Debt", "Long Term Debt And Capital Lease Obligation", "Long Term Debt"]
EQUITY_ROWS = ["Stockholders Equity", "Common Stock Equity", "Total Equity Gross Minority Interest"]
CASH_ROWS = [
    "Cash And Cash Equivalents",
    "Cash Cash Equivalents And Short Term Investments",
    "Cash And Short Term Investments",
]
PRETAX_ROWS = ["Pretax Income"]
TAX_PROVISION_ROWS = ["Tax Provision"]
TAX_RATE_ROWS = ["Tax Rate For Calcs"]

MIN_GROWTH = 0.18
MIN_RULE_OF_40 = 0.40
MIN_ROIC = 0.15
MIN_QUARTERLY_REVENUE_R2 = 0.90
MIN_POSITIVE_SURPRISE_QUARTERS = 6
LOW_VOL_BETA_TARGET = 1.10
MAX_PEG_RATIO = 1.10

DEFAULT_SHORTLIST_PREDICTABILITY_WEIGHT = 0.55
DEFAULT_SHORTLIST_EFFICIENCY_WEIGHT = 0.45
DEFAULT_MOAT_SECTOR_WEIGHT = 0.25
DEFAULT_MOAT_FCF_WEIGHT = 0.35
DEFAULT_MOAT_ECOSYSTEM_WEIGHT = 0.25
DEFAULT_MOAT_PEG_WEIGHT = 0.15
DEFAULT_FINAL_SHORTLIST_WEIGHT = 0.65
DEFAULT_FINAL_MOAT_WEIGHT = 0.35

TOP_WEIGHTED_SECTORS = {"Information Technology", "Technology", "Communication Services"}
CYCLICAL_SECTORS = {"Industrials", "Financial Services", "Financial", "Financials"}


def normalize_symbol(symbol: str) -> str:
    return str(symbol).strip().upper().replace(".", "-")


def load_sp500_universe() -> tuple[list[str], str]:
    """Return S&P 500 symbols.

    Tries stockanalysis.com first, then Wikipedia, then the configured stock list.
    """
    import requests

    # --- Primary: stockanalysis.com ---
    try:
        resp = requests.get(SP500_STOCKANALYSIS_URL, headers=_BROWSER_HEADERS, timeout=15)
        resp.raise_for_status()
        from io import StringIO
        tables = pd.read_html(StringIO(resp.text))
        if not tables:
            raise ValueError("No tables returned from stockanalysis.com")
        symbols = [normalize_symbol(s) for s in tables[0]["Symbol"].dropna().tolist()]
        symbols = list(dict.fromkeys(symbols))
        if not symbols:
            raise ValueError("No S&P 500 symbols parsed from stockanalysis.com")
        return symbols, "stockanalysis.com S&P 500"
    except Exception:
        pass

    # --- Fallback: Wikipedia ---
    try:
        tables = pd.read_html(SP500_WIKI_URL)
        if not tables:
            raise ValueError("No tables returned from Wikipedia")
        symbols = [normalize_symbol(s) for s in tables[0]["Symbol"].dropna().tolist()]
        symbols = list(dict.fromkeys(symbols))
        if not symbols:
            raise ValueError("No S&P 500 symbols parsed from Wikipedia")
        return symbols, "Wikipedia S&P 500"
    except Exception:
        pass

    # --- Last resort: configured stock list ---
    return [normalize_symbol(s) for s in STOCK_SYMBOLS], "Configured stock list fallback"


def load_sp400_universe() -> tuple[list[str], str]:
    """Return S&P 400 MidCap symbols, falling back to configured symbols if needed."""
    try:
        tables = pd.read_html(SP400_WIKI_URL)
        if not tables:
            raise ValueError("No tables returned from Wikipedia")
        symbols = [normalize_symbol(s) for s in tables[0]["Symbol"].dropna().tolist()]
        symbols = list(dict.fromkeys(symbols))
        if not symbols:
            raise ValueError("No S&P 400 symbols parsed")
        return symbols, "Wikipedia S&P 400 MidCap"
    except Exception:
        return [normalize_symbol(s) for s in STOCK_SYMBOLS], "Configured stock list fallback"


def _safe_float(value) -> float:
    try:
        return float(value) if value is not None else np.nan
    except Exception:
        return np.nan


def _bounded_score(value: float, low: float, high: float, invert: bool = False) -> float:
    if not np.isfinite(value):
        return np.nan
    if high <= low:
        return 1.0
    score = float(np.clip((value - low) / (high - low), 0.0, 1.0))
    return 1.0 - score if invert else score


def _mean_ignore_nan(values: list[float]) -> float:
    clean = [float(v) for v in values if np.isfinite(v)]
    return float(np.mean(clean)) if clean else np.nan


def _weighted_score(weighted_values: list[tuple[float, float]]) -> float:
    clean = [(float(v), float(w)) for v, w in weighted_values if np.isfinite(v) and w > 0]
    if not clean:
        return np.nan
    weight_sum = sum(w for _, w in clean)
    return float(sum(v * w for v, w in clean) / weight_sum)


def _normalize_weight_map(raw_weights: dict[str, float], default_weights: dict[str, float]) -> dict[str, float]:
    cleaned = {}
    for key, default in default_weights.items():
        try:
            value = float(raw_weights.get(key, default))
        except Exception:
            value = default
        cleaned[key] = max(0.0, value)

    total = sum(cleaned.values())
    if total <= 0:
        cleaned = default_weights.copy()
        total = sum(cleaned.values())
    return {key: value / total for key, value in cleaned.items()}


def _screen_session():
    """The project's shared curl_cffi Chrome session — the Yahoo 429 fix — reused
    across the screen's hundreds of fundamentals scrapes so higher concurrency
    isn't throttled.

    One shared session (not one-per-thread) is deliberate: Yahoo hands out a
    single auth "crumb" per session, so sharing avoids the "Invalid Crumb" 401s
    that appear when many fresh sessions each race to bootstrap their own. This
    matches how ``data_source`` already shares the session across threads.
    Returns ``None`` if curl_cffi is unavailable (yfinance uses its default).
    """
    try:
        from data_source import _get_yf_session
        return _get_yf_session()
    except Exception:
        return None


def _safe_ticker_attr(ticker: yf.Ticker, attr_name: str, default):
    try:
        value = getattr(ticker, attr_name)
    except Exception:
        return default
    return default if value is None else value


def _statement_series(statement: pd.DataFrame | None, row_names: list[str], periods: int = 4) -> pd.Series:
    if statement is None or statement.empty:
        return pd.Series(dtype=float)

    row = None
    for name in row_names:
        if name in statement.index:
            row = statement.loc[name]
            break
    if row is None:
        return pd.Series(dtype=float)
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]

    series = pd.to_numeric(row, errors="coerce").dropna()
    if series.empty:
        return pd.Series(dtype=float)

    try:
        dt_index = pd.to_datetime(series.index)
        series = pd.Series(series.values, index=dt_index).sort_index()
    except Exception:
        series = pd.Series(series.values).iloc[::-1]

    return series.tail(periods)


def _statement_latest_value(statement: pd.DataFrame | None, row_names: list[str]) -> float:
    series = _statement_series(statement, row_names, periods=8)
    if series.empty:
        return np.nan
    vals = pd.to_numeric(series, errors="coerce").dropna()
    return float(vals.iloc[-1]) if not vals.empty else np.nan


def compute_cagr(series: pd.Series) -> float:
    vals = pd.to_numeric(series, errors="coerce").dropna().astype(float)
    if len(vals) < 2:
        return np.nan
    start = float(vals.iloc[0])
    end = float(vals.iloc[-1])
    if start <= 0 or end <= 0:
        return np.nan
    years = len(vals) - 1
    return float((end / start) ** (1 / years) - 1)


def compute_r_squared(series: pd.Series) -> float:
    vals = pd.to_numeric(series, errors="coerce").dropna().astype(float)
    if len(vals) < 2:
        return np.nan
    x = np.arange(len(vals), dtype=float)
    y = vals.values
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot == 0:
        return 1.0
    slope, intercept = np.polyfit(x, y, 1)
    fitted = slope * x + intercept
    ss_res = float(np.sum((y - fitted) ** 2))
    return float(np.clip(1.0 - (ss_res / ss_tot), 0.0, 1.0))


def _earnings_surprise_series(frame: pd.DataFrame | None, recent_quarters: int = 8) -> pd.Series:
    if frame is None or frame.empty:
        return pd.Series(dtype=float)

    df = frame.copy()
    surprise_col = next((c for c in ["Surprise(%)", "Surprise (%)", "Surprise %"] if c in df.columns), None)
    if surprise_col:
        surprise = (
            df[surprise_col]
            .astype(str)
            .str.replace("%", "", regex=False)
            .replace({"None": np.nan, "nan": np.nan, "": np.nan})
        )
        surprise = pd.to_numeric(surprise, errors="coerce")
    elif {"EPS Estimate", "Reported EPS"}.issubset(df.columns):
        est = pd.to_numeric(df["EPS Estimate"], errors="coerce")
        rep = pd.to_numeric(df["Reported EPS"], errors="coerce")
        denom = est.abs().replace(0, np.nan)
        surprise = (rep - est) / denom * 100.0
    else:
        return pd.Series(dtype=float)

    surprise = pd.to_numeric(surprise, errors="coerce").dropna()
    if surprise.empty:
        return pd.Series(dtype=float)
    return surprise.tail(recent_quarters)


def earnings_surprise_std_from_frame(frame: pd.DataFrame | None, recent_quarters: int = 8) -> float:
    surprise = _earnings_surprise_series(frame, recent_quarters=recent_quarters)
    if len(surprise) < 2:
        return np.nan
    return float(surprise.std(ddof=0))


def positive_earnings_surprise_count_from_frame(frame: pd.DataFrame | None, recent_quarters: int = 8) -> int:
    surprise = _earnings_surprise_series(frame, recent_quarters=recent_quarters)
    return int((surprise > 0).sum()) if not surprise.empty else 0


def _margin_expansion_score(revenue_series: pd.Series, ebit_series: pd.Series) -> float:
    margins = pd.concat([revenue_series.rename("rev"), ebit_series.rename("ebit")], axis=1).dropna()
    if len(margins) < 2:
        return np.nan
    current = margins.iloc[-1]
    previous = margins.iloc[-2]
    if current["rev"] == 0 or previous["rev"] == 0:
        return np.nan
    return float((current["ebit"] / current["rev"]) - (previous["ebit"] / previous["rev"]))


def compute_roic(financials: pd.DataFrame | None, balance_sheet: pd.DataFrame | None) -> float:
    ebit = _statement_latest_value(financials, EBIT_ROWS)
    if not np.isfinite(ebit):
        return np.nan

    tax_rate = _statement_latest_value(financials, TAX_RATE_ROWS)
    if not np.isfinite(tax_rate):
        tax_provision = _statement_latest_value(financials, TAX_PROVISION_ROWS)
        pretax_income = _statement_latest_value(financials, PRETAX_ROWS)
        if np.isfinite(tax_provision) and np.isfinite(pretax_income) and pretax_income != 0:
            tax_rate = tax_provision / pretax_income
    if not np.isfinite(tax_rate):
        tax_rate = 0.21
    tax_rate = float(np.clip(tax_rate, 0.0, 0.35))

    debt = _statement_latest_value(balance_sheet, TOTAL_DEBT_ROWS)
    equity = _statement_latest_value(balance_sheet, EQUITY_ROWS)
    cash = _statement_latest_value(balance_sheet, CASH_ROWS)
    debt = 0.0 if not np.isfinite(debt) else float(debt)
    cash = 0.0 if not np.isfinite(cash) else float(cash)
    if not np.isfinite(equity):
        return np.nan

    invested_capital = debt + float(equity) - cash
    if invested_capital <= 0:
        return np.nan

    nopat = ebit * (1.0 - tax_rate)
    return float(nopat / invested_capital)


def _sector_dominance_score(sector: str) -> float:
    if sector in TOP_WEIGHTED_SECTORS:
        return 1.0
    if sector in CYCLICAL_SECTORS:
        return 0.80
    return 0.45


def _ecosystem_moat_score(sector: str, industry: str) -> float:
    text = f"{sector} {industry}".lower()
    switching_cost_hits = any(keyword in text for keyword in [
        "software", "cloud", "enterprise", "cyber", "database", "infrastructure", "platform",
    ])
    network_effect_hits = any(keyword in text for keyword in [
        "payment", "payments", "social", "marketplace", "exchange", "advertising", "network",
    ])
    intangible_asset_hits = any(keyword in text for keyword in [
        "semiconductor", "ai", "brand", "pharma", "biotech", "medical", "media",
    ])
    signals = [switching_cost_hits, network_effect_hits, intangible_asset_hits]
    return float(sum(signals) / len(signals))


def _peg_score(peg_ratio: float) -> float:
    if not np.isfinite(peg_ratio):
        return np.nan
    if peg_ratio <= MAX_PEG_RATIO:
        return 1.0
    return float(np.clip(1.0 - ((peg_ratio - MAX_PEG_RATIO) / 1.4), 0.0, 1.0))


def compute_top_stock_row(ticker: str, session=None) -> dict:
    if session is None:
        session = _screen_session()  # per-thread Chrome session (429 fix)
    tk = yf.Ticker(ticker, session=session) if session is not None else yf.Ticker(ticker)
    info = _safe_ticker_attr(tk, "info", {}) or {}
    financials = _safe_ticker_attr(tk, "financials", pd.DataFrame())
    quarterly_financials = _safe_ticker_attr(tk, "quarterly_financials", pd.DataFrame())
    if quarterly_financials is None or quarterly_financials.empty:
        quarterly_financials = _safe_ticker_attr(tk, "quarterly_income_stmt", pd.DataFrame())
    cashflow = _safe_ticker_attr(tk, "cashflow", pd.DataFrame())
    balance_sheet = _safe_ticker_attr(tk, "balance_sheet", pd.DataFrame())
    earnings_dates = _safe_ticker_attr(tk, "earnings_dates", pd.DataFrame())

    revenue_series = _statement_series(financials, REVENUE_ROWS)
    net_income_series = _statement_series(financials, NET_INCOME_ROWS)
    eps_series = _statement_series(financials, EPS_ROWS)
    _statement_series(financials, EBIT_ROWS)
    fcf_series = _statement_series(cashflow, FCF_ROWS)
    quarterly_revenue_series = _statement_series(quarterly_financials, REVENUE_ROWS, periods=8)

    revenue_cagr = compute_cagr(revenue_series)
    net_income_cagr = compute_cagr(net_income_series)
    eps_cagr = compute_cagr(eps_series)
    if not np.isfinite(eps_cagr):
        eps_cagr = net_income_cagr

    revenue_r2 = compute_r_squared(quarterly_revenue_series)
    net_income_r2 = compute_r_squared(net_income_series)
    revenue_growth = _safe_float(info.get("revenueGrowth"))
    operating_margin = _safe_float(info.get("operatingMargins"))
    beta = _safe_float(info.get("beta"))
    peg_ratio = _safe_float(info.get("pegRatio"))
    market_cap = _safe_float(info.get("marketCap"))
    free_cashflow = _safe_float(info.get("freeCashflow"))

    rule_of_40 = (
        float(revenue_growth + operating_margin)
        if np.isfinite(revenue_growth) and np.isfinite(operating_margin)
        else np.nan
    )
    roic = compute_roic(financials, balance_sheet)
    earnings_std = earnings_surprise_std_from_frame(earnings_dates)
    positive_surprise_quarters = positive_earnings_surprise_count_from_frame(earnings_dates)
    fcf_yield = (
        float(free_cashflow / market_cap)
        if np.isfinite(free_cashflow) and np.isfinite(market_cap) and market_cap > 0
        else np.nan
    )
    fcf_cagr = compute_cagr(fcf_series)
    low_vol_growth = bool(
        np.isfinite(beta) and beta < LOW_VOL_BETA_TARGET and np.isfinite(revenue_cagr) and revenue_cagr >= MIN_GROWTH
    )

    efficiency_score = _mean_ignore_nan([
        _bounded_score(revenue_cagr, MIN_GROWTH, 0.35),
        _bounded_score(eps_cagr, MIN_GROWTH, 0.35),
        _bounded_score(rule_of_40, MIN_RULE_OF_40, 0.70),
        _bounded_score(roic, MIN_ROIC, 0.30),
    ])
    predictability_score = _mean_ignore_nan([
        revenue_r2,
        _bounded_score(float(positive_surprise_quarters), MIN_POSITIVE_SURPRISE_QUARTERS, 8.0),
        _bounded_score(earnings_std, 0.0, 10.0, invert=True),
        1.0 if low_vol_growth else _bounded_score(beta, 0.80, 1.40, invert=True),
    ])
    shortlist_score = _weighted_score([
        (predictability_score, DEFAULT_SHORTLIST_PREDICTABILITY_WEIGHT),
        (efficiency_score, DEFAULT_SHORTLIST_EFFICIENCY_WEIGHT),
    ])

    sector = info.get("sector") or "N/A"
    industry = info.get("industry") or "N/A"
    sector_dominance_score = _sector_dominance_score(sector)
    fcf_quality_score = _mean_ignore_nan([
        _bounded_score(fcf_yield, 0.01, 0.05),
        _bounded_score(fcf_cagr - net_income_cagr, -0.05, 0.10),
    ])
    ecosystem_score = _ecosystem_moat_score(sector, industry)
    peg_score = _peg_score(peg_ratio)
    moat_score = _weighted_score([
        (sector_dominance_score, DEFAULT_MOAT_SECTOR_WEIGHT),
        (fcf_quality_score, DEFAULT_MOAT_FCF_WEIGHT),
        (ecosystem_score, DEFAULT_MOAT_ECOSYSTEM_WEIGHT),
        (peg_score, DEFAULT_MOAT_PEG_WEIGHT),
    ])
    final_score = _weighted_score([
        (shortlist_score, DEFAULT_FINAL_SHORTLIST_WEIGHT),
        (moat_score, DEFAULT_FINAL_MOAT_WEIGHT),
    ])

    passed_quant_screen = bool(
        np.isfinite(revenue_cagr) and revenue_cagr >= MIN_GROWTH
        and np.isfinite(eps_cagr) and eps_cagr >= MIN_GROWTH
        and np.isfinite(rule_of_40) and rule_of_40 >= MIN_RULE_OF_40
        and np.isfinite(roic) and roic > MIN_ROIC
    )
    passed_predictability_test = bool(
        passed_quant_screen
        and np.isfinite(revenue_r2) and revenue_r2 >= MIN_QUARTERLY_REVENUE_R2
        and positive_surprise_quarters >= MIN_POSITIVE_SURPRISE_QUARTERS
    )

    moat_notes = []
    if sector in TOP_WEIGHTED_SECTORS:
        moat_notes.append("Operates in a top-weighted 2026 leadership sector")
    elif sector in CYCLICAL_SECTORS:
        moat_notes.append("Operates in a cyclical sector with rebound potential")
    if np.isfinite(fcf_cagr) and np.isfinite(net_income_cagr) and fcf_cagr > net_income_cagr:
        moat_notes.append("FCF growth is outpacing net income growth")
    if low_vol_growth:
        moat_notes.append("Low-beta growth profile stands out versus the index")
    if ecosystem_score >= 0.67:
        moat_notes.append("Industry profile suggests ecosystem-style switching costs or network effects")
    if np.isfinite(peg_ratio) and peg_ratio <= MAX_PEG_RATIO:
        moat_notes.append("PEG ratio remains disciplined for a growth leader")
    if not moat_notes:
        moat_notes.append("Structural moat signals are mixed")

    return {
        "Ticker": ticker,
        "Company": info.get("longName") or ticker,
        "Sector": sector,
        "Industry": industry,
        "Revenue CAGR": revenue_cagr,
        "EPS CAGR": eps_cagr,
        "Net Income CAGR": net_income_cagr,
        "Revenue Growth": revenue_growth,
        "Operating Margin": operating_margin,
        "Rule of 40": rule_of_40,
        "ROIC": roic,
        "Quarterly Revenue R²": revenue_r2,
        "Net Income R²": net_income_r2,
        "Positive Surprise Quarters": int(positive_surprise_quarters),
        "Earnings Surprise Std (%)": earnings_std,
        "Beta": beta,
        "Low-Vol Growth": low_vol_growth,
        "FCF Yield": fcf_yield,
        "FCF CAGR": fcf_cagr,
        "PEG Ratio": peg_ratio,
        "Sector Dominance Score": sector_dominance_score,
        "FCF Quality Score": fcf_quality_score,
        "Ecosystem Score": ecosystem_score,
        "Efficiency Score": efficiency_score,
        "Shortlist Score": shortlist_score,
        "Moat Score": moat_score,
        "Predictability Score": predictability_score,
        "PEG Score": peg_score,
        "Final Score": final_score,
        "Passed Quant Screen": passed_quant_screen,
        "Passed Predictability Test": passed_predictability_test,
        "Moat Notes": "; ".join(moat_notes),
    }


def screen_top_stocks(
    universe: list[str],
    top_n: int = 10,
    pre_moat_n: int = 20,
    workers: int = 12,
    shortlist_predictability_weight: float = DEFAULT_SHORTLIST_PREDICTABILITY_WEIGHT,
    shortlist_efficiency_weight: float = DEFAULT_SHORTLIST_EFFICIENCY_WEIGHT,
    moat_sector_weight: float = DEFAULT_MOAT_SECTOR_WEIGHT,
    moat_fcf_weight: float = DEFAULT_MOAT_FCF_WEIGHT,
    moat_ecosystem_weight: float = DEFAULT_MOAT_ECOSYSTEM_WEIGHT,
    moat_peg_weight: float = DEFAULT_MOAT_PEG_WEIGHT,
    final_shortlist_weight: float = DEFAULT_FINAL_SHORTLIST_WEIGHT,
    final_moat_weight: float = DEFAULT_FINAL_MOAT_WEIGHT,
) -> dict:
    symbols = list(dict.fromkeys(normalize_symbol(s) for s in universe if str(s).strip()))
    if not symbols:
        empty = pd.DataFrame()
        return {
            "all_rows": empty,
            "quant_pass": empty,
            "predictability_pass": empty,
            "moat_pool": empty,
            "top_10": empty,
            "universe_size": 0,
        }

    rows = []
    max_workers = max(1, min(workers, len(symbols)))

    # Warm the shared session's Yahoo auth "crumb" once up front, so the worker
    # pool doesn't fire N concurrent requests that each try to bootstrap it (the
    # "Invalid Crumb" 401 race).
    _session = _screen_session()
    if _session is not None:
        try:
            _ = yf.Ticker(symbols[0], session=_session).fast_info
        except Exception:
            pass

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Workers reuse the single warmed session via _screen_session().
        futures = {
            executor.submit(compute_top_stock_row, symbol): symbol
            for symbol in symbols
        }
        for future in as_completed(futures):
            symbol = futures[future]
            try:
                rows.append(future.result())
            except Exception:
                rows.append({"Ticker": symbol, "Company": symbol, "Passed Quant Screen": False})

    all_rows = pd.DataFrame(rows)
    if all_rows.empty:
        return {
            "all_rows": all_rows,
            "quant_pass": all_rows,
            "predictability_pass": all_rows,
            "moat_pool": all_rows,
            "top_10": all_rows,
            "universe_size": len(symbols),
        }

    for col, default in {
        "Passed Quant Screen": False,
        "Passed Predictability Test": False,
        "Efficiency Score": np.nan,
        "Predictability Score": np.nan,
        "Shortlist Score": np.nan,
        "Revenue CAGR": np.nan,
        "Quarterly Revenue R²": np.nan,
        "Final Score": np.nan,
        "Moat Score": np.nan,
        "PEG Ratio": np.nan,
        "PEG Score": np.nan,
    }.items():
        if col not in all_rows.columns:
            all_rows[col] = default

    shortlist_weights = _normalize_weight_map(
        {
            "predictability": shortlist_predictability_weight,
            "efficiency": shortlist_efficiency_weight,
        },
        {
            "predictability": DEFAULT_SHORTLIST_PREDICTABILITY_WEIGHT,
            "efficiency": DEFAULT_SHORTLIST_EFFICIENCY_WEIGHT,
        },
    )
    moat_weights = _normalize_weight_map(
        {
            "sector": moat_sector_weight,
            "fcf": moat_fcf_weight,
            "ecosystem": moat_ecosystem_weight,
            "peg": moat_peg_weight,
        },
        {
            "sector": DEFAULT_MOAT_SECTOR_WEIGHT,
            "fcf": DEFAULT_MOAT_FCF_WEIGHT,
            "ecosystem": DEFAULT_MOAT_ECOSYSTEM_WEIGHT,
            "peg": DEFAULT_MOAT_PEG_WEIGHT,
        },
    )
    final_weights = _normalize_weight_map(
        {
            "shortlist": final_shortlist_weight,
            "moat": final_moat_weight,
        },
        {
            "shortlist": DEFAULT_FINAL_SHORTLIST_WEIGHT,
            "moat": DEFAULT_FINAL_MOAT_WEIGHT,
        },
    )

    all_rows["Shortlist Score"] = all_rows.apply(
        lambda row: _weighted_score([
            (row.get("Predictability Score", np.nan), shortlist_weights["predictability"]),
            (row.get("Efficiency Score", np.nan), shortlist_weights["efficiency"]),
        ]),
        axis=1,
    )
    all_rows["Moat Score"] = all_rows.apply(
        lambda row: _weighted_score([
            (row.get("Sector Dominance Score", np.nan), moat_weights["sector"]),
            (row.get("FCF Quality Score", np.nan), moat_weights["fcf"]),
            (row.get("Ecosystem Score", np.nan), moat_weights["ecosystem"]),
            (row.get("PEG Score", np.nan), moat_weights["peg"]),
        ]),
        axis=1,
    )
    all_rows["Final Score"] = all_rows.apply(
        lambda row: _weighted_score([
            (row.get("Shortlist Score", np.nan), final_weights["shortlist"]),
            (row.get("Moat Score", np.nan), final_weights["moat"]),
        ]),
        axis=1,
    )

    all_rows = all_rows.sort_values(
        by=["Shortlist Score", "Efficiency Score", "Predictability Score", "Quarterly Revenue R²"],
        ascending=[False, False, False, False],
        na_position="last",
    ).reset_index(drop=True)
    quant_pass = all_rows[all_rows["Passed Quant Screen"]].copy()
    predictability_pass = quant_pass[quant_pass["Passed Predictability Test"]].copy()
    moat_pool = predictability_pass.head(pre_moat_n).copy()
    moat_pool = moat_pool.sort_values(
        by=["Final Score", "Moat Score", "PEG Score"],
        ascending=[False, False, False],
        na_position="last",
    )
    peg_disciplined = moat_pool[
        moat_pool["PEG Ratio"].isna() | (moat_pool["PEG Ratio"] <= MAX_PEG_RATIO)
    ].copy()
    finalists = peg_disciplined if len(peg_disciplined) >= top_n else moat_pool
    top_10 = finalists.head(top_n).reset_index(drop=True)

    return {
        "all_rows": all_rows,
        "quant_pass": quant_pass.reset_index(drop=True),
        "predictability_pass": predictability_pass.reset_index(drop=True),
        "moat_pool": moat_pool.reset_index(drop=True),
        "top_10": top_10,
        "universe_size": len(symbols),
        "scoring_weights": {
            "shortlist": shortlist_weights,
            "moat": moat_weights,
            "final": final_weights,
        },
    }

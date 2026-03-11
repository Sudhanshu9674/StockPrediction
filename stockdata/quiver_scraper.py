"""
QuiverQuant web scraper — congressional and insider trading activity.

Scrapes congressional trades from:
  https://www.quiverquant.com/congresstrading/stock/{TICKER}

Scrapes insider trades from:
  https://www.quiverquant.com/_get_ticker_insiders/{TICKER}/

Credentials are loaded from environment variables:
  QUIVER_USERNAME
  QUIVER_PASSWORD

Set them before running:
  export QUIVER_USERNAME=your_username
  export QUIVER_PASSWORD=your_password
"""
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_utils import get_project_env_path, get_project_env_signature, load_project_env
from logging_config import get_logger

logger = get_logger(__name__)

load_project_env()

_BASE = "https://www.quiverquant.com"
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _flatten_plotly_value(value) -> str:
    while isinstance(value, list):
        if not value:
            return ""
        value = value[0]
    if value is None:
        return ""
    return _clean(str(value))


def _extract_labeled_value(text: str, start_label: str, end_label: str | None = None) -> str:
    if not text:
        return ""
    if end_label:
        pattern = rf"{re.escape(start_label)}:\s*(.*?){re.escape(end_label)}:"
    else:
        pattern = rf"{re.escape(start_label)}:\s*(.*)$"
    match = re.search(pattern, text)
    return _clean(match.group(1)) if match else ""


def _coerce_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _coerce_int(value):
    number = _coerce_float(value)
    return int(number) if number is not None else None


def _get_quiver_credentials() -> tuple[str, str]:
    load_project_env()
    return os.environ.get("QUIVER_USERNAME", "").strip(), os.environ.get("QUIVER_PASSWORD", "").strip()


def get_quiver_credentials_error() -> str:
    username, password = _get_quiver_credentials()
    missing = []
    if not username:
        missing.append("QUIVER_USERNAME")
    if not password:
        missing.append("QUIVER_PASSWORD")
    if not missing:
        return ""

    env_path = get_project_env_path()
    missing_list = ", ".join(missing)
    return (
        f"QuiverQuant credentials missing: {missing_list}. "
        f"Set them as environment variables or add them to {env_path.name} in the project root."
    )


def get_quiver_cache_key() -> str:
    username, password = _get_quiver_credentials()
    return "|".join([
        get_project_env_signature(),
        f"user={int(bool(username))}",
        f"pass={int(bool(password))}",
    ])


class QuiverScraper:
    """
    Session-based scraper for QuiverQuant.

    Usage
    -----
    q = QuiverScraper()
    df = q.congress_trades("AAPL")
    summary = q.congress_summary(["AAPL", "NVDA", "TSLA"])
    """

    def __init__(self):
        self._session: requests.Session | None = None

    # ------------------------------------------------------------------
    # Auth
    # ------------------------------------------------------------------

    def _login(self) -> requests.Session:
        username, password = _get_quiver_credentials()
        credentials_error = get_quiver_credentials_error()
        if credentials_error:
            raise EnvironmentError(credentials_error)

        s = requests.Session()
        s.headers.update(_HEADERS)

        # Get CSRF token
        r = s.get(f"{_BASE}/login/", timeout=15)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        csrf_input = soup.find("input", {"name": "csrfmiddlewaretoken"})
        if not csrf_input:
            raise RuntimeError("Could not find CSRF token on login page.")
        csrf = csrf_input["value"]

        # POST credentials
        resp = s.post(
            f"{_BASE}/login/",
            data={
                "csrfmiddlewaretoken": csrf,
                "username": username,
                "password": password,
            },
            headers={"Referer": f"{_BASE}/login/"},
            timeout=15,
        )
        resp.raise_for_status()

        if "dashboard" not in resp.url and "logout" not in resp.text.lower():
            raise RuntimeError("QuiverQuant login failed. Check credentials.")

        logger.info("QuiverQuant login successful.")
        return s

    @property
    def session(self) -> requests.Session:
        if self._session is None:
            self._session = self._login()
        return self._session

    def reset(self):
        """Force re-login on next request."""
        self._session = None

    def _public_json_get(self, url: str) -> dict:
        response = requests.get(
            url,
            headers={
                **_HEADERS,
                "Accept": "application/json",
                "X-Requested-With": "XMLHttpRequest",
            },
            timeout=20,
        )
        response.raise_for_status()
        try:
            payload = response.json()
        except ValueError:
            payload = json.loads(response.text)
        return payload if isinstance(payload, dict) else {}

    def _parse_politician_metadata(self, politician_raw: str) -> tuple[str, str, str]:
        politician_raw = _clean(politician_raw)
        match = re.search(r"^(.*?)\s+(House|Senate)\s*/\s*([A-Z])$", politician_raw)
        if match:
            politician = match.group(1).strip()
            chamber = match.group(2)
            party = "Democrat" if match.group(3) == "D" else "Republican"
            return politician, party, chamber

        match2 = re.search(r"^(.*?),\s*(.*?)\s+(Senate|House)\s*/\s*([A-Z])$", politician_raw)
        if match2:
            politician = f"{match2.group(2)} {match2.group(1)}"
            chamber = match2.group(3)
            party = "Democrat" if match2.group(4) == "D" else "Republican"
            return politician, party, chamber

        return politician_raw, "", ""

    def _extract_plotly_traces(self, html: str) -> list[dict]:
        traces = []
        decoder = json.JSONDecoder()
        marker = "Plotly.newPlot("
        search_pos = 0

        while True:
            marker_idx = html.find(marker, search_pos)
            if marker_idx == -1:
                break

            data_start = html.find("[", marker_idx)
            if data_start == -1:
                break

            try:
                payload, consumed = decoder.raw_decode(html[data_start:])
            except json.JSONDecodeError:
                search_pos = marker_idx + len(marker)
                continue

            if isinstance(payload, list):
                traces.extend(trace for trace in payload if isinstance(trace, dict))
            search_pos = data_start + consumed

        return traces

    def _infer_plotly_transaction(self, trace: dict, description: str) -> str:
        for raw_value in (trace.get("meta"), trace.get("name")):
            value = _flatten_plotly_value(raw_value).lower()
            if "purchase" in value:
                return "Purchase"
            if "sale" in value:
                return "Sale"
            if "exchange" in value:
                return "Exchange"

        description_txn = _extract_labeled_value(description, "Transaction Type", "Transaction Size")
        return description_txn or ""

    def _parse_plotly_congress_rows(self, ticker: str, html: str) -> list[dict]:
        rows = []
        for trace in self._extract_plotly_traces(html):
            trace_name = _clean(str(trace.get("name", ""))).lower()
            if "stock purchase" not in trace_name and "stock sale" not in trace_name:
                continue

            xs = trace.get("x") if isinstance(trace.get("x"), list) else []
            politicians = trace.get("customdata") if isinstance(trace.get("customdata"), list) else []
            amounts = trace.get("hovertext") if isinstance(trace.get("hovertext"), list) else []
            descriptions = trace.get("text") if isinstance(trace.get("text"), list) else []
            row_count = max(len(xs), len(politicians), len(amounts), len(descriptions))

            for index in range(row_count):
                trade_date = _flatten_plotly_value(xs[index]) if index < len(xs) else ""
                description = _flatten_plotly_value(descriptions[index]) if index < len(descriptions) else ""
                politician_raw = _flatten_plotly_value(politicians[index]) if index < len(politicians) else ""
                amount_range = _flatten_plotly_value(amounts[index]) if index < len(amounts) else ""

                if not politician_raw:
                    politician_raw = _extract_labeled_value(description, "Politician", "Transaction Type")
                if not amount_range:
                    amount_range = _extract_labeled_value(description, "Transaction Size")

                transaction = self._infer_plotly_transaction(trace, description)
                if not trade_date or not transaction:
                    continue

                politician, party, chamber = self._parse_politician_metadata(politician_raw)
                pretty_description = description
                if politician or transaction or amount_range:
                    pretty_description = _clean(
                        f"Politician: {politician}; Transaction Type: {transaction}; "
                        f"Transaction Size: {amount_range}"
                    )

                rows.append({
                    "Ticker": ticker,
                    "Transaction": transaction,
                    "Amount Range": amount_range,
                    "Politician": politician,
                    "Party": party,
                    "Chamber": chamber,
                    "Filed Date": pd.NaT,
                    "Trade Date": trade_date,
                    "Description": pretty_description,
                })

        return rows

    def _parse_table_congress_rows(self, ticker: str, soup: BeautifulSoup) -> list[dict]:
        table = soup.find("table")
        if not table:
            return []

        rows = []
        for tr in table.find_all("tr")[1:]:
            tds = tr.find_all("td")
            if len(tds) < 5:
                continue
            raw = [_clean(td.get_text()) for td in tds]

            politician, party, chamber = self._parse_politician_metadata(raw[2])

            txn_raw = raw[1]
            txn_match = re.match(r"^(Purchase|Sale|Exchange)\s*(.*)$", txn_raw)
            if txn_match:
                txn_type = txn_match.group(1)
                amount_range = txn_match.group(2).strip()
            else:
                txn_type = txn_raw
                amount_range = ""

            rows.append({
                "Ticker": ticker,
                "Transaction": txn_type,
                "Amount Range": amount_range,
                "Politician": politician,
                "Party": party,
                "Chamber": chamber,
                "Filed Date": raw[3],
                "Trade Date": raw[4],
                "Description": raw[5] if len(raw) > 5 and raw[5] != "-" else "",
            })

        return rows

    def _finalize_congress_trades(self, rows: list[dict]) -> pd.DataFrame:
        df = pd.DataFrame(rows)
        if df.empty:
            return df

        df["Trade Date"] = pd.to_datetime(df["Trade Date"], errors="coerce")
        df["Filed Date"] = pd.to_datetime(df["Filed Date"], errors="coerce")
        df = df.sort_values("Trade Date", ascending=False)
        return df.reset_index(drop=True)

    def _parse_insider_rows(self, ticker: str, insider_rows: list) -> list[dict]:
        rows = []
        if not isinstance(insider_rows, list):
            return rows

        for raw_row in insider_rows:
            if not isinstance(raw_row, (list, tuple)) or len(raw_row) < 7:
                continue

            rows.append({
                "Ticker": ticker,
                "Insider": _clean(str(raw_row[0])) if raw_row[0] is not None else "",
                "Transaction": _clean(str(raw_row[1])) if raw_row[1] is not None else "",
                "Shares": _coerce_int(raw_row[2]) if len(raw_row) > 2 else None,
                "Price": _coerce_float(raw_row[3]) if len(raw_row) > 3 else None,
                "Shares Held": _coerce_int(raw_row[4]) if len(raw_row) > 4 else None,
                "Trade Date": raw_row[5] if len(raw_row) > 5 else None,
                "Reported": raw_row[6] if len(raw_row) > 6 else None,
                "Title": _clean(str(raw_row[7])) if len(raw_row) > 7 and raw_row[7] is not None else "",
                "Shares Change Pct": _coerce_float(raw_row[8]) if len(raw_row) > 8 else None,
            })

        return rows

    def _finalize_insider_trades(self, rows: list[dict]) -> pd.DataFrame:
        df = pd.DataFrame(rows)
        if df.empty:
            return df

        for numeric_col in ["Shares", "Price", "Shares Held", "Shares Change Pct"]:
            df[numeric_col] = pd.to_numeric(df[numeric_col], errors="coerce")

        df["Trade Value"] = df["Shares"].fillna(0).mul(df["Price"].fillna(0))

        df["Trade Date"] = pd.to_datetime(df["Trade Date"], errors="coerce")
        df["Reported"] = pd.to_datetime(df["Reported"], errors="coerce")
        df = df.sort_values(["Trade Date", "Reported"], ascending=False, na_position="last")
        return df.reset_index(drop=True)

    # ------------------------------------------------------------------
    # Congressional trades
    # ------------------------------------------------------------------

    def congress_trades(self, ticker: str) -> pd.DataFrame:
        """
        Scrape congressional trading records for one ticker.

        Returns DataFrame with columns:
          Ticker, Transaction, Amount Range, Politician, Party, Chamber,
          Filed Date, Trade Date, Description
        """
        url = f"{_BASE}/congresstrading/stock/{ticker}"
        try:
            r = self.session.get(url, timeout=20)
            r.raise_for_status()
        except Exception as e:
            logger.error(f"QuiverQuant fetch error for {ticker}: {e}")
            return pd.DataFrame()

        rows = self._parse_plotly_congress_rows(ticker, r.text)
        if rows:
            return self._finalize_congress_trades(rows)

        soup = BeautifulSoup(r.text, "html.parser")
        rows = self._parse_table_congress_rows(ticker, soup)
        if rows:
            return self._finalize_congress_trades(rows)

        logger.warning(f"No congress trading data found for {ticker}.")
        return pd.DataFrame()

    # ------------------------------------------------------------------
    # Multi-ticker summary
    # ------------------------------------------------------------------

    def congress_summary(self, tickers: list, days_back: int = 90) -> pd.DataFrame:
        """
        For each ticker, return the most recent congressional trades
        within the last `days_back` calendar days.
        """
        since = pd.Timestamp.now() - pd.Timedelta(days=days_back)
        frames = []
        for ticker in tickers:
            df = self.congress_trades(ticker)
            if df.empty:
                continue
            recent = df[df["Trade Date"] >= since]
            if not recent.empty:
                frames.append(recent)
            logger.info(f"{ticker}: {len(recent)} congress trades in last {days_back}d")

        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True).sort_values("Trade Date", ascending=False)

    # ------------------------------------------------------------------
    # Heat: buy vs sell pressure per ticker
    # ------------------------------------------------------------------

    def buy_sell_pressure(self, tickers: list, days_back: int = 90) -> pd.DataFrame:
        """
        Returns one row per ticker with:
          Ticker, Buys, Sells, Net Signal, Latest Politician, Latest Date
        """
        since = pd.Timestamp.now() - pd.Timedelta(days=days_back)
        rows = []
        for ticker in tickers:
            df = self.congress_trades(ticker)
            if df.empty:
                rows.append({"Ticker": ticker, "Buys": 0, "Sells": 0,
                              "Net Signal": "No Data", "Latest Politician": "", "Latest Date": None})
                continue
            recent = df[df["Trade Date"] >= since]
            buys = (recent["Transaction"] == "Purchase").sum()
            sells = (recent["Transaction"] == "Sale").sum()
            net = buys - sells
            signal = "BUY PRESSURE" if net > 0 else "SELL PRESSURE" if net < 0 else "NEUTRAL"
            latest = recent.iloc[0] if not recent.empty else {}
            rows.append({
                "Ticker": ticker,
                "Buys": int(buys),
                "Sells": int(sells),
                "Net (B-S)": int(net),
                "Signal": signal,
                "Latest Politician": latest.get("Politician", "") if isinstance(latest, pd.Series) else "",
                "Latest Trade Date": latest.get("Trade Date", None) if isinstance(latest, pd.Series) else None,
            })
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Insider trades
    # ------------------------------------------------------------------

    def insider_trades(self, ticker: str) -> pd.DataFrame:
        """
        Fetch insider trading records for one ticker.

        Returns DataFrame with columns:
          Ticker, Insider, Transaction, Shares, Price, Shares Held,
          Trade Date, Reported, Title, Shares Change Pct
        """
        url = f"{_BASE}/_get_ticker_insiders/{ticker}/"
        try:
            payload = self._public_json_get(url)
        except Exception as e:
            logger.error(f"QuiverQuant insider fetch error for {ticker}: {e}")
            return pd.DataFrame()

        rows = self._parse_insider_rows(ticker, payload.get("insider_trades", []))
        if rows:
            return self._finalize_insider_trades(rows)

        logger.warning(f"No insider trading data found for {ticker}.")
        return pd.DataFrame()

    def insider_buy_sell_pressure(self, tickers: list, days_back: int = 90) -> pd.DataFrame:
        """
        Returns one row per ticker with:
          Ticker, Buys, Sells, buy/sell share totals, buy/sell value totals,
          Net (B-S), Signal, Latest Insider, Latest Trade Date
        """
        since = pd.Timestamp.now() - pd.Timedelta(days=days_back)
        rows = []
        for ticker in tickers:
            df = self.insider_trades(ticker)
            if df.empty:
                rows.append({
                    "Ticker": ticker,
                    "Buys": 0,
                    "Sells": 0,
                    "Buy Shares": 0,
                    "Sell Shares": 0,
                    "Net Shares": 0,
                    "Buy Value": 0.0,
                    "Sell Value": 0.0,
                    "Net Value": 0.0,
                    "Net (B-S)": 0,
                    "Signal": "No Data",
                    "Latest Insider": "",
                    "Latest Trade Date": None,
                })
                continue

            recent = df[df["Trade Date"] >= since]
            buy_rows = recent[recent["Transaction"] == "Purchase"]
            sell_rows = recent[recent["Transaction"] == "Sale"]

            buys = len(buy_rows)
            sells = len(sell_rows)
            buy_shares = buy_rows["Shares"].fillna(0).sum()
            sell_shares = sell_rows["Shares"].fillna(0).sum()
            buy_value = buy_rows["Trade Value"].fillna(0).sum()
            sell_value = sell_rows["Trade Value"].fillna(0).sum()
            net = buys - sells
            signal = "BUY PRESSURE" if net > 0 else "SELL PRESSURE" if net < 0 else "NEUTRAL"
            latest = recent.iloc[0] if not recent.empty else {}
            rows.append({
                "Ticker": ticker,
                "Buys": int(buys),
                "Sells": int(sells),
                "Buy Shares": int(buy_shares),
                "Sell Shares": int(sell_shares),
                "Net Shares": int(buy_shares - sell_shares),
                "Buy Value": float(buy_value),
                "Sell Value": float(sell_value),
                "Net Value": float(buy_value - sell_value),
                "Net (B-S)": int(net),
                "Signal": signal,
                "Latest Insider": latest.get("Insider", "") if isinstance(latest, pd.Series) else "",
                "Latest Trade Date": latest.get("Trade Date", None) if isinstance(latest, pd.Series) else None,
            })

        return pd.DataFrame(rows)

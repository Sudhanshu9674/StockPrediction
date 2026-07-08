import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dashboard_utils import (
    build_resource_about_markdown,
    extract_base_url,
    format_loaded_message,
    format_loading_message,
    merge_resource_urls,
    normalize_congress_pressure,
    validate_selected_symbols,
)


def test_format_loading_message_pluralizes_stocks():
    assert format_loading_message("ARIMA forecasts", 3) == "Loading ARIMA forecasts for 3 selected stocks..."


def test_format_loading_message_handles_single_stock():
    assert format_loading_message("price targets", 1) == "Loading price targets for 1 selected stock..."


def test_format_loaded_message_pluralizes_stocks():
    assert format_loaded_message("ARIMA forecasts", 3) == "Loaded ARIMA forecasts for 3 selected stocks."


def test_format_loaded_message_handles_single_stock():
    assert format_loaded_message("price targets", 1) == "Loaded price targets for 1 selected stock."


def test_validate_selected_symbols_keeps_all_valid_selected_stocks():
    selected = [f"STK{i}" for i in range(12)]

    result = validate_selected_symbols(selected)

    assert result == selected
    assert len(result) == 12


def test_validate_selected_symbols_filters_invalid_entries_only():
    selected = ["AAPL", "MSFT", "BAD!", "TOO-LONG-SYMBOL"]

    result = validate_selected_symbols(selected)

    assert result == ["AAPL", "MSFT"]


def test_extract_base_url_normalizes_to_scheme_and_host_only():
    assert extract_base_url("https://finance.yahoo.com/quote/AAPL?p=AAPL") == "https://finance.yahoo.com"


def test_extract_base_url_defaults_scheme_for_plain_hostnames():
    assert extract_base_url("www.quiverquant.com/congresstrading/stock/AAPL") == "https://www.quiverquant.com"


def test_merge_resource_urls_deduplicates_and_preserves_order():
    merged = merge_resource_urls(
        ["https://finance.yahoo.com"],
        [
            "https://finance.yahoo.com/news/article-1",
            "https://www.quiverquant.com/congresstrading/stock/AAPL",
            "https://finance.yahoo.com/quote/MSFT",
            "https://example.com/path",
        ],
    )

    assert merged == [
        "https://finance.yahoo.com",
        "https://www.quiverquant.com",
        "https://example.com",
    ]


def test_build_resource_about_markdown_handles_empty_state():
    markdown = build_resource_about_markdown([])

    assert "Resources Used" in markdown
    assert "No external resources recorded yet" in markdown


def test_build_resource_about_markdown_renders_unique_links():
    markdown = build_resource_about_markdown([
        "https://finance.yahoo.com/quote/AAPL",
        "https://www.quiverquant.com/congresstrading/stock/AAPL",
    ])

    assert "[https://finance.yahoo.com](https://finance.yahoo.com)" in markdown
    assert "[https://www.quiverquant.com](https://www.quiverquant.com)" in markdown


def test_normalize_congress_pressure_renames_legacy_signal_column():
    df = pd.DataFrame([
        {"Ticker": "AAPL", "Buys": 3, "Sells": 1, "Net Signal": "BUY PRESSURE"}
    ])

    result = normalize_congress_pressure(df)

    assert "Signal" in result.columns
    assert result.loc[0, "Signal"] == "BUY PRESSURE"


def test_normalize_congress_pressure_derives_signal_from_buys_and_sells():
    df = pd.DataFrame([
        {"Ticker": "AAPL", "Buys": 4, "Sells": 1},
        {"Ticker": "MSFT", "Buys": 1, "Sells": 3},
        {"Ticker": "NVDA", "Buys": 2, "Sells": 2},
    ])

    result = normalize_congress_pressure(df)

    assert result["Signal"].tolist() == ["BUY PRESSURE", "SELL PRESSURE", "NEUTRAL"]

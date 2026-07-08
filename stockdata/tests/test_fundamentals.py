"""Tests for the fundamentals access layer (fundamentals.py).

All network access is mocked, so these run offline and deterministically.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fundamentals as fnd  # noqa: E402


# --- _num parser -------------------------------------------------------------
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("5.25T", 5.25e12),
        ("253.49B", 253.49e9),
        ("24.22B", 24.22e9),
        ("6.53", 6.53),
        ("$1.00 (0.46%)", 1.00),
        ("304.59 (+40.43%)", 304.59),
        ("-12.5M", -12.5e6),
        (32.81, 32.81),
        (None, None),
        ("", None),
        ("N/A", None),
    ],
)
def test_num_parser(raw, expected):
    assert fnd._num(raw) == expected


# --- scrape gating -----------------------------------------------------------
def test_scrape_disabled_by_default(monkeypatch):
    monkeypatch.delenv("STOCK_ALLOW_SCRAPE", raising=False)
    assert fnd._scrape_allowed() is False
    # Adapter must short-circuit without any network call.
    assert fnd._from_stockanalysis("NVDA") is None


@pytest.mark.parametrize("val", ["1", "true", "YES", "on"])
def test_scrape_enabled_via_env(monkeypatch, val):
    monkeypatch.setenv("STOCK_ALLOW_SCRAPE", val)
    assert fnd._scrape_allowed() is True


# --- fallback ordering -------------------------------------------------------
def _good(tag):
    d = fnd._blank()
    d.update(market_cap=1e9, pe_ratio=10.0, description=tag)
    return d


def test_yfinance_wins_when_useful(monkeypatch):
    monkeypatch.setattr(fnd, "_from_yfinance", lambda t: _good("yf"))
    monkeypatch.setattr(fnd, "_from_fmp", lambda t: _good("fmp"))
    monkeypatch.setattr(fnd, "_from_stockanalysis", lambda t: _good("sa"))
    out = fnd.get_fundamentals("NVDA")
    assert out["source"] == "yfinance"
    assert out["ticker"] == "NVDA"
    assert out["description"] == "yf"


def test_falls_through_to_next_source(monkeypatch):
    monkeypatch.setattr(fnd, "_from_yfinance", lambda t: None)
    monkeypatch.setattr(fnd, "_from_fmp", lambda t: _good("fmp"))
    monkeypatch.setattr(fnd, "_from_stockanalysis", lambda t: _good("sa"))
    out = fnd.get_fundamentals("NVDA")
    assert out["source"] == "fmp"


def test_scrape_used_only_as_last_resort(monkeypatch):
    monkeypatch.setattr(fnd, "_from_yfinance", lambda t: None)
    monkeypatch.setattr(fnd, "_from_fmp", lambda t: None)
    monkeypatch.setattr(fnd, "_from_stockanalysis", lambda t: _good("sa"))
    out = fnd.get_fundamentals("NVDA")
    assert out["source"] == "stockanalysis (scrape)"


def test_adapter_exception_does_not_break_chain(monkeypatch):
    def boom(_t):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(fnd, "_from_yfinance", boom)
    monkeypatch.setattr(fnd, "_from_fmp", lambda t: _good("fmp"))
    monkeypatch.setattr(fnd, "_from_stockanalysis", lambda t: None)
    out = fnd.get_fundamentals("NVDA")
    assert out["source"] == "fmp"


def test_all_sources_fail_returns_none(monkeypatch):
    monkeypatch.setattr(fnd, "_from_yfinance", lambda t: None)
    monkeypatch.setattr(fnd, "_from_fmp", lambda t: None)
    monkeypatch.setattr(fnd, "_from_stockanalysis", lambda t: None)
    assert fnd.get_fundamentals("NVDA") is None


def test_not_useful_result_is_skipped(monkeypatch):
    """A dict lacking both market_cap and pe_ratio is treated as not useful."""
    weak = fnd._blank()
    weak.update(eps=5.0)  # no market_cap, no pe_ratio
    monkeypatch.setattr(fnd, "_from_yfinance", lambda t: weak)
    monkeypatch.setattr(fnd, "_from_fmp", lambda t: _good("fmp"))
    monkeypatch.setattr(fnd, "_from_stockanalysis", lambda t: None)
    out = fnd.get_fundamentals("NVDA")
    assert out["source"] == "fmp"

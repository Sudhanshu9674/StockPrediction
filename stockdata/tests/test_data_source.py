"""Tests for the central data-access layer (data_source.py).

All network access is mocked, so these run offline and deterministically.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import data_source as ds  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate_cache(tmp_path, monkeypatch):
    """Point the disk cache at a temp dir and reset the yfinance session global."""
    monkeypatch.setattr(ds, "_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(ds, "_yf_session", None)
    # Don't actually sleep during backoff/pacing in tests.
    monkeypatch.setattr(ds.time, "sleep", lambda *_a, **_k: None)
    yield


def _frame(n=5, tz=None):
    idx = pd.date_range("2024-01-01", periods=n, freq="D", tz=tz)
    return pd.DataFrame(
        {"Open": 1.0, "High": 2.0, "Low": 0.5, "Close": 1.5, "Volume": 100},
        index=idx,
    )


# --- normalisation -----------------------------------------------------------
def test_normalise_strips_timezone_and_names_index():
    out = ds._normalise(_frame(tz="US/Eastern"))
    assert out.index.tz is None
    assert out.index.name == "Date"
    assert list(out.columns) == ["Open", "High", "Low", "Close", "Volume"]


def test_normalise_adds_missing_volume():
    df = _frame().drop(columns=["Volume"])
    out = ds._normalise(df)
    assert "Volume" in out.columns


def test_normalise_empty_returns_canonical_columns():
    out = ds._normalise(pd.DataFrame())
    assert out.empty
    assert list(out.columns) == ds._OHLCV


# --- period window slicing ---------------------------------------------------
def test_period_start_known_and_max():
    assert ds._period_start("max") is None
    assert ds._period_start("1y") is not None


# --- get_history: yfinance primary ------------------------------------------
def test_get_history_uses_yfinance_first(monkeypatch):
    monkeypatch.setattr(ds, "_yf_history", lambda *a, **k: _frame(10))
    monkeypatch.setattr(ds, "_api_history", lambda *a, **k: pytest.fail("API should not be called"))
    out = ds.get_history("AAPL", period="2y")
    assert len(out) == 10


def test_get_history_falls_back_to_api_when_yf_empty(monkeypatch):
    monkeypatch.setattr(ds, "_yf_history", lambda *a, **k: pd.DataFrame(columns=ds._OHLCV))
    monkeypatch.setattr(ds, "_active_api", lambda: ("twelvedata", "KEY"))
    monkeypatch.setattr(ds, "_api_history", lambda *a, **k: _frame(7))
    out = ds.get_history("AAPL", period="max")
    assert len(out) == 7


def test_get_history_falls_back_when_yf_raises(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("429 Too Many Requests")
    monkeypatch.setattr(ds, "_yf_history", boom)
    monkeypatch.setattr(ds, "_active_api", lambda: ("fmp", "KEY"))
    monkeypatch.setattr(ds, "_api_history", lambda *a, **k: _frame(3))
    out = ds.get_history("AAPL")
    assert len(out) == 3


def test_get_history_keyless_returns_empty_when_yf_fails(monkeypatch):
    monkeypatch.setattr(ds, "_yf_history", lambda *a, **k: pd.DataFrame(columns=ds._OHLCV))
    monkeypatch.setattr(ds, "_active_api", lambda: None)  # no key configured
    out = ds.get_history("AAPL")
    assert out.empty


# --- caching -----------------------------------------------------------------
def test_get_history_caches_and_reuses(monkeypatch):
    calls = {"n": 0}

    def counting_yf(*a, **k):
        calls["n"] += 1
        return _frame(5)

    monkeypatch.setattr(ds, "_yf_history", counting_yf)
    ds.get_history("MSFT", period="1y")
    ds.get_history("MSFT", period="1y")  # second call should hit the cache
    assert calls["n"] == 1


def test_clear_cache(monkeypatch):
    monkeypatch.setattr(ds, "_yf_history", lambda *a, **k: _frame(5))
    ds.get_history("MSFT", period="1y")
    removed = ds.clear_cache()
    assert removed >= 1


# --- keyed-API selection -----------------------------------------------------
def test_active_api_prefers_twelvedata(monkeypatch):
    monkeypatch.setenv("TWELVEDATA_API_KEY", "a")
    monkeypatch.setenv("FMP_API_KEY", "b")
    assert ds._active_api() == ("twelvedata", "a")


def test_active_api_none_when_no_keys(monkeypatch):
    for env in ("TWELVEDATA_API_KEY", "FMP_API_KEY", "ALPHAVANTAGE_API_KEY"):
        monkeypatch.delenv(env, raising=False)
    assert ds._active_api() is None

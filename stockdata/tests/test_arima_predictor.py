"""
Tests for StockPredictorARIMA (offline / no network).
"""
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from prediction.StockPredictorARIMA import StockPredictorARIMA


def _make_fake_history(n=500):
    """Return a fake yfinance history DataFrame with 'Close' column."""
    dates = pd.bdate_range(end=pd.Timestamp.today(), periods=n)
    prices = np.cumsum(np.random.randn(n)) + 100
    return pd.DataFrame({'Close': prices}, index=dates)


class TestStockPredictorARIMA:
    def setup_method(self):
        self.predictor = StockPredictorARIMA(["AAPL", "MSFT"], forecast_days=5)

    def test_forecast_returns_series_with_correct_length(self):
        fake_hist = _make_fake_history()
        with patch("prediction.StockPredictorARIMA.yf.Ticker") as mock_ticker:
            mock_ticker.return_value.history.return_value = fake_hist
            result = self.predictor.forecast_prices("AAPL")

        assert result is not None
        assert len(result) == 5

    def test_forecast_returns_none_on_empty_data(self):
        with patch("prediction.StockPredictorARIMA.yf.Ticker") as mock_ticker:
            mock_ticker.return_value.history.return_value = pd.DataFrame()
            result = self.predictor.forecast_prices("FAKE")
        assert result is None

    def test_forecast_index_is_business_dates(self):
        fake_hist = _make_fake_history()
        with patch("prediction.StockPredictorARIMA.yf.Ticker") as mock_ticker:
            mock_ticker.return_value.history.return_value = fake_hist
            result = self.predictor.forecast_prices("AAPL")

        assert result is not None
        # All dates should be weekdays (business days)
        for date in result.index:
            assert date.weekday() < 5, f"{date} is a weekend"

    def test_forecast_values_are_numeric(self):
        fake_hist = _make_fake_history()
        with patch("prediction.StockPredictorARIMA.yf.Ticker") as mock_ticker:
            mock_ticker.return_value.history.return_value = fake_hist
            result = self.predictor.forecast_prices("AAPL")

        assert result is not None
        assert result.dtype in (float, np.float64)

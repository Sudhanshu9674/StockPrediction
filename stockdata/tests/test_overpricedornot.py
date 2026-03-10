"""
Tests for StockOverpriceVerifier.
Run from the stockdata/ directory:
    pytest tests/test_overpricedornot.py -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stock_ratio.overpricedornot import StockOverpriceVerifier


class TestStockOverpriceVerifier:
    def test_overpriced_returns_correct_message(self):
        # PE = 200/5 = 40 > 25 (benchmark) -> overpriced
        result = StockOverpriceVerifier.is_overpriced(200, 5, 25)
        assert "overpriced" in result.lower()
        assert "fairly valued" not in result.lower()

    def test_not_overpriced_returns_correct_message(self):
        # PE = 100/10 = 10 < 25 -> fairly valued
        result = StockOverpriceVerifier.is_overpriced(100, 10, 25)
        assert "fairly valued" in result.lower()

    def test_zero_eps_returns_unavailable(self):
        result = StockOverpriceVerifier.is_overpriced(100, 0, 25)
        assert "zero" in result.lower()

    def test_pe_equal_to_benchmark_is_not_overpriced(self):
        # PE = 100/4 = 25 == benchmark -> not overpriced (boundary)
        result = StockOverpriceVerifier.is_overpriced(100, 4, 25)
        assert "fairly valued" in result.lower()

    def test_negative_eps_returns_loss_making_message(self):
        result = StockOverpriceVerifier.is_overpriced(100, -5, 25)
        assert "loss" in result.lower() or "negative" in result.lower()

    def test_very_high_pe_is_overpriced(self):
        result = StockOverpriceVerifier.is_overpriced(10000, 1, 30)
        assert "overpriced" in result.lower()

    def test_returns_string_always(self):
        for eps in [1, 5, 10, -1, 0.001]:
            result = StockOverpriceVerifier.is_overpriced(100, eps, 20)
            assert isinstance(result, str)

    def test_string_eps_returns_unavailable(self):
        result = StockOverpriceVerifier.is_overpriced(100, "Error", 25)
        assert "unavailable" in result.lower()

    def test_none_eps_returns_unavailable(self):
        result = StockOverpriceVerifier.is_overpriced(100, None, 25)
        assert "unavailable" in result.lower()

    def test_none_benchmark_returns_unavailable(self):
        result = StockOverpriceVerifier.is_overpriced(100, 5.0, None)
        assert "unavailable" in result.lower()

    def test_string_benchmark_returns_unavailable(self):
        result = StockOverpriceVerifier.is_overpriced(100, 5.0, "P/E not found")
        assert "unavailable" in result.lower()

    def test_pe_values_shown_in_result(self):
        # Result should include the computed P/E numbers for transparency
        result = StockOverpriceVerifier.is_overpriced(200, 5, 25)
        assert "40" in result   # PE = 200/5 = 40
        assert "25" in result   # benchmark

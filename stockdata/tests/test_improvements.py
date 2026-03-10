"""
Additional tests covering the improved modules.
Tests are offline (no network calls) using mocks.
"""
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ---------------------------------------------------------------------------
# Backtester metrics
# ---------------------------------------------------------------------------

class TestBacktesterMetrics:
    def test_mae_basic(self):
        from prediction.Backtester import _mae
        actual = np.array([100.0, 110.0, 120.0])
        forecast = np.array([102.0, 108.0, 122.0])
        assert round(_mae(actual, forecast), 4) == round((2 + 2 + 2) / 3, 4)

    def test_rmse_basic(self):
        from prediction.Backtester import _rmse
        actual = np.array([100.0, 100.0])
        forecast = np.array([103.0, 97.0])
        assert round(_rmse(actual, forecast), 4) == 3.0

    def test_mape_excludes_zero_actuals(self):
        from prediction.Backtester import _mape
        actual = np.array([0.0, 100.0])
        forecast = np.array([0.0, 110.0])
        # Zero actual is excluded; only second pair: |100-110|/100 = 10%
        assert _mape(actual, forecast) == pytest.approx(10.0, abs=0.01)

    def test_directional_accuracy_all_correct(self):
        from prediction.Backtester import _directional_accuracy
        actual = np.array([100.0, 102.0, 104.0, 103.0])
        forecast = np.array([100.0, 101.0, 103.0, 102.0])
        # Both go up, up, down => 100%
        assert _directional_accuracy(actual, forecast) == 100.0

    def test_directional_accuracy_all_wrong(self):
        from prediction.Backtester import _directional_accuracy
        actual = np.array([100.0, 102.0, 104.0])
        forecast = np.array([100.0, 99.0, 98.0])
        assert _directional_accuracy(actual, forecast) == 0.0

    def test_compute_metrics_returns_empty_on_insufficient_overlap(self):
        from prediction.Backtester import compute_metrics
        actual = pd.Series([100.0], index=pd.to_datetime(["2024-01-01"]))
        forecast = pd.Series([101.0], index=pd.to_datetime(["2024-01-01"]))
        # Only 1 common point — need >= 2 for directional accuracy
        result = compute_metrics(actual, forecast)
        assert result == {}

    def test_compute_metrics_returns_dict_with_expected_keys(self):
        from prediction.Backtester import compute_metrics
        idx = pd.bdate_range("2024-01-01", periods=10)
        actual = pd.Series(np.linspace(100, 110, 10), index=idx)
        forecast = pd.Series(np.linspace(101, 111, 10), index=idx)
        result = compute_metrics(actual, forecast)
        assert "MAE ($)" in result
        assert "RMSE ($)" in result
        assert "MAPE (%)" in result
        assert "Directional Accuracy (%)" in result
        assert result["Days Compared"] == 10

    def test_select_best_result_prefers_lower_mape(self):
        from prediction.Backtester import select_best_result
        arima = {"ticker": "AAPL", "model": "ARIMA", "metrics": {"MAPE (%)": 3.0, "RMSE ($)": 5.0, "Directional Accuracy (%)": 55.0}}
        prophet = {"ticker": "AAPL", "model": "Prophet", "metrics": {"MAPE (%)": 6.0, "RMSE ($)": 4.0, "Directional Accuracy (%)": 60.0}}
        best = select_best_result([prophet, arima])
        assert best["model"] == "ARIMA"
        assert "selection_basis" in best

    def test_select_best_result_uses_rmse_as_tiebreaker(self):
        from prediction.Backtester import select_best_result
        arima = {"ticker": "AAPL", "model": "ARIMA", "metrics": {"MAPE (%)": 4.0, "RMSE ($)": 5.5, "Directional Accuracy (%)": 58.0}}
        prophet = {"ticker": "AAPL", "model": "Prophet", "metrics": {"MAPE (%)": 4.0, "RMSE ($)": 4.5, "Directional Accuracy (%)": 40.0}}
        best = select_best_result([arima, prophet])
        assert best["model"] == "Prophet"

    def test_best_model_table_returns_one_row_per_ticker(self):
        from prediction.Backtester import StockBacktester
        bt = StockBacktester(["AAPL", "MSFT"])
        results = [
            {"ticker": "AAPL", "model": "ARIMA", "metrics": {"MAPE (%)": 3.0, "RMSE ($)": 5.0, "Directional Accuracy (%)": 55.0}},
            {"ticker": "AAPL", "model": "Prophet", "metrics": {"MAPE (%)": 6.0, "RMSE ($)": 6.0, "Directional Accuracy (%)": 60.0}},
            {"ticker": "MSFT", "model": "ARIMA", "metrics": {"MAPE (%)": 7.0, "RMSE ($)": 8.0, "Directional Accuracy (%)": 50.0}},
            {"ticker": "MSFT", "model": "Prophet", "metrics": {"MAPE (%)": 5.0, "RMSE ($)": 7.5, "Directional Accuracy (%)": 52.0}},
        ]
        df = bt.best_model_table(results)
        assert len(df) == 2
        assert set(df["Ticker"]) == {"AAPL", "MSFT"}
        assert dict(zip(df["Ticker"], df["Selected Model"])) == {"AAPL": "ARIMA", "MSFT": "Prophet"}

    def test_backtest_best_uses_stronger_model(self):
        from prediction.Backtester import StockBacktester
        bt = StockBacktester(["AAPL"])
        arima = {"ticker": "AAPL", "model": "ARIMA", "metrics": {"MAPE (%)": 2.5, "RMSE ($)": 3.0, "Directional Accuracy (%)": 60.0}}
        prophet = {"ticker": "AAPL", "model": "Prophet", "metrics": {"MAPE (%)": 5.5, "RMSE ($)": 6.0, "Directional Accuracy (%)": 62.0}}
        with patch.object(bt, "backtest_arima", return_value=arima), patch.object(bt, "backtest_prophet", return_value=prophet):
            best = bt.backtest_best("AAPL")
        assert best["model"] == "ARIMA"


class TestAutoForecast:
    def test_load_close_removes_timezone(self):
        from prediction.AutoForecast import _load_close
        idx = pd.date_range("2024-01-01", periods=5, freq="B", tz="US/Eastern")
        hist = pd.DataFrame({"Close": [100, 101, 102, 103, 104]}, index=idx)
        with patch("prediction.AutoForecast.yf.Ticker") as mock_ticker:
            mock_ticker.return_value.history.return_value = hist
            close = _load_close("AAPL", "2y")
        assert close is not None
        assert close.index.tz is None
        assert float(close.iloc[-1]) == 104.0

    def test_forecast_auto_best_uses_arima_branch(self):
        """When both models succeed, ensemble blends both (calls both functions)."""
        from prediction.AutoForecast import forecast_auto_best
        close = pd.Series(np.linspace(100, 160, 65), index=pd.bdate_range("2024-01-01", periods=65))
        forecast = pd.Series([105.0, 106.0], index=pd.bdate_range("2024-01-08", periods=2))
        lower = forecast - 1.0
        upper = forecast + 1.0
        with patch("prediction.AutoForecast._load_close", return_value=close), \
             patch("prediction.AutoForecast._forecast_arima_from_close", return_value=(forecast, lower, upper)) as mock_arima, \
             patch("prediction.AutoForecast._forecast_prophet_from_close", return_value=(forecast, lower, upper)) as mock_prophet:
            result = forecast_auto_best("AAPL", days=2)
        assert "Ensemble" in result["model"]
        mock_arima.assert_called_once()
        mock_prophet.assert_called_once()

    def test_forecast_auto_best_uses_prophet_branch(self):
        """When ARIMA fails, falls back to Prophet only."""
        from prediction.AutoForecast import forecast_auto_best
        close = pd.Series(np.linspace(100, 170, 70), index=pd.bdate_range("2024-01-01", periods=70))
        forecast = pd.Series([171.0, 172.0], index=pd.bdate_range("2024-04-08", periods=2))
        lower = forecast - 2.0
        upper = forecast + 2.0
        with patch("prediction.AutoForecast._load_close", return_value=close), \
             patch("prediction.AutoForecast._forecast_prophet_from_close", return_value=(forecast, lower, upper)) as mock_prophet, \
             patch("prediction.AutoForecast._forecast_arima_from_close", side_effect=Exception("fail")):
            result = forecast_auto_best("MSFT", days=2)
        assert result["model"] == "Prophet"
        assert result["forecast_upper"].equals(upper)
        mock_prophet.assert_called_once()


# ---------------------------------------------------------------------------
# BestBuyAnalyzer signals (no network)
# ---------------------------------------------------------------------------

def _make_close(n=260, start_price=100.0) -> pd.Series:
    dates = pd.bdate_range(end=pd.Timestamp.today(), periods=n)
    rng = np.random.default_rng(42)
    prices = start_price + np.cumsum(rng.normal(0, 0.5, n))
    prices = np.clip(prices, 50, 300)
    return pd.Series(prices, index=dates, name="Close")


class TestBestBuyAnalyzerSignals:
    def _make_analyzer(self, close: pd.Series):
        from prediction.BestBuyAnalyzer import BestBuyAnalyzer
        ana = BestBuyAnalyzer.__new__(BestBuyAnalyzer)
        ana.ticker = "TEST"
        ana.years = 5
        ana._close = close
        return ana

    def test_signal_sentiment_maps_positive_to_high_score(self):
        ana = self._make_analyzer(_make_close())
        score, note = ana._signal_sentiment(0.5)
        assert score > 0.5
        assert "bullish" in note.lower()

    def test_signal_sentiment_maps_negative_to_low_score(self):
        ana = self._make_analyzer(_make_close())
        score, note = ana._signal_sentiment(-0.5)
        assert score < 0.5
        assert "bearish" in note.lower()

    def test_signal_congress_all_buys(self):
        ana = self._make_analyzer(_make_close())
        score, note = ana._signal_congress(buys=5, sells=0)
        assert score == 1.0
        assert "net buyers" in note.lower()

    def test_signal_congress_all_sells(self):
        ana = self._make_analyzer(_make_close())
        score, note = ana._signal_congress(buys=0, sells=5)
        assert score == 0.0
        assert "net sellers" in note.lower()

    def test_signal_congress_no_data(self):
        ana = self._make_analyzer(_make_close())
        score, note = ana._signal_congress(buys=0, sells=0)
        assert score == 0.5

    def test_signal_prophet_upside_strong(self):
        ana = self._make_analyzer(_make_close(start_price=100.0))
        score, note = ana._signal_prophet_upside(p30=110.0)  # 10% upside
        assert score == 1.0
        assert "strong upside" in note.lower()

    def test_signal_prophet_downside(self):
        ana = self._make_analyzer(_make_close(start_price=100.0))
        score, note = ana._signal_prophet_upside(p30=90.0)  # 10% downside
        assert score == 0.1

    def test_signal_prophet_none_returns_neutral(self):
        ana = self._make_analyzer(_make_close())
        score, _ = ana._signal_prophet_upside(p30=None)
        assert score == 0.5

    def test_today_signal_composite_in_range(self):
        close = _make_close(n=300, start_price=100.0)
        ana = self._make_analyzer(close)
        result = ana.today_signal(p30=105.0, sentiment_score=0.1, congress_buys=2, congress_sells=1)
        assert 0.0 <= result["composite_score"] <= 1.0
        assert result["recommendation"] in {"STRONG BUY", "BUY", "HOLD / WATCH", "WAIT", "AVOID TODAY"}
        assert result["current_price"] > 0


# ---------------------------------------------------------------------------
# NewsSentimentAnalyzer
# ---------------------------------------------------------------------------

class TestNewsSentimentAnalyzer:
    def test_score_headline_positive(self):
        from prediction.NewsSentiment import NewsSentimentAnalyzer
        ana = NewsSentimentAnalyzer(["AAPL"])
        score = ana.score_headline("Stock surges to all-time high on record earnings")
        assert score > 0.0

    def test_score_headline_negative(self):
        from prediction.NewsSentiment import NewsSentimentAnalyzer
        ana = NewsSentimentAnalyzer(["AAPL"])
        score = ana.score_headline("Company crashes, massive losses, bankruptcy fears")
        assert score < 0.0

    def test_get_sentiment_df_empty_news(self):
        from prediction.NewsSentiment import NewsSentimentAnalyzer
        ana = NewsSentimentAnalyzer(["FAKE"])
        with patch.object(ana, "fetch_news", return_value=[]):
            df = ana.get_sentiment_df("FAKE")
        assert df.empty

    def test_get_sentiment_df_processes_items(self):
        from prediction.NewsSentiment import NewsSentimentAnalyzer
        ana = NewsSentimentAnalyzer(["AAPL"])
        fake_news = [
            {"content": {"title": "Great earnings", "pubDate": "2024-03-01T12:00:00Z"}},
            {"content": {"title": "Stock drops sharply", "pubDate": "2024-03-02T12:00:00Z"}},
        ]
        with patch.object(ana, "fetch_news", return_value=fake_news):
            df = ana.get_sentiment_df("AAPL")
        assert len(df) == 2
        assert "sentiment" in df.columns
        assert "title" in df.columns

    def test_get_all_latest_returns_one_row_per_ticker(self):
        from prediction.NewsSentiment import NewsSentimentAnalyzer
        ana = NewsSentimentAnalyzer(["AAPL", "MSFT"])
        fake_news = [{"content": {"title": "Good news today", "pubDate": "2024-03-01T10:00:00Z"}}]
        with patch.object(ana, "fetch_news", return_value=fake_news):
            df = ana.get_all_latest()
        assert len(df) == 2
        assert set(df["Ticker"]) == {"AAPL", "MSFT"}


# ---------------------------------------------------------------------------
# QuiverScraper credential enforcement
# ---------------------------------------------------------------------------

class TestQuiverScraperCredentials:
    def test_raises_when_credentials_missing(self):
        from quiver_scraper import QuiverScraper
        scraper = QuiverScraper()
        env = {k: v for k, v in os.environ.items()
               if k not in ("QUIVER_USERNAME", "QUIVER_PASSWORD")}
        with patch("quiver_scraper.load_project_env", return_value=False), patch.dict(os.environ, env, clear=True):
            with pytest.raises(EnvironmentError, match="QUIVER_USERNAME"):
                scraper._login()

    def test_raises_when_only_username_set(self):
        from quiver_scraper import QuiverScraper
        scraper = QuiverScraper()
        env = {k: v for k, v in os.environ.items() if k != "QUIVER_PASSWORD"}
        env["QUIVER_USERNAME"] = "testuser"
        with patch("quiver_scraper.load_project_env", return_value=False), patch.dict(os.environ, env, clear=True):
            with pytest.raises(EnvironmentError):
                scraper._login()

    def test_credentials_error_mentions_dotenv(self):
        from quiver_scraper import get_quiver_credentials_error

        with patch("quiver_scraper.load_project_env", return_value=False), patch.dict(os.environ, {}, clear=True):
            error = get_quiver_credentials_error()

        assert "QUIVER_USERNAME" in error
        assert "QUIVER_PASSWORD" in error
        assert ".env" in error


class TestProjectEnvLoading:
    def test_load_project_env_reads_values_without_overriding_existing(self, tmp_path):
        from env_utils import get_project_env_signature, load_project_env

        dotenv_path = tmp_path / ".env"
        dotenv_path.write_text(
            "# sample\n"
            "QUIVER_USERNAME=file_user\n"
            "QUIVER_PASSWORD='file_pass'\n"
            "SMTP_PASSWORD=mail_secret\n",
            encoding="utf-8",
        )

        with patch.dict(os.environ, {"QUIVER_USERNAME": "env_user"}, clear=True):
            loaded = load_project_env(dotenv_path)

            assert loaded is True
            assert os.environ["QUIVER_USERNAME"] == "env_user"
            assert os.environ["QUIVER_PASSWORD"] == "file_pass"
            assert os.environ["SMTP_PASSWORD"] == "mail_secret"
            assert get_project_env_signature(dotenv_path).startswith("dotenv:")


class TestQuiverScraperCongressParsing:
    def _make_scraper_with_payload(self):
        from quiver_scraper import QuiverScraper

        now = pd.Timestamp.now().normalize()
        old_sale = (now - pd.Timedelta(days=60)).isoformat()
        recent_sale = (now - pd.Timedelta(days=5)).isoformat()
        recent_purchase = (now - pd.Timedelta(days=3)).isoformat()

        html = f"""
        <html><body><script>
        window.PLOTLYENV=window.PLOTLYENV || {{}};
        Plotly.newPlot("chart", [
          {{"name":"Closing Price","x":["2025-01-01"],"y":[100.0],"type":"scatter"}},
          {{"customdata":["Nancy Pelosi","Josh Gottheimer"],"hovertext":["$15,001 - $50,000","$1,001 - $15,000"],"meta":["Sale"],"mode":"markers","name":"Stock Sales","text":[["Politician: Nancy PelosiTransaction Type: SaleTransaction Size: $15,001 - $50,000"],["Politician: Josh GottheimerTransaction Type: SaleTransaction Size: $1,001 - $15,000"]],"x":["{old_sale}","{recent_sale}"],"y":[150.0,175.0],"type":"scatter"}},
          {{"customdata":["Thomas Suozzi"],"hovertext":["$50,001 - $100,000"],"meta":["Purchase"],"mode":"markers","name":"Stock Purchases","text":[["Politician: Thomas SuozziTransaction Type: PurchaseTransaction Size: $50,001 - $100,000"]],"x":["{recent_purchase}"],"y":[176.0],"type":"scatter"}}
        ], {{}}, {{"responsive": true}});
        </script></body></html>
        """

        scraper = QuiverScraper()
        scraper._session = MagicMock()
        response = MagicMock()
        response.text = html
        response.raise_for_status.return_value = None
        scraper._session.get.return_value = response
        return scraper

    def test_congress_trades_parses_plotly_payload(self):
        scraper = self._make_scraper_with_payload()

        df = scraper.congress_trades("AAPL")

        assert list(df["Ticker"]) == ["AAPL", "AAPL", "AAPL"]
        assert list(df["Transaction"]) == ["Purchase", "Sale", "Sale"]
        assert list(df["Politician"]) == ["Thomas Suozzi", "Josh Gottheimer", "Nancy Pelosi"]
        assert list(df["Amount Range"]) == [
            "$50,001 - $100,000",
            "$1,001 - $15,000",
            "$15,001 - $50,000",
        ]
        assert df["Filed Date"].isna().all()
        assert pd.api.types.is_datetime64_any_dtype(df["Trade Date"])

    def test_buy_sell_pressure_uses_recent_plotly_trades(self):
        scraper = self._make_scraper_with_payload()

        pressure = scraper.buy_sell_pressure(["AAPL"], days_back=30)

        row = pressure.iloc[0]
        assert row["Ticker"] == "AAPL"
        assert row["Buys"] == 1
        assert row["Sells"] == 1
        assert row["Signal"] == "NEUTRAL"
        assert row["Latest Politician"] == "Thomas Suozzi"
        assert pd.notna(row["Latest Trade Date"])


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------

class TestConfigValidation:
    def test_valid_config_loads(self):
        from config import CONFIG
        assert "stocks" in CONFIG
        assert "email" in CONFIG
        assert "paths" in CONFIG

    def test_stock_symbols_nonempty(self):
        from config import STOCK_SYMBOLS
        assert len(STOCK_SYMBOLS) > 10  # at least 10 stocks configured

    def test_email_port_is_integer(self):
        from config import EMAIL_CFG
        assert isinstance(EMAIL_CFG["smtp_port"], int)

    def test_pdf_output_path_type(self):
        from config import PDF_OUTPUT
        assert isinstance(PDF_OUTPUT, Path)


# ---------------------------------------------------------------------------
# main.py helpers
# ---------------------------------------------------------------------------

class TestMainHelpers:
    def _make_runner(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from main import StockAnalysisRunner
        return StockAnalysisRunner(["AAPL"])

    def test_launch_dashboard_uses_streamlit_module(self):
        import main

        with patch("main.subprocess.run", return_value=MagicMock(returncode=0)) as mock_run:
            code = main.launch_dashboard(port=8502)

        assert code == 0
        cmd = mock_run.call_args.args[0]
        assert cmd[:4] == [sys.executable, "-m", "streamlit", "run"]
        assert cmd[4].endswith("dashboard.py")
        assert cmd[-2:] == ["--server.port", "8502"]

    def test_main_defaults_to_dashboard(self):
        import main

        with patch("main.launch_dashboard", return_value=12) as mock_launch:
            code = main.main([])

        assert code == 12
        mock_launch.assert_called_once_with(port=None)

    def test_main_batch_keeps_report_runner_available(self):
        import main

        with patch("main.setup_logging") as mock_logging, patch("main.StockAnalysisRunner") as mock_runner:
            code = main.main(["--batch"])

        assert code == 0
        mock_logging.assert_called_once()
        mock_runner.assert_called_once_with(main.STOCK_SYMBOLS)
        mock_runner.return_value.run.assert_called_once()

    def test_root_app_launcher_delegates_to_main(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
        import app

        fake_main = MagicMock()
        fake_main.main.return_value = 7
        with patch.dict(sys.modules, {"main": fake_main}):
            code = app.run(["--port", "8502"])

        assert code == 7
        fake_main.main.assert_called_once_with(["--port", "8502"])

    def test_is_stock_linear_flat(self):
        runner = self._make_runner()
        dates = pd.bdate_range("2023-01-01", periods=100)
        data = pd.DataFrame({"Close": [100.0] * 100}, index=dates)
        assert runner.is_stock_linear(data) is True

    def test_is_stock_linear_big_move(self):
        runner = self._make_runner()
        dates = pd.bdate_range("2023-01-01", periods=100)
        prices = [100.0] * 50 + [200.0] * 50  # 100% jump
        data = pd.DataFrame({"Close": prices}, index=dates)
        assert runner.is_stock_linear(data) is False

    def test_is_stock_linear_returns_builtin_bool(self):
        runner = self._make_runner()
        dates = pd.bdate_range("2023-01-01", periods=5)
        data = pd.DataFrame({"Close": [100.0, 100.5, 99.5, 100.2, 100.1]}, index=dates)
        assert isinstance(runner.is_stock_linear(data), bool)

    def test_get_stock_name_cached(self):
        runner = self._make_runner()
        with patch("main.StockName.get_stock_name", return_value="Apple Inc.") as mock_fn:
            name1 = runner.get_stock_name_cached("AAPL")
            name2 = runner.get_stock_name_cached("AAPL")
        assert name1 == "Apple Inc."
        # Should only call once due to cache
        mock_fn.assert_called_once()


# ---------------------------------------------------------------------------
# stock_name.py helpers
# ---------------------------------------------------------------------------

class TestStockName:
    def test_get_stock_name_uses_request_timeout_and_yfinance_fallback(self):
        from stock_ratio.stock_name import StockName

        with patch("stock_ratio.stock_name.requests.get", side_effect=Exception("network down")) as mock_get:
            with patch("stock_ratio.stock_name.yf.Ticker") as mock_ticker:
                mock_ticker.return_value.info = {"longName": "Apple Inc."}
                assert StockName.get_stock_name("AAPL") == "Apple Inc"

        assert mock_get.call_count == 4
        assert all(call.kwargs["timeout"] == 10 for call in mock_get.call_args_list)


# ---------------------------------------------------------------------------
# FinancialSummaryAnalyzer — missing files graceful degradation
# ---------------------------------------------------------------------------

class TestFinancialSummaryAnalyzer:
    def test_missing_files_does_not_crash(self, tmp_path):
        from stock_ratio.FinancialSummary import FinancialSummaryAnalyzer
        analyzer = FinancialSummaryAnalyzer(
            financial_data_path=tmp_path / "nonexistent.xlsx",
            key_statistics_path=tmp_path / "nonexistent2.xlsx",
        )
        assert analyzer.combined_analysis is None

    def test_generate_summary_without_data_returns_string(self, tmp_path):
        from stock_ratio.FinancialSummary import FinancialSummaryAnalyzer
        analyzer = FinancialSummaryAnalyzer(
            financial_data_path=tmp_path / "nonexistent.xlsx",
            key_statistics_path=tmp_path / "nonexistent2.xlsx",
        )
        summary = analyzer.generate_summary()
        assert isinstance(summary, str)
        assert len(summary) > 0

    def test_save_without_data_returns_empty_string(self, tmp_path):
        from stock_ratio.FinancialSummary import FinancialSummaryAnalyzer
        analyzer = FinancialSummaryAnalyzer(
            financial_data_path=tmp_path / "nonexistent.xlsx",
            key_statistics_path=tmp_path / "nonexistent2.xlsx",
        )
        result = analyzer.save(output_dir=tmp_path)
        assert result == ""


# ---------------------------------------------------------------------------
# Logging — RotatingFileHandler is used
# ---------------------------------------------------------------------------

class TestLoggingConfig:
    def test_setup_logging_uses_rotating_handler(self, tmp_path):
        import logging
        from logging.handlers import RotatingFileHandler
        from unittest.mock import patch

        with patch("logging_config.LOG_FILE", tmp_path / "test.log"):
            from logging_config import setup_logging
            setup_logging()

        root = logging.getLogger()
        handler_types = [type(h) for h in root.handlers]
        assert RotatingFileHandler in handler_types


# ---------------------------------------------------------------------------
# prophet_utils.py model selection
# ---------------------------------------------------------------------------

class TestProphetModelSelection:
    def _series(self, n=140):
        idx = pd.bdate_range("2024-01-01", periods=n)
        return pd.Series(np.linspace(100.0, 120.0, n), index=idx)

    def test_select_prophet_config_uses_baseline_when_history_short(self):
        from prediction.prophet_utils import select_prophet_config

        selected = select_prophet_config(self._series(n=60), minimum_history=120)
        assert selected["name"] == "baseline"

    def test_select_prophet_config_switches_when_validation_is_better(self):
        from prediction.prophet_utils import select_prophet_config

        series = self._series()
        configs = (
            {"name": "baseline", "params": {"tag": "baseline"}},
            {"name": "winner", "params": {"tag": "winner"}},
        )

        def fake_fit(train, periods, freq, config):
            idx = pd.bdate_range(train.index[-1] + pd.Timedelta(days=1), periods=periods)
            trend = np.linspace(0.15, 0.15 * periods, periods)
            offset = 5.0 if config["tag"] == "baseline" else 0.0
            yhat = float(train.iloc[-1]) + trend + offset
            future = pd.DataFrame({
                "ds": idx,
                "yhat": yhat,
                "yhat_lower": yhat - 1,
                "yhat_upper": yhat + 1,
            })
            history = pd.DataFrame({"ds": train.index, "y": train.values})
            return history, pd.DataFrame(), future

        with patch("prediction.prophet_utils._fit_prophet", side_effect=fake_fit):
            selected = select_prophet_config(
                series,
                validation_days=20,
                candidate_configs=configs,
            )

        assert selected["name"] == "winner"

    def test_select_prophet_config_respects_improvement_threshold(self):
        from prediction.prophet_utils import select_prophet_config

        series = self._series()
        configs = (
            {"name": "baseline", "params": {"tag": "baseline"}},
            {"name": "slightly_better", "params": {"tag": "slightly_better"}},
        )

        def fake_fit(train, periods, freq, config):
            idx = pd.bdate_range(train.index[-1] + pd.Timedelta(days=1), periods=periods)
            values = float(train.iloc[-1]) + np.linspace(0.15, 0.15 * periods, periods)
            if config["tag"] == "baseline":
                yhat = values + 0.40
            else:
                yhat = values + 0.10
            future = pd.DataFrame({
                "ds": idx,
                "yhat": yhat,
                "yhat_lower": yhat - 1,
                "yhat_upper": yhat + 1,
            })
            history = pd.DataFrame({"ds": train.index, "y": train.values})
            return history, pd.DataFrame(), future

        with patch("prediction.prophet_utils._fit_prophet", side_effect=fake_fit):
            selected = select_prophet_config(
                series,
                validation_days=20,
                min_improvement=0.5,
                candidate_configs=configs,
            )

        assert selected["name"] == "baseline"

    def test_run_prophet_forecast_falls_back_to_baseline_if_selected_fit_fails(self):
        from prediction.prophet_utils import run_prophet_forecast

        series = self._series()
        configs = (
            {"name": "baseline", "params": {"tag": "baseline"}},
            {"name": "winner", "params": {"tag": "winner"}},
        )

        def fake_fit(train, periods, freq, config):
            idx = pd.bdate_range(train.index[-1] + pd.Timedelta(days=1), periods=periods)
            if config["tag"] == "winner" and periods == 30:
                raise RuntimeError("selected config failed")
            offset = 2.0 if config["tag"] == "baseline" else 0.0
            future = pd.DataFrame({
                "ds": idx,
                "yhat": np.linspace(100.0 + offset, 110.0 + offset, periods),
                "yhat_lower": np.linspace(99.0 + offset, 109.0 + offset, periods),
                "yhat_upper": np.linspace(101.0 + offset, 111.0 + offset, periods),
            })
            history = pd.DataFrame({"ds": train.index, "y": train.values})
            forecast_all = pd.concat([
                history.assign(yhat=train.values, yhat_lower=train.values, yhat_upper=train.values),
                future,
            ], ignore_index=True)
            return history, forecast_all, future

        with patch("prediction.prophet_utils._fit_prophet", side_effect=fake_fit):
            result = run_prophet_forecast(
                series,
                periods=30,
                candidate_configs=configs,
            )

        assert result["selected_config_name"] == "baseline"
        assert len(result["forecast_future"]) == 30


class TestProphetTrendOutlook:
    def _history_frame(self, start: float, end: float, periods: int = 80) -> pd.DataFrame:
        idx = pd.bdate_range("2024-01-01", periods=periods)
        return pd.DataFrame({"ds": idx, "y": np.linspace(start, end, periods)})

    def _forecast_frame(self, start: float, end: float, periods: int = 30) -> pd.DataFrame:
        idx = pd.bdate_range("2024-04-22", periods=periods)
        return pd.DataFrame({"ds": idx, "yhat": np.linspace(start, end, periods)})

    def test_summarize_prophet_outlook_detects_continuing_up(self):
        from prediction.prophet_utils import summarize_prophet_outlook

        history = self._history_frame(100.0, 120.0)
        forecast = self._forecast_frame(121.0, 135.0)

        result = summarize_prophet_outlook(history, forecast)

        assert result["label"] == "Continuing Up"
        assert result["history_direction"] == "up"
        assert result["forecast_direction"] == "up"

    def test_summarize_prophet_outlook_detects_reversing_down(self):
        from prediction.prophet_utils import summarize_prophet_outlook

        history = self._history_frame(100.0, 120.0)
        forecast = self._forecast_frame(119.0, 105.0)

        result = summarize_prophet_outlook(history, forecast)

        assert result["label"] == "Reversing Down"
        assert result["history_direction"] == "up"
        assert result["forecast_direction"] == "down"

    def test_summarize_prophet_outlook_detects_sideways(self):
        from prediction.prophet_utils import summarize_prophet_outlook

        history = self._history_frame(100.0, 120.0)
        forecast = self._forecast_frame(120.1, 121.0)

        result = summarize_prophet_outlook(history, forecast)

        assert result["label"] == "Sideways"
        assert result["forecast_direction"] == "sideways"

    def test_summarize_prophet_outlook_detects_uptrend_after_sideways_history(self):
        from prediction.prophet_utils import summarize_prophet_outlook

        history = self._history_frame(100.0, 101.0)
        forecast = self._forecast_frame(101.5, 109.0)

        result = summarize_prophet_outlook(history, forecast)

        assert result["label"] == "Uptrend"
        assert result["history_direction"] == "sideways"
        assert result["forecast_direction"] == "up"


class TestCandleBehavior:
    def _history(self, close_values, open_values=None, highs=None, lows=None):
        idx = pd.bdate_range("2024-01-01", periods=len(close_values))
        close = np.array(close_values, dtype=float)
        open_ = np.array(open_values if open_values is not None else close - 0.4, dtype=float)
        high = np.array(highs if highs is not None else np.maximum(open_, close) + 0.6, dtype=float)
        low = np.array(lows if lows is not None else np.minimum(open_, close) - 0.6, dtype=float)
        volume = np.linspace(1000, 2000, len(close_values))
        return pd.DataFrame({
            "Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume,
        }, index=idx)

    def test_analyze_candle_behavior_detects_bullish_breakout(self):
        from prediction.candle_behavior import analyze_candle_behavior

        close = list(np.linspace(100.0, 110.0, 29)) + [114.0]
        hist = self._history(close, open_values=list(np.linspace(99.6, 109.6, 29)) + [112.8])

        result = analyze_candle_behavior(hist)

        assert result["prediction"] == "Bullish Breakout"
        assert result["bias"] == "bullish"

    def test_analyze_candle_behavior_detects_bearish_breakdown(self):
        from prediction.candle_behavior import analyze_candle_behavior

        close = list(np.linspace(110.0, 100.0, 29)) + [96.0]
        hist = self._history(close, open_values=list(np.linspace(110.4, 100.4, 29)) + [97.2])

        result = analyze_candle_behavior(hist)

        assert result["prediction"] == "Bearish Breakdown"
        assert result["bias"] == "bearish"

    def test_analyze_candle_behavior_detects_bullish_reversal(self):
        from prediction.candle_behavior import analyze_candle_behavior

        close = list(np.linspace(110.0, 103.0, 25)) + [102.0, 100.0, 98.0, 95.0, 96.0]
        open_values = list(np.linspace(110.4, 103.4, 25)) + [102.4, 100.6, 98.5, 95.4, 94.5]
        highs = list(np.maximum(open_values, close) + 0.6)
        lows = list(np.minimum(open_values, close) - 0.6)
        highs[-1] = 96.5
        lows[-1] = 92.0
        hist = self._history(close, open_values=open_values, highs=highs, lows=lows)

        result = analyze_candle_behavior(hist)

        assert result["prediction"] == "Bullish Reversal"
        assert result["bias"] == "bullish"

    def test_analyze_candle_behavior_returns_neutral_when_ohlc_missing(self):
        from prediction.candle_behavior import analyze_candle_behavior

        hist = pd.DataFrame({"Close": [100.0, 101.0, 102.0]})
        result = analyze_candle_behavior(hist)

        assert result["prediction"] == "Range / Sideways"
        assert result["bias"] == "neutral"

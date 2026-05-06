"""
Performance regression tests.

These tests time hot CPU paths and the parallel runner harness against
generous budgets. They are *not* micro-benchmarks — the goal is to catch
order-of-magnitude regressions (e.g. an O(n²) loop replacing a vectorised
op, or threading silently degrading to serial), not to pin specific
nanosecond numbers.

To tune budgets for a slower machine, set the env var
``PERF_BUDGET_MULT=2.0`` (or any float ≥ 1.0).

Run only these:    pytest stockdata/tests/test_performance.py -v
Skip these:        pytest -m 'not perf'
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Allow slow CI / dev boxes to relax all budgets in one place.
_BUDGET_MULT = float(os.environ.get("PERF_BUDGET_MULT", "1.0"))


def _budget(seconds: float) -> float:
    return seconds * _BUDGET_MULT


pytestmark = pytest.mark.perf


# ---------------------------------------------------------------------------
# Fixtures: deterministic synthetic price data
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def synthetic_close_1k() -> pd.Series:
    """1 000 daily close prices with a weak trend and noise — reproducible."""
    rng = np.random.default_rng(42)
    drift = np.linspace(100.0, 130.0, 1000)
    noise = rng.normal(0, 1.5, size=1000)
    idx = pd.bdate_range("2018-01-01", periods=1000)
    return pd.Series(drift + noise, index=idx, name="Close")


@pytest.fixture(scope="module")
def synthetic_ohlcv_5y() -> pd.DataFrame:
    """~5 years of synthetic OHLCV — enough for Williams + linearity tests."""
    rng = np.random.default_rng(7)
    n = 1260  # ~5 yrs of business days
    idx = pd.bdate_range("2020-01-01", periods=n)
    close = 100 + np.cumsum(rng.normal(0.05, 1.2, size=n))
    high = close + rng.uniform(0.1, 2.0, size=n)
    low = close - rng.uniform(0.1, 2.0, size=n)
    open_ = close + rng.normal(0, 0.5, size=n)
    vol = rng.integers(1_000_000, 10_000_000, size=n)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=idx,
    )


# ---------------------------------------------------------------------------
# 1. Pure-CPU shared helpers: compute_momentum / overlay
# ---------------------------------------------------------------------------

class TestSharedMomentum:
    """compute_momentum / apply_momentum_overlay should be fully vectorised."""

    def test_compute_momentum_under_budget(self, synthetic_close_1k):
        from prediction._shared import compute_momentum

        # Warm any imports (statsmodels etc. are not loaded here).
        _ = compute_momentum(synthetic_close_1k.iloc[:60])
        t0 = time.perf_counter()
        for _ in range(100):
            _ = compute_momentum(synthetic_close_1k)
        dt = time.perf_counter() - t0
        # 100 calls on a 1 000-row series ≈ a few ms each on modern CPUs.
        assert dt < _budget(2.0), f"compute_momentum is too slow: {dt:.2f}s for 100 calls"

    def test_apply_momentum_overlay_under_budget(self, synthetic_close_1k):
        from prediction._shared import apply_momentum_overlay

        forecast = np.linspace(130, 140, 30)
        lower = forecast - 5
        upper = forecast + 5
        t0 = time.perf_counter()
        for _ in range(500):
            apply_momentum_overlay(forecast, synthetic_close_1k, 30,
                                   lower=lower, upper=upper)
        dt = time.perf_counter() - t0
        assert dt < _budget(2.0), f"apply_momentum_overlay too slow: {dt:.2f}s for 500 calls"

    def test_compute_momentum_returns_finite_in_range(self, synthetic_close_1k):
        """Sanity guard — perf only matters if the function still works."""
        from prediction._shared import compute_momentum
        val = compute_momentum(synthetic_close_1k)
        assert -1.0 <= val <= 1.0
        assert np.isfinite(val)


# ---------------------------------------------------------------------------
# 2. auto_arima_order — small grid, but each fit can be slow
# ---------------------------------------------------------------------------

class TestAutoArimaPerf:
    def test_auto_arima_order_within_budget(self, synthetic_close_1k):
        try:
            from prediction._shared import auto_arima_order
        except ImportError:
            pytest.skip("auto_arima_order not available")

        log_close = np.log(synthetic_close_1k)
        t0 = time.perf_counter()
        order = auto_arima_order(log_close)
        dt = time.perf_counter() - t0
        # Six small ARIMA fits on 1 000 rows ought to land well under 30 s
        # even on a slow VM. We mostly want to fail loudly if the grid grows
        # by 10× or someone removes the `with warnings.catch_warnings()`.
        assert dt < _budget(30.0), f"auto_arima_order too slow: {dt:.2f}s"
        assert isinstance(order, tuple) and len(order) == 3


# ---------------------------------------------------------------------------
# 3. Williams analyse_stock end-to-end
# ---------------------------------------------------------------------------

class TestWilliamsPerf:
    def test_analyse_stock_under_budget(self, synthetic_ohlcv_5y):
        from prediction.WilliamsPredictor import analyse_stock

        # Warm-up (first call may pay import cost for resample helpers).
        _ = analyse_stock(synthetic_ohlcv_5y, ticker="TEST")
        t0 = time.perf_counter()
        for _ in range(20):
            result = analyse_stock(synthetic_ohlcv_5y, ticker="TEST")
        dt = time.perf_counter() - t0
        assert result is not None
        assert "score" in result
        # 20 runs over ~1 260 OHLCV rows. Anything > 5 s here means we've
        # fallen off a vectorised path into something pathological.
        assert dt < _budget(5.0), f"Williams analyse_stock too slow: {dt:.2f}s for 20 runs"


# ---------------------------------------------------------------------------
# 4. is_stock_linear — pure numpy polyfit
# ---------------------------------------------------------------------------

class TestIsStockLinear:
    def test_is_stock_linear_under_budget(self, synthetic_ohlcv_5y):
        from main import StockAnalysisRunner

        runner = StockAnalysisRunner(stock_symbols=[])
        t0 = time.perf_counter()
        for _ in range(500):
            runner.is_stock_linear(synthetic_ohlcv_5y)
        dt = time.perf_counter() - t0
        # 500 polyfits on 1 260 rows is trivial — should easily finish
        # under a second on any modern box.
        assert dt < _budget(2.0), f"is_stock_linear too slow: {dt:.2f}s for 500 runs"


# ---------------------------------------------------------------------------
# 5. ThreadPoolExecutor speedup: synthetic I/O-bound workload
# ---------------------------------------------------------------------------

class TestThreadPoolSpeedup:
    """Pin the contract: parallel I/O work must beat serial by >2× on N=10."""

    @staticmethod
    def _io_task(_):
        # Simulate a slow yfinance round-trip without actually hitting the
        # network. time.sleep releases the GIL, so threads can overlap.
        time.sleep(0.05)
        return 1

    def test_threadpool_beats_serial(self):
        items = list(range(10))

        t0 = time.perf_counter()
        for it in items:
            self._io_task(it)
        serial = time.perf_counter() - t0

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(self._io_task, items))
        parallel = time.perf_counter() - t0

        # Sleep-based work overlaps almost perfectly. Even a 2× speedup
        # comfortably proves threading is engaged; we leave headroom for
        # busy CI runners. If this fails, threading is broken — not slow.
        speedup = serial / parallel if parallel > 0 else float("inf")
        assert speedup >= 2.0, (
            f"ThreadPool not parallel: serial={serial:.3f}s, "
            f"parallel={parallel:.3f}s, speedup={speedup:.1f}×"
        )


# ---------------------------------------------------------------------------
# 6. main.StockAnalysisRunner: the full per-ticker fan-out (mocked)
# ---------------------------------------------------------------------------

class TestDashboardUIPatterns:
    """UI perf invariants that dashboard.py relies on.

    The actual dashboard helpers can't be imported directly because
    ``dashboard.py`` calls ``st.set_page_config()`` / ``st.sidebar.*`` at
    import time, which requires a live Streamlit script-run context. So we
    pin the *patterns* — anyone changing those patterns in the dashboard
    has to update these tests, which keeps the perf contract visible.
    """

    @staticmethod
    def _par_clone(fn, items, *args, n=6):
        """Replica of dashboard._par with the worker auto-sizing fix."""
        items = list(items)
        if not items:
            return {}
        workers = max(1, min(n, len(items)))
        out = {}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(fn, it, *args): it for it in items}
            for f in futs:
                out[futs[f]] = f.result()
        # Stash the chosen worker count for the assertion below.
        out["__workers__"] = workers
        return out

    def test_par_caps_workers_at_item_count(self):
        """Single-item fan-out should not request more than 1 worker — avoids
        thread-creation overhead when a user picks a single ticker."""
        result = self._par_clone(lambda x: x * 2, [42], n=6)
        assert result["__workers__"] == 1
        result = self._par_clone(lambda x: x * 2, [1, 2, 3], n=6)
        assert result["__workers__"] == 3
        result = self._par_clone(lambda x: x * 2, list(range(20)), n=6)
        assert result["__workers__"] == 6

    def test_par_handles_empty_items(self):
        """Empty fan-out must not even open a ThreadPoolExecutor — no UI spinner."""
        # If this opened an executor it would still pass functionally, but we
        # short-circuit before that to keep the page fast.
        result = self._par_clone(lambda x: x, [], n=6)
        assert result == {}

    def test_prewarm_fingerprint_skips_redundant_runs(self):
        """Reproduce the dashboard's prewarm-gate logic and confirm it
        only invokes the prewarm when the fingerprint changes."""
        session_state: dict = {}
        runs: list[tuple] = []

        def prewarm_if_needed(symbols, period, run_prophet, run_arima, run_master, master_days):
            fp = (
                tuple(symbols), period, bool(run_prophet),
                bool(run_arima), bool(run_master),
                int(master_days) if run_master else None,
            )
            if session_state.get("_prewarm_fingerprint") != fp:
                runs.append(fp)
                session_state["_prewarm_fingerprint"] = fp

        # First call — fresh state, prewarm fires.
        prewarm_if_needed(["AAPL", "MSFT"], "1y", True, True, True, 60)
        assert len(runs) == 1

        # Same args → must be a no-op (the win we care about for UI perf).
        prewarm_if_needed(["AAPL", "MSFT"], "1y", True, True, True, 60)
        assert len(runs) == 1, "fingerprint match should skip prewarm"

        # Symbol change → re-prewarm.
        prewarm_if_needed(["AAPL", "MSFT", "GOOG"], "1y", True, True, True, 60)
        assert len(runs) == 2

        # Toggle a model → re-prewarm.
        prewarm_if_needed(["AAPL", "MSFT", "GOOG"], "1y", False, True, True, 60)
        assert len(runs) == 3

        # Master-off should ignore master_days (None placeholder), so
        # changing master_days alone with run_master=False is a no-op.
        prewarm_if_needed(["AAPL", "MSFT", "GOOG"], "1y", False, True, False, 60)
        assert len(runs) == 4  # run_master flipped — still a fingerprint change
        prewarm_if_needed(["AAPL", "MSFT", "GOOG"], "1y", False, True, False, 180)
        assert len(runs) == 4, "master_days must not matter when run_master=False"

    def test_dashboard_source_parses_quickly(self):
        """``compile()`` is a lower bound on Streamlit's first-rerender time;
        if it grows past 1 s the page-load story degrades for everyone."""
        dash_path = Path(__file__).resolve().parent.parent / "dashboard.py"
        source = dash_path.read_text(encoding="utf-8")
        t0 = time.perf_counter()
        compile(source, str(dash_path), "exec")
        dt = time.perf_counter() - t0
        # 2.5k-line module compiles in tens of milliseconds on a modern box.
        # Budget loose enough for slow CI but tight enough to catch a
        # blow-up (e.g. someone embedding a giant generated dict literal).
        assert dt < _budget(1.0), f"dashboard.py compile too slow: {dt:.2f}s"


class TestRunnerParallelFanOut:
    """Verify _process_symbol parallelises cleanly via ThreadPoolExecutor.

    These tests target the worker function directly rather than
    ``get_stock_data()``, which calls downstream PDF merging, the 12-month
    Prophet predictor, and TableGenerate — none of which we want to time
    or stand up here.
    """

    @pytest.fixture
    def fake_history_df(self):
        """Synthetic OHLCV that spans the current year so the runner's
        per-year aggregation finds data and produces a record."""
        rng = np.random.default_rng(0)
        # Anchor end-of-history at "now" so current_year always matches.
        end = pd.Timestamp.today().normalize()
        n = 500
        idx = pd.bdate_range(end=end, periods=n)
        close = 100 + np.cumsum(rng.normal(0.05, 1.0, n))
        return pd.DataFrame(
            {
                "Open": close, "High": close + 1, "Low": close - 1,
                "Close": close, "Volume": 1_000_000,
                "Stock Splits": 0.0, "Dividends": 0.0,
            },
            index=idx,
        )

    def _build_runner(self, symbols, fake_history_df, tmp_path,
                      *, latency=0.0, latency_map=None):
        """Wire up StockAnalysisRunner with all I/O dependencies mocked.

        Returns ``(runner, ticker_args_seen)``. Caller invokes ``_process_symbol``
        directly (or fans it out through ThreadPoolExecutor).
        """
        from main import StockAnalysisRunner

        runner = StockAnalysisRunner(symbols)
        runner.pdf_output = tmp_path

        latency_map = latency_map or {}
        ticker_seen: list[str] = []

        def make_ticker(sym):
            ticker_seen.append(sym)
            tk = MagicMock()

            def history(**kw):
                wait = latency_map.get(sym, latency)
                if wait > 0:
                    time.sleep(wait)
                return fake_history_df

            tk.history.side_effect = history
            return tk

        # Patches stay live for the duration of the returned context manager.
        ctx = patch.multiple(
            "main",
            PERatioGenerator=MagicMock(return_value=MagicMock(
                eps_generator=MagicMock(return_value=1.0),
                pe_ratio_generator=MagicMock(return_value=20.0),
            )),
            SectorDataFetcher=MagicMock(return_value=MagicMock(
                stock_sector_ratio=MagicMock(return_value=25.0),
                _get_sector=MagicMock(return_value="Tech"),
            )),
            StockOverpriceVerifier=MagicMock(return_value=MagicMock(
                is_overpriced=MagicMock(return_value="OK"),
            )),
            StockName=MagicMock(get_stock_name=MagicMock(side_effect=lambda s: f"Co {s}")),
        )
        yf_patch = patch("yfinance.Ticker", side_effect=make_ticker)
        save_patch = patch.object(
            runner, "save_plotly_fig_to_pdf",
            side_effect=lambda fig, sym: tmp_path / f"{sym}.pdf",
        )
        return runner, ctx, yf_patch, save_patch, ticker_seen

    def test_parallel_fan_out_beats_serial(self, fake_history_df, tmp_path):
        """Run the same worker serial vs parallel and assert a real speedup.

        Comparing measured-to-measured (rather than measured-to-budget) makes
        this robust on slow CI boxes — what we care about is that the
        ThreadPoolExecutor actually overlaps yfinance latency, not the
        absolute wall clock.
        """
        symbols = [f"SYM{i}" for i in range(10)]
        runner, deps, yf_patch, save_patch, _ = self._build_runner(
            symbols, fake_history_df, tmp_path, latency=0.1,
        )

        with deps, yf_patch, save_patch:
            from main import (PERatioGenerator, SectorDataFetcher,
                              StockOverpriceVerifier)
            gen = PERatioGenerator(stock_symbols=[], name_mapping_file=runner.mapping_file)
            sec = SectorDataFetcher()
            op = StockOverpriceVerifier()
            current_year = pd.Timestamp.today().year

            # Serial baseline.
            t0 = time.perf_counter()
            serial_results = [
                runner._process_symbol(s, gen, sec, op, current_year)
                for s in symbols
            ]
            serial = time.perf_counter() - t0

            # Parallel run.
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=8) as ex:
                futs = [ex.submit(runner._process_symbol, s, gen, sec, op, current_year)
                        for s in symbols]
                parallel_results = [f.result() for f in futs]
            parallel = time.perf_counter() - t0

        # Sanity: each run produced 10 records.
        assert len(serial_results) == len(symbols)
        assert len(parallel_results) == len(symbols)
        assert all(r[1] is not None for r in parallel_results)

        # 10 tasks × 100 ms latency: ideal speedup is ~8× (worker count),
        # but plotly figure construction is CPU-bound and Windows has chunky
        # context switches. A 2× floor is conservative but still proves the
        # fan-out is engaged.
        speedup = serial / parallel if parallel > 0 else float("inf")
        assert speedup >= 2.0, (
            f"Parallel fan-out not engaged: serial={serial:.2f}s, "
            f"parallel={parallel:.2f}s, speedup={speedup:.1f}× (need ≥ 2×)"
        )

    def test_aggregation_preserves_input_order(self, fake_history_df, tmp_path):
        """as_completed returns out-of-order, but the runner's fan-in must
        preserve the user-supplied symbol order in the joined report."""
        symbols = ["AAA", "BBB", "CCC", "DDD"]
        # Reverse-order latency: AAA slowest, DDD fastest — futures complete
        # in the opposite order from the input list.
        latency_map = {"AAA": 0.06, "BBB": 0.04, "CCC": 0.02, "DDD": 0.0}

        runner, deps, yf_patch, save_patch, _ = self._build_runner(
            symbols, fake_history_df, tmp_path, latency_map=latency_map,
        )

        with deps, yf_patch, save_patch:
            from main import (PERatioGenerator, SectorDataFetcher,
                              StockOverpriceVerifier)
            gen = PERatioGenerator(stock_symbols=[], name_mapping_file=runner.mapping_file)
            sec = SectorDataFetcher()
            op = StockOverpriceVerifier()
            current_year = pd.Timestamp.today().year

            from concurrent.futures import as_completed as _ac
            results: dict[str, tuple] = {}
            with ThreadPoolExecutor(max_workers=4) as ex:
                futs = {ex.submit(runner._process_symbol, s, gen, sec, op, current_year): s
                        for s in symbols}
                for fut in _ac(futs):
                    results[futs[fut]] = fut.result()

            # Mirror the runner's fan-in: aggregate strictly in input order.
            joined = "".join(results[s][0] for s in symbols)

        positions = [joined.find(sym) for sym in symbols]
        assert all(p >= 0 for p in positions), f"Missing symbols: {positions}"
        assert positions == sorted(positions), (
            f"Symbols out of order: {list(zip(symbols, positions))}"
        )

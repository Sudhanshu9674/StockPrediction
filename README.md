# Stock Prediction Pro

A full-stack stock analysis and forecasting dashboard built with Streamlit, Prophet, ARIMA, and live news sentiment. Tracks 47 stocks across 9 sectors with buy signals, congressional trading data, and multi-horizon price targets.

---

## Navigation

Views are chosen from the **sidebar menu** (🧭 Menu). Only the open view runs its
code, so the app loads fast and there's nothing to "enable" — each view shows a
spinner and a **load-time badge** while it fetches, plus a one-line write-up of
what it does. A **market-status strip** at the top shows the current NYSE session
(pre-market / regular / after-hours) in Eastern Time, and closes on weekends and
holidays.

## Features

| View | What it does |
|---|---|
| **⚡ Live / Day Trading** | Intraday candles with VWAP, EMA 9/20, RSI, MACD and pivot support/resistance, a Buy/Sell/Wait signal, and auto-refresh (Yahoo data ~15 min delayed) |
| **Summary** | Key financial metrics (P/E, Beta, Market Cap, Dividends) for all selected stocks |
| **Price Targets** | Prophet forecasts at +30 days, +180 days, +1 year with confidence bands |
| **Buy Signals** | 6-signal composite buy score (Seasonal + Price vs Low + Momentum + Prophet + News + Congress) |
| **Price History** | Normalised return comparison chart + per-stock charts with volume |
| **Prophet Forecast** | 12-month Prophet forecast with yearly Jan 1 markers |
| **ARIMA Forecast** | 30-day ARIMA(5,1,0) forecast with 90% confidence intervals |
| **Backtest** | Train/test accuracy: MAE, RMSE, MAPE, Directional Accuracy |
| **News & Sentiment** | VADER-scored headlines from Yahoo Finance (bullish/bearish/neutral) |
| **Congress Trades** | Congressional buy/sell pressure from QuiverQuant filings |

---

## Requirements

- Python **3.10 or 3.11** (Prophet requires Python < 3.13)
- Windows, macOS, or Linux

---

## Quick Start

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd StockPrediction
```

### 2. Create a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

To also install the development/CI tooling (pytest + ruff):

```bash
pip install -r requirements-dev.txt
```

> **Note:** Prophet requires additional system dependencies. If the install fails:
> ```bash
> # Windows — install Visual C++ Build Tools first, then:
> pip install pystan==2.19.1.1
> pip install prophet
>
> # macOS
> brew install gcc
> pip install prophet
> ```

### 4. Download NLTK data (for news sentiment)

```bash
python -c "import nltk; nltk.download('vader_lexicon')"
```

### 5. Run the dashboard

```bash
streamlit run stockdata/dashboard.py
```

Or use the default launcher:

```bash
python stockdata/main.py
```

Or the even shorter root launcher:

```bash
python app.py
```

Open your browser at **http://localhost:8501**

---

## Configuration

All settings live in `config.yaml` at the project root.

### Stocks

Edit the `stocks.symbols` list to add or remove tickers:

```yaml
stocks:
  symbols:
    - AAPL
    - NVDA
    - TSLA
    # add more here
```

Currently tracking **47 stocks** across 10 sectors (Technology, Healthcare, Consumer Staples, Financial, Industrial, Energy, Utilities, Real Estate, Dividend/Infrastructure, Consumer/Transport).

### Email Reports (optional)

The `main.py` batch runner can email PDF reports. Set your SMTP password as an environment variable — **never hardcode it**:

```bash
# Windows
set SMTP_PASSWORD=your_gmail_app_password

# macOS / Linux
export SMTP_PASSWORD=your_gmail_app_password
```

Update the sender/recipient in `config.yaml`:

```yaml
email:
  sender: "your@gmail.com"
  recipient: "recipient@gmail.com"
  smtp_server: "smtp.gmail.com"
  smtp_port: 587
```

> Gmail requires an **App Password** (not your regular password).
> Enable at: Google Account → Security → 2-Step Verification → App Passwords

### Market Data & Rate Limits

All price-history fetches go through [`stockdata/data_source.py`](stockdata/data_source.py),
which uses **yfinance with a `curl_cffi` browser session + backoff + a 1-hour disk
cache** as the keyless primary source. This is what prevents Yahoo "Too Many
Requests (429)" errors.

If you still hit rate limits (e.g. running the full 50-ticker batch repeatedly),
set **any one** of these free-tier API keys as an environment variable and the
data layer will automatically use it as a fallback when Yahoo throttles:

```bash
# Pick ONE (first found wins). All have free tiers.
set TWELVEDATA_API_KEY=...      # twelvedata.com  (800 req/day)
set FMP_API_KEY=...             # financialmodelingprep.com (250 req/day)
set ALPHAVANTAGE_API_KEY=...    # alphavantage.co (25 req/day)
```

Tuning env vars (all optional): `STOCK_RUNNER_WORKERS` (default **2** — keep low to
avoid 429s), `STOCK_CACHE_TTL` (cache seconds, default 3600, `0` disables),
`STOCK_FETCH_RETRIES`, `STOCK_FETCH_MIN_INTERVAL`, `STOCK_CACHE_DIR`.

### Congressional Trading (QuiverQuant)

The Congress Trades tab scrapes [QuiverQuant](https://www.quiverquant.com). Credentials are loaded from environment variables:

```bash
# Windows
set QUIVER_USERNAME=your_username
set QUIVER_PASSWORD=your_password

# macOS / Linux
export QUIVER_USERNAME=your_username
export QUIVER_PASSWORD=your_password
```

---

## Running the Batch PDF Report (optional)

`main.py` now launches the dashboard by default. Use `--batch` to generate a full PDF report for all stocks and email it:

```bash
cd StockPrediction
python stockdata/main.py --batch
```

This will:
1. Fetch price data, P/E ratios, sector ratios for all stocks
2. Generate individual stock charts as PDFs
3. Run 12-month Prophet forecasts
4. Merge all PDFs into `stockdata/pdf_gen/combined.pdf`
5. Email the combined PDF

> This takes **5-15 minutes** depending on your internet connection.

---

## Running Tests & Linting

Test discovery and the `pythonpath` are configured in `pyproject.toml`, so a bare
`pytest` works from the project root:

```bash
pytest                  # full suite
pytest -m "not perf"    # skip the slower performance-regression tests
pytest -m perf          # only the performance tests
```

Lint with ruff (config also in `pyproject.toml`):

```bash
ruff check stockdata app.py conftest.py
ruff check . --fix      # auto-fix the safe findings
```

Both run automatically in CI (`.github/workflows/ci.yml`) on every push/PR across
Python 3.11 and 3.12.

Test suite (124 functional tests + 13 perf tests):
- `test_config.py` — config loader & validation
- `test_arima_predictor.py` — ARIMA forecast shape/types
- `test_master_predictor.py` — XGBoost Master Predictor
- `test_overpricedornot.py` — P/E valuation logic
- `test_pe_ratio.py` — P/E ratio scraper
- `test_dashboard_utils.py` — dashboard helper functions
- `test_main_startup.py` — batch runner startup
- `test_improvements.py` — regression tests for past fixes
- `test_performance.py` — performance regression (`@pytest.mark.perf`)

---

## Project Structure

```
StockPrediction/
├── config.yaml                          # All configuration (stocks, email, paths)
├── pyproject.toml                       # Project metadata + ruff & pytest config
├── requirements.txt                     # Runtime dependencies
├── requirements-dev.txt                 # Dev/CI tooling (pytest, ruff)
├── conftest.py                          # Pytest path bootstrap
├── app.py                               # Root launcher
├── README.md
├── .github/workflows/ci.yml             # Lint + test CI pipeline
└── stockdata/
    ├── dashboard.py                     # Streamlit dashboard (main entry point)
    ├── main.py                          # Batch PDF report runner
    ├── data_source.py                   # Central price-history layer (yfinance + API fallback + cache)
    ├── config.py                        # Config loader
    ├── logging_config.py                # Logging setup
    ├── quiver_scraper.py                # QuiverQuant congressional trades scraper
    ├── prediction/
    │   ├── MasterPredictor.py           # XGBoost ML predictor + fundamentals
    │   ├── BestBuyAnalyzer.py           # Seasonal + 6-signal buy score
    │   ├── Backtester.py                # ARIMA/Prophet backtest with metrics
    │   ├── AutoForecast.py              # Auto-selects best forecast model
    │   ├── NewsSentiment.py             # VADER news sentiment from Yahoo Finance
    │   ├── StockPredictorARIMA.py       # 30-day ARIMA forecast
    │   ├── StockPredictorProphetSentiment.py  # Prophet + sentiment overlay
    │   └── StockPredictorTwelveMonth.py # 12-month Prophet forecast (PDF output)
    ├── stock_ratio/
    │   ├── FinancialSummary.py          # Financial metrics from Excel data
    │   ├── TableGenerate.py             # Stock data table builder
    │   ├── overpricedornot.py           # P/E valuation check
    │   ├── sector_pe_ratio.py           # Sector P/E ratio scraper
    │   ├── stock_name.py                # Company name fetcher
    │   └── stock_pe_ratio.py            # Stock P/E and EPS scraper
    ├── tests/                           # pytest suite (9 modules)
    ├── pdf_gen/                         # Generated PDF reports (git-ignored)
    └── logs/                            # Log files (git-ignored)
```

---

## Dashboard Usage Guide

### Sidebar Controls

| Control | Description |
|---|---|
| **Category** | Filter the stock list by the `# Header` groups in `config.yaml` (Technology, Healthcare, Beena Stocks, …). Changing it re-selects every ticker in the chosen category. Defaults to **Beena Stocks**. |
| **Select stocks** | Choose which tickers (from the selected categories) to analyze. Defaults to all stocks in the chosen category. |
| **History period** | 3mo / 6mo / 1y / 2y / 3y / 5y |
| **Prophet 12-Month** | Enable to run 12-month forecast (slow, cached 1hr) |
| **Sentiment-Enhanced Prophet** | Enable to run Prophet + news overlay (slow) |
| **ARIMA 30-Day** | Enable to run ARIMA forecast (slow, cached 1hr) |
| **Backtest model** | ARIMA / Prophet / Both |
| **Cutoff (days ago)** | How far back to set the training cutoff for backtest |
| **Run Backtest** | Enable to run the backtest |
| **Clear Cache & Refresh** | Force re-fetch all data |

### Caching

All expensive operations are cached:

| Operation | Cache TTL |
|---|---|
| yfinance price history | 1 hour |
| yfinance stock info | 1 hour |
| Prophet multi-horizon forecast | 1 hour |
| ARIMA forecast | 1 hour |
| News sentiment | 30 minutes |
| Buy signal analysis | 30 minutes |
| Congressional trades | 30 minutes |

On the **second load** (after cache warms up), the dashboard loads near-instantly.

### Fast-by-default loading

To keep the initial page load fast (and avoid Yahoo `429 Too Many Requests`
errors), the dashboard starts with only a **6-stock basket** selected and the
**cheap tabs on** (Summary, Price History). Heavier work is **opt-in** — tick the
relevant checkbox to run it:

- Sidebar: Prophet 12-Month, Sentiment-Enhanced Prophet, ARIMA, Master Predictor, Backtest
- In-tab **Run …** toggles: Price Targets, Buy Signals, News & Sentiment, Williams, Elite Stocks, Top 50 Gainers, S&P 500 Membership Changes

Add more tickers or enable models as needed; results are cached per the table above.

---

## Prediction Models

### Prophet (12-Month / Multi-Horizon)
- Facebook Prophet with weekly + yearly seasonality
- `changepoint_prior_scale=0.05` for conservative trend fitting
- Outputs 30d, 180d, 1yr price targets with 95% confidence bands
- Calendar year markers (Jan 1 lines) on all forecast charts

### ARIMA (30-Day)
- ARIMA(5,1,0) — 5 autoregressive lags, 1 differencing pass
- Uses `get_forecast()` for proper 90% confidence intervals
- 2 years of history as training data

### Sentiment-Enhanced Prophet
- Volatility-weighted sentiment overlay formula:
  `adjustment = sentiment_score × beta × daily_vol × sqrt(30/252)`
- Capped at ±8% to prevent extreme news blowing up the forecast
- Adjustment ramped linearly from 0% on day-1 to full on day-30

### Buy Signal Score (0–100)
| Signal | Weight | What it measures |
|---|---|---|
| Seasonal | 10% | Is this month historically cheap? |
| Price vs 52W Low | 25% | How far above the yearly floor? |
| Momentum (Dip) | 20% | Is price below 20-day moving average? |
| Prophet Upside | 25% | Does 30-day forecast predict a rise? |
| News Sentiment | 10% | Is recent news bullish or bearish? |
| Congress Signal | 10% | Are politicians net buyers or sellers? |

| Score | Recommendation |
|---|---|
| 70–100 | STRONG BUY |
| 58–69 | BUY |
| 45–57 | HOLD / WATCH |
| 33–44 | WAIT |
| 0–32 | AVOID TODAY |

---

## Troubleshooting

**Prophet install fails on Windows**
```bash
pip install pystan==2.19.1.1 cmdstanpy prophet
```

**NLTK vader_lexicon missing** (News tab shows "No news found")
```bash
python -c "import nltk; nltk.download('vader_lexicon')"
```
If that fails on macOS with `CERTIFICATE_VERIFY_FAILED` (python.org builds ship
without CA certs), use certifi's bundle:
```bash
SSL_CERT_FILE="$(python -c 'import certifi; print(certifi.where())')" \
  python -c "import nltk; nltk.download('vader_lexicon')"
```
The app now retries with certifi automatically, so this is only needed for a
manual pre-download.

**kaleido error (PDF chart export)**
```bash
pip install kaleido==0.2.1
```

**Port 8501 already in use**
```bash
streamlit run stockdata/dashboard.py --server.port 8502
```

**QuiverQuant login fails**
- Check your credentials in environment variables
- The site may be down or have changed its login form structure

---

## License

MIT License — free to use, modify, and distribute.

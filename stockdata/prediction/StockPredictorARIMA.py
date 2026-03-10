"""
ARIMA-based stock price predictor for short-term (30 business-day) forecasting.
Complements the Prophet-based 12-month predictor with a classical time-series approach.
"""
import warnings
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.platypus import Image, SimpleDocTemplate, Spacer, Table, TableStyle
from statsmodels.tsa.arima.model import ARIMA

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import PDF_OUTPUT
from logging_config import get_logger


class StockPredictorARIMA:
    """
    Forecast stock prices using ARIMA(p,d,q).
    Default order (5,1,0) works well for most daily equity series.
    """

    def __init__(self, tickers: list[str], forecast_days: int = 30, order: tuple = (5, 1, 2)):
        self.tickers = tickers
        self.forecast_days = forecast_days
        self.order = order
        self.logger = get_logger(__name__)

    # ------------------------------------------------------------------
    # Core forecasting
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_momentum(close: pd.Series) -> float:
        """RSI + EMA crossover + trend → combined momentum score in [-1, +1]."""
        if len(close) < 50:
            return 0.0
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        rsi_val = float(rsi.iloc[-1]) if np.isfinite(rsi.iloc[-1]) else 50.0
        rsi_sig = float(np.clip((rsi_val - 50) / 20, -1, 1))
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd_pct = float((ema12.iloc[-1] - ema26.iloc[-1]) / close.iloc[-1])
        ema_sig = float(np.clip(macd_pct * 20, -1, 1))
        ema50 = close.ewm(span=50, adjust=False).mean()
        trend_sig = 1.0 if float(close.iloc[-1]) > float(ema50.iloc[-1]) else -1.0
        return float(np.clip(0.35 * rsi_sig + 0.35 * ema_sig + 0.30 * trend_sig, -1, 1))

    def forecast_prices(self, ticker: str) -> pd.Series | None:
        """Return a Series of forecasted closing prices indexed by business date.
        Uses log-transform + linear trend + momentum overlay for non-flat, directional forecasts."""
        self.logger.info(f"Running ARIMA forecast for {ticker}...")
        try:
            data = yf.Ticker(ticker).history(period="2y")
            if data.empty:
                self.logger.warning(f"No historical data for {ticker}.")
                return None

            close = data['Close'].dropna()
            if len(close) < 60:
                self.logger.warning(f"Insufficient data for {ticker} ({len(close)} rows).")
                return None

            close.index = close.index.tz_localize(None) if close.index.tz else close.index
            log_close = np.log(close)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = ARIMA(log_close, order=self.order, trend="t")
                fitted = model.fit()

            forecast_log = fitted.forecast(steps=self.forecast_days)
            forecast_values = np.exp(forecast_log)

            # Momentum overlay
            mom = self._compute_momentum(close)
            daily_vol = float(close.pct_change().dropna().std())
            ann_vol = daily_vol * np.sqrt(252)
            mom_adj = mom * 0.4 * ann_vol * np.sqrt(self.forecast_days / 252)
            mom_adj = float(np.clip(mom_adj, -0.10, 0.10))
            ramp = np.power(np.linspace(0, 1, self.forecast_days), 1.5)
            forecast_values = forecast_values * (1 + mom_adj * ramp)

            last_date = close.index[-1]
            future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=self.forecast_days)
            return pd.Series(forecast_values.values, index=future_dates, name=ticker).round(2)

        except Exception as e:
            self.logger.error(f"ARIMA error for {ticker}: {e}")
            return None

    def forecast_all(self) -> dict[str, pd.Series]:
        """Forecast all tickers and return {ticker: forecast_series}."""
        return {t: r for t in self.tickers if (r := self.forecast_prices(t)) is not None}

    # ------------------------------------------------------------------
    # Summary table
    # ------------------------------------------------------------------

    def build_summary_table(self) -> pd.DataFrame:
        """
        Build a summary DataFrame with start/end/change for each ticker.
        Columns: Ticker, Current Price, Day-1 Forecast, Day-30 Forecast, Expected Change (%)
        """
        # Pre-fetch all forecasts once to avoid calling forecast_prices twice per ticker
        all_forecasts = self.forecast_all()

        rows = []
        for ticker in self.tickers:
            forecast = all_forecasts.get(ticker)
            if forecast is None:
                continue
            try:
                hist = yf.Ticker(ticker).history(period="1d")
                current = round(hist['Close'].iloc[-1], 2) if not hist.empty else None
            except Exception:
                current = None
            if current is None:
                continue

            day1 = round(float(forecast.iloc[0]), 2)
            day_end = round(float(forecast.iloc[-1]), 2)
            pct = round(((day_end - current) / current) * 100, 2) if current else None

            rows.append({
                "Ticker": ticker,
                "Current Price": current,
                "Day-1 Forecast": day1,
                f"Day-{self.forecast_days} Forecast": day_end,
                # Store numeric pct for sorting; format for display below
                "_pct": pct,
                "Expected Change (%)": f"{pct}%" if pct is not None else "N/A",
            })

        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.sort_values("_pct", ascending=False, na_position='last').drop(columns=["_pct"])
            df = df.reset_index(drop=True)
        return df

    # ------------------------------------------------------------------
    # PDF output
    # ------------------------------------------------------------------

    def save_to_pdf(self, filename: str = None) -> Path:
        """Generate a PDF with the summary table and individual ticker charts."""
        if filename is None:
            filename = f"ARIMA_30Day_{datetime.today().strftime('%b_%d')}.pdf"

        pdf_path = PDF_OUTPUT / filename
        PDF_OUTPUT.mkdir(parents=True, exist_ok=True)

        summary_df = self.build_summary_table()
        all_forecasts = self.forecast_all()

        doc = SimpleDocTemplate(str(pdf_path), pagesize=landscape(letter))
        elements = []

        # --- Title ---
        title = Table([['ARIMA 30-Day Stock Price Forecast']], colWidths=[700])
        title.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 16),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 14),
        ]))
        elements.append(title)
        elements.append(Spacer(1, 10))

        # --- Summary table ---
        if not summary_df.empty:
            table_data = [summary_df.columns.tolist()] + summary_df.values.tolist()
            tbl = Table(table_data)
            tbl.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 9),
                ('BACKGROUND', (0, 1), (-1, -1), colors.lightblue),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.black),
            ]))
            elements.append(tbl)
            elements.append(Spacer(1, 20))

        # --- Individual charts ---
        chart_files = []
        for ticker, forecast in all_forecasts.items():
            try:
                hist = yf.Ticker(ticker).history(period="6mo")
                hist.index = hist.index.tz_localize(None) if hist.index.tz else hist.index

                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=hist.index, y=hist['Close'],
                    name='Historical', mode='lines', line=dict(color='steelblue')
                ))
                fig.add_trace(go.Scatter(
                    x=forecast.index, y=forecast.values,
                    name='ARIMA Forecast', mode='lines+markers',
                    line=dict(color='firebrick', dash='dash')
                ))
                fig.update_layout(
                    title=f'{ticker} — 30-Day ARIMA Forecast',
                    xaxis_title='Date', yaxis_title='Price ($)',
                    template='plotly_white', width=1200, height=600
                )

                chart_path = f"arima_chart_{ticker}.png"
                pio.write_image(fig, chart_path)
                chart_files.append(chart_path)
                elements.append(Image(chart_path, width=600, height=300))
                elements.append(Spacer(1, 15))
            except Exception as e:
                self.logger.error(f"Chart error for {ticker}: {e}")

        doc.build(elements)
        self.logger.info(f"ARIMA PDF saved at: {pdf_path}")

        for f in chart_files:
            p = Path(f)
            if p.exists():
                p.unlink()

        return pdf_path


# --- CLI entry point ---
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from config import STOCK_SYMBOLS
    from logging_config import setup_logging

    setup_logging()
    predictor = StockPredictorARIMA(STOCK_SYMBOLS[:10], forecast_days=30)
    out = predictor.save_to_pdf()
    print(f"Done. PDF at: {out}")

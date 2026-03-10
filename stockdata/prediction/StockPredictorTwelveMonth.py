from datetime import datetime, timedelta
import yfinance as yf
import pandas as pd
from tabulate import tabulate
from reportlab.lib.pagesizes import letter, landscape
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Image, Spacer
from reportlab.lib import colors
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.io as pio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import PDF_OUTPUT
from logging_config import get_logger
from prediction.prophet_utils import run_prophet_forecast


class StockPredictorTwelveMonth:
    def __init__(self, tickers):
        self.tickers = tickers
        self.logger = get_logger(__name__)

    def forecast_prices(self, ticker):
        self.logger.info(f"Fetching data for {ticker}...")

        stock_data = pd.DataFrame()
        for period in ["5y", "3y", "2y"]:
            try:
                stock_data = yf.Ticker(ticker).history(period=period)
                if not stock_data.empty:
                    self.logger.debug(f"Data found for {ticker} for period: {period}")
                    break
                else:
                    self.logger.debug(f"No data for {ticker} period {period}. Trying next...")
            except Exception as e:
                self.logger.error(f"Error fetching {ticker} for {period}: {e}")

        if stock_data.empty:
            self.logger.warning(f"No data found for {ticker}. Skipping...")
            return None

        close = stock_data["Close"].dropna()
        close.index = close.index.tz_localize(None) if close.index.tz else close.index
        prophet_result = run_prophet_forecast(close, periods=12, freq="M")
        forecast_data = prophet_result["forecast_future"][["ds", "yhat"]].copy()
        forecast_data['Month'] = forecast_data['ds'].dt.strftime('%b-%y')

        return forecast_data.set_index('Month')['yhat'].round(2)

    def generate_next_twelve_months(self):
        today = datetime.today()
        return [(today + timedelta(days=30 * i)).strftime('%b-%y') for i in range(12)]

    def add_monthly_means_to_table(self, df):
        all_monthly_means = pd.DataFrame()

        for ticker in self.tickers:
            try:
                monthly_mean = self.forecast_prices(ticker)
                if monthly_mean is not None:
                    monthly_mean_df = pd.DataFrame(monthly_mean).transpose()
                    monthly_mean_df['Ticker'] = ticker
                    all_monthly_means = pd.concat([all_monthly_means, monthly_mean_df], axis=0)
            except Exception as e:
                self.logger.error(f"Error forecasting {ticker}: {e}")

        months = self.generate_next_twelve_months()
        for month in months:
            if month not in all_monthly_means.columns:
                all_monthly_means[month] = None

        all_monthly_means = all_monthly_means[['Ticker'] + months]
        final_df = pd.merge(df, all_monthly_means, on='Ticker', how='left').drop_duplicates('Ticker')

        percentage_changes = []
        for _, row in final_df.iterrows():
            current_price = row['Current Price']
            last_forecasted_price = row[months[-1]]

            if isinstance(current_price, pd.Series):
                current_price = current_price.iloc[0]
            if isinstance(last_forecasted_price, pd.Series):
                last_forecasted_price = last_forecasted_price.iloc[0]

            if pd.notna(current_price) and pd.notna(last_forecasted_price):
                pct = ((last_forecasted_price - current_price) / current_price) * 100
                percentage_changes.append(round(pct, 2))
            else:
                percentage_changes.append(None)

        final_df['Percent'] = percentage_changes
        final_df = final_df.sort_values(by='Percent', ascending=False, na_position='last')
        final_df['Percent'] = [f"{x}%" if x is not None else None for x in final_df['Percent']]

        return final_df

    def save_to_pdf(self, df, filename=None):
        if filename is None:
            filename = f"Predictions_12_Months_{datetime.today().strftime('%b_%d')}.pdf"

        pdf_path = PDF_OUTPUT / filename
        PDF_OUTPUT.mkdir(parents=True, exist_ok=True)

        doc = SimpleDocTemplate(str(pdf_path), pagesize=landscape(letter))

        title = Table([['12 Months Prediction']], colWidths=[len(df.columns) * 50])
        title.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 14),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
        ]))

        data = [df.columns.tolist()] + df.round(2).values.tolist()
        table = Table(data)
        style = TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 6.5),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 0.25, colors.black),
        ])

        for row_idx, row in enumerate(df.itertuples(index=False), start=1):
            current_price = row[2]
            if current_price is not None:
                for col_idx in range(8, len(df.columns) - 1):
                    try:
                        predicted_value = row[col_idx]
                        if pd.notna(predicted_value) and isinstance(predicted_value, (int, float)) and predicted_value < current_price:
                            style.add('BACKGROUND', (col_idx, row_idx), (col_idx, row_idx), colors.lightcoral)
                    except (ValueError, TypeError, AttributeError):
                        pass

        table.setStyle(style)
        elements = [title, table, Spacer(1, 20)]

        forecast_columns = df.columns[8:-1]
        for ticker in df['Ticker']:
            forecast_values = df[df['Ticker'] == ticker][forecast_columns].transpose()
            forecast_values.columns = [ticker]
            forecast_values = forecast_values.reset_index()
            forecast_values.columns = ['Month', 'Forecasted Price']
            company_name = df[df['Ticker'] == ticker]['Company'].values[0]

            fig = px.bar(forecast_values, x='Month', y='Forecasted Price',
                         title=f'- {ticker} - {company_name} -',
                         template='plotly_white', width=1200, height=1000,
                         color_discrete_sequence=['darkblue'])
            fig.update_layout(
                title={'text': f'- {ticker} - {company_name} -', 'x': 0.5, 'xanchor': 'center'},
                title_font=dict(size=28, color='black', family='Helvetica-Bold'),
                bargap=0.2
            )
            fig.update_traces(texttemplate='%{y:.2f}', textposition='outside',
                              textfont=dict(size=20, color='darkred', family='Helvetica-Bold'))

            chart_path = f"chart_{ticker}.png"
            pio.write_image(fig, chart_path)
            elements.append(Image(chart_path, width=550, height=350))
            elements.append(Spacer(1, 20))

        doc.build(elements)
        self.logger.info(f"PDF saved at: {pdf_path}")

        for ticker in df['Ticker']:
            chart_path = Path(f"chart_{ticker}.png")
            if chart_path.exists():
                chart_path.unlink()

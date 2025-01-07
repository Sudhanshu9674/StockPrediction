from datetime import datetime, timedelta
from prophet import Prophet
import yfinance as yf
import pandas as pd
from tabulate import tabulate
from reportlab.lib.pagesizes import letter, landscape
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Image, Spacer
from reportlab.lib import colors

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import plotly.express as px
import plotly.io as pio
import os

# from stockdata.stock_ratio.TableGenerate import TableGenerate


class StockPredictorThirteenDays:
    def __init__(self, tickers):
        self.tickers = tickers

    def forecast_prices(self, ticker):
        print(f"Fetching data for {ticker}...")

        periods = ["5y", "3y", "2y"]
        stock_data = pd.DataFrame()
        for period in periods:
            try:
                stock_data = yf.Ticker(ticker).history(period=period).reset_index()
                if not stock_data.empty:
                    print(f"Data found for {ticker} for period: {period}")
                    break
                else:
                    print(f"No data found for {ticker} for {period}. Trying next period...")
            except Exception as e:
                print(f"Error fetching data for {ticker} for {period}: {e}")

        if stock_data.empty:
            print(f"No data found for {ticker}. Skipping...")
            return None

        # Prepare data for Prophet: Remove timezone if it exists in 'ds'
        stock_data = stock_data.rename(columns={"Date": "ds", "Close": "y"})
        if pd.api.types.is_datetime64_any_dtype(stock_data['ds']):
            stock_data['ds'] = stock_data['ds'].dt.tz_localize(None)

        # Train the Prophet model
        model = Prophet()
        model.fit(stock_data)

        # Forecast for the next 14 days including today
        future = model.make_future_dataframe(periods=14, freq='D', include_history=True)
        forecast = model.predict(future)

        # Extract the necessary forecast data including today
        forecast_data = forecast[['ds', 'yhat']].tail(14)  # Last 14 days including today
        forecast_data['Day'] = pd.to_datetime(forecast_data['ds']).dt.strftime('%d-%b')

        # # Log forecasted data for debugging
        # print(f"\nForecasted Data for {ticker}:")
        # print(tabulate(forecast_data[['Day', 'yhat']], headers='keys', tablefmt='psql'))

        # Fill in missing days if present
        expected_days = self.generate_next_thirteen_days()
        forecast_data = forecast_data.set_index('Day')
        for day in expected_days:
            if day not in forecast_data.index:
                print(f"Missing forecast for {day}, adding placeholder for {ticker}.")
                forecast_data.loc[day] = [None, None]  # Add placeholder for missing day with two columns

        # Sort the dataframe to maintain order
        # forecast_data = forecast_data.sort_index()

        # Print forecast data after filling missing days
        # print(f"\nCompleted Forecast Data for {ticker}:")
        # print(tabulate(forecast_data, headers='keys', tablefmt='psql'))

        return forecast_data['yhat'].round(2)

    def generate_next_thirteen_days(self):
        """Generate a list of the next 13 days dynamically, excluding today."""
        today = datetime.today()
        return [(today + timedelta(days=i+1)).strftime('%d-%b') for i in range(13)]

    def add_daily_means_to_table(self, df):
        """Calculate and add daily means as new columns to the DataFrame."""
        all_daily_means = pd.DataFrame()

        for ticker in self.tickers:
            try:
                daily_mean = self.forecast_prices(ticker)
                if daily_mean is not None:
                    daily_mean_df = pd.DataFrame(daily_mean).transpose()
                    daily_mean_df['Ticker'] = ticker
                    all_daily_means = pd.concat([all_daily_means, daily_mean_df], axis=0)
            except Exception as e:
                print(f"Error forecasting {ticker}: {e}")

        # Ensure all days are columns, even if some forecasts are missing
        days = self.generate_next_thirteen_days()
        for day in days:
            if day not in all_daily_means.columns:
                all_daily_means[day] = None

        # Sort columns to ensure correct date order
        if 'Ticker' in all_daily_means.columns:
            all_daily_means = all_daily_means[['Ticker'] + days]
        else:
            all_daily_means = all_daily_means[days]

        # Merge the forecast data with the original DataFrame based on 'Ticker'
        final_df = pd.merge(df, all_daily_means, on='Ticker', how='left').drop_duplicates('Ticker')

        # Add percentage change column
        percentage_changes = []
        for index, row in final_df.iterrows():
            current_price = row['Current Price']
            last_forecasted_price = row[days[-1]]  # Last days forecasted price
            if pd.notna(current_price) and pd.notna(last_forecasted_price):
                percentage_change = ((last_forecasted_price - current_price) / current_price) * 100
                percentage_changes.append(round(percentage_change, 2))
            else:
                percentage_changes.append(None)
        final_df['Percent'] = percentage_changes

        # Sort by percentage change in descending order
        final_df = final_df.sort_values(by='Percent', ascending=False, na_position='last')
        final_df['Percent'] = [f"{x}%" if x is not None else None for x in final_df['Percent']]

        return final_df

    def save_to_pdf(self, df, filename=f"Predictions_13_Days_{datetime.today().strftime('%b_%d')}.pdf"):
        pdf_path = "C:/Users/mourn/PycharmProjects/DataScienceLearning/stockdata/pdf_gen/" + filename

        doc = SimpleDocTemplate(pdf_path, pagesize=landscape(letter))
        # Add title to the PDF
        title = Table([['13 Days Prediction']], colWidths=[len(df.columns) * 50])
        title.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 14),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
        ]))
        data = [df.columns.tolist()] + df.round(2).values.tolist()

        # Adjust table style for better fitting in PDF and color code predictions lower than today's price
        table = Table(data)
        style = TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 6),  # Adjust font size for fitting
            ('BOTTOMPADDING', (0, 0), (-1, 0), 8),  # Reduce padding for better fit
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 0.25, colors.black),
        ])

        # Highlight cells where predicted price is lower than today's price
        for row_idx, row in enumerate(df.itertuples(index=False), start=1):
            current_price = row[2]  # 'Current Price' is the third column, index 2
            if current_price is not None:
                for col_idx in range(8, len(df.columns) - 1):  # Start from the forecast columns after EPS, exclude percentage change column
                    try:
                        predicted_value = row[col_idx]
                        if pd.notna(predicted_value) and isinstance(predicted_value, (int, float)) and predicted_value < current_price:
                            style.add('BACKGROUND', (col_idx, row_idx), (col_idx, row_idx), colors.lightcoral)
                    except (ValueError, TypeError, AttributeError):
                        pass

        table.setStyle(style)

        elements = [title, table, Spacer(1, 20)]

        # Extract forecast columns from the updated DataFrame starting from index 8 till the end, excluding percentage change
        forecast_columns = df.columns[8:-1]

        # Create individual interactive bar charts for each ticker using Plotly and save them as images
        for ticker in df['Ticker']:
            forecast_values = df[df['Ticker'] == ticker][forecast_columns].transpose()
            forecast_values.columns = [ticker]
            forecast_values = forecast_values.reset_index()
            forecast_values.columns = ['Days', 'Forecasted Price']
            company_name = df[df['Ticker'] == ticker]['Company'].values[0]
            fig = px.bar(forecast_values, x='Days', y='Forecasted Price', title=f'- {ticker} - {company_name} -',
                         template='plotly_white', width=1200, height=1000, color_discrete_sequence=['darkblue'])

            fig.update_layout(
                title={'text': f'- {ticker} - {company_name} -', 'x': 0.5, 'xanchor': 'center'},
                title_font=dict(size=28, color='black', family='Helvetica-Bold'),
                bargap=0.2  # Adjust bargap to make columns thinner
            )

            # Add annotations for each bar to display the value on top of each bar
            fig.update_traces(
                texttemplate='%{y:.2f}',
                textposition='outside',
                textfont=dict(
                    size=20,
                    color='darkred',
                    family='Helvetica-Bold'
                )
            )

            # Save chart as image
            chart_path = f"chart_{ticker}.png"
            pio.write_image(fig, chart_path)

            # Add image to PDF
            elements.append(Image(chart_path, width=550, height=350))
            elements.append(Spacer(1, 20))

        doc.build(elements)
        print(f"PDF saved at: {pdf_path}")

        # Clean up chart images
        for ticker in df['Ticker']:
            chart_path = f"chart_{ticker}.png"
            if os.path.exists(chart_path):
                os.remove(chart_path)
#
# if __name__ == "__main__":
#     # Create an instance of the TableGenerate class
#     table_gen = TableGenerate()
#     df = table_gen.get_dataframe()
#     # Truncate company names if longer than 20 characters
#     df['Company'] = df['Company'].apply(lambda x: x[:9] + '...' if len(x) > 9 else x)
#     print("\nExtracted DataFrame:\n", df)
#
#     # Retrieve tickers from the DataFrame
#     tickers = df['Ticker'].tolist()
#     print(f"\nFound Tickers: {tickers}")
#
#     # Initialize StockPredictor with the tickers
#     stock_predictor = StockPredictorThirteenDays(tickers)
#
#     # Run forecasts and update the table with daily means
#     updated_df = stock_predictor.add_daily_means_to_table(df)
#
#     # Print updated DataFrame with daily means and percentage change
#     print("\nUpdated DataFrame with Daily Means and Percentage:")
#     print(tabulate(updated_df, headers='keys', tablefmt='psql'))
#
#     # Save the final table to PDF with charts
#     stock_predictor.save_to_pdf(updated_df)

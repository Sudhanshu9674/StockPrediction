from datetime import datetime, timedelta
from prophet import Prophet
import yfinance as yf
import pandas as pd
from tabulate import tabulate
from reportlab.lib.pagesizes import letter, landscape
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Image, Spacer
from reportlab.lib import colors
from stockdata.stock_ratio.TableGenerate import TableGenerate
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import plotly.express as px
import plotly.io as pio
import os


class StockPredictorTwelveWeeks:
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

        # Forecast for the next 12 weeks including today
        future = model.make_future_dataframe(periods=84, freq='D', include_history=True)  # 12 weeks = 84 days
        forecast = model.predict(future)

        # Extract the necessary forecast data including today
        forecast['Week'] = pd.to_datetime(forecast['ds']).dt.strftime(
            '%Y-W%U')  # Use ISO week numbering for consistency
        forecast_data = forecast[['Week', 'yhat']].groupby('Week').mean().reset_index()

        return forecast_data.set_index('Week')['yhat'].round(2)

    def generate_next_twelve_weeks(self):
        """Generate a list of the next 12 weeks dynamically, excluding the current week."""
        today = datetime.today()
        return [(today + timedelta(weeks=i + 1)).strftime('%Y-W%U') for i in range(12)]

    def add_weekly_means_to_table(self, df):
        """Calculate and add weekly means as new columns to the DataFrame."""
        all_weekly_means = pd.DataFrame()

        for ticker in self.tickers:
            try:
                weekly_mean = self.forecast_prices(ticker)
                if weekly_mean is not None:
                    weekly_mean_df = pd.DataFrame(weekly_mean).transpose()
                    weekly_mean_df['Ticker'] = ticker
                    all_weekly_means = pd.concat([all_weekly_means, weekly_mean_df], axis=0)
            except Exception as e:
                print(f"Error forecasting {ticker}: {e}")

        # Ensure all weeks are columns, even if some forecasts are missing
        weeks = self.generate_next_twelve_weeks()
        for week in weeks:
            if week not in all_weekly_means.columns:
                all_weekly_means[week] = None

        # Sort columns to ensure correct date order
        if 'Ticker' in all_weekly_means.columns:
            all_weekly_means = all_weekly_means[['Ticker'] + weeks]
        else:
            all_weekly_means = all_weekly_means[weeks]

        # Rename columns before executing percentage logic
        df.rename(columns={"Current Price": "C. Price", "High Price": "H. Pr", "Low Price": "L. Pr", "Dividends": "Divi"}, inplace=True)

        # Merge the forecast data with the original DataFrame based on 'Ticker'
        if all_weekly_means.empty:
            print("No weekly forecast data available for merging.")
            return df
        final_df = pd.merge(df, all_weekly_means, on='Ticker', how='left').drop_duplicates('Ticker')

        # Add percentage change column
        percentage_changes = []
        for index, row in final_df.iterrows():
            current_price = row['C. Price']
            last_forecasted_price = row[weeks[-1]]  # Last week's forecasted price
            if pd.notna(current_price) and pd.notna(last_forecasted_price):
                if current_price > 0:
                    percentage_change = ((last_forecasted_price - current_price) / current_price) * 100
                else:
                    percentage_change = None
            else:
                percentage_change = None
            percentage_changes.append(round(percentage_change, 2) if percentage_change is not None else None)

        final_df['Percent'] = percentage_changes

        # Sort by percentage change in descending order
        final_df = final_df.sort_values(by='Percent', ascending=False, na_position='last')
        final_df['Percent'] = final_df['Percent'].apply(lambda x: f"{x}%" if pd.notna(x) else None)

        return final_df

    def save_to_pdf(self, df, filename=f"Predictions_12_Weeks_{datetime.today().strftime('%b_%d')}.pdf"):
        pdf_dir = os.path.join(os.path.dirname(__file__), '..', 'pdf_gen')
        pdf_path = os.path.join(pdf_dir, filename)

        # Ensure the directory exists
        if not os.path.exists(pdf_dir):
            os.makedirs(pdf_dir)

        doc = SimpleDocTemplate(pdf_path, pagesize=landscape(letter))
        # Add title to the PDF
        title = Table([['12 Weeks Prediction']], colWidths=[len(df.columns) * 50])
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
            ('BOTTOMPADDING', (0, 0), (-1, 0), 6),  # Reduce padding for better fit
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 0.25, colors.black),
        ])

        # Highlight cells where predicted price is lower than today's price
        for row_idx, row in enumerate(df.itertuples(index=False), start=1):
            current_price = row[2]  # 'Current Price' is the third column, index 2
            if current_price is not None:
                for col_idx in range(8,
                                     len(df.columns) - 1):  # Start from the forecast columns after EPS, exclude percentage change column
                    try:
                        predicted_value = row[col_idx]
                        if pd.notna(predicted_value) and isinstance(predicted_value,
                                                                    (int, float)) and predicted_value < current_price:
                            style.add('BACKGROUND', (col_idx, row_idx), (col_idx, row_idx), colors.lightcoral)
                    except (ValueError, TypeError, AttributeError):
                        pass

        table.setStyle(style)

        elements = [title, table, Spacer(1, 20)]

        # Extract forecast columns from the updated DataFrame starting from index 8 till the end, excluding percentage change
        forecast_columns = df.columns[8:-1]

        # Create individual interactive bar charts for each ticker using Plotly and save them as images
        for ticker in df['Ticker']:
            forecast_values = df[df['Ticker'] == ticker][forecast_columns].dropna(axis=1).transpose()
            forecast_values.columns = [ticker]
            forecast_values = forecast_values.reset_index()
            forecast_values.columns = ['Weeks', 'Forecasted Price']
            company_name = df[df['Ticker'] == ticker]['Company'].values[0]
            fig = px.bar(forecast_values, x='Weeks', y='Forecasted Price', title=f'- {ticker} - {company_name} -',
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
            chart_path = os.path.join(pdf_dir, f"chart_{ticker}.png")
            pio.write_image(fig, chart_path)

            # Add image to PDF
            elements.append(Image(chart_path, width=550, height=350))
            elements.append(Spacer(1, 20))

        doc.build(elements)
        print(f"PDF saved at: {pdf_path}")

        # Clean up chart images
        for ticker in df['Ticker']:
            chart_path = os.path.join(pdf_dir, f"chart_{ticker}.png")
            if os.path.exists(chart_path):
                os.remove(chart_path)

if __name__ == "__main__":
    # Create an instance of the TableGenerate class
    table_gen = TableGenerate()
    df = table_gen.get_dataframe()
    # Truncate company names if longer than 20 characters
    df['Company'] = df['Company'].apply(lambda x: x[:5] + '...' if len(x) > 5 else x)
    # print("\nExtracted DataFrame:\n", df)

    # Retrieve tickers from the DataFrame
    tickers = df['Ticker'].tolist()
    # print(f"\nFound Tickers: {tickers}")

    # Initialize StockPredictor with the tickers
    stock_predictor = StockPredictorTwelveWeeks(tickers)

    # Run forecasts and update the table with weekly means
    updated_df = stock_predictor.add_weekly_means_to_table(df)

    # Print updated DataFrame with weekly means and percentage change
    print("\nUpdated DataFrame with Weekly Means and Percentage:")
    print(tabulate(updated_df, headers='keys', tablefmt='psql'))

    # Save the final table to PDF with charts
    stock_predictor.save_to_pdf(updated_df)

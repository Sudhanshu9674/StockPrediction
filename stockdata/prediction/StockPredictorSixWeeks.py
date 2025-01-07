from datetime import datetime, timedelta
from prophet import Prophet
import yfinance as yf
import pandas as pd
from tabulate import tabulate
from reportlab.lib.pagesizes import letter, landscape
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle
from reportlab.lib import colors
from stockdata.stock_ratio.TableGenerate import TableGenerate


class StockPredictorSixWeeks:
    def __init__(self, tickers):
        self.tickers = tickers

    def forecast_prices(self, ticker):
        periods = ["5y", "3y", "2y"]
        print(f"Fetching data for {ticker}...")

        # Fetch historical data for the ticker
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

        # Prepare data for Prophet: Remove timezone from 'ds'
        stock_data = stock_data.rename(columns={"Date": "ds", "Close": "y"})
        stock_data['ds'] = stock_data['ds'].dt.tz_localize(None)

        # Train the Prophet model
        model = Prophet()
        model.fit(stock_data)

        # Forecast for the next 6 weeks
        future = model.make_future_dataframe(periods=6, freq='W')
        forecast = model.predict(future)

        # Extract the forecast for the next 6 weeks
        forecast_data = forecast[['ds', 'yhat']].tail(6)
        forecast_data['Week'] = forecast_data['ds'].dt.strftime('Week %U')

        return forecast_data.set_index('Week')['yhat'].round(2)

    def generate_next_six_weeks(self):
        """Generate a list of the next 6 weeks dynamically, excluding the current week."""
        today = datetime.today()
        current_week = int(today.strftime('%U'))
        return [f'Week {current_week + i}' for i in range(1, 7)]

    def add_weekly_means_to_table(self, df):
        """Calculate and add weekly means as new columns to the DataFrame."""
        all_weekly_means = pd.DataFrame()

        # Forecast for each ticker and collect weekly means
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
        weeks = self.generate_next_six_weeks()
        for week in weeks:
            if week not in all_weekly_means.columns:
                all_weekly_means[week] = None

        # Sort columns to ensure correct week order
        all_weekly_means = all_weekly_means[['Ticker'] + weeks]

        # Merge the forecast data with the original DataFrame based on 'Ticker'
        final_df = pd.merge(df, all_weekly_means, on='Ticker', how='left').drop_duplicates('Ticker')

        return final_df

    def save_to_pdf(self, df, filename="Predictions_Next_6_Weeks.pdf"):
        pdf_path = "C:/Users/mourn/PycharmProjects/DataScienceLearning/stockdata/pdf_gen/" + filename

        doc = SimpleDocTemplate(pdf_path, pagesize=landscape(letter))
        # Add title to the PDF
        title = Table([['6 Weeks Prediction']], colWidths=[len(df.columns) * 50])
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
            ('FONTSIZE', (0, 0), (-1, -1), 8),  # Adjust font size for fitting
            ('BOTTOMPADDING', (0, 0), (-1, 0), 8),  # Reduce padding for better fit
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 0.25, colors.black),
        ])

        # Highlight cells where predicted price is lower than today's price
        for row_idx, row in enumerate(df.itertuples(index=False), start=1):
            current_price = row[2]  # 'Current Price' is the third column, index 2
            if current_price is not None:
                for col_idx in range(8, len(df.columns)):  # Start from the forecast columns after EPS
                    try:
                        predicted_value = row[col_idx]
                        if pd.notna(predicted_value) and isinstance(predicted_value, (int, float)) and predicted_value < current_price:
                            style.add('BACKGROUND', (col_idx, row_idx), (col_idx, row_idx), colors.lightcoral)
                    except (ValueError, TypeError, AttributeError):
                        pass

        table.setStyle(style)
        doc.build([title, table])
        print(f"PDF saved at: {pdf_path}")


if __name__ == "__main__":
    # Create an instance of the TableGenerate class
    table_gen = TableGenerate()
    df = table_gen.get_dataframe()
    # Truncate company names if longer than 20 characters
    df['Company'] = df['Company'].apply(lambda x: x[:20] + '...' if len(x) > 20 else x)
    print("\nExtracted DataFrame:\n", df)

    # Print the formatted table
    print("\nFormatted Table:\n")
    print(tabulate(df, headers='keys', tablefmt='psql'))

    # Retrieve tickers from the DataFrame
    tickers = df['Ticker'].tolist()
    print(f"\nFound Tickers: {tickers}")

    # Initialize StockPredictor with the tickers
    stock_predictor = StockPredictorSixWeeks(tickers)

    # Run forecasts and update the table with weekly means
    updated_df = stock_predictor.add_weekly_means_to_table(df)

    # Save the final table to PDF
    stock_predictor.save_to_pdf(updated_df)

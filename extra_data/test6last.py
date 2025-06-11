import yfinance as yf
import matplotlib
import requests
from bs4 import BeautifulSoup
import pandas as pd
import numpy as np
import time

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from matplotlib.backends.backend_pdf import PdfPages
from datetime import datetime, timedelta

matplotlib.use('Agg')  # Use a non-interactive backend
import matplotlib.pyplot as plt


# Function to get the S&P 500 stock symbols
def get_sp500_stocks():
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    response = requests.get(url)
    soup = BeautifulSoup(response.content, 'html.parser')
    table = soup.find('table', {'id': 'constituents'})

    sp500_symbols = []
    for row in table.find_all('tr')[1:]:
        symbol = row.find_all('td')[0].text.strip()
        sp500_symbols.append(symbol)

    return sp500_symbols


# Function to scrape stock metrics from Yahoo Finance using BeautifulSoup
def scrape_stock_metrics(stock_symbol):
    url = f"https://finance.yahoo.com/quote/{stock_symbol}/"
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3'}

    try:
        response = requests.get(url, headers=headers)
        if response.status_code != 200:
            raise Exception(f"Error fetching the page: Status code {response.status_code}")

        soup = BeautifulSoup(response.content, 'html.parser')
        metrics = {}

        # Extract Beta
        beta_element = soup.find('span', string='Beta (5Y Monthly)')
        beta_value = beta_element.find_next_sibling('span').text if beta_element else 'N/A'
        metrics['Beta'] = beta_value

        # Extract P/E Ratio
        pe_ratio_element = soup.find('span', string='PE Ratio (TTM)')
        pe_ratio_value = pe_ratio_element.find_next_sibling('span').text if pe_ratio_element else 'N/A'
        metrics['P/E Ratio'] = pe_ratio_value

        # Extract Forward Dividend & Yield
        dividend_yield_element = soup.find('span', title='Forward Dividend & Yield')
        if dividend_yield_element:
            dividend_yield_value = dividend_yield_element.find_next('span', class_='value').text
        else:
            dividend_yield_value = 'N/A'
        metrics['Dividend Yield'] = dividend_yield_value

        return metrics

    except Exception as e:
        print(f"Error retrieving data for {stock_symbol}: {e}")
        return {'P/E Ratio': 'N/A', 'Dividend Yield': 'N/A', 'Beta': 'N/A'}


# Helper function to safely parse numeric values from strings
def parse_float(value):
    try:
        # Remove unwanted characters like commas, parentheses, and extra symbols
        cleaned_value = value.replace(',', '').split()[0]
        return float(cleaned_value)
    except (ValueError, AttributeError):
        return None  # Return None if parsing fails


# Function to calculate simple moving average
def calculate_sma(data, window):
    return data['Close'].rolling(window=window).mean()


# Function to calculate RSI (Relative Strength Index)
def calculate_rsi(data, window=14):
    delta = data['Close'].diff(1)
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)

    avg_gain = gain.rolling(window=window).mean()
    avg_loss = loss.rolling(window=window).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))

    return rsi


# Function to predict stock prices and filter stocks to invest in
def predict_stock_prices(stock_symbols):
    end_date = datetime.now()
    start_date = end_date - timedelta(days=4 * 365)

    pdf_file_name = 'recommended-stocks-report.pdf'  # Name for the single PDF file
    with PdfPages(pdf_file_name) as pdf:
        total_stocks = len(stock_symbols)
        processed_count = 0

        for stock_symbol in stock_symbols:
            processed_count += 1
            print(f"Processing {processed_count}/{total_stocks}: {stock_symbol}")

            try:
                data = yf.download(stock_symbol, start=start_date.strftime('%Y-%m-%d'),
                                   end=end_date.strftime('%Y-%m-%d'))

                # Check if the data is empty or if download failed
                if data.empty:
                    print(f"Warning: No data found for {stock_symbol}. Skipping this stock.")
                    continue

                # Calculate SMA and RSI
                data['SMA_50'] = calculate_sma(data, 50)
                data['RSI'] = calculate_rsi(data)

                # Train RandomForestRegressor model for stock price prediction
                data['Date'] = (data.index.astype(np.int64) // 10 ** 9)
                X = data[['Date', 'SMA_50', 'RSI']].dropna().values
                y = data['Close'].loc[data[['Date', 'SMA_50', 'RSI']].dropna().index].values

                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                model = RandomForestRegressor(n_estimators=100, random_state=42)
                model.fit(X_train, y_train)
                predicted_prices = model.predict(X_test)

                # Scrape stock metrics
                metrics = scrape_stock_metrics(stock_symbol)
                latest_price = data['Close'].iloc[-1] if not data.empty else 'N/A'
                predicted_price = model.predict(X[-1].reshape(1, -1))[0] if len(X) > 0 else 'N/A'

                # Parse scraped metrics into numerical values
                pe_ratio = parse_float(metrics['P/E Ratio'])
                dividend_yield = parse_float(metrics['Dividend Yield'])
                beta = parse_float(metrics['Beta'])

                # Determine buy/sell signal using multiple criteria
                recommendation = ""
                if isinstance(predicted_price, float) and isinstance(latest_price, float):
                    if (predicted_price > latest_price and
                            pe_ratio is not None and pe_ratio < 20 and
                            dividend_yield is not None and dividend_yield > 2 and
                            beta is not None and beta < 1.5 and
                            data['RSI'].iloc[-1] < 70):
                        recommendation = "Good time to invest!"

                # Only save the stock in the PDF if it is a good time to invest
                if recommendation == "Good time to invest!":
                    # Prepare the investment analysis text
                    analysis_text = f'Analysis of {stock_symbol}:\n'
                    analysis_text += f'Latest Closing Price: ${latest_price:.2f}\n' if latest_price != 'N/A' else 'Latest Closing Price: N/A\n'
                    analysis_text += f'Predicted Price for Latest Date: ${predicted_price:.2f}\n' if predicted_price != 'N/A' else 'Predicted Price: N/A\n'
                    analysis_text += f'P/E Ratio: {metrics["P/E Ratio"]}\n'
                    analysis_text += f'Dividend Yield: {dividend_yield:.2f}%\n' if dividend_yield is not None else 'Dividend Yield: N/A\n'
                    analysis_text += f'Beta: {metrics["Beta"]}\n\n'
                    analysis_text += "Recommendation: Good time to invest! 💰\n"

                    # Plot and save analysis to the PDF
                    plt.figure(figsize=(10, 5))
                    plt.text(0.1, 0.5, analysis_text, fontsize=12)
                    plt.axis('off')
                    pdf.savefig()
                    plt.close()

            except Exception as e:
                print(f"Error processing {stock_symbol} ({processed_count}/{total_stocks}): {e}")

    print(f'Document generated as {pdf_file_name} with recommended stocks for investment!')


if __name__ == '__main__':
    # Get all S&P 500 stock symbols
    sp500_symbols = get_sp500_stocks()

    # Predict stock prices and save only recommended stocks
    predict_stock_prices(sp500_symbols)

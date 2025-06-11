import yfinance as yf
import time

def get_stock_data_with_delay(tickers):
    for ticker_symbol in tickers:
        ticker = yf.Ticker(ticker_symbol)
        try:
            stock_data = ticker.history(period='max')
            print(f"Successfully retrieved data for {ticker_symbol}")
            # Do something with stock_data (e.g., save to file)
        except Exception as e:
            print(f"Error retrieving data for {ticker_symbol}: {e}")
        time.sleep(2)  # Wait 2 seconds before the next request

if __name__ == '__main__':
    tickers = ['AAPL', 'GOOG', 'MSFT']  # Example list of stock tickers
    get_stock_data_with_delay(tickers)
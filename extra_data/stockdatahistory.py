import yfinance as yf

# Define the stock symbol
ticker = "BRK-B"

# Fetch historical data with a shorter date range
aapl_data = yf.download(ticker, start="2022-01-01", end="2023-01-01")

# Display the data
print(aapl_data.head())

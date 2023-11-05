import yfinance as yf

ticker = yf.Ticker("AAPL")
data = ticker.history(period="1d")
print(f"Stock Data for: {ticker.info['longName']} - '")
print(data)

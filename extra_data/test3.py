from pytrends.request import TrendReq

# Create a pytrends object
pytrends = TrendReq()

# Build the payload for the request
kw_list = ["AAPL"]
pytrends.build_payload(kw_list, cat=7, timeframe='2020-01-01 2023-11-02', geo='', gprop='')

# Get interest over time data
try:
    df = pytrends.interest_over_time()
    print(df)
except Exception as e:
    print(f"An error occurred: {e}")

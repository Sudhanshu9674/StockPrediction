import os
from alpha_vantage.timeseries import TimeSeries
import pandas as pd


class StockName:

    @classmethod
    def get_stock_name(cls, symbol):
        # api_key = os.environ.get('ALPHA_VANTAGE_API_KEY')
        api_key = "60QCPMPO5E7JTSP4"
        if not api_key:
            raise ValueError("API key not found in environment variable 'ALPHA_VANTAGE_API_KEY'")

        ts = TimeSeries(key=api_key)
        try:
            data, meta_data = ts.get_symbol_search(symbol)
            if not data.empty:
                stock_name = data.iloc[0]['2. name']
                return stock_name
            else:
                return "Stock symbol not found or invalid."
        except Exception as e:
            return f"An error occurred: {e}"


# Example usage:
symbol = 'AAPL'  # Apple Inc.
stock_name = StockName.get_stock_name(symbol)
print(f'The stock name for symbol "{symbol}" is: {stock_name}')

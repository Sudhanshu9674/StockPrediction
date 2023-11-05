import requests
from bs4 import BeautifulSoup


class StockName:

    @classmethod
    def get_stock_name(cls, stockSymbol):
        url = f'https://finance.yahoo.com/quote/{stockSymbol}'
        response = requests.get(url)

        if response.status_code == 200:
            soup = BeautifulSoup(response.content, 'html.parser')
            name_tag = soup.find('h1', {'class': 'D(ib)'})
            if name_tag:
                name_text = name_tag.text.split(' (')[0]  # Split to remove the stock symbol from the name
                return name_text
            else:
                return "Stock name tag not found."
        else:
            return f"HTTP error occurred: {response.status_code}"

#
# # Example usage:
# symbol = 'AAPL'  # Apple Inc.
# stock_name = StockName.get_stock_name(symbol)
# print(f'The stock name for symbol "{symbol}" is: {stock_name}')

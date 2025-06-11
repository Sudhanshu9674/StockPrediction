import requests
from bs4 import BeautifulSoup
import re
import yfinance as yf


class StockName:
    @staticmethod
    def stock_name(stock_symbol):
        # Attempt to get stock name using yfinance first
        try:
            ticker = yf.Ticker(stock_symbol)
            name_stock = ticker.info.get('longName', None)
            if name_stock:
                print('This is the stock name (yfinance):', name_stock)
                return name_stock
        except Exception as e:
            print(f"Error fetching stock name using yfinance for {stock_symbol}: {e}")

        # If yfinance fails, fall back to web scraping
        print("Falling back to web scraping...")
        try:
            # Build the Yahoo Finance URL using the stock symbol
            url = f"https://finance.yahoo.com/quote/{stock_symbol}"

            # Add headers to mimic a browser request
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/113.0.0.0 Safari/537.36'
            }

            # Fetch the webpage
            response = requests.get(url, headers=headers)
            response.raise_for_status()

            # Parse the page content
            soup = BeautifulSoup(response.content, 'html.parser')

            # Locate the stock name using an h1 tag with dynamic class matching
            stock_name_element = soup.find('h1', class_=re.compile(r'^yf-'))
            if stock_name_element:
                full_text = stock_name_element.get_text(strip=True)
                # Extract only the company name part before "(" and remove the dot
                name_stock = full_text.split('(')[0].replace('.', '').strip()
                print('This is the stock name:', name_stock)
                return name_stock
            else:
                print("Stock name element not found in web scraping.")
                return None
        except Exception as e:
            print(f"Error fetching stock name from Yahoo Finance website for {stock_symbol}: {e}")
            return None


# Example usage
stock_name = StockName.stock_name("WMT")
print(stock_name)

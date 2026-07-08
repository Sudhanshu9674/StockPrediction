import re
import sys
import time
from pathlib import Path

import requests
import yfinance as yf
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from logging_config import get_logger

logger = get_logger(__name__)

_REQUEST_TIMEOUT_SECONDS = 10

class StockName:
    @classmethod
    def get_stock_name(cls, stock_symbol):
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/113.0.0.0 Safari/537.36'
        }

        def fetch_with_retries(source_name, fetch_function, retries=2, delay=1):
            """Retries fetching data a specified number of times."""
            for attempt in range(1, retries + 1):
                try:
                    return fetch_function()
                except Exception as e:
                    logger.warning(
                        "Error on attempt %s from %s for %s: %s",
                        attempt,
                        source_name,
                        stock_symbol,
                        e,
                    )
                    if attempt < retries:
                        logger.info(
                            "Retrying %s for %s in %s seconds.",
                            source_name,
                            stock_symbol,
                            delay,
                        )
                        time.sleep(delay)
            return None

        # Step 1: Fetch stock name from NASDAQ
        def fetch_nasdaq():
            nasdaq_url = f"https://www.nasdaq.com/market-activity/stocks/{stock_symbol.lower()}"
            response = requests.get(nasdaq_url, headers=headers, timeout=_REQUEST_TIMEOUT_SECONDS)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'html.parser')
            # Locate the stock name using the updated class
            stock_name_element = soup.find('h1', class_=re.compile(r'-heading$'))
            if stock_name_element:
                full_text = stock_name_element.get_text(strip=True)
                return full_text.split('(')[0].rstrip()
            raise ValueError("Stock name not found on NASDAQ")

        stock_name = fetch_with_retries("NASDAQ", fetch_nasdaq)
        if stock_name:
            # print(f"Fetched stock name (NASDAQ): {stock_name}")
            pass
        # Step 2: Fetch stock name from Yahoo Finance via web scraping
        if not stock_name:
            def fetch_yahoo():
                yahoo_url = f"https://finance.yahoo.com/quote/{stock_symbol}"
                response = requests.get(yahoo_url, headers=headers, timeout=_REQUEST_TIMEOUT_SECONDS)
                response.raise_for_status()
                soup = BeautifulSoup(response.content, 'html.parser')
                stock_name_element = soup.find('h1', class_=re.compile(r'^yf-'))
                if stock_name_element:
                    full_text = stock_name_element.get_text(strip=True)
                    return full_text.split('(')[0].rstrip()
                raise ValueError("Stock name not found on Yahoo Finance")

            stock_name = fetch_with_retries("Yahoo Finance", fetch_yahoo)
            if stock_name:
                # print(f"Fetched stock name (Yahoo): {stock_name}")
                pass

        # Step 3: Fetch stock name using yfinance
        if not stock_name:
            def fetch_yfinance():
                ticker = yf.Ticker(stock_symbol)
                name_stock = ticker.info.get('longName')
                if name_stock:
                    return name_stock
                raise ValueError("Stock name not found using yfinance")

            stock_name = fetch_with_retries("yfinance", fetch_yfinance)
            if stock_name:
                # print(f"Fetched stock name (yfinance): {stock_name}")
                pass

        # Remove unnecessary descriptors and trailing dots to finalize stock name
        if stock_name:
            stock_name = re.sub(r'\s+(Common Stock|Preferred Stock|Class.*)$', '', stock_name, flags=re.IGNORECASE)  # Remove descriptors
            stock_name = stock_name.rstrip('.')  # Remove any trailing dots
            return stock_name

        # If all methods fail, return None
        logger.warning("Unable to fetch stock name from any source for %s.", stock_symbol)
        return None

# # Example usage:
# symbol = 'BIP'
# stock_name = StockName.get_stock_name(symbol)
# # Uncomment below to print the stock name
# print(f'The stock name for symbol \"{symbol}\" is: {stock_name}')

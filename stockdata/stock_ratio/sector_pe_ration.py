import requests
from bs4 import BeautifulSoup
import pandas as pd
from io import StringIO
import yfinance as yf
import logging
from tenacity import retry, stop_after_attempt, wait_fixed

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SectorDataFetcher:
    def __init__(self, url_sector='https://finviz.com/groups.ashx?g=sector&v=120&o=-pe'):
        self.url_sector = url_sector

    @retry(stop=stop_after_attempt(3), wait=wait_fixed(1))
    def _get_sector_data(self, sector):  # Retry mechanism added
        try:
            response = requests.get(self.url_sector, headers={'User-Agent': 'Mozilla/5.0'}, timeout=10)
            response.raise_for_status()  # Check for valid response
            logger.info(f'Received response with status code: {response.status_code}')
        except requests.RequestException as e:
            logger.error(f'Failed to retrieve the page: {e}')
            raise  # Reraise the exception to be caught by the retry decorator

        soup = BeautifulSoup(response.content, 'html.parser')
        fv_container = soup.find(class_='fv-container')

        if fv_container:
            tables = fv_container.find_all('table')
            data_table = tables[2]
            df = pd.read_html(StringIO(str(data_table)))[0]
            logger.info(f'Successfully parsed data table for sector: {sector}')
        else:
            logger.error('fv-container class not found')
            return None

        sector_data = df[df['Name'].str.contains(sector, case=False)]
        if not sector_data.empty:
            pe_ratio = sector_data['P/E'].values[0]
            return pe_ratio
        else:
            logger.error(f'Sector name {sector} not found')
            return None

    @staticmethod
    def _get_sector(stock_symbol):
        url = f"https://finance.yahoo.com/quote/{stock_symbol}/profile?p={stock_symbol}"
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3"}
        try:
            response = requests.get(url, headers=headers)
            soup = BeautifulSoup(response.content, 'html.parser')
            sector_line = soup.find_all('span', {'class': 'Fw(600)'})[1]  # The sector is found in the second span with class 'Fw(600)'
            sector = sector_line.text if sector_line else "Sector information not found"
            logger.info(f'This is sector: {sector}')

            if sector == 'Financial Services':
                return 'Financial'
            else:
                return sector
        except Exception as e:
            logger.error(f"Error: {e}")
            return None  # Return None in case of an error


    def stock_sector_ratio(self, stock_symbol):
        stock_sector = self._get_sector(stock_symbol)
        if stock_sector:
            stock_sector_ratio = self._get_sector_data(stock_sector)
            if stock_sector_ratio is not None:
                logger.info(f'Successfully retrieved stock sector ratio for stock symbol: {stock_symbol}')
                return float(stock_sector_ratio)
        logger.error(f'Failed to retrieve stock sector ratio for stock symbol: {stock_symbol}')
        return None

# # Example usage:
# if __name__ == "__main__":
#     stock_name = 'AAPL'
#     sector_fetcher = SectorDataFetcher()
#     sector_ratio = sector_fetcher.stock_sector_ratio(stock_name)
#     print(f"The P/E ratio for {stock_name} is {sector_ratio}")

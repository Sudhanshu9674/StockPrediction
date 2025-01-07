import requests
import logging
import re
from lxml import html

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SectorDataFetcher:
    @staticmethod
    def _get_sector(stock_symbol):
        url = f"https://stockanalysis.com/stocks/{stock_symbol}/"
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3"
        }
        try:
            response = requests.get(url, headers=headers)
            tree = html.fromstring(response.content)

            # Use the provided XPath to locate the sector information
            sector = tree.xpath("//div[@class='mt-3 grid grid-cols-2 gap-3']/div[contains(.,'Sector')]/a/text()")
            sector = sector[0].strip() if sector else "Sector information not found"

            # logger.info(f'This is sector: {sector}')
            return sector
        except Exception as e:
            logger.error(f"Error: {e}")
            return None  # Return None in case of an error

    @staticmethod
    def stock_sector_ratio(stock_symbol):
        # Always fetch the sector using _get_sector
        sector = SectorDataFetcher._get_sector(stock_symbol)
        if not sector or sector == "Sector information not found":
            logger.error("Sector information not found. Cannot fetch sector ratio.")
            return None

        url = f"https://stockanalysis.com/stocks/sector/{sector.lower()}/"
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3"
        }
        try:
            response = requests.get(url, headers=headers)
            tree = html.fromstring(response.content)

            # Locate the value using the CSS selector `.my-6 > div:nth-of-type(4)`
            value = tree.cssselect(".my-6 > div:nth-of-type(4)")
            ratio = value[0].text_content().strip() if value else "Value not found"

            # Extract numeric value (e.g., 49.22) using regex
            numeric_value = re.search(r"\d+(\.\d+)?", ratio)
            numeric_ratio = numeric_value.group(0) if numeric_value else "Numeric value not found"

            # logger.info(f"Sector ratio for {sector}: {numeric_ratio}")
            return float(numeric_ratio)
        except Exception as e:
            logger.error(f"Error: {e}")
            return None  # Return None in case of an error

#
# # Example test
# stock_symbol = "AAPL"
# ratio = SectorDataFetcher.stock_sector_ratio(stock_symbol)
# print(f"Sector ratio for: {SectorDataFetcher._get_sector(stock_symbol)} - {stock_symbol}: {ratio}")

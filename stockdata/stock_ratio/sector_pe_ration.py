import requests
import logging
import re
from lxml import html

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SectorDataFetcher:
    @staticmethod
    def _convert_ticker_for_stockanalysis(stock_symbol):
        """Convert ticker symbols from yfinance format to stockanalysis.com format"""
        # Convert from yfinance format (BRK-B) to stockanalysis.com format (BRK.B)
        return stock_symbol.replace('-', '.')

    @staticmethod
    def _get_sector(stock_symbol):
        # Convert ticker format for stockanalysis.com
        sa_ticker = SectorDataFetcher._convert_ticker_for_stockanalysis(stock_symbol)

        url = f"https://stockanalysis.com/stocks/{sa_ticker}/"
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

        # Format the sector for the URL - replace spaces with hyphens and lowercase
        formatted_sector = sector.lower().replace(' ', '-')
        url = f"https://stockanalysis.com/stocks/sector/{formatted_sector}/"

        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3"
        }
        try:
            logger.info(f"Fetching sector P/E ratio from: {url}")
            response = requests.get(url, headers=headers)

            # Check if the response was successful
            if response.status_code != 200:
                logger.error(f"Failed to fetch data: HTTP {response.status_code}")
                return None

            tree = html.fromstring(response.content)

            # Try multiple selectors to find the P/E ratio
            selectors = [
                ".my-6 > div:nth-of-type(4)",  # Original selector
                "div[data-test='pe-ratio']",    # Try a more specific selector
                "div.flex.items-center:contains('P/E')",  # Common pattern on the site
                "div:contains('P/E Ratio')",    # Look for text content
                ".sector-data div:contains('P/E')"  # Another possible location
            ]

            ratio = "Value not found"
            for selector in selectors:
                try:
                    elements = tree.cssselect(selector)
                    if elements:
                        ratio = elements[0].text_content().strip()
                        logger.info(f"Found ratio with selector '{selector}': {ratio}")
                        break
                except Exception as selector_error:
                    logger.debug(f"Selector '{selector}' failed: {selector_error}")

            # If still not found, try a more general approach
            if ratio == "Value not found":
                # Look for any element containing "P/E" and a number
                for element in tree.cssselect('div'):
                    text = element.text_content()
                    if 'P/E' in text and re.search(r'\d+(\.\d+)?', text):
                        ratio = text
                        logger.info(f"Found P/E ratio using general search: {ratio}")
                        break

            # Extract numeric value (e.g., 49.22) using regex
            numeric_value = re.search(r"\d+(\.\d+)?", ratio)
            numeric_ratio = numeric_value.group(0) if numeric_value else "Numeric value not found"

            if numeric_ratio == "Numeric value not found":
                logger.error(f"Could not extract numeric value from ratio: {ratio}")
                return None

            logger.info(f"Sector ratio for {sector}: {numeric_ratio}")
            return float(numeric_ratio)
        except Exception as e:
            logger.error(f"Error: {e}")
            return None  # Return None in case of an error

# # Example test
# stock_symbol = "BIP"
# ratio = SectorDataFetcher.stock_sector_ratio(stock_symbol)
# print(f"Sector ratio for: {SectorDataFetcher._get_sector(stock_symbol)} - {stock_symbol}: {ratio}")

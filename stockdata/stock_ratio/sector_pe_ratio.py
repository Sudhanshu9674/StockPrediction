import re
import sys
from functools import lru_cache
from pathlib import Path

import requests
from lxml import html

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from logging_config import get_logger

logger = get_logger(__name__)

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}
_TIMEOUT = 15


class SectorDataFetcher:
    @staticmethod
    def _convert_ticker_for_stockanalysis(stock_symbol: str) -> str:
        """Convert yfinance format (BRK-B) to stockanalysis.com format (BRK.B)."""
        return stock_symbol.replace('-', '.')

    @staticmethod
    @lru_cache(maxsize=256)
    def _get_sector(stock_symbol: str) -> str | None:
        sa_ticker = SectorDataFetcher._convert_ticker_for_stockanalysis(stock_symbol)
        url = f"https://stockanalysis.com/stocks/{sa_ticker}/"
        try:
            response = requests.get(url, headers=_HEADERS, timeout=_TIMEOUT)
            response.raise_for_status()
            tree = html.fromstring(response.content)
            sector = tree.xpath(
                "//div[@class='mt-3 grid grid-cols-2 gap-3']/div[contains(.,'Sector')]/a/text()"
            )
            return sector[0].strip() if sector else None
        except Exception as e:
            logger.error(f"Error fetching sector for {stock_symbol}: {e}")
            return None

    @staticmethod
    @lru_cache(maxsize=64)
    def _fetch_sector_pe(sector: str) -> float | None:
        formatted_sector = sector.lower().replace(' ', '-')
        url = f"https://stockanalysis.com/stocks/sector/{formatted_sector}/"
        try:
            logger.info(f"Fetching sector P/E ratio from: {url}")
            response = requests.get(url, headers=_HEADERS, timeout=_TIMEOUT)
            if response.status_code != 200:
                logger.error(f"Failed to fetch sector data: HTTP {response.status_code}")
                return None

            tree = html.fromstring(response.content)

            selectors = [
                ".my-6 > div:nth-of-type(4)",
                "div[data-test='pe-ratio']",
            ]
            ratio_text = None
            for selector in selectors:
                try:
                    elements = tree.cssselect(selector)
                    if elements:
                        ratio_text = elements[0].text_content().strip()
                        break
                except Exception:
                    pass

            # General fallback: find any div containing "P/E" and a number
            if not ratio_text:
                for element in tree.cssselect('div'):
                    text = element.text_content()
                    if 'P/E' in text and re.search(r'\d+(\.\d+)?', text):
                        ratio_text = text
                        break

            if not ratio_text:
                logger.error(f"Could not find P/E ratio for sector: {sector}")
                return None

            match = re.search(r"\d+(\.\d+)?", ratio_text)
            if not match:
                logger.error(f"Could not extract numeric value from: {ratio_text}")
                return None

            return float(match.group(0))
        except Exception as e:
            logger.error(f"Error fetching sector P/E for {sector}: {e}")
            return None

    @staticmethod
    def stock_sector_ratio(stock_symbol: str) -> float | None:
        sector = SectorDataFetcher._get_sector(stock_symbol)
        if not sector:
            logger.error(f"Sector not found for {stock_symbol}.")
            return None
        return SectorDataFetcher._fetch_sector_pe(sector)

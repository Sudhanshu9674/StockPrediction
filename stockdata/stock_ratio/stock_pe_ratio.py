import re
import json
import sys
from pathlib import Path

import requests
import yfinance as yf
from bs4 import BeautifulSoup
from tenacity import retry, stop_after_attempt, wait_fixed

from .stock_name import StockName

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from logging_config import get_logger

logger = get_logger(__name__)


class PERatioGenerator:
    def __init__(self, stock_symbols, name_mapping_file=None):
        self.stock_symbols = stock_symbols
        self.name_mapping = self.load_name_mapping(name_mapping_file)
        self._yf_info_cache: dict = {}

    @staticmethod
    def load_name_mapping(file_path):
        """Load name mapping from a JSON file."""
        try:
            with open(file_path, mode='r') as json_file:
                return json.load(json_file)
        except Exception as e:
            logger.warning(f"Error loading name mapping from {file_path}: {e}")
            return {}

    def remove_company_suffix(self, modify_stock_name):
        """Remove suffix from company names based on name mapping."""
        if modify_stock_name in self.name_mapping.values():
            return modify_stock_name

        for pattern, abbreviation in self.name_mapping.items():
            if re.match(pattern, modify_stock_name, re.IGNORECASE):
                return abbreviation

        modify_stock_name = re.sub(r"(?<!\s)&(?! )", "", modify_stock_name)
        modify_stock_name = re.sub(r"\s&\s", " and ", modify_stock_name)
        modify_stock_name = re.sub(r"\.com", "", modify_stock_name, flags=re.IGNORECASE)
        pattern = re.compile(r"\s*(?:, Inc|Inc|Inc\.|Corporation|Company|Technologies"
                             r"|Markets|Corp|Incorporated|Systems|plc|'s|International Inc|Holdings"
                             r"|Communications Inc)\b", re.IGNORECASE)
        modified_string = re.sub(pattern, '', modify_stock_name)
        modified_string = re.sub(r"\.+$", '', modified_string)
        modified_string = modified_string.lower()
        modified_string = modified_string.replace(' ', '-').replace('the-', '')
        modified_string = re.sub('jpmorgan-chase-and-co', 'jp-morgan-chase', modified_string)
        modified_string = re.sub(r'block', 'square', modified_string)
        modified_string = re.sub(r'unitedhealth-group', 'united-health', modified_string)
        modified_string = re.sub(r'hartford-financial-services-group', 'the-hartford', modified_string)
        modified_string = re.sub(r'alphabet', 'alphabet-google', modified_string)
        return modified_string

    @staticmethod
    @retry(stop=stop_after_attempt(3), wait=wait_fixed(1))
    def fetch_data(url, element_class):
        logger.debug(f"Fetching data from URL: {url}")
        try:
            response = requests.get(url, timeout=15)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'html.parser')
            span_element = soup.find("span", class_=element_class)
            if span_element:
                value = span_element.text.strip().replace(',', '').replace('$', '')
                return float(value)
            else:
                logger.debug(f"Element with class '{element_class}' not found at {url}.")
                return None
        except requests.exceptions.RequestException as e:
            logger.error(f"Error fetching data from {url}: {e}")
            raise

    @classmethod
    def get_pe_ratio(cls, modified_stock_name):
        url = f'https://companiesmarketcap.com/{modified_stock_name}/pe-ratio/'
        return cls.fetch_data(url, "background-ya")

    @classmethod
    def get_eps(cls, modified_stock_name):
        url = f'https://companiesmarketcap.com/{modified_stock_name}/eps/'
        return cls.fetch_data(url, "background-ya")

    def _yf_info(self, stock_symbol: str) -> dict:
        """Fetch yfinance info dict (cached per instance), returning {} on any failure."""
        if stock_symbol in self._yf_info_cache:
            return self._yf_info_cache[stock_symbol]
        try:
            info = yf.Ticker(stock_symbol).info
            result = info if isinstance(info, dict) else {}
        except Exception as e:
            logger.debug(f"yfinance info unavailable for {stock_symbol}: {e}")
            result = {}
        self._yf_info_cache[stock_symbol] = result
        return result

    def pe_ratio_generator(self, stock_symbol):
        # Try yfinance first (fast, no scraping)
        info = self._yf_info(stock_symbol)
        yf_pe = info.get("trailingPE") or info.get("forwardPE")
        if yf_pe is not None:
            try:
                return round(float(yf_pe), 2)
            except (ValueError, TypeError):
                pass

        # Fallback to web scraping
        try:
            stock_original_name = StockName.get_stock_name(stock_symbol)
            modified_stock_name = (
                self.name_mapping.get(stock_original_name, stock_original_name)
                if stock_original_name in self.name_mapping.values()
                else self.remove_company_suffix(stock_original_name)
            )
            pe_ratio = self.get_pe_ratio(modified_stock_name)
            return pe_ratio if pe_ratio is not None else "P/E ratio not found"
        except Exception as e:
            logger.error(f"Error generating P/E ratio for {stock_symbol}: {e}")
            return "Error"

    def eps_generator(self, stock_symbol):
        # Try yfinance first (fast, no scraping)
        info = self._yf_info(stock_symbol)
        yf_eps = info.get("trailingEps")
        if yf_eps is not None:
            try:
                return round(float(yf_eps), 2)
            except (ValueError, TypeError):
                pass

        # Fallback to web scraping
        try:
            stock_original_name = StockName.get_stock_name(stock_symbol)
            modified_stock_name = (
                self.name_mapping.get(stock_original_name, stock_original_name)
                if stock_original_name in self.name_mapping.values()
                else self.remove_company_suffix(stock_original_name)
            )
            eps_value = self.get_eps(modified_stock_name)
            return eps_value if eps_value is not None else "EPS not found"
        except Exception as e:
            logger.error(f"Error generating EPS for {stock_symbol}: {e}")
            return "Error"

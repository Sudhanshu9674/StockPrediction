import requests
from bs4 import BeautifulSoup
import re
from tenacity import retry, stop_after_attempt, wait_fixed
import json
# from stock_name import StockName
from .stock_name import StockName  # Importing the StockName class

class PERatioGenerator:
    def __init__(self, stock_symbols, name_mapping_file=None):
        self.stock_symbols = stock_symbols
        self.name_mapping = self.load_name_mapping(name_mapping_file)

    @staticmethod
    def load_name_mapping(file_path):
        """
        Load name mapping from a JSON file.
        :param file_path: Path to the name mapping file
        :return: Dictionary with pattern-abbreviation pairs
        """
        try:
            with open(file_path, mode='r') as json_file:
                return json.load(json_file)
        except Exception as e:
            print(f"Error loading name mapping from {file_path}: {e}")
            return {}

    def remove_company_suffix(self, modify_stock_name):
        """
        Remove suffix from company names based on name mapping.
        """
        if modify_stock_name in self.name_mapping.values():
            return modify_stock_name  # Skip modification if it exists in name mapping

        for pattern, abbreviation in self.name_mapping.items():
            if re.match(pattern, modify_stock_name, re.IGNORECASE):
                return abbreviation

        # Apply suffix removal logic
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

    @retry(stop=stop_after_attempt(3), wait=wait_fixed(1))
    @staticmethod
    def fetch_data(url, element_class):
        print(f"Fetching data from URL: {url}")
        try:
            response = requests.get(url)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'html.parser')
            span_element = soup.find("span", class_=element_class)
            if span_element:
                value = span_element.text.strip().replace(',', '').replace('$', '')
                return float(value)
            else:
                print(f"Element with class '{element_class}' not found.")
                return None
        except requests.exceptions.RequestException as e:
            print(f"Error fetching data from {url}: {e}")
            raise

    @classmethod
    def get_pe_ratio(cls, modified_stock_name):
        url = f'https://companiesmarketcap.com/{modified_stock_name}/pe-ratio/'
        return cls.fetch_data(url, "background-ya")

    @classmethod
    def get_eps(cls, modified_stock_name):
        url = f'https://companiesmarketcap.com/{modified_stock_name}/eps/'
        return cls.fetch_data(url, "background-ya")

    def pe_ratio_generator(self, stock_symbol):
        try:
            stock_original_name = StockName.get_stock_name(stock_symbol)
            # Check if the name exists in name mapping
            modified_stock_name = (
                self.name_mapping.get(stock_original_name, stock_original_name)
                if stock_original_name in self.name_mapping.values()
                else self.remove_company_suffix(stock_original_name)
            )
            pe_ratio = self.get_pe_ratio(modified_stock_name)
            return pe_ratio if pe_ratio is not None else "P/E ratio not found"
        except Exception as e:
            print(f"Error generating P/E ratio for {stock_symbol}: {e}")
            return "Error"

    def eps_generator(self, stock_symbol):
        try:
            stock_original_name = StockName.get_stock_name(stock_symbol)
            # Check if the name exists in name mapping
            modified_stock_name = (
                self.name_mapping.get(stock_original_name, stock_original_name)
                if stock_original_name in self.name_mapping.values()
                else self.remove_company_suffix(stock_original_name)
            )
            eps_value = self.get_eps(modified_stock_name)
            return eps_value if eps_value is not None else "EPS not found"
        except Exception as e:
            print(f"Error generating EPS for {stock_symbol}: {e}")
            return "Error"

#
# # Example usage
# if __name__ == "__main__":
#     # Path to the JSON file
#     mapping_file = r'C:\Users\mourn\PycharmProjects\DataScienceLearning\stockdata\stock_ratio\jsonData\name_mapping.json'
#     generator = PERatioGenerator(stock_symbols=[], name_mapping_file=mapping_file)
#     stock_symbol = 'LOW'
#     eps = generator.eps_generator(stock_symbol)
#     pe_ratio = generator.pe_ratio_generator(stock_symbol)
#     print(f'{stock_symbol} - EPS: {eps}, P/E Ratio: {pe_ratio}')

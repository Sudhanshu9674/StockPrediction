import yfinance as yf
import requests
from bs4 import BeautifulSoup
import re
from tenacity import retry, stop_after_attempt, wait_fixed
from stock_ratio.stock_name import StockName

class PERatioGenerator:
    def __init__(self, stock_symbols):
        self.stock_symbols = stock_symbols

    @staticmethod
    def stock_name(stock_symbol):
        ticker = yf.Ticker(stock_symbol)
        # name_stock = ticker.info['longName']
        name_stock = StockName.get_stock_name(stock_symbol)
        print('this is named Stock: ', name_stock)
        return name_stock

    @retry(stop=stop_after_attempt(3), wait=wait_fixed(1))
    @staticmethod
    def get_pe_ratio(stock_name_pe_ratio):
        url = f'https://companiesmarketcap.com/{stock_name_pe_ratio}/pe-ratio/'
        try:
            response = requests.get(url)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'html.parser')
            span_element = soup.find("span", class_="background-ya")
            if span_element:
                pe_ratio = float(span_element.text.strip())
                return pe_ratio
            else:
                print("Could not find the P/E ratio on the page.")
                return None
        except requests.exceptions.RequestException as e:
            print(f"An error occurred: {e}")
            raise  # re-raise the exception to trigger retry

    @staticmethod
    def remove_company_suffix(modify_stock_name):
        modify_stock_name = re.sub(r"(?<!\s)&(?! )", "", modify_stock_name)
        modify_stock_name = re.sub(r"\s&\s", " and ", modify_stock_name)
        modify_stock_name = re.sub(r"\.com", "", modify_stock_name, flags=re.IGNORECASE)
        pattern = re.compile(r"\s*(?:, Inc|Inc|Inc\.|Corporation|Company|Technologies|Markets|Corp)\b", re.IGNORECASE)
        modified_string = re.sub(pattern, '', modify_stock_name)
        modified_string = re.sub(r"\.+$", '', modified_string)
        modified_string = modified_string.lower()
        modified_string = modified_string.replace(' ', '-').replace('the-', '')
        modified_string = re.sub('jpmorgan-chase-and-co', 'jp-morgan-chase', modified_string)
        modified_string = re.sub(r'block', 'square', modified_string)
        return modified_string

    @retry(stop=stop_after_attempt(3), wait=wait_fixed(1))
    @staticmethod
    def get_eps(stock_name_pe_ratio):
        url = f'https://companiesmarketcap.com/{stock_name_pe_ratio}/eps/'
        try:
            response = requests.get(url)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'html.parser')
            span_element = soup.find("span", class_="background-ya")
            if span_element:
                # Remove the dollar sign before converting to float
                eps_value = span_element.text.strip().replace('$', '')
                eps_float = float(eps_value)
                return eps_float
            else:
                print("Could not find the EPS on the page.")
                return None
        except requests.exceptions.RequestException as e:
            print(f"An error occurred: {e}")
            raise  # re-raise the exception to trigger retry

    @classmethod
    def pe_ratio_generator(self, stock_symbol):
        stock_original_name = self.stock_name(stock_symbol)
        modified_stock_name = self.remove_company_suffix(stock_original_name)
        pe_ratio_for_stock = self.get_pe_ratio(modified_stock_name)
        return float(pe_ratio_for_stock)

    @classmethod
    def eps_generator(self, stock_symbol):
        stock_original_name = self.stock_name(stock_symbol)
        modified_stock_name = self.remove_company_suffix(stock_original_name)
        stock_eps = self.get_eps(modified_stock_name)
        return float(stock_eps)
#
# if __name__ == "__main__":
#     # Create an instance of the PERatioGenerator class
#     # Assuming stock_symbols is an iterable like a list, if not you can pass an empty list or None
#     pe_ratio_generator = PERatioGenerator(stock_symbols=[])
#
#     # Call the eps_generator method on the instance, passing in a stock symbol
#     # Replace 'AAPL' with the stock symbol of your choice
#     stock_symbol = 'AAPL'
#     eps_value = pe_ratio_generator.eps_generator(stock_symbol)
#
#     # Print the result
#     print(f'The EPS value for {stock_symbol} is {eps_value}')

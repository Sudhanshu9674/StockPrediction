import requests
from bs4 import BeautifulSoup
import json
from typing import Optional, Dict, Any

# Constants
BASE_URL = "https://stockanalysis.com/stocks/{ticker}/statistics/"

def fetch_financial_data(ticker: str) -> Dict[str, Any]:
    """
    Fetches financial data for the given stock ticker.

    :param ticker: Stock ticker symbol (e.g., "PG" for Procter & Gamble)
    :return: Dictionary containing financial data or error message
    """
    url = BASE_URL.format(ticker=ticker)
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }
    try:
        response = requests.get(url, headers=headers)
        response.raise_for_status()

        # Debug: Print the response content
        print(response.text)  # Check if the response contains the expected data

        soup = BeautifulSoup(response.text, 'html.parser')

        data = {
            "revenue": fetch_value(soup, "td:-soup-contains('Revenue') + td"),
            "gross_profit": fetch_value(soup, "td:-soup-contains('Gross Profit') + td"),
            "operating_income": fetch_value(soup, "td:-soup-contains('Operating Income') + td"),
            "net_income": fetch_value(soup, "td:-soup-contains('Net Income') + td"),
            "ebitda": fetch_value(soup, "td:-soup-contains('EBITDA') + td"),
            "ebit": fetch_value(soup, "td:-soup-contains('EBIT') + td"),
            "eps": fetch_value(soup, "td:-soup-contains('Earnings Per Share (EPS)') + td"),
            "total_debt": fetch_value(soup, "td:-soup-contains('Total Debt') + td"),
            "equity": fetch_value(soup, "td:-soup-contains('Equity (Book Value)') + td"),
            "shares_outstanding": fetch_value(soup, "td:-soup-contains('Shares Outstanding') + td"),
            "operating_cash_flow": fetch_value(soup, "td:-soup-contains('Operating Cash Flow') + td"),
            "capital_expenditures": fetch_value(soup, "td:-soup-contains('Capital Expenditures') + td"),
            "gross_margin": fetch_value(soup, "td:-soup-contains('Gross Margin') + td"),
            "peg_ratio": fetch_value(soup, "td:-soup-contains('PEG Ratio') + td"),
            "beta": fetch_value(soup, "td:-soup-contains('Beta') + td"),
            "short_interest": fetch_value(soup, "td:-soup-contains('Short Interest') + td"),
        }

        return {k: v for k, v in data.items() if v is not None}  # Remove None values

    except requests.RequestException as e:
        return {"error": f"Network error: {str(e)}"}
    except Exception as e:
        return {"error": f"An error occurred: {str(e)}"}

def fetch_value(soup: BeautifulSoup, selector: str) -> Optional[float]:
    """
    Fetches a numeric value from the HTML using the given selector.

    :param soup: BeautifulSoup object
    :param selector: CSS selector for the element
    :return: Parsed numeric value or None if not found
    """
    element = soup.select_one(selector)
    if element:
        value_str = element.text.strip()
        return parse_value_to_numeric(value_str)
    return None

def parse_value_to_numeric(value_str: str) -> Optional[float]:
    """
    Converts a value string into a numeric value.

    :param value_str: Value string (e.g., "43.43B", "$5.80", "19,244,000,000")
    :return: Numeric value or None if parsing fails
    """
    try:
        value_str = value_str.replace('$', '').replace(',', '').strip()
        if value_str.endswith('B'):
            return float(value_str[:-1]) * 1e9
        elif value_str.endswith('M'):
            return float(value_str[:-1]) * 1e6
        elif value_str.endswith('K'):
            return float(value_str[:-1]) * 1e3
        else:
            return float(value_str)
    except ValueError:
        return None

# Example usage
ticker = "HIG"
result = fetch_financial_data(ticker)
print(json.dumps(result, indent=4))
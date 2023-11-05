import requests
from bs4 import BeautifulSoup

def get_stock_sector(ticker):
    url = f"https://finance.yahoo.com/quote/{ticker}/profile?p={ticker}"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3"}

    response = requests.get(url, headers=headers)

    if response.status_code != 200:
        print(f"Failed to retrieve the page with status code: {response.status_code}")
        return None

    soup = BeautifulSoup(response.content, 'html.parser')
    sector_element = soup.find("span", string="Sector(s)").find_next("span")

    if sector_element:
        return sector_element.text
    else:
        print(f"Failed to find sector information for {ticker}")
        return None

# Example usage:
ticker = "AAPL"
sector = get_stock_sector(ticker)
if sector:
    print(f"Sector: {sector}")

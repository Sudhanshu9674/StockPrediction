from tenacity import retry, stop_after_attempt, wait_fixed
import requests
from bs4 import BeautifulSoup


class StockEPS:
    @retry(stop=stop_after_attempt(3), wait=wait_fixed(1))
    @staticmethod
    def get_eps(stock_name_eps):
        # Build the URL
        url = f'https://companiesmarketcap.com/{stock_name_eps}/eps/'
        print("This is the URL for EPS value:", url)

        try:
            # Fetch the webpage
            response = requests.get(url)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'html.parser')

            # Locate the EPS value
            span_element = soup.find("span", class_="background-ya")
            if span_element:
                # Extract and clean up the EPS value
                eps_value = span_element.text.strip().replace('$', '').replace(',', '')
                print("EPS value found:", eps_value)
                return float(eps_value)  # Convert to float
            else:
                print("Could not find the EPS value on the page.")
                return None
        except requests.exceptions.RequestException as e:
            print(f"An error occurred while fetching the EPS value: {e}")
            raise  # Re-raise the exception to trigger retry


# Example usage
eps = StockEPS.get_eps("walmart")
print(eps)

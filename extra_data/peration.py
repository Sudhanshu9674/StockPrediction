from tenacity import retry, stop_after_attempt, wait_fixed
import requests
from bs4 import BeautifulSoup


class StockPE:
    @retry(stop=stop_after_attempt(3), wait=wait_fixed(1))
    @staticmethod
    def get_pe_ratio(stock_name_pe_ratio):
        # Build the URL
        url = f'https://companiesmarketcap.com/{stock_name_pe_ratio}/pe-ratio/'
        print("This is the URL for P/E ratio:", url)

        try:
            # Fetch the webpage
            response = requests.get(url)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'html.parser')

            # Locate the P/E ratio value
            span_element = soup.find("span", class_="background-ya")
            if span_element:
                # Extract and clean up the P/E ratio value
                pe_ratio = span_element.text.strip()
                pe_ratio = pe_ratio.replace(',', '')  # Remove any commas (for large numbers)
                pe_ratio = float(pe_ratio)  # Convert to float
                print("P/E ratio found:", pe_ratio)
                return float(pe_ratio)
            else:
                print("Could not find the P/E ratio on the page.")
                return None
        except requests.exceptions.RequestException as e:
            print(f"An error occurred while fetching the P/E ratio: {e}")
            raise  # Re-raise the exception to trigger retry


# Example usage
pe_ratio = StockPE.get_pe_ratio("walmart")
print(pe_ratio)

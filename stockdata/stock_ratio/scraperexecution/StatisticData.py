import os
import re
from datetime import datetime

import pandas as pd
import requests
from bs4 import BeautifulSoup
from openpyxl import Workbook, load_workbook
from openpyxl.utils.dataframe import dataframe_to_rows

from stockdata.stock_ratio.TableGenerate import TableGenerate


class StatisticData:
    def __init__(self, tickers):
        self.tickers = tickers
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/85.0.4183.121 Safari/537.36"
        }
        self.save_path = r"C:\Users\mourn\PycharmProjects\DataScienceLearning\stockdata\stock_ratio\scraper\readdata"
        self.filename = f"key_statistics_{datetime.now().strftime('%m_%d')}.xlsx"
        self.full_path = os.path.join(self.save_path, self.filename)

    def get_soup(self, url):
        # Make the GET request
        response = requests.get(url, headers=self.headers)
        # Parse the HTML content using BeautifulSoup
        return BeautifulSoup(response.content, "html.parser")

    def extract_data(self, url):
        soup = self.get_soup(url)
        # Find the specific table with the class starting with "table yf-1"
        table = soup.find("table", class_=re.compile("table yf-"))
        if not table:
            return [], []

        # Extract headers from the table
        headers = []
        header_row = table.find("thead").find_all("th")
        headers = [header.text.strip() for header in header_row]

        # Extract all rows of the table body
        rows = table.find("tbody").find_all("tr")
        data = []
        for row in rows:
            columns = row.find_all("td")
            row_data = [col.text.strip() for col in columns]
            data.append(row_data)

        return headers, data

    def get_data_table(self, ticker):
        url = f"https://finance.yahoo.com/quote/{ticker}/key-statistics/"
        headers, data = self.extract_data(url)
        # Convert data to a DataFrame
        if data:
            df = pd.DataFrame(data, columns=headers)
        else:
            df = pd.DataFrame()
        return df

    def save_data_table(self):
        if os.path.exists(self.full_path):
            workbook = load_workbook(self.full_path)
        else:
            workbook = Workbook()
            workbook.remove(workbook.active)  # Remove default sheet if exists

        for ticker in self.tickers:
            df = self.get_data_table(ticker)
            if not df.empty:
                # Add or replace a sheet for the current ticker
                if ticker in workbook.sheetnames:
                    sheet = workbook[ticker]
                    workbook.remove(sheet)  # Remove old sheet if exists

                sheet = workbook.create_sheet(title=ticker)
                for row in dataframe_to_rows(df, index=False, header=True):
                    sheet.append(row)

                print(f"Data for ticker '{ticker}' saved to sheet.")
            else:
                print(f"No data available for ticker '{ticker}'.")

        workbook.save(self.full_path)
        print(f"Data saved to {self.full_path}")

# Usage example
if __name__ == "__main__":
    # Example 1: Create an instance with a list of tickers
    table_gen = TableGenerate()
    df = table_gen.get_dataframe()
    # Truncate company names if longer than 20 characters
    df['Company'] = df['Company'].apply(lambda x: x[:9] + '...' if len(x) > 9 else x)
    print("\nExtracted DataFrame:\n", df)

    # Retrieve tickers from the DataFrame
    tickers = df['Ticker'].tolist()
    print(f"\nFound Tickers: {tickers}")

    # df = pd.DataFrame({'Ticker': ['MSFT', 'GOOGL', 'META', 'TSLA', 'NVDA',]})  # Example DataFrame with one ticker
    statistics_scraper = StatisticData(df['Ticker'].tolist())
    statistics_scraper.save_data_table()

# Please note: The structure of the Yahoo Finance page may change frequently,
# and they also use obfuscation and JavaScript to make scraping challenging.
# This approach may require adjustments if they modify the HTML structure.

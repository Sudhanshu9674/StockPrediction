import os
import re
from datetime import datetime

import pandas as pd
import requests
from bs4 import BeautifulSoup
from openpyxl import Workbook, load_workbook
from openpyxl.utils.dataframe import dataframe_to_rows

from stockdata.stock_ratio.TableGenerate import TableGenerate


class FinancData:
    def __init__(self, tickers):
        self.tickers = tickers
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/85.0.4183.121 Safari/537.36"
        }
        self.save_path = r"C:\Users\mourn\PycharmProjects\DataScienceLearning\stockdata\stock_ratio\scraper\readdata"
        self.filename = f"financial_data_{datetime.now().strftime('%m_%d')}.xlsx"
        self.full_path = os.path.join(self.save_path, self.filename)

    def get_soup(self, url):
        # Make the GET request
        response = requests.get(url, headers=self.headers)
        if response.status_code == 200:
            return BeautifulSoup(response.content, "html.parser")
        else:
            print(f"Failed to retrieve data from {url}, status code: {response.status_code}")
            return None

    def extract_data(self, url):
        soup = self.get_soup(url)
        if not soup:
            return [], []

        # Find the container holding the financial data
        table_container = soup.find("div", class_=re.compile(r"tableContainer"))
        if not table_container:
            print("Table container not found")
            return [], []

        # Extract the header rows (if any)
        headers = []
        table_body = table_container.find("div", class_=re.compile(r"tableBody"))
        rows = table_body.find_all("div", class_=re.compile(r"row")) if table_body else []
        first_row = rows[0] if rows else None
        if first_row:
            columns = first_row.find_all("div", recursive=False)
            headers = [col.text.strip() for col in columns]
            headers = ["Breakdown", "TTM", "9/30/2023", "9/30/2022", "9/30/2021", "9/30/2020"]

        # Extract the body rows
        data = []
        for row in rows:
            cols = row.find_all("div", recursive=False)
            row_data = [col.get_text(strip=True) for col in cols]
            if row_data:  # Only add non-empty rows
                data.append(row_data)
                # print("Row data extracted:", row_data)  # Print each row of data

        return headers, data

    def get_data_table(self, ticker):
        url = f"https://finance.yahoo.com/quote/{ticker}/financials/"
        headers, data = self.extract_data(url)

        # Convert data to DataFrame
        if data:
            # Align data with headers by filling missing values if necessary
            max_cols = max(len(row) for row in data)
            if headers and len(headers) < max_cols:
                headers.extend([f"Column_{i+1}" for i in range(len(headers), max_cols)])
            elif len(headers) > max_cols:
                data = [row + [''] * (len(headers) - len(row)) for row in data]
            df = pd.DataFrame(data, columns=headers)
            if 'Column_7' in df.columns:
                df = df.drop(columns=['Column_7'])  # Drop the 7th column if it exists
            print(f"Data for {ticker}:")
            # print(df)  # Print the DataFrame
        else:
            df = pd.DataFrame(columns=headers if headers else None)
            print(f"Partial or no data available for ticker {ticker}")
            # print(df)

        return df

    def save_data_table(self):
        # Attempt to load existing workbook, or create a new one if the file is corrupt or missing
        try:
            if os.path.exists(self.full_path):
                workbook = load_workbook(self.full_path)
            else:
                raise FileNotFoundError
        except (FileNotFoundError, KeyError, OSError) as e:
            print(f"Error loading workbook: {e}. Creating a new workbook.")
            workbook = Workbook()
            if workbook.active:  # Make sure there is at least one active sheet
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
                # Create a placeholder sheet for empty tickers
                sheet = workbook.create_sheet(title=f"{ticker}_NoData")
                sheet.append(["No data available"])

        # Make sure there's at least one visible sheet before saving
        if not workbook.sheetnames:
            sheet = workbook.create_sheet(title="NoData")
            sheet.append(["No data available for any ticker"])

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

    # df = pd.DataFrame({'Ticker': ['MSFT', 'GOOGL', 'META', 'TSLA', 'NVDA']})  # Example DataFrame with tickers
    yahoo_scraper = FinancData(df['Ticker'].tolist())
    yahoo_scraper.save_data_table()

import re
import os
import pandas as pd
import PyPDF2
from tabulate import tabulate


class TableGenerate:
    def __init__(self):
        self.pdf_path = self.get_pdf_path()  # Choose the correct PDF file
        self.df = self.extract_stock_data_from_pdf()  # Store extracted data in the instance

    def get_pdf_path(self):
        """Check if stock_report.pdf exists, otherwise use combined.pdf."""
        stock_report_path = r"C:\Users\mourn\PycharmProjects\DataScienceLearning\stockdata\pdf_gen\stock_report.pdf"
        combined_pdf_path = r"C:\Users\mourn\PycharmProjects\DataScienceLearning\stockdata\pdf_gen\combined.pdf"

        if os.path.exists(stock_report_path):
            return stock_report_path
        elif os.path.exists(combined_pdf_path):
            print(f"Warning: stock_report.pdf not found. Using combined.pdf instead.")
            return combined_pdf_path
        else:
            raise FileNotFoundError("Neither stock_report.pdf nor combined.pdf was found.")

    def safe_float(self, pattern, text):
        """Helper function to safely extract a float from a regex match."""
        match = re.search(pattern, text)
        return float(match.group(1)) if match else None

    def extract_stock_data_from_pdf(self):
        pdf_text = ""
        with open(self.pdf_path, "rb") as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page_num in range(len(pdf_reader.pages)):
                pdf_text += pdf_reader.pages[page_num].extract_text()

        # Print extracted text for debugging
        # Uncomment the following line to see raw text
        # print(pdf_text)

        stock_sections = re.split(r"Stock Data for:", pdf_text)[1:]
        stocks = []
        for section in stock_sections:
            company_name_match = re.search(r"(.*?)\s*-\s*'(\w+)'", section)
            if not company_name_match:
                continue

            stock_data = {
                "Company": company_name_match.group(1).strip(),
                "Ticker": company_name_match.group(2).strip(),
                "Current Price": self.safe_float(r"Current stock price.*?\$([\d.]+)", section),
                "High Price": self.safe_float(r"Current year high:\s*\$([\d.]+)", section),
                "Low Price": self.safe_float(r"Current year low:\s*\$([\d.]+)", section),
                "Dividends": self.safe_float(r"Dividends total:\s*\$?([\d.]+)", section),
                "P/E Ratio": self.safe_float(r"P/E ratio.*?is:\s*(-?[\d.]+)", section),
                "EPS": self.safe_float(r"stock ESP is:\s*(-?[\d.]+)", section),
            }
            stocks.append(stock_data)

        # Return a DataFrame with extracted data
        return pd.DataFrame(stocks)

    def get_dataframe(self):
        """Return the extracted DataFrame."""
        return self.df


if __name__ == "__main__":
    # Create an instance of the class
    table_gen = TableGenerate()

    # Get the DataFrame and print it
    df = table_gen.get_dataframe()
    print("\nExtracted DataFrame:\n", df)
    print("\nFormatted Table:\n")
    print(tabulate(df, headers='keys', tablefmt='psql'))

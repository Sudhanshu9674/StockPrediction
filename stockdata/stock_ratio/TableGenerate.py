import re
import sys
from pathlib import Path

import pandas as pd
import PyPDF2
from tabulate import tabulate

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import PDF_OUTPUT
from logging_config import get_logger


class TableGenerate:
    def __init__(self):
        self.logger = get_logger(__name__)
        self.pdf_path = self._get_pdf_path()
        self.df = self._extract_stock_data_from_pdf()

    @classmethod
    def from_data(cls, records: list) -> "TableGenerate":
        """
        Build a TableGenerate from a list of dicts — no PDF needed.
        Each dict should have keys matching the DataFrame columns:
          Company, Ticker, Current Price, High Price, Low Price,
          Dividends, P/E Ratio, EPS
        """
        obj = object.__new__(cls)
        obj.logger = get_logger(__name__)
        obj.pdf_path = None
        obj.df = pd.DataFrame(records)
        return obj

    def _get_pdf_path(self) -> Path:
        stock_report = PDF_OUTPUT / "stock_report.pdf"
        combined = PDF_OUTPUT / "combined.pdf"
        if stock_report.exists():
            return stock_report
        elif combined.exists():
            self.logger.warning("stock_report.pdf not found. Using combined.pdf instead.")
            return combined
        raise FileNotFoundError("Neither stock_report.pdf nor combined.pdf was found.")

    def _safe_float(self, pattern, text):
        match = re.search(pattern, text)
        return float(match.group(1)) if match else None

    def _extract_stock_data_from_pdf(self) -> pd.DataFrame:
        pdf_text = ""
        with open(self.pdf_path, "rb") as file:
            reader = PyPDF2.PdfReader(file)
            for page in reader.pages:
                pdf_text += page.extract_text()

        stock_sections = re.split(r"Stock Data for:", pdf_text)[1:]
        stocks = []
        for section in stock_sections:
            match = re.search(r"(.*?)\s*-\s*'(\w+)'", section)
            if not match:
                continue
            stocks.append({
                "Company": match.group(1).strip(),
                "Ticker": match.group(2).strip(),
                "Current Price": self._safe_float(r"Current stock price.*?\$([\d.]+)", section),
                "High Price": self._safe_float(r"Current year high:\s*\$([\d.]+)", section),
                "Low Price": self._safe_float(r"Current year low:\s*\$([\d.]+)", section),
                "Dividends": self._safe_float(r"Dividends total:\s*\$?([\d.]+)", section),
                "P/E Ratio": self._safe_float(r"P/E ratio.*?is:\s*(-?[\d.]+)", section),
                "EPS": self._safe_float(r"stock ESP is:\s*(-?[\d.]+)", section),
            })

        return pd.DataFrame(stocks)

    def get_dataframe(self) -> pd.DataFrame:
        return self.df


if __name__ == "__main__":
    table_gen = TableGenerate()
    df = table_gen.get_dataframe()
    print("\nExtracted DataFrame:\n", df)
    print("\nFormatted Table:\n")
    print(tabulate(df, headers='keys', tablefmt='psql'))

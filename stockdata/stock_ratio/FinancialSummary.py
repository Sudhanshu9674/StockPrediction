"""
Financial summary analysis module.
Loads income statement and key statistics data to compute margins,
growth rates, and valuation metrics. Generates a plain-text summary.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CONFIG, PROJECT_ROOT
from logging_config import get_logger

logger = get_logger(__name__)


class FinancialSummaryAnalyzer:
    def __init__(self, financial_data_path: Path = None, key_statistics_path: Path = None):
        self.financial_data_path = financial_data_path or (PROJECT_ROOT / CONFIG["paths"]["financial_data"])
        self.key_statistics_path = key_statistics_path or (PROJECT_ROOT / CONFIG["paths"]["key_statistics"])
        self.combined_analysis = None
        self.trailing_pe = np.nan
        self.peg_ratio = np.nan
        self._load_and_analyze()

    def _load_and_analyze(self):
        # Guard: skip if source files are missing
        if not Path(self.financial_data_path).exists():
            logger.warning(f"Financial data file not found: {self.financial_data_path}")
            return
        if not Path(self.key_statistics_path).exists():
            logger.warning(f"Key statistics file not found: {self.key_statistics_path}")
            return

        try:
            df1 = pd.read_excel(self.financial_data_path)
            df2 = pd.read_excel(self.key_statistics_path)
        except Exception as e:
            logger.error(f"Failed to read Excel files: {e}")
            return

        # Clean income statement
        df1['TTM'] = pd.to_numeric(df1['TTM'].replace({',': ''}, regex=True), errors='coerce')
        df1 = df1.ffill()
        metrics = ['Total Revenue', 'Gross Profit', 'Operating Income', 'Net Income Common Stockholders', 'EBITDA']
        df1_filtered = df1[df1['Breakdown'].isin(metrics)].copy()
        df1_filtered['Revenue Growth (%)'] = df1_filtered['TTM'].pct_change() * 100

        def margin(row_label):
            row = df1_filtered.loc[df1_filtered['Breakdown'] == row_label, 'TTM']
            rev = df1_filtered.loc[df1_filtered['Breakdown'] == 'Total Revenue', 'TTM']
            if row.empty or rev.empty or rev.values[0] == 0:
                return np.nan
            return (row.values[0] / rev.values[0]) * 100

        df1_filtered['Gross Profit Margin (%)'] = margin('Gross Profit')
        df1_filtered['Operating Margin (%)'] = margin('Operating Income')
        df1_filtered['Net Income Margin (%)'] = margin('Net Income Common Stockholders')
        df1_filtered['EBITDA Margin (%)'] = margin('EBITDA')

        # Clean key statistics
        for col in ['Current', df2.columns[1] if len(df2.columns) > 1 else 'Previous']:
            if col in df2.columns:
                df2[col] = df2[col].replace({'T': 'e12', 'B': 'e9'}, regex=True)
                df2[col] = pd.to_numeric(df2[col].replace({',': ''}, regex=True), errors='coerce')
        df2 = df2.ffill()

        def get_val(label, col='Current'):
            row = df2.loc[df2.iloc[:, 0] == label, col]
            return row.values[0] if not row.empty else np.nan

        previous_column = df2.columns[1] if len(df2.columns) > 1 else 'Current'
        market_cap_c = get_val('Market Cap')
        market_cap_p = get_val('Market Cap', previous_column)
        ev_c = get_val('Enterprise Value')
        ev_p = get_val('Enterprise Value', previous_column)

        market_cap_growth = ((market_cap_c - market_cap_p) / market_cap_p) * 100 if market_cap_p and not np.isnan(market_cap_p) else np.nan
        ev_growth = ((ev_c - ev_p) / ev_p) * 100 if ev_p and not np.isnan(ev_p) else np.nan

        trailing_pe = get_val('Trailing P/E')
        forward_pe = get_val('Forward P/E')
        peg_ratio = get_val('PEG Ratio (5yr expected)')
        price_sales = get_val('Price/Sales')
        price_book = get_val('Price/Book')
        ev_revenue = get_val('Enterprise Value/Revenue')
        ev_ebitda = get_val('Enterprise Value/EBITDA')

        self.trailing_pe = trailing_pe
        self.peg_ratio = peg_ratio

        extra_labels = ['Market Cap', 'Enterprise Value', 'Trailing P/E', 'Forward P/E',
                        'PEG Ratio', 'Price/Sales', 'Price/Book', 'EV/Revenue', 'EV/EBITDA']
        extra_values = [market_cap_c, ev_c, trailing_pe, forward_pe,
                        peg_ratio, price_sales, price_book, ev_revenue, ev_ebitda]

        pe_diff = (trailing_pe - forward_pe) if (not np.isnan(trailing_pe) and not np.isnan(forward_pe)) else np.nan

        self.combined_analysis = pd.DataFrame({
            'Metric': list(df1_filtered['Breakdown']) + extra_labels,
            'Current Value': list(df1_filtered['TTM']) + extra_values,
            'Revenue Growth (%)': list(df1_filtered['Revenue Growth (%)']) + [np.nan] * 9,
            'Gross Profit Margin (%)': list(df1_filtered['Gross Profit Margin (%)']) + [np.nan] * 9,
            'Operating Margin (%)': list(df1_filtered['Operating Margin (%)']) + [np.nan] * 9,
            'Net Income Margin (%)': list(df1_filtered['Net Income Margin (%)']) + [np.nan] * 9,
            'EBITDA Margin (%)': list(df1_filtered['EBITDA Margin (%)']) + [np.nan] * 9,
            'Growth (%)': [np.nan] * len(df1_filtered) + [market_cap_growth, ev_growth] + [np.nan] * 7,
            'P/E Difference': [np.nan] * len(df1_filtered) + [pe_diff] + [np.nan] * 8,
        })

    def _safe_revenue_growth(self) -> float | None:
        if self.combined_analysis is None or self.combined_analysis.empty:
            return None
        col = self.combined_analysis['Revenue Growth (%)'].dropna()
        return float(col.iloc[0]) if not col.empty else None

    def _safe_gross_margin(self) -> float | None:
        if self.combined_analysis is None or self.combined_analysis.empty:
            return None
        col = self.combined_analysis['Gross Profit Margin (%)'].dropna()
        return float(col.iloc[0]) if not col.empty else None

    def generate_summary(self) -> str:
        if self.combined_analysis is None:
            return "Financial data not available."

        summary = []

        revenue_growth = self._safe_revenue_growth()
        if revenue_growth is None:
            summary.append("Revenue growth data not available.")
        elif revenue_growth > 10:
            summary.append(f"Strong revenue growth of {revenue_growth:.2f}%, indicating expansion.")
        elif revenue_growth > 0:
            summary.append(f"Moderate revenue growth of {revenue_growth:.2f}%.")
        else:
            summary.append(f"Declining revenue with a growth rate of {revenue_growth:.2f}%.")

        gross_margin = self._safe_gross_margin()
        if gross_margin is None:
            summary.append("Gross margin data not available.")
        elif gross_margin > 50:
            summary.append("Excellent gross profit margin, indicating strong cost control.")
        elif gross_margin > 20:
            summary.append("Healthy gross profit margin.")
        else:
            summary.append("Low gross profit margin, which may indicate high costs.")

        if pd.isna(self.trailing_pe):
            summary.append("Trailing P/E not available.")
        elif self.trailing_pe < 0:
            summary.append("Negative P/E ratio (company reported a loss).")
        elif self.trailing_pe < 15:
            summary.append("Low P/E ratio, potentially undervalued.")
        elif self.trailing_pe > 25:
            summary.append("High P/E ratio, which could suggest overvaluation.")
        else:
            summary.append("P/E ratio is within a reasonable range.")

        if pd.isna(self.peg_ratio):
            summary.append("PEG ratio not available.")
        elif self.peg_ratio < 1:
            summary.append("Low PEG ratio, indicating attractive growth potential.")
        else:
            summary.append("PEG ratio suggests growth is priced in.")

        return "\n".join(summary)

    def save(self, output_dir: Path = None):
        if self.combined_analysis is None:
            logger.warning("No financial analysis to save — source files were missing.")
            return ""

        out = output_dir or (PROJECT_ROOT / CONFIG["paths"]["scraper_data"])
        out.mkdir(parents=True, exist_ok=True)

        csv_path = out / "combined_financial_analysis.csv"
        self.combined_analysis.to_csv(csv_path, index=False)
        logger.info(f"Saved analysis to {csv_path}")

        summary_text = self.generate_summary()
        txt_path = out / "financial_summary.txt"
        txt_path.write_text(summary_text)
        logger.info(f"Saved summary to {txt_path}")

        return summary_text


if __name__ == "__main__":
    analyzer = FinancialSummaryAnalyzer()
    summary = analyzer.save()
    print("\nDynamic Summary:")
    print(summary)

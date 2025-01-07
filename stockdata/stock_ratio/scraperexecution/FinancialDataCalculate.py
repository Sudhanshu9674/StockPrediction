from datetime import datetime

import pandas as pd
import numpy as np

from stockdata.stock_ratio.TableGenerate import TableGenerate


class FinancialDataAnalysis:
    def __init__(self, file_path1, file_path2, output_csv_path, output_summary_path, tickers):
        self.file_path1 = file_path1
        self.file_path2 = file_path2
        self.output_csv_path = output_csv_path
        self.output_summary_path = output_summary_path
        self.tickers = tickers
        self.combined_analysis = None
        self.dynamic_summary = None

    def load_data(self, ticker):
        # Load datasets from Excel files for a specific ticker
        self.df1 = pd.read_excel(self.file_path1, sheet_name=ticker)  # data1
        self.df2 = pd.read_excel(self.file_path2, sheet_name=ticker)  # data2

    def clean_and_prepare_data(self):
        # Clean and prepare data1
        self.df1['TTM'] = pd.to_numeric(self.df1['TTM'].replace({',': ''}, regex=True), errors='coerce')
        self.df1 = self.df1.ffill()  # Forward fill any missing values for TTM
        df1_filtered = self.df1[self.df1['Breakdown'].isin(['Total Revenue', 'Gross Profit', 'Operating Income', 'Net Income Common Stockholders', 'EBITDA'])].copy()

        # Analysis on data1
        df1_filtered['Revenue Growth (%)'] = df1_filtered['TTM'].pct_change() * 100
        df1_filtered['Gross Profit Margin (%)'] = (df1_filtered.loc[df1_filtered['Breakdown'] == 'Gross Profit', 'TTM'].values[0] / df1_filtered.loc[df1_filtered['Breakdown'] == 'Total Revenue', 'TTM'].values[0]) * 100
        df1_filtered['Operating Margin (%)'] = (df1_filtered.loc[df1_filtered['Breakdown'] == 'Operating Income', 'TTM'].values[0] / df1_filtered.loc[df1_filtered['Breakdown'] == 'Total Revenue', 'TTM'].values[0]) * 100
        df1_filtered['Net Income Margin (%)'] = (df1_filtered.loc[df1_filtered['Breakdown'] == 'Net Income Common Stockholders', 'TTM'].values[0] / df1_filtered.loc[df1_filtered['Breakdown'] == 'Total Revenue', 'TTM'].values[0]) * 100
        df1_filtered['EBITDA Margin (%)'] = (df1_filtered.loc[df1_filtered['Breakdown'] == 'EBITDA', 'TTM'].values[0] / df1_filtered.loc[df1_filtered['Breakdown'] == 'Total Revenue', 'TTM'].values[0]) * 100

        # Clean and prepare data2
        self.df2['Current'] = self.df2['Current'].replace({'T': 'e12', 'B': 'e9'}, regex=True)
        self.df2['Current'] = pd.to_numeric(self.df2['Current'].replace({',': ''}, regex=True), errors='coerce')
        self.df2 = self.df2.ffill()  # Forward fill missing values

        previous_column = '9/30/2023'  # Use this column as the previous period for comparison
        self.df2[previous_column] = self.df2[previous_column].replace({'T': 'e12', 'B': 'e9'}, regex=True)
        self.df2[previous_column] = pd.to_numeric(self.df2[previous_column].replace({',': ''}, regex=True), errors='coerce')

        # Analysis on data2
        market_cap_current = self.df2.loc[self.df2['Unnamed: 0'] == 'Market Cap', 'Current'].values[0]
        market_cap_previous = self.df2.loc[self.df2['Unnamed: 0'] == 'Market Cap', previous_column].values[0]
        enterprise_value_current = self.df2.loc[self.df2['Unnamed: 0'] == 'Enterprise Value', 'Current'].values[0]
        enterprise_value_previous = self.df2.loc[self.df2['Unnamed: 0'] == 'Enterprise Value', previous_column].values[0]

        market_cap_growth = ((market_cap_current - market_cap_previous) / market_cap_previous) * 100
        enterprise_value_growth = ((enterprise_value_current - enterprise_value_previous) / enterprise_value_previous) * 100

        trailing_pe = self.df2.loc[self.df2['Unnamed: 0'] == 'Trailing P/E', 'Current'].values[0]
        forward_pe = self.df2.loc[self.df2['Unnamed: 0'] == 'Forward P/E', 'Current'].values[0]
        peg_ratio = self.df2.loc[self.df2['Unnamed: 0'] == 'PEG Ratio (5yr expected)', 'Current'].values[0]
        price_sales = self.df2.loc[self.df2['Unnamed: 0'] == 'Price/Sales', 'Current'].values[0]
        price_book = self.df2.loc[self.df2['Unnamed: 0'] == 'Price/Book', 'Current'].values[0]
        ev_revenue = self.df2.loc[self.df2['Unnamed: 0'] == 'Enterprise Value/Revenue', 'Current'].values[0]
        ev_ebitda = self.df2.loc[self.df2['Unnamed: 0'] == 'Enterprise Value/EBITDA', 'Current'].values[0]

        # Combine Analysis
        self.combined_analysis = pd.DataFrame({
            'Metric': list(df1_filtered['Breakdown']) + ['Market Cap', 'Enterprise Value', 'Trailing P/E', 'Forward P/E', 'PEG Ratio', 'Price/Sales', 'Price/Book', 'EV/Revenue', 'EV/EBITDA'],
            'Current Value': list(df1_filtered['TTM']) + [market_cap_current, enterprise_value_current, trailing_pe, forward_pe, peg_ratio, price_sales, price_book, ev_revenue, ev_ebitda],
            'Revenue Growth (%)': list(df1_filtered['Revenue Growth (%)']) + [np.nan] * 9,
            'Gross Profit Margin (%)': list(df1_filtered['Gross Profit Margin (%)']) + [np.nan] * 9,
            'Operating Margin (%)': list(df1_filtered['Operating Margin (%)']) + [np.nan] * 9,
            'Net Income Margin (%)': list(df1_filtered['Net Income Margin (%)']) + [np.nan] * 9,
            'EBITDA Margin (%)': list(df1_filtered['EBITDA Margin (%)']) + [np.nan] * 9,
            'Growth (%)': [np.nan] * len(df1_filtered) + [market_cap_growth, enterprise_value_growth] + [np.nan] * 7,
            'P/E Difference': [np.nan] * len(df1_filtered) + [trailing_pe - forward_pe] + [np.nan] * 8
        })

    def generate_summary(self):
        df = self.combined_analysis
        summary = []

        # Revenue Growth
        revenue_growth = df['Revenue Growth (%)'].iloc[0]  # Total Revenue growth
        if revenue_growth > 10:
            summary.append(f"Strong revenue growth of {revenue_growth:.2f}%, indicating expansion.")
        elif revenue_growth > 0:
            summary.append(f"Moderate revenue growth of {revenue_growth:.2f}%.")
        else:
            summary.append(f"Declining revenue with a growth rate of {revenue_growth:.2f}%.")

        # Profit Margins
        gross_margin = df['Gross Profit Margin (%)'].iloc[1]
        if gross_margin > 50:
            summary.append("Excellent gross profit margin, indicating strong cost control.")
        elif gross_margin > 20:
            summary.append("Healthy gross profit margin.")
        else:
            summary.append("Low gross profit margin, which may indicate high costs.")

        # P/E Ratio
        trailing_pe = df.loc[df['Metric'] == 'Trailing P/E', 'Current Value'].values[0]
        if trailing_pe < 15:
            summary.append("Low P/E ratio, potentially undervalued.")
        elif trailing_pe > 25:
            summary.append("High P/E ratio, which could suggest overvaluation.")
        else:
            summary.append("P/E ratio is within a reasonable range.")

        # PEG Ratio
        peg_ratio = df.loc[df['Metric'] == 'PEG Ratio', 'Current Value'].values[0]
        if peg_ratio < 1:
            summary.append("Low PEG ratio, indicating attractive growth potential.")
        else:
            summary.append("PEG ratio suggests growth is priced in.")

        self.dynamic_summary = "\n".join(summary)

    def save_outputs(self, ticker):
        # Save combined analysis to CSV
        output_csv_path = self.output_csv_path.replace('.csv', f'_{ticker}.csv')
        self.combined_analysis.to_csv(output_csv_path, index=False)

        # Save dynamic summary to a text file for reference
        output_summary_path = self.output_summary_path.replace('.txt', f'_{ticker}.txt')
        with open(output_summary_path, 'w') as f:
            f.write(self.dynamic_summary)

    def run_analysis(self):
        for ticker in self.tickers:
            print(f"Running analysis for {ticker}...")
            self.load_data(ticker)
            self.clean_and_prepare_data()
            self.generate_summary()
            self.save_outputs(ticker)
            print(f"\nDynamic Summary for {ticker}:\n{self.dynamic_summary}\n")


# Usage
table_gen = TableGenerate()
df = table_gen.get_dataframe()
# Truncate company names if longer than 20 characters
df['Company'] = df['Company'].apply(lambda x: x[:9] + '...' if len(x) > 9 else x)
print("\nExtracted DataFrame:\n", df)

# Retrieve tickers from the DataFrame
tickers = df['Ticker'].tolist()
print(f"\nFound Tickers: {tickers}")

file_path1 = fr"C:\Users\mourn\PycharmProjects\DataScienceLearning\stockdata\stock_ratio\scraper\readdata\financial_data_{datetime.now().strftime('%m_%d')}.xlsx"
file_path2 = fr"C:\Users\mourn\PycharmProjects\DataScienceLearning\stockdata\stock_ratio\scraper\readdata\key_statistics_{datetime.now().strftime('%m_%d')}.xlsx"
output_csv_path = r'C:\Users\mourn\PycharmProjects\DataScienceLearning\stockdata\stock_ratio\scraper\summarydata\combined_financial_analysis.csv'
output_summary_path = r'C:\Users\mourn\PycharmProjects\DataScienceLearning\stockdata\stock_ratio\scraper\summarydata\financial_summary.txt'

analysis = FinancialDataAnalysis(file_path1, file_path2, output_csv_path, output_summary_path, tickers)
analysis.run_analysis()

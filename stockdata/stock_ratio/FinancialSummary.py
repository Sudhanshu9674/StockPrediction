import pandas as pd
import numpy as np

# Define file paths for the input Excel files
file_path1 = r'C:\Users\mourn\PycharmProjects\DataScienceLearning\stockdata\stock_ratio\scraper\financial_data_10_23.xlsx'
file_path2 = r'C:\Users\mourn\PycharmProjects\DataScienceLearning\stockdata\stock_ratio\scraper\key_statistics_10_23.xlsx'

# Load datasets from Excel files
df1 = pd.read_excel(file_path1)  # data1
df2 = pd.read_excel(file_path2)  # data2

# Clean and prepare data1
df1['TTM'] = pd.to_numeric(df1['TTM'].replace({',': ''}, regex=True), errors='coerce')
df1 = df1.ffill()  # Forward fill any missing values for TTM
df1_filtered = df1[df1['Breakdown'].isin(['Total Revenue', 'Gross Profit', 'Operating Income', 'Net Income Common Stockholders', 'EBITDA'])].copy()

# Analysis on data1
df1_filtered['Revenue Growth (%)'] = df1_filtered['TTM'].pct_change() * 100
df1_filtered['Gross Profit Margin (%)'] = (df1_filtered.loc[df1_filtered['Breakdown'] == 'Gross Profit', 'TTM'].values[0] / df1_filtered.loc[df1_filtered['Breakdown'] == 'Total Revenue', 'TTM'].values[0]) * 100
df1_filtered['Operating Margin (%)'] = (df1_filtered.loc[df1_filtered['Breakdown'] == 'Operating Income', 'TTM'].values[0] / df1_filtered.loc[df1_filtered['Breakdown'] == 'Total Revenue', 'TTM'].values[0]) * 100
df1_filtered['Net Income Margin (%)'] = (df1_filtered.loc[df1_filtered['Breakdown'] == 'Net Income Common Stockholders', 'TTM'].values[0] / df1_filtered.loc[df1_filtered['Breakdown'] == 'Total Revenue', 'TTM'].values[0]) * 100
df1_filtered['EBITDA Margin (%)'] = (df1_filtered.loc[df1_filtered['Breakdown'] == 'EBITDA', 'TTM'].values[0] / df1_filtered.loc[df1_filtered['Breakdown'] == 'Total Revenue', 'TTM'].values[0]) * 100

# Clean and prepare data2
df2['Current'] = df2['Current'].replace({'T': 'e12', 'B': 'e9'}, regex=True)
df2['Current'] = pd.to_numeric(df2['Current'].replace({',': ''}, regex=True), errors='coerce')
df2 = df2.ffill()  # Forward fill missing values

previous_column = '9/30/2023'  # Use this column as the previous period for comparison
df2[previous_column] = df2[previous_column].replace({'T': 'e12', 'B': 'e9'}, regex=True)
df2[previous_column] = pd.to_numeric(df2[previous_column].replace({',': ''}, regex=True), errors='coerce')

market_cap_current = df2.loc[df2['Unnamed: 0'] == 'Market Cap', 'Current'].values[0]
market_cap_previous = df2.loc[df2['Unnamed: 0'] == 'Market Cap', previous_column].values[0]
enterprise_value_current = df2.loc[df2['Unnamed: 0'] == 'Enterprise Value', 'Current'].values[0]
enterprise_value_previous = df2.loc[df2['Unnamed: 0'] == 'Enterprise Value', previous_column].values[0]

market_cap_growth = ((market_cap_current - market_cap_previous) / market_cap_previous) * 100
enterprise_value_growth = ((enterprise_value_current - enterprise_value_previous) / enterprise_value_previous) * 100

trailing_pe = df2.loc[df2['Unnamed: 0'] == 'Trailing P/E', 'Current'].values[0]
forward_pe = df2.loc[df2['Unnamed: 0'] == 'Forward P/E', 'Current'].values[0]
peg_ratio = df2.loc[df2['Unnamed: 0'] == 'PEG Ratio (5yr expected)', 'Current'].values[0]
price_sales = df2.loc[df2['Unnamed: 0'] == 'Price/Sales', 'Current'].values[0]
price_book = df2.loc[df2['Unnamed: 0'] == 'Price/Book', 'Current'].values[0]
ev_revenue = df2.loc[df2['Unnamed: 0'] == 'Enterprise Value/Revenue', 'Current'].values[0]
ev_ebitda = df2.loc[df2['Unnamed: 0'] == 'Enterprise Value/EBITDA', 'Current'].values[0]

combined_analysis = pd.DataFrame({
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

# Generate Dynamic Summary
def generate_summary(df):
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
    if trailing_pe < 15:
        summary.append("Low P/E ratio, potentially undervalued.")
    elif trailing_pe > 25:
        summary.append("High P/E ratio, which could suggest overvaluation.")
    else:
        summary.append("P/E ratio is within a reasonable range.")

    # PEG Ratio
    if peg_ratio < 1:
        summary.append("Low PEG ratio, indicating attractive growth potential.")
    else:
        summary.append("PEG ratio suggests growth is priced in.")

    return "\n".join(summary)

dynamic_summary = generate_summary(combined_analysis)
print("\nDynamic Summary:")
print(dynamic_summary)

# Save to a single CSV file at the specified path
output_file = r'C:\Users\mourn\PycharmProjects\DataScienceLearning\stockdata\stock_ratio\scraper\combined_financial_analysis.csv'
combined_analysis.to_csv(output_file, index=False)

# Save dynamic summary to a text file for reference
with open(r'C:\Users\mourn\PycharmProjects\DataScienceLearning\stockdata\stock_ratio\scraper\financial_summary.txt', 'w') as f:
    f.write(dynamic_summary)

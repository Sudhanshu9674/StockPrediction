import yfinance as yf
import numpy as np
import datetime
from fpdf import FPDF
import plotly.graph_objects as go
import smtplib
import os
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.application import MIMEApplication
import plotly.io as pio
import PyPDF2
from io import BytesIO
import pandas as pd
from tabulate import tabulate

from stock_ratio.stock_name import StockName
from stock_ratio.overpricedornot import StockOverpriceVerifier
from stock_ratio.sector_pe_ration import SectorDataFetcher
from stock_ratio.stock_pe_ratio import PERatioGenerator
from prediction.StockPredictorTwelveMonth import StockPredictorTwelveMonth
from stock_ratio.TableGenerate import TableGenerate


class StockAnalysisRunner:
    def __init__(self, stock_symbols):
        self.stock_symbols = stock_symbols
        self.FILEPATH_PDF = r"C:\Users\mourn\PycharmProjects\DataScienceLearning\stockdata\pdf_gen"
        self.mapping_file = r'C:\Users\mourn\PycharmProjects\DataScienceLearning\stockdata\stock_ratio\jsonData\name_mapping.json'
        self.pdf_paths = []
        self.stock_name_cache = {}  # Cache to store stock names

    def get_stock_name_cached(self, stock_symbol):
        # Check if the stock name is already in the cache
        if stock_symbol not in self.stock_name_cache:
            # Retrieve the name and store it in the cache
            self.stock_name_cache[stock_symbol] = StockName.get_stock_name(stock_symbol)
        return self.stock_name_cache[stock_symbol]

    # Get stock data for a symbol for the last 5 years
    def get_stock_data_for_last_5_years(self, stock_symbol):
        stock_data = yf.Ticker(stock_symbol)
        last_5_years_data = stock_data.history(period="5y")
        return last_5_years_data

    # Check if stock trend is mostly linear
    def is_stock_linear(self, stock_data):
        # A simplistic check: just comparing the start and end prices
        start_price = stock_data.iloc[0]['Close']
        end_price = stock_data.iloc[-1]['Close']
        price_difference = end_price - start_price
        return abs(price_difference) < (0.05 * start_price)

    # Generate and save a PDF
    def generate_pdf(self, content, filename):
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", size=12)
        pdf.multi_cell(0, 10, content)
        pdf.output(filename)

    def save_plotly_fig_to_pdf(self, fig, stock_symbol):
        output_path = fr"C:\Users\mourn\PycharmProjects\DataScienceLearning\stockdata\pdf_gen\{stock_symbol}_figure.pdf"
        buf = BytesIO()
        pio.write_image(fig, buf, format='pdf')
        buf.seek(0)
        with open(output_path, 'wb') as f:
            f.write(buf.read())
        return output_path  # return the path to the created PDF for later merging

    def send_email_with_pdf(self, subject, receiver_email, pdf_filename):
        sender_email = "anar.rustamov0001@gmail.com"
        message_body = "Hello, this is an email with a PDF attachment."

        # Create the email message
        msg = MIMEMultipart()
        msg["From"] = sender_email
        msg["To"] = receiver_email
        msg["Subject"] = subject
        msg.attach(MIMEText(message_body, "plain"))

        # Attach the PDF file
        try:
            with open(pdf_filename, "rb") as pdf_file:
                base_pdf_filename = os.path.basename(pdf_filename)
                pdf_attachment = MIMEApplication(pdf_file.read(), _subtype="pdf")
                pdf_attachment.add_header("Content-Disposition", f"attachment; filename= {base_pdf_filename}")
                msg.attach(pdf_attachment)
        except FileNotFoundError:
            print(f"Error: The file '{pdf_filename}' was not found.")
            exit(1)

        # Gmail SMTP server configuration
        smtp_server = "smtp.gmail.com"
        smtp_port = 587  # Port 587 for TLS
        smtp_username = "anar.rustamov0001@gmail.com"
        smtp_password = os.environ.get("SMTP_PASSWORD")  # Fetch password from environment variable

        if not smtp_password:
            print("Error: SMTP_PASSWORD environment variable not set.")
            exit(1)

        # Connect to the SMTP server and send the email
        try:
            with smtplib.SMTP(smtp_server, smtp_port) as server:
                server.starttls()  # Enable TLS
                server.login(smtp_username, smtp_password)  # Login to your Gmail account
                server.sendmail(sender_email, receiver_email, msg.as_string())
        except smtplib.SMTPException as e:
            print(f"Error sending email: {e}")
            exit(1)

        print("Email sent successfully!")

    # Main stock analysis function
    def get_stock_data(self):
        output_str = ""
        for stock_symbol in stock_symbols:
            # Add a header line for the stock
            output_str += f"\n{'-' * 20} {stock_symbol} {'-' * 20}\n"

            stockDataExecuted = StockName.get_stock_name(stock_symbol)
            ticker = yf.Ticker(stock_symbol)

            try:
                # Get the stock's historical data
                stock_data = ticker.history(period='max')
                # Get the current stock price
                current_price = ticker.history(period='1d')['Close'].iloc[0]
            except IndexError:
                print(f"Stock {stock_symbol} not found or might be delisted.")
                output_str += f"Stock {stock_symbol} not found or might be delisted.\n"
                continue

            # Adding initial stock data
            output_str += f"Stock Data for: {stockDataExecuted} - '{stock_symbol}'\n"
            output_str += f"Current stock price: {stock_symbol} - ${current_price:.2f}\n"

            # Fetch P/E ratio and other metrics from third-party classes
            generator = PERatioGenerator(stock_symbols=[], name_mapping_file=self.mapping_file)
            stock_eps = generator.eps_generator(stock_symbol)
            pe_ratio = generator.pe_ratio_generator(stock_symbol)
            output_str += f"The P/E ratio for {stock_symbol} is: {pe_ratio} and stock ESP is: {stock_eps}\n"

            sector_fetcher = SectorDataFetcher()
            sector_ratio = sector_fetcher.stock_sector_ratio(stock_symbol)
            output_str += f"The P/E ratio {sector_fetcher._get_sector(stock_symbol)} sector - {sector_ratio}\n"

            overprice_check = StockOverpriceVerifier()
            verify_stock = overprice_check.is_overpriced(current_price, stock_eps, sector_ratio)
            output_str += f"{stock_symbol} - {verify_stock}\n"

            # Filter rows where the "Stock Splits" column is greater than 0.0
            split_data = stock_data[stock_data['Stock Splits'] > 0.0]
            total_splits = split_data['Stock Splits'].sum()
            output_str += f"{int(total_splits)} - Times Stock Split\n"

            result = current_price * total_splits if total_splits else current_price
            output_str += f"If not split, the price: ${result:.2f}\n"

            # Print the total dividends
            dividends_total = stock_data['Dividends'].sum()
            output_str += f"Dividends total: ${dividends_total:.2f}\n"

            # Extracting data for the current and previous years
            current_year = datetime.datetime.now().year
            yearly_data = {}
            for i in range(4):  # Include current and last 3 years
                year = current_year - i
                year_data = stock_data.loc[str(year)]
                yearly_data[year] = {
                    "high": year_data['High'].max(),
                    "low": year_data['Low'].min()
                }

            # Output yearly high/low differences
            for year, data in yearly_data.items():
                difference = data["high"] - data["low"]
                if year == current_year:
                    output_str += f"Current year high: ${data['high']:.2f}, Current year low: ${data['low']:.2f}\n"
                else:
                    output_str += f"Year {year} high: ${data['high']:.2f}, low: ${data['low']:.2f}, difference: ${difference:.2f}\n"

            this_year_high = yearly_data[current_year]["high"]
            this_year_low = yearly_data[current_year]["low"]
            difference_this_year = this_year_high - current_price
            difference_high_low = this_year_high - this_year_low

            # Mean difference calculation
            mean_difference = sum(data["high"] - data["low"] for data in yearly_data.values()) / len(yearly_data)
            output_str += f"Mean difference (average of yearly high/low differences): ${mean_difference:.2f}\n"

            # Logic for buying recommendations
            if difference_this_year >= mean_difference:
                if total_splits:
                    output_str += f"Great time to buy {stock_symbol}: Current year's difference ${difference_this_year:.2f} >= Mean ${mean_difference:.2f} with splits.\n"
                elif self.is_stock_linear(stock_data):
                    output_str += f"Great time to buy {stock_symbol}: Stock chart indicates a strong linear trend.\n"
                else:
                    output_str += f"Check stock {stock_symbol} more closely: Stock chart is not linear.\n"
            elif difference_this_year > difference_high_low:
                output_str += f"Good time to buy {stock_symbol}: Current year's difference ${difference_this_year:.2f} > Difference high/low ${difference_high_low:.2f}\n"
            else:
                output_str += f"{stock_symbol} - Current difference ${difference_this_year:.2f} is not greater than mean ${mean_difference:.2f}\n"

            # Plotting the stock data
            fig = go.Figure(data=[go.Scatter(x=stock_data.index, y=stock_data['Close'], mode='lines')])
            fig.add_trace(go.Scatter(x=[stock_data.index[-1]], y=[current_price],
                                     mode='markers', marker=dict(color='red', size=10), name='Current Price'))
            fig.update_layout(title=f'{stock_symbol} Stock Price History', xaxis_title='Date',
                              yaxis_title='Close Price ($)')
            fig.show()

            self.generate_pdf(output_str, self.FILEPATH_PDF + r"\stock_report.pdf")

            pdf_path = self.save_plotly_fig_to_pdf(fig, stock_symbol)
            self.pdf_paths.append(pdf_path)

        # Debugging to ensure third-party outputs are included
        print(output_str)

        self.merge_pdfs(self.pdf_paths, self.FILEPATH_PDF + r'\combined_data.pdf')
        # Stock predictor called
        table_gen = TableGenerate()
        df = table_gen.get_dataframe()
        # Truncate company names if longer than 20 characters
        df['Company'] = df['Company'].apply(lambda x: x[:9] + '...' if len(x) > 9 else x)
        print("\nExtracted DataFrame:\n", df)

        # Print the formatted table
        print("\nFormatted Table:\n")
        print(tabulate(df, headers='keys', tablefmt='psql'))

        # Retrieve tickers from the DataFrame
        tickers = df['Ticker'].tolist()
        print(f"\nFound Tickers: {tickers}")

        # Initialize StockPredictor with the tickers
        stock_predictor = StockPredictorTwelveMonth(tickers)

        # Run forecasts and update the table with daily means
        updated_df = stock_predictor.add_monthly_means_to_table(df)

        # Save the final table to PDF
        stock_predictor.save_to_pdf(updated_df)

        self.combine_pdfs(self.FILEPATH_PDF + r'\stock_report.pdf',
                          self.FILEPATH_PDF + r'\combined_data.pdf',
                          self.FILEPATH_PDF + f'\Predictions_12_Months_{datetime.datetime.today().strftime("%b_%d")}.pdf',
                          self.FILEPATH_PDF + r'\combined.pdf')

    def combine_pdfs(self, pdf1_path, pdf2_path, pdf3_path, output_path):
        # Create a PDF merger object
        merger = PyPDF2.PdfMerger()

        # Append the three PDFs
        with open(pdf1_path, 'rb') as pdf1_file:
            merger.append(pdf1_file)

        with open(pdf2_path, 'rb') as pdf2_file:
            merger.append(pdf2_file)

        with open(pdf3_path, 'rb') as pdf3_file:
            merger.append(pdf3_file)

        # Write the combined PDF to the output file
        with open(output_path, 'wb') as output_file:
            merger.write(output_file)

    def merge_pdfs(self, pdf_paths, output_path, folder_path=None):
        merger = PyPDF2.PdfMerger()  # Use PdfMerger instead of PdfFileMerger
        for pdf in pdf_paths:
            pdf_file_path = os.path.join(folder_path, pdf) if folder_path else pdf
            merger.append(pdf_file_path)
        merger.write(output_path)
        merger.close()

    def delete_files_in_folder(self, folder_path=None):
        folder_path = folder_path or self.FILEPATH_PDF
        for filename_pdf in os.listdir(folder_path):
            file_path = os.path.join(folder_path, filename_pdf)
            if os.path.isfile(file_path):
                os.remove(file_path)
                print(f'Deleted: {file_path}')
            else:
                print(f'Skipped: {file_path}')

    def run(self):
        self.get_stock_data()
        # Send PDF Email
        filename = self.FILEPATH_PDF + r"\combined.pdf"
        email_subject = "Your Stock Analysis Report"
        recipient_email = "anar.rustamov0001@gmail.com"
        self.send_email_with_pdf(email_subject, recipient_email, filename)
        self.delete_files_in_folder()


if __name__ == "__main__":
    stock_symbols = [

        'AAPL', 'MSFT',
        'AMZN', 'GOOGL', 'NVDA',  # Technology
        'JNJ', 'UNH', 'PFE',  # Healthcare
        'PG', 'KO', 'WMT',  # Consumer Staples
        'JPM', 'BRK.B',    # Financial
        'CAT', 'BA',    # Industrial
        'XOM', 'CVX',   # Energy
        'NEE', 'DUK',  # Utilities
        'PLD', 'AMT', 'IRM',   # RealEstate

        'T', 'ARCC', 'BEP', 'NEE', 'JNJ', 'KO', 'BIP', 'CSCO', 'PG', 'PEP',  # Best Dividend

        'HOOD', 'TSLA', 'ABNB', 'MO', 'LYFT', 'DASH', 'UBER', 'META', 'SHOP',  'HIG', 'INTC', 'TM', 'MRK', 'GD',  # Random

        # 'AAPL','MSFT','AMZN','GOOG','TSLA','NVDA','FB','BRK.B','JPM','JNJ','V','WMT','PG','MA','UNH','HD','VZ','DIS','PFE','KO','NFLX','INTC','T','MRK','PEP','ABT','CSCO','ORCL','CMCSA','XOM','BAC','NKE','CVX','CRM','ABBV','MCD','LLY','TMO','MDT','WFC','HON','AMGN','PYPL','BMY','TXN','UPS','UNP','QCOM','SBUX','RTX','LIN','C','IBM','GS','ACN','SPGI','MO','BLK','SCHW','CAT','AMT','ADP','PLD','GOOGL','MS','GE','NEE','AMD','COST','PM','NOW','LOW','BKNG','CHTR'
        # ,'DHR','TGT','EL','MMC','ADI','SYK','COP','APD','ZTS','CB','AXP','CVS','MU','CL','INTU','DE','PGR','LMT','TMUS','MRNA','MMM','F','SNPS','AON','EQIX','ROP'

    ]  # You can add more stock symbols if needed.

    runner = StockAnalysisRunner(stock_symbols)
    runner.run()

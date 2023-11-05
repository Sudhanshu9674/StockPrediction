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
import sys
from stock_ratio.stock_name import StockName
from stock_ratio.overpricedornot import StockOverpriceVerifier
from stock_ratio.sector_pe_ration import SectorDataFetcher
from stock_ratio.stock_pe_ratio import PERatioGenerator


class StockAnalysisRunner:
    def __init__(self, stock_symbols):
        self.stock_symbols = stock_symbols
        self.FILEPATH_PDF = r"C:\Users\mourn\PycharmProjects\DataScienceLearning\sock_data\pdf_gen"
        self.pdf_paths = []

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
        output_path = fr"C:\Users\mourn\PycharmProjects\DataScienceLearning\sock_data\pdf_gen\{stock_symbol}_figure.pdf"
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
            ticker = yf.Ticker(stock_symbol)

            try:
                # Get the stock's historical data
                stock_data = ticker.history(period='max')
                # Get the current stock price
                current_price = ticker.history(period='1d')['Close'].iloc[0]
            except IndexError:
                print(f"Stock {stock_symbol} not found or might be delinted.")
                output_str += f"Stock {stock_symbol} not found or might be delinted."
                continue

            print("=" * 80)
            output_str += "=" * 76 + "\n"
            print(f"Stock Data for: {StockName.get_stock_name(stock_symbol)} - '{stock_symbol}'")
            output_str += f"Stock Data for: {StockName.get_stock_name(stock_symbol)} - '{stock_symbol}'\n"
            print("=" * 80)
            output_str += "=" * 76 + "\n"
            # Print the first few rows
            print(stock_data.tail())

            # Filter rows where the "Stock Splits" column is greater than 0.0
            split_data = stock_data[stock_data['Stock Splits'] > 0.0]

            # Print the filtered data
            print("Rows where Stock Splits > 0.0:")
            print(split_data)

            output_str += "Rows where Stock Splits > 0.0:\n"
            output_str += str(split_data)

            # Print the total stock splits and their impacts
            total_splits = split_data['Stock Splits'].sum()
            print(f"Total Stock Splits: {total_splits:.2f}")
            output_str += f"Total Stock Splits: {total_splits:.2f}\n"
            if total_splits == 0:
                result = current_price
            else:
                result = current_price * total_splits
            print(f"If it was not split price will be: ${result:.2f}")
            output_str += f"If it was not split price will be: ${result:.2f}\n"

            # Print the total dividends
            dividends_total = stock_data['Dividends'].sum()
            print(f"Dividends total: {dividends_total:.2f}")
            output_str += f"Dividends total: {dividends_total:.2f}\n"
            # Print current stock price
            print(f"Current {stock_symbol} stock price: ${current_price:.2f}")
            output_str += f"Current {stock_symbol} stock price: ${current_price:.2f}\n"
            # Extracting data for current and previous years
            current_year = datetime.datetime.now().year
            this_year_data = stock_data.loc[str(current_year)]
            last_year = current_year - 1
            last_year_data = stock_data.loc[str(last_year)]
            last_year2 = current_year - 2
            last_year_data2 = stock_data.loc[str(last_year2)]

            # Print price differences for the years
            this_year_high = this_year_data['High'].max()
            this_year_low = this_year_data['Low'].min()
            difference = this_year_high - current_price
            difference_high_low = this_year_high - this_year_low
            print(
                f"This year's high price ${this_year_high:.2f} Today's price ${current_price:.2f} Difference = ${difference:.2f}")
            output_str += f"This year's high price ${this_year_high:.2f} Today's price ${current_price:.2f} Difference = ${difference:.2f}\n"
            print(
                f"This year's high price ${this_year_high:.2f} This year low ${this_year_low:.2f} Difference = ${difference_high_low:.2f}")
            output_str += f"This year's high price ${this_year_high:.2f} This year low ${this_year_low:.2f} Difference = ${difference_high_low:.2f}\n"
            last_year_high = last_year_data['High'].max()
            last_year_low = last_year_data['Low'].min()
            difference_last_year = last_year_high - last_year_low
            print(
                f"Last year's high price ${last_year_high:.2f} Last year's low price ${last_year_low:.2f} Difference = ${difference_last_year:.2f}")
            output_str += f"Last year's high price ${last_year_high:.2f} Last year's low price ${last_year_low:.2f} Difference = ${difference_last_year:.2f}\n"

            last_year_high2 = last_year_data2['High'].max()
            last_year_low2 = last_year_data2['Low'].min()
            difference_last_year2 = last_year_high2 - last_year_low2
            print(
                f"2Last year's high price ${last_year_high2:.2f} 2Last year's low price ${last_year_low2:.2f} Difference = ${difference_last_year2:.2f}")
            output_str += f"2Last year's high price ${last_year_high2:.2f} 2Last year's low price ${last_year_low2:.2f} Difference = ${difference_last_year2:.2f}\n"

            mean_difference = (difference_last_year + difference_last_year2) / 2
            print(f"Mean difference value: ${mean_difference:.2f}")
            output_str += f"Mean difference value: ${mean_difference:.2f}"

            # Logic verification of suggestion stock buying
            if difference >= mean_difference:
                if total_splits != 0:
                    print(
                        f"Great time to buy {stock_symbol}: Current year's difference ${difference:.2f} is greater than or equal to the mean difference of ${mean_difference:.2f} and the stock has undergone splits.")
                    output_str += f"Great time to buy {stock_symbol}: Current year's difference ${difference:.2f} is greater than or equal to the mean difference of ${mean_difference:.2f} and the stock has undergone splits.\n"
                else:
                    if self.is_stock_linear(stock_data):  # This is the new logic.
                        print(f"Great time to buy {stock_symbol}: Stock chart indicates a strong linear trend.")
                        output_str += f"Great time to buy {stock_symbol}: Stock chart indicates a strong linear trend.\n"
                    else:
                        print(f"Check stock {stock_symbol} more closely: Stock chart is not linear.")
                        output_str += f"Check stock {stock_symbol} more closely: Stock chart is not linear.\n"
            elif difference > difference_last_year:
                print(
                    f"Good time to buy {stock_symbol}: Current year's difference ${difference:.2f} is greater than last year's ${difference_last_year:.2f}.")
                output_str += f"Good time to buy {stock_symbol}: Current year's difference ${difference:.2f} is greater than last year's ${difference_last_year:.2f}.\n"
            else:
                print(
                    f"Current difference is not greater than mean difference: ${difference:.2f} >= ${mean_difference:.2f}")
                output_str += f"Current difference is not greater than mean difference: ${difference:.2f} >= ${mean_difference:.2f}\n"

            # Check if there were any stock splits in the last 5 years
            five_years_ago = (pd.Timestamp.now() - pd.DateOffset(years=5)).tz_localize('America/New_York')
            last_5_years_data = stock_data.loc[stock_data.index >= five_years_ago]

            has_splits_last_5_years = (last_5_years_data['Stock Splits'] > 0.0).any()
            # Check if there were any dividends in the last 5 years
            dividends_last_5_years = last_5_years_data['Dividends'].sum()

            if not self.is_stock_linear(
                    stock_data) and last_year_low2 >= current_price and not has_splits_last_5_years and dividends_last_5_years <= 0:  # Modified this condition
                print(
                    f"{StockName.get_stock_name(stock_symbol)} Not recommended to buy. Last 2 Year Low ${last_year_low2:.2f} - ${current_price:.2f}")
                output_str += f"{StockName.get_stock_name(stock_symbol)} Not recommended to buy. Last 2 Year Low ${last_year_low2:.2f} - ${current_price:.2f}\n"

            # Plotting the stock data
            current_date = stock_data.index[-1]
            current_price = stock_data['Close'].iloc[-1]

            fig = go.Figure(data=[go.Scatter(x=stock_data.index,
                                             y=stock_data['Close'],
                                             mode='lines',
                                             name='Close Price',
                                             hoverinfo='x+y')])

            # Add a point for the current price
            fig.add_trace(go.Scatter(x=[current_date],
                                     y=[current_price],
                                     mode='markers',
                                     marker=dict(color='red', size=10),
                                     name='Current Price',
                                     hoverinfo='x+y'))

            fig.update_layout(title=f'{stock_symbol} Stock Price History',
                              xaxis_title='Date',
                              yaxis_title='Closing Price (in $)')
            fig.show()

            print("\n" + "-" * 80 + "\n")
            output_str += "\n" + "-" * 130 + "\n"

            this_year_high_date = this_year_data['High'].idxmax().strftime('%Y-%m-%d')
            this_year_low_date = this_year_data['Low'].idxmin().strftime('%Y-%m-%d')

            # Get dates of high and low prices for the last year
            last_year_high_date = last_year_data['High'].idxmax().strftime('%Y-%m-%d')
            last_year_low_date = last_year_data['Low'].idxmin().strftime('%Y-%m-%d')

            # Get dates of high and low prices for two years ago
            last_year_high_date2 = last_year_data2['High'].idxmax().strftime('%Y-%m-%d')
            last_year_low_date2 = last_year_data2['Low'].idxmin().strftime('%Y-%m-%d')

            # Print dates for high and low prices
            print(
                f"This year's high price date: {this_year_high_date} ${this_year_high:.2f} ${current_price:.2f} ${difference:.2f}")
            output_str += f"This year's high price date: {this_year_high_date} ${this_year_high:.2f} ${current_price:.2f} ${difference:.2f}\n"
            print(f"This year's low price date: {this_year_low_date} ${this_year_low:.2f}")
            output_str += f"This year's low price date: {this_year_low_date} ${this_year_low:.2f}\n"
            print(
                f"Last year's high price date: {last_year_high_date} ${last_year_high:.2f} ${difference_last_year:.2f}")
            output_str += f"Last year's high price date: {last_year_high_date} ${last_year_high:.2f} ${difference_last_year:.2f}\n"
            print(f"Last year's low price date: {last_year_low_date} ${last_year_low:.2f}")
            output_str += f"Last year's low price date: {last_year_low_date} ${last_year_low:.2f}\n"
            print(
                f"2 years ago high price date: {last_year_high_date2} ${last_year_high2:.2f} ${difference_last_year2:.2f}")
            output_str += f"2 years ago high price date: {last_year_high_date2} ${last_year_high2:.2f} ${difference_last_year2:.2f}\n"
            print(f"2 years ago low price date: {last_year_low_date2} ${last_year_low2:.2f}")
            output_str += f"2 years ago low price date: {last_year_low_date2} ${last_year_low2:.2f}\n"

            # Mean High and Low
            mean_high_last_3_years = np.mean([this_year_high, last_year_high, last_year_high2])
            mean_low_last_3_years = np.mean([this_year_low, last_year_low, last_year_low2])
            mean_last_3_year_dif = mean_high_last_3_years - mean_low_last_3_years

            print(f"Mean High of 3 years: ${mean_high_last_3_years:.2f} ${mean_last_3_year_dif:.2f}")
            output_str += f"Mean High of 3 years: ${mean_high_last_3_years:.2f} ${mean_last_3_year_dif:.2f}\n"
            print(f"Mean Low of 3 years: ${mean_low_last_3_years:.2f}")
            output_str += f"Mean Low of 3 years: ${mean_low_last_3_years:.2f}\n"

            if difference >= difference_high_low:
                print(f"Good time to buy: {difference:.2f} >= {difference_high_low:.2f}")
                output_str += f"Good time to buy: {difference:.2f} >= {difference_high_low:.2f}\n"
            else:
                print(
                    f"Current difference is not greater than this year difference: {difference:.2f} >= {difference_high_low:.2f}")
                output_str += f"Current difference is not greater than this year difference: {difference:.2f} >= {difference_high_low:.2f}\n"

            self.generate_pdf(output_str, self.FILEPATH_PDF + r"\stock_report.pdf")

            pdf_path = self.save_plotly_fig_to_pdf(fig, stock_symbol)
            self.pdf_paths.append(pdf_path)
            # get Stock PE ratio
            pe_ratio = PERatioGenerator.pe_ratio_generator(stock_symbol)
            stock_eps = PERatioGenerator.eps_generator(stock_symbol)
            print(f'The P/E ratio for {stock_symbol} is {pe_ratio} eps: {stock_eps}')
            output_str += f'The P/E ratio for {stock_symbol} is: {pe_ratio} and stock eps is: {stock_eps}\n'

            sector_fetcher = SectorDataFetcher()
            sector_ratio = sector_fetcher.stock_sector_ratio(stock_symbol)
            print(f"The P/E ratio based on stock sector {sector_ratio}")
            output_str += f'The P/E ratio based on stock sector {sector_ratio}\n'

            overprice_check = StockOverpriceVerifier()
            verify_stock = overprice_check.is_overpriced(current_price, stock_eps, sector_ratio)
            print(f"{stock_symbol} - {verify_stock}")
            output_str += f'{stock_symbol} - {verify_stock}\n'

        self.merge_pdfs(self.pdf_paths, self.FILEPATH_PDF + r'\combined_data.pdf')
        self.combine_pdfs(self.FILEPATH_PDF + r'\stock_report.pdf', self.FILEPATH_PDF + r'\combined_data.pdf',
                          self.FILEPATH_PDF + r'\combined.pdf')

    def combine_pdfs(self, pdf1_path, pdf2_path, output_path):
        # Create a PDF merger object
        merger = PyPDF2.PdfMerger()

        # Append the two PDFs
        with open(pdf1_path, 'rb') as pdf1_file:
            merger.append(pdf1_file)

        with open(pdf2_path, 'rb') as pdf2_file:
            merger.append(pdf2_file)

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
        'AAPL',
        # 'UBER', 'MSFT', 'AMZN', 'TSLA', 'T', 'ABNB', 'MO', 'HOOD', 'SQ', 'LYFT', 'DASH', 'NVDA', 'JPM', 'PG', 'META'
    ]  # You can add more stock symbols if needed.
    runner = StockAnalysisRunner(stock_symbols)
    runner.run()

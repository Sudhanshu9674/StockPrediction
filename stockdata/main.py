import argparse
import datetime
import os
import smtplib
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from io import BytesIO
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import PyPDF2
from config import EMAIL_CFG, NAME_MAPPING, PDF_OUTPUT, STOCK_SYMBOLS
from data_source import get_history
from env_utils import load_project_env
from fpdf import FPDF
from logging_config import get_logger, setup_logging
from prediction.StockPredictorTwelveMonth import StockPredictorTwelveMonth
from stock_ratio.overpricedornot import StockOverpriceVerifier
from stock_ratio.sector_pe_ratio import SectorDataFetcher
from stock_ratio.stock_name import StockName
from stock_ratio.stock_pe_ratio import PERatioGenerator
from stock_ratio.TableGenerate import TableGenerate
from tabulate import tabulate

load_project_env()


class StockAnalysisRunner:
    def __init__(self, stock_symbols):
        self.stock_symbols = stock_symbols
        self.pdf_output = PDF_OUTPUT
        self.mapping_file = NAME_MAPPING
        self.pdf_paths = []
        self.stock_name_cache = {}
        self._cache_lock = threading.Lock()
        # Worker pool size. Yahoo aggressively rate-limits concurrent requests,
        # so we default low (2) to stay under the 429 threshold; the data layer
        # also paces, backs off, and caches. Raise via STOCK_RUNNER_WORKERS only
        # if you have a keyed API fallback configured (see data_source.py).
        self.max_workers = int(os.environ.get("STOCK_RUNNER_WORKERS", "2"))
        self.logger = get_logger(__name__)

    def get_stock_name_cached(self, stock_symbol):
        with self._cache_lock:
            cached = self.stock_name_cache.get(stock_symbol)
        if cached is not None:
            return cached
        # Fetch outside the lock so a slow lookup doesn't serialize all workers.
        name = StockName.get_stock_name(stock_symbol)
        with self._cache_lock:
            self.stock_name_cache.setdefault(stock_symbol, name)
        return name

    def get_stock_data_for_last_5_years(self, stock_symbol):
        return get_history(stock_symbol, period="5y")

    def is_stock_linear(self, stock_data):
        """A stock is considered "linear" when its price track follows a straight
        line closely — i.e. a linear regression of close-vs-time has a high R² and
        a small slope relative to the price level. Endpoint comparison alone (the
        old test) treated 100→200→100 as linear; the slope/R² test does not."""
        if stock_data is None or stock_data.empty or 'Close' not in stock_data:
            return False

        close = stock_data['Close'].dropna().astype(float)
        if len(close) < 2 or float(close.iloc[0]) <= 0:
            return False

        x = np.arange(len(close), dtype=float)
        y = close.values
        slope, intercept = np.polyfit(x, y, 1)
        fitted = slope * x + intercept
        ss_res = float(np.sum((y - fitted) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0

        net_return = abs(float(close.iloc[-1]) - float(close.iloc[0])) / float(close.iloc[0])
        return bool(r_squared >= 0.85 and net_return < 0.05)

    def generate_pdf(self, content, filename):
        # fpdf uses latin-1 internally; replace characters it can't encode
        safe_content = content.encode("latin-1", errors="replace").decode("latin-1")
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", size=12)
        pdf.multi_cell(0, 10, safe_content)
        pdf.output(str(filename))

    def save_plotly_fig_to_pdf(self, fig, stock_symbol):
        output_path = self.pdf_output / f"{stock_symbol}_figure.pdf"
        buf = BytesIO()
        pio.write_image(fig, buf, format='pdf')
        buf.seek(0)
        with open(output_path, 'wb') as f:
            f.write(buf.read())
        return output_path

    def send_email_with_pdf(self, subject, receiver_email, pdf_filename):
        sender_email = EMAIL_CFG["sender"]
        message_body = EMAIL_CFG.get("body", "Please find your stock analysis report attached.")

        msg = MIMEMultipart()
        msg["From"] = sender_email
        msg["To"] = receiver_email
        msg["Subject"] = subject
        msg.attach(MIMEText(message_body, "plain"))

        try:
            with open(pdf_filename, "rb") as pdf_file:
                base_name = os.path.basename(str(pdf_filename))
                attachment = MIMEApplication(pdf_file.read(), _subtype="pdf")
                attachment.add_header("Content-Disposition", f"attachment; filename={base_name}")
                msg.attach(attachment)
        except FileNotFoundError:
            self.logger.error(f"PDF file not found: {pdf_filename}")
            return

        smtp_password = os.environ.get("SMTP_PASSWORD")
        if not smtp_password:
            self.logger.error("SMTP_PASSWORD environment variable not set.")
            return

        try:
            with smtplib.SMTP(EMAIL_CFG["smtp_server"], EMAIL_CFG["smtp_port"]) as server:
                server.starttls()
                server.login(sender_email, smtp_password)
                server.sendmail(sender_email, receiver_email, msg.as_string())
            self.logger.info("Email sent successfully.")
        except smtplib.SMTPException as e:
            self.logger.error(f"Error sending email: {e}")

    def _process_symbol(self, stock_symbol, generator, sector_fetcher,
                        overprice_check, current_year):
        """Compute everything for one ticker.

        Returns ``(text_section, record_or_None, pdf_path_or_None)``. Network
        and PDF rendering happen here, so this is what the thread pool runs.
        """
        lines = [f"\n{'-' * 20} {stock_symbol} {'-' * 20}"]
        stock_name = self.get_stock_name_cached(stock_symbol)

        try:
            stock_data = get_history(stock_symbol, period='max')
            if stock_data.empty:
                raise IndexError("empty history")
            # Reuse the max-period frame for the live price — saves a second
            # yfinance round-trip per ticker (≈ N × ~0.3 s for N symbols).
            current_price = float(stock_data['Close'].iloc[-1])
        except IndexError:
            self.logger.warning(f"Stock {stock_symbol} not found or delisted.")
            lines.append(f"Stock {stock_symbol} not found or might be delisted.")
            return "\n".join(lines) + "\n", None, None

        lines.append(f"Stock Data for: {stock_name} - '{stock_symbol}'")
        lines.append(f"Current stock price: {stock_symbol} - ${current_price:.2f}")

        stock_eps = generator.eps_generator(stock_symbol)
        pe_ratio = generator.pe_ratio_generator(stock_symbol)
        lines.append(f"The P/E ratio for {stock_symbol} is: {pe_ratio} and stock ESP is: {stock_eps}")

        sector_ratio = sector_fetcher.stock_sector_ratio(stock_symbol)
        lines.append(f"The P/E ratio {sector_fetcher._get_sector(stock_symbol)} sector - {sector_ratio}")

        if sector_ratio is not None:
            verify_stock = overprice_check.is_overpriced(current_price, stock_eps, sector_ratio)
        else:
            verify_stock = "Valuation check unavailable (sector P/E not found)"
        lines.append(f"{stock_symbol} - {verify_stock}")

        split_data = stock_data[stock_data['Stock Splits'] > 0.0]
        split_count = len(split_data)
        cumulative_factor = float(split_data['Stock Splits'].prod()) if split_count else 1.0
        lines.append(f"{split_count} - Times Stock Split")

        result = current_price * cumulative_factor if split_count else current_price
        lines.append(f"If not split, the price: ${result:.2f}")

        dividends_total = stock_data['Dividends'].sum()
        lines.append(f"Dividends total: ${dividends_total:.2f}")

        yearly_data = {}
        idx = stock_data.index
        if hasattr(idx, 'tz') and idx.tz is not None:
            idx = idx.tz_localize(None)
        for i in range(4):
            year = current_year - i
            try:
                year_data = stock_data[idx.year == year]
                if not year_data.empty:
                    yearly_data[year] = {
                        "high": year_data['High'].max(),
                        "low": year_data['Low'].min(),
                    }
                else:
                    self.logger.debug(f"No data for {stock_symbol} for year {year}")
            except Exception as e:
                self.logger.error(f"Error processing {stock_symbol} for year {year}: {e}")

        for year, data in yearly_data.items():
            difference = data["high"] - data["low"]
            if year == current_year:
                lines.append(f"Current year high: ${data['high']:.2f}, Current year low: ${data['low']:.2f}")
            else:
                lines.append(f"Year {year} high: ${data['high']:.2f}, low: ${data['low']:.2f}, difference: ${difference:.2f}")

        if not yearly_data or current_year not in yearly_data:
            self.logger.warning(f"Insufficient yearly data for {stock_symbol}, skipping recommendation.")
            return "\n".join(lines) + "\n", None, None

        this_year_high = yearly_data[current_year]["high"]
        this_year_low = yearly_data[current_year]["low"]
        difference_this_year = this_year_high - current_price
        difference_high_low = this_year_high - this_year_low
        mean_difference = sum(d["high"] - d["low"] for d in yearly_data.values()) / len(yearly_data)
        lines.append(f"Mean difference (average of yearly high/low differences): ${mean_difference:.2f}")

        if difference_this_year >= mean_difference:
            if split_count:
                lines.append(f"Great time to buy {stock_symbol}: diff ${difference_this_year:.2f} >= mean ${mean_difference:.2f} with splits.")
            elif self.is_stock_linear(stock_data):
                lines.append(f"Great time to buy {stock_symbol}: strong linear trend.")
            else:
                lines.append(f"Check {stock_symbol} more closely: chart is not linear.")
        elif difference_this_year > difference_high_low:
            lines.append(f"Good time to buy {stock_symbol}: diff ${difference_this_year:.2f} > high/low ${difference_high_low:.2f}")
        else:
            lines.append(f"{stock_symbol} - diff ${difference_this_year:.2f} not greater than mean ${mean_difference:.2f}")

        fig = go.Figure(data=[go.Scatter(x=stock_data.index, y=stock_data['Close'], mode='lines')])
        fig.add_trace(go.Scatter(x=[stock_data.index[-1]], y=[current_price],
                                 mode='markers', marker={"color": 'red', "size": 10}, name='Current Price'))
        fig.update_layout(title=f'{stock_symbol} Stock Price History',
                          xaxis_title='Date', yaxis_title='Close Price ($)')

        record = {
            "Company": stock_name,
            "Ticker": stock_symbol,
            "Current Price": round(float(current_price), 2),
            "High Price": round(float(this_year_high), 2),
            "Low Price": round(float(this_year_low), 2),
            "Dividends": round(float(dividends_total), 2),
            "P/E Ratio": pe_ratio if isinstance(pe_ratio, (int, float)) else None,
            "EPS": stock_eps if isinstance(stock_eps, (int, float)) else None,
        }
        pdf_path = self.save_plotly_fig_to_pdf(fig, stock_symbol)
        return "\n".join(lines) + "\n", record, pdf_path

    def get_stock_data(self):
        stock_records = []  # accumulate data for TableGenerate.from_data()
        generator = PERatioGenerator(stock_symbols=[], name_mapping_file=self.mapping_file)
        sector_fetcher = SectorDataFetcher()
        overprice_check = StockOverpriceVerifier()
        current_year = datetime.datetime.now().year

        # Ensure the output directory exists once, before fan-out, so worker
        # threads don't race on mkdir.
        self.pdf_output.mkdir(parents=True, exist_ok=True)

        # Per-ticker work is dominated by yfinance round-trips and plotly→PDF
        # rendering — both release the GIL, so a thread pool is the right
        # tool. Aggregate in original symbol order so the report is stable.
        results: dict[str, tuple[str, dict | None, Path | None]] = {}
        worker_count = max(1, min(self.max_workers, len(self.stock_symbols)))
        with ThreadPoolExecutor(max_workers=worker_count) as ex:
            futs = {
                ex.submit(self._process_symbol, sym, generator, sector_fetcher,
                          overprice_check, current_year): sym
                for sym in self.stock_symbols
            }
            for fut in as_completed(futs):
                sym = futs[fut]
                try:
                    results[sym] = fut.result()
                except Exception as e:
                    self.logger.error(f"Failed processing {sym}: {e}")
                    results[sym] = (
                        f"\n{'-' * 20} {sym} {'-' * 20}\n[Failed: {e}]\n",
                        None,
                        None,
                    )

        output_parts = []
        for sym in self.stock_symbols:
            text, record, pdf_path = results.get(sym, ("", None, None))
            output_parts.append(text)
            if record is not None:
                stock_records.append(record)
            if pdf_path is not None:
                self.pdf_paths.append(pdf_path)
        output_str = "".join(output_parts)

        # Single text report covering every ticker — written once after the
        # parallel fan-in so we don't overwrite each prior ticker's section.
        self.generate_pdf(output_str, self.pdf_output / "stock_report.pdf")

        self.logger.info("Stock data collection complete.")

        combined_data_path = self.pdf_output / 'combined_data.pdf'
        self.merge_pdfs(self.pdf_paths, combined_data_path)

        # Use structured data directly — no PDF parsing needed
        table_gen = TableGenerate.from_data(stock_records) if stock_records else TableGenerate()
        df = table_gen.get_dataframe()
        df['Company'] = df['Company'].apply(lambda x: x[:9] + '...' if len(x) > 9 else x)
        self.logger.info(f"\nFormatted Table:\n{tabulate(df, headers='keys', tablefmt='psql')}")

        tickers = df['Ticker'].tolist()
        self.logger.info(f"Found Tickers: {tickers}")

        stock_predictor = StockPredictorTwelveMonth(tickers)
        updated_df = stock_predictor.add_monthly_means_to_table(df)
        stock_predictor.save_to_pdf(updated_df)

        prediction_filename = f'Predictions_12_Months_{datetime.datetime.today().strftime("%b_%d")}.pdf'
        self.merge_pdfs(
            [
                self.pdf_output / 'stock_report.pdf',
                combined_data_path,
                self.pdf_output / prediction_filename,
            ],
            self.pdf_output / 'combined.pdf',
        )

    def merge_pdfs(self, pdf_paths, output_path):
        merger = PyPDF2.PdfMerger()
        for pdf in pdf_paths:
            merger.append(str(pdf))
        merger.write(str(output_path))
        merger.close()

    def delete_files_in_folder(self, folder_path=None):
        folder = folder_path or self.pdf_output
        for item in folder.iterdir():
            if item.is_file():
                item.unlink()
                self.logger.info(f"Deleted: {item}")

    def run(self):
        self.get_stock_data()
        combined_path = self.pdf_output / "combined.pdf"
        self.send_email_with_pdf(EMAIL_CFG["subject"], EMAIL_CFG["recipient"], combined_path)
        self.delete_files_in_folder()


def launch_dashboard(port: int | None = None) -> int:
    """Launch the Streamlit dashboard and wait for it to exit."""
    project_root = Path(__file__).resolve().parent.parent
    dashboard_path = Path(__file__).resolve().with_name("dashboard.py")
    command = [sys.executable, "-m", "streamlit", "run", str(dashboard_path)]
    if port is not None:
        command.extend(["--server.port", str(port)])
    return subprocess.run(command, cwd=str(project_root), check=False).returncode


def launch_batch_report_in_background() -> subprocess.Popen:
    """Start the full-stock PDF/email batch run without blocking dashboard launch."""
    project_root = Path(__file__).resolve().parent.parent
    main_path = Path(__file__).resolve()
    command = [sys.executable, str(main_path), "--batch"]
    return subprocess.Popen(command, cwd=str(project_root))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Launch the Streamlit dashboard or run the batch PDF report."
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Run the PDF/email batch report instead of the dashboard.",
    )
    parser.add_argument(
        "--port",
        type=int,
        help="Optional Streamlit port when launching the dashboard.",
    )
    parser.add_argument(
        "--email-on-start",
        action="store_true",
        help="Launch the dashboard and also start the full-stock PDF/email batch job.",
    )
    args = parser.parse_args(argv)

    if args.batch:
        setup_logging()
        runner = StockAnalysisRunner(STOCK_SYMBOLS)
        runner.run()
        return 0

    if args.email_on_start:
        launch_batch_report_in_background()

    return launch_dashboard(port=args.port)


if __name__ == "__main__":
    raise SystemExit(main())

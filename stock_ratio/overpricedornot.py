import yfinance as yf


class StockOverpriceVerifier:
    @classmethod
    def is_overpriced(cls, current_price, earnings_per_share, benchmark_pe_ratio):
        try:
            # Calculate the Price/Earnings (P/E) ratio for the stock.
            pe_ratio = current_price / earnings_per_share

            # Compare the calculated P/E ratio with the benchmark.
            if pe_ratio > benchmark_pe_ratio:
                return "Stock is overpriced."
            else:
                return "Stock is not overpriced."

        except ZeroDivisionError:
            return "Error: Earnings per share (EPS) cannot be zero."
        except Exception as e:
            return f"Error: {str(e)}"

#
# def is_stock_overpriced(ticker, sector_average_pe):
#     stock = yf.Ticker(ticker)
#     stock_info = stock.info
#     stock_pe = stock_info.get('trailingPE')
#
#     if stock_pe is None:
#         print(f'No P/E ratio available for {ticker}.')
#         return None
#
#     if stock_pe > sector_average_pe:
#         return True
#     else:
#         return False
#
#
# # Assuming the average P/E ratio for the tech sector is 26 (this is a hypothetical number)
# tech_sector_average_pe = 34
#
# # Check if Apple's stock is overpriced based on the P/E ratio
# ticker = 'AAPL'
# overpriced = is_stock_overpriced(ticker, tech_sector_average_pe)
#
# if overpriced is None:
#     print(f'No data available to determine if {ticker} is overpriced.')
# elif overpriced:
#     print(f'{ticker} is overpriced based on its P/E ratio compared to the tech sector average.')
# else:
#     print(f'{ticker} is not overpriced based on its P/E ratio compared to the tech sector average.')

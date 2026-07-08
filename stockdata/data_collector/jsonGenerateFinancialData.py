import json

import requests
from bs4 import BeautifulSoup


def get_financial_data_by_ticker(ticker):
    """
    Fetches the numeric gross profit and revenue data for the given stock ticker.

    :param ticker: Stock ticker symbol (e.g., "PG" for Procter & Gamble)
    :return: Gross profit and revenue as a JSON object
    """
    url = f"https://stockanalysis.com/stocks/{ticker}/statistics/"
    print('URL: ', url)
    try:
        # Send a GET request to the URL
        response = requests.get(url)
        response.raise_for_status()

        # Parse the HTML content of the page
        soup = BeautifulSoup(response.text, 'html.parser')

        # Fetch Revenue
        revenue_element = soup.find('a', class_='text-default', href=f'/stocks/{ticker.lower()}/revenue/')
        revenue = None
        revenue_title = None
        if revenue_element:
            revenue_value_td = revenue_element.find_next('td')  # Locate the adjacent <td>
            if revenue_value_td:
                revenue_title = revenue_value_td.get('title')  # Extract the title attribute
                revenue_text = revenue_value_td.text.strip()  # Extract the visible text
                revenue = parse_value_to_numeric(revenue_title or revenue_text)  # Prefer title, fallback to text

        # Fetch Gross Profit
        gross_profit_td = soup.select_one(
            "table[data-test='statistics-table'] tr:has(td:-soup-contains('Gross Profit')) > td:nth-of-type(1)"
        )
        gross_profit = None
        gross_profit_title = None
        if gross_profit_td:
            gross_profit_value_td = gross_profit_td.find_next('td')  # Locate the adjacent <td>
            if gross_profit_value_td:
                gross_profit_title = gross_profit_value_td.get('title')  # Extract the title attribute
                gross_profit_text = gross_profit_value_td.text.strip()  # Extract the visible text
                gross_profit = parse_value_to_numeric(
                    gross_profit_title or gross_profit_text)  # Prefer title, fallback to text

        # Fetch Operating Income
        operating_income_td = soup.select_one(
            "table[data-test='statistics-table'] tr:has(td:-soup-contains('Operating Income')) > td:nth-of-type(1)"
        )
        operating_income = None
        operating_income_title = None
        if operating_income_td:
            operating_income_value_td = operating_income_td.find_next('td')  # Locate the adjacent <td>
            if operating_income_value_td:
                operating_income_title = operating_income_value_td.get('title')  # Extract the title attribute
                operating_income_text = operating_income_value_td.text.strip()  # Extract the visible text
                operating_income = parse_value_to_numeric(
                    operating_income_title or operating_income_text)  # Prefer title, fallback to text

        # Fetch Net Income
        net_income_td = soup.select_one(
            "table[data-test='statistics-table'] tr:has(td:-soup-contains('Net Income')) > td:nth-of-type(1)"
        )
        net_income = None
        net_income_title = None
        if net_income_td:
            net_income_value_td = net_income_td.find_next('td')  # Locate the adjacent <td>
            if net_income_value_td:
                net_income_title = net_income_value_td.get('title')  # Extract the title attribute
                net_income_text = net_income_value_td.text.strip()  # Extract the visible text
                net_income = parse_value_to_numeric(
                    net_income_title or net_income_text)  # Prefer title, fallback to text

        # Fetch EBITDA
        ebitda_td = soup.select_one("div.mt-3\\.5 div:nth-of-type(3) td:-soup-contains('EBITDA')")
        ebitda = None
        ebitda_title = None
        if ebitda_td:
            ebitda_value_td = ebitda_td.find_next_sibling('td')  # Navigate to the adjacent <td>
            if ebitda_value_td:
                ebitda_title = ebitda_value_td.get('title')  # Extract the title attribute
                ebitda_text = ebitda_value_td.text.strip()  # Extract the visible text
                ebitda = parse_value_to_numeric(ebitda_title or ebitda_text)  # Prefer title, fallback to text

        # Fetch EBIT
        ebit_td = soup.select_one(
            "div.mt-3\\.5 > div.flex.flex-col > div:nth-of-type(3) tr:nth-of-type(7) td.px-\\[5px\\]"
        )
        ebit = None
        ebit_title = None
        if ebit_td:
            ebit_value_td = ebit_td.find_next_sibling('td')  # Navigate to the adjacent <td> for the value
            if ebit_value_td:
                ebit_title = ebit_value_td.get('title')  # Extract the title attribute
                ebit_text = ebit_value_td.text.strip()  # Extract the visible text
                ebit = parse_value_to_numeric(ebit_title or ebit_text)  # Prefer title, fallback to text

        # Fetch EPS
        eps_label_td = soup.select_one("td:has(span:-soup-contains('Earnings Per Share (EPS)'))")
        eps = None
        eps_title = None
        if eps_label_td:
            eps_value_td = eps_label_td.find_next_sibling('td')  # Navigate to the adjacent <td>
            if eps_value_td:
                eps_title = eps_value_td.get('title')  # Extract the title attribute
                eps_text = eps_value_td.text.strip()  # Extract the visible text
                eps = parse_value_to_numeric(eps_title or eps_text)  # Prefer title, fallback to text

        # Fetch Total Debt
        total_debt_td = soup.select_one("span:-soup-contains('Total Debt')")
        total_debt = None
        total_debt_title = None
        if total_debt_td:
            total_debt_value_td = total_debt_td.find_parent('td').find_next_sibling(
                'td')  # Navigate to the adjacent <td>
            if total_debt_value_td:
                total_debt_title = total_debt_value_td.get('title')  # Extract the title attribute
                total_debt_text = total_debt_value_td.text.strip()  # Extract the visible text
                total_debt = parse_value_to_numeric(
                    total_debt_title or total_debt_text)  # Prefer title, fallback to text

        # Fetch Equity
        equity_span = soup.select_one("span:-soup-contains('Equity (Book Value)')")
        equity = None
        equity_title = None
        if equity_span:
            equity_value_td = equity_span.find_parent('td').find_next_sibling('td')  # Navigate to the adjacent <td>
            if equity_value_td:
                equity_title = equity_value_td.get('title')  # Extract the title attribute
                equity_text = equity_value_td.text.strip()  # Extract the visible text
                equity = parse_value_to_numeric(equity_title or equity_text)  # Prefer title, fallback to text

        # Fetch Shares Outstanding
        shares_outstanding_td = soup.select_one(
            "#main div:nth-of-type(1) div:nth-of-type(4) tr:nth-of-type(2) td:first-child"
        )
        shares_outstanding = None
        shares_outstanding_title = None
        if shares_outstanding_td:
            shares_outstanding_value_td = shares_outstanding_td.find_next_sibling('td')  # Navigate to the adjacent <td>
            if shares_outstanding_value_td:
                shares_outstanding_title = shares_outstanding_value_td.get('title')  # Extract the title attribute
                shares_outstanding_text = shares_outstanding_value_td.text.strip()  # Extract the visible text
                shares_outstanding = parse_value_to_numeric(
                    shares_outstanding_title or shares_outstanding_text)  # Prefer title, fallback to text

        # Operating Cash Flow
        operating_cash_flow_span = soup.select_one("span:-soup-contains('Operating Cash Flow')")
        operating_cash_flow_title = None
        operating_cash_flow = None  # Initialize the final numeric value
        if operating_cash_flow_span:
            operating_cash_flow_value_td = operating_cash_flow_span.find_parent('td').find_next_sibling(
                'td')  # Navigate to the adjacent <td>
            if operating_cash_flow_value_td:
                operating_cash_flow_title = operating_cash_flow_value_td.get('title')  # Extract the title attribute
                if operating_cash_flow_title:
                    operating_cash_flow = parse_value_to_numeric(operating_cash_flow_title)  # Convert to numeric

        # Fetch Capital Expenditures
        capital_expenditures_span = soup.select_one(
            "#main div:nth-of-type(2) > div:nth-of-type(5) tr:nth-of-type(2) span")
        capital_expenditures = None
        capital_expenditures_title = None
        if capital_expenditures_span:
            capital_expenditures_value_td = capital_expenditures_span.find_parent('td').find_next_sibling(
                'td')  # Navigate to the adjacent <td>
            if capital_expenditures_value_td:
                capital_expenditures_title = capital_expenditures_value_td.get('title')  # Extract the title attribute
                capital_expenditures_text = capital_expenditures_value_td.text.strip()  # Extract the visible text
                capital_expenditures = parse_value_to_numeric(
                    capital_expenditures_title or capital_expenditures_text)  # Prefer title, fallback to text

        # Fetch Gross Margin
        gross_margin_td = soup.select_one(
            "#main div:nth-of-type(2) > div:nth-of-type(6) tr:nth-of-type(1) > td:nth-of-type(1)")
        gross_margin = None
        gross_margin_title = None
        if gross_margin_td:
            gross_margin_value_td = gross_margin_td.find_next_sibling('td')  # Navigate to the adjacent <td>
            if gross_margin_value_td:
                gross_margin_title = gross_margin_value_td.get('title')  # Extract the title attribute
                gross_margin_text = gross_margin_value_td.text.strip()  # Extract the visible text

                # Prefer title for numeric conversion; clean percentage symbols
                gross_margin_raw = gross_margin_title or gross_margin_text
                if gross_margin_raw:
                    gross_margin = parse_value_to_numeric(gross_margin_raw.replace('%', ''))  # Remove % symbol

        # Fetch PEG Ratio
        peg_ratio_span = soup.select_one("#main div:nth-of-type(5) tr:nth-of-type(9) span")
        peg_ratio = None
        peg_ratio_title = None
        if peg_ratio_span:
            peg_ratio_value_td = peg_ratio_span.find_parent('td').find_next_sibling(
                'td')  # Navigate to the adjacent <td>
            if peg_ratio_value_td:
                peg_ratio_title = peg_ratio_value_td.get('title')  # Extract the title attribute
                peg_ratio_text = peg_ratio_value_td.text.strip()  # Extract the visible text
                # Prefer title for numeric conversion; fallback to text
                peg_ratio = parse_value_to_numeric(peg_ratio_title or peg_ratio_text)

        # Fetch Beta
        beta_td = soup.select_one(
            "#main > .space-y-5 > div:nth-of-type(2) > div:nth-of-type(1) tr:nth-of-type(1) > td:nth-of-type(1)")
        beta = None
        beta_title = None
        if beta_td:
            beta_value_td = beta_td.find_next_sibling('td')  # Navigate to the adjacent <td>
            if beta_value_td:
                beta_title = beta_value_td.get('title')  # Extract the title attribute
                beta_text = beta_value_td.text.strip()  # Extract the visible text
                # Prefer title for numeric conversion; fallback to text
                beta = parse_value_to_numeric(beta_title or beta_text)

        # Fetch Short Interest
        short_interest_td = soup.select_one(
            "#main > .space-y-5 > div:nth-of-type(2) > div:nth-of-type(2) tr:nth-of-type(1) > td:nth-of-type(1)")
        short_interest = None
        short_interest_title = None
        if short_interest_td:
            short_interest_value_td = short_interest_td.find_next_sibling('td')  # Navigate to the adjacent <td>
            if short_interest_value_td:
                short_interest_title = short_interest_value_td.get('title')  # Extract the title attribute
                short_interest_text = short_interest_value_td.text.strip()  # Extract the visible text
                # Prefer title for numeric conversion; fallback to text
                short_interest = parse_value_to_numeric(short_interest_title or short_interest_text)

        # Return both as JSON
        if gross_profit is not None or revenue is not None:
            return json.dumps({
                # "ticker": ticker,
                "revenue": revenue,
                "gross_profit": gross_profit,
                "operating_income": operating_income,
                "net_income": net_income,
                "ebitda": ebitda,
                "ebit": ebit,
                "eps": eps,
                "total_debt": total_debt,
                "equity": equity,
                "shares_outstanding": shares_outstanding,
                "operating_cash_flow": operating_cash_flow,
                "capital_expenditures": capital_expenditures,
                "gross_margin": gross_margin,
                "peg_ratio": peg_ratio,
                "beta": beta,
                "short_interest": short_interest
            }, indent=4)
        else:
            return json.dumps({
                "ticker": ticker,
                "error": "Financial data not found for the given ticker."
            }, indent=4)
    except Exception as e:
        return json.dumps({
            "ticker": ticker,
            "error": f"An error occurred: {str(e)}"
        }, indent=4)


def parse_value_to_numeric(value_str):
    """
    Converts a value string (revenue, profit, or numeric amounts) into a numeric value.

    :param value_str: Value string (e.g., "43.43B", "$5.80", "19,244,000,000")
    :return: Numeric value (e.g., 43430000000.0, 5.80, 19244000000.0) or None if parsing fails
    """
    try:
        # Remove dollar signs and commas, then strip whitespace
        value_str = value_str.replace('$', '').replace(',', '').strip()

        # Handle suffixes
        if value_str.endswith('B'):
            return float(value_str[:-1]) * 1e9
        elif value_str.endswith('M'):
            return float(value_str[:-1]) * 1e6
        elif value_str.endswith('K'):
            return float(value_str[:-1]) * 1e3
        else:
            # Handle plain numbers
            return float(value_str)
    except ValueError:
        return None



# Example usage
ticker = "HIG"
result = get_financial_data_by_ticker(ticker)
print(result)

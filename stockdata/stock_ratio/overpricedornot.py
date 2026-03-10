import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from logging_config import get_logger

logger = get_logger(__name__)


class StockOverpriceVerifier:
    @classmethod
    def is_overpriced(cls, current_price, earnings_per_share, benchmark_pe_ratio) -> str:
        """
        Compare the stock's P/E ratio against a sector benchmark.

        Edge cases handled:
        - Non-numeric EPS (e.g. "Error", None) -> returns informative message
        - Negative EPS (loss-making company) -> P/E is meaningless, noted explicitly
        - Zero EPS -> avoids ZeroDivisionError
        - Non-numeric benchmark -> returns informative message
        """
        try:
            eps = float(earnings_per_share)
        except (TypeError, ValueError):
            logger.debug(f"Non-numeric EPS value: {earnings_per_share!r}")
            return "Valuation check unavailable (EPS not numeric)."

        try:
            benchmark = float(benchmark_pe_ratio)
        except (TypeError, ValueError):
            logger.debug(f"Non-numeric benchmark P/E: {benchmark_pe_ratio!r}")
            return "Valuation check unavailable (benchmark P/E not numeric)."

        if eps == 0:
            return "Valuation check unavailable (EPS is zero)."

        if eps < 0:
            return "Company is loss-making (negative EPS) — P/E ratio not meaningful."

        pe_ratio = current_price / eps

        if pe_ratio > benchmark:
            return f"Stock may be overpriced (P/E {pe_ratio:.1f} > sector {benchmark:.1f})."
        else:
            return f"Stock appears fairly valued (P/E {pe_ratio:.1f} <= sector {benchmark:.1f})."

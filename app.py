"""Convenience launcher for the StockPrediction app."""
import sys
from pathlib import Path


def run(argv=None) -> int:
    root = Path(__file__).resolve().parent
    stockdata_dir = root / "stockdata"
    if str(stockdata_dir) not in sys.path:
        sys.path.insert(0, str(stockdata_dir))

    from main import main as stockdata_main

    return stockdata_main(sys.argv[1:] if argv is None else argv)


if __name__ == "__main__":
    raise SystemExit(run())

"""Pytest bootstrap.

Adds the ``stockdata`` package directory to ``sys.path`` once for the whole
test session, so individual test modules don't each need to manipulate the
path. (``pythonpath`` in pyproject.toml covers modern pytest; this is a
belt-and-braces fallback for older runners and direct invocation.)
"""
import sys
from pathlib import Path

_STOCKDATA = Path(__file__).resolve().parent / "stockdata"
if str(_STOCKDATA) not in sys.path:
    sys.path.insert(0, str(_STOCKDATA))

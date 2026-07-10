"""
Central configuration loader.
Reads config.yaml from the project root and exposes typed constants.
"""
from pathlib import Path

import yaml

_HERE = Path(__file__).resolve().parent      # stockdata/
PROJECT_ROOT = _HERE.parent                  # DataScienceLearning/


_REQUIRED_KEYS = {
    "stocks": ["symbols"],
    "email": ["sender", "recipient", "smtp_server", "smtp_port"],
    "paths": ["pdf_output", "name_mapping", "scraper_data", "log_file"],
}


def load_config() -> dict:
    config_path = PROJECT_ROOT / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"config.yaml not found at {config_path}")
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError("config.yaml must be a YAML mapping at the top level.")
    for section, keys in _REQUIRED_KEYS.items():
        if section not in cfg:
            raise KeyError(f"config.yaml is missing required section: '{section}'")
        for key in keys:
            if key not in cfg[section]:
                raise KeyError(f"config.yaml [{section}] is missing required key: '{key}'")
    return cfg


def load_stock_categories() -> dict[str, list[str]]:
    """Group tickers under the ``# Category`` comment headers in config.yaml.

    ``yaml.safe_load`` discards comments, so we parse the raw ``stocks.symbols``
    block textually: each ``# Header`` comment starts a category, and every
    ``- TICKER`` line beneath it (until the next header or the end of the block)
    belongs to that category. Tickers appearing before any header fall under
    "Uncategorized". Insertion order is preserved so the UI lists categories in
    file order.
    """
    config_path = PROJECT_ROOT / "config.yaml"
    categories: dict[str, list[str]] = {}
    current = "Uncategorized"
    symbols_indent: int | None = None

    with open(config_path) as f:
        lines = f.readlines()

    in_block = False
    for raw in lines:
        stripped = raw.strip()
        indent = len(raw) - len(raw.lstrip(" "))

        if not in_block:
            # Enter the block once we see the `symbols:` key.
            if stripped.startswith("symbols:"):
                in_block = True
                symbols_indent = indent
            continue

        if not stripped:
            continue  # blank line — keep scanning
        # A non-blank line indented at/above `symbols:` ends the block
        # (e.g. the next top-level key like `paths:`), unless it's a comment.
        if indent <= (symbols_indent or 0) and not stripped.startswith("#"):
            break

        if stripped.startswith("#"):
            current = stripped.lstrip("#").strip() or "Uncategorized"
        elif stripped.startswith("- "):
            ticker = stripped[2:].strip().strip("'\"")
            if ticker:
                categories.setdefault(current, []).append(ticker)

    # Drop an empty leading "Uncategorized" bucket if nothing landed in it.
    if not categories.get("Uncategorized"):
        categories.pop("Uncategorized", None)
    return categories


CONFIG = load_config()

# --- Convenience accessors ---
STOCK_SYMBOLS: list[str] = CONFIG["stocks"]["symbols"]
STOCK_CATEGORIES: dict[str, list[str]] = load_stock_categories()
EMAIL_CFG: dict = CONFIG["email"]
LOG_CFG: dict = CONFIG.get("logging", {})

PDF_OUTPUT: Path = PROJECT_ROOT / CONFIG["paths"]["pdf_output"]
NAME_MAPPING: Path = PROJECT_ROOT / CONFIG["paths"]["name_mapping"]
SCRAPER_DATA: Path = PROJECT_ROOT / CONFIG["paths"]["scraper_data"]
LOG_FILE: Path = PROJECT_ROOT / CONFIG["paths"]["log_file"]

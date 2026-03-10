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
    with open(config_path, "r") as f:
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


CONFIG = load_config()

# --- Convenience accessors ---
STOCK_SYMBOLS: list[str] = CONFIG["stocks"]["symbols"]
EMAIL_CFG: dict = CONFIG["email"]
LOG_CFG: dict = CONFIG.get("logging", {})

PDF_OUTPUT: Path = PROJECT_ROOT / CONFIG["paths"]["pdf_output"]
NAME_MAPPING: Path = PROJECT_ROOT / CONFIG["paths"]["name_mapping"]
SCRAPER_DATA: Path = PROJECT_ROOT / CONFIG["paths"]["scraper_data"]
LOG_FILE: Path = PROJECT_ROOT / CONFIG["paths"]["log_file"]

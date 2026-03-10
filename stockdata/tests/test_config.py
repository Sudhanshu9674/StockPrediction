"""
Tests for the config loader.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class TestConfig:
    def test_config_loads_without_error(self):
        from config import CONFIG
        assert CONFIG is not None
        assert isinstance(CONFIG, dict)

    def test_stock_symbols_is_nonempty_list(self):
        from config import STOCK_SYMBOLS
        assert isinstance(STOCK_SYMBOLS, list)
        assert len(STOCK_SYMBOLS) > 0

    def test_known_tickers_present(self):
        from config import STOCK_SYMBOLS
        for ticker in ("AAPL", "MSFT", "NVDA", "GOOGL"):
            assert ticker in STOCK_SYMBOLS

    def test_pdf_output_is_path(self):
        from config import PDF_OUTPUT
        assert isinstance(PDF_OUTPUT, Path)

    def test_name_mapping_is_path(self):
        from config import NAME_MAPPING
        assert isinstance(NAME_MAPPING, Path)

    def test_email_cfg_has_required_keys(self):
        from config import EMAIL_CFG
        for key in ("sender", "recipient", "smtp_server", "smtp_port"):
            assert key in EMAIL_CFG, f"Missing email config key: {key}"

    def test_project_root_exists(self):
        from config import PROJECT_ROOT
        assert PROJECT_ROOT.exists()

    def test_config_yaml_present(self):
        from config import PROJECT_ROOT
        assert (PROJECT_ROOT / "config.yaml").exists()

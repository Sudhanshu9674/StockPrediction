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


class TestStockCategories:
    def test_categories_parsed_and_ordered_dict(self):
        from config import STOCK_CATEGORIES
        assert isinstance(STOCK_CATEGORIES, dict)
        assert len(STOCK_CATEGORIES) > 0
        # Every value is a non-empty list of ticker strings.
        for name, tickers in STOCK_CATEGORIES.items():
            assert isinstance(name, str) and name
            assert isinstance(tickers, list) and tickers
            assert all(isinstance(t, str) and t for t in tickers)

    def test_categories_cover_all_symbols_without_dupes(self):
        from config import STOCK_CATEGORIES, STOCK_SYMBOLS
        flat = [t for tickers in STOCK_CATEGORIES.values() for t in tickers]
        # No ticker is double-counted, and the union equals the flat symbol list.
        assert len(flat) == len(set(flat)), "a ticker appears in two categories"
        assert set(flat) == set(STOCK_SYMBOLS)

    def test_known_category_headers_present(self):
        from config import STOCK_CATEGORIES
        assert "Technology" in STOCK_CATEGORIES
        assert "AAPL" in STOCK_CATEGORIES["Technology"]

    def test_parser_groups_headers_and_ignores_top_level_keys(self, tmp_path):
        """Directly exercise the textual parser on a synthetic config."""
        import config
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "stocks:\n"
            "  symbols:\n"
            "    # Tech\n"
            "    - AAPL\n"
            "    - MSFT\n"
            "    # Energy\n"
            "    - XOM\n"
            "paths:\n"
            "  pdf_output: x\n"
        )
        orig = config.PROJECT_ROOT
        try:
            config.PROJECT_ROOT = tmp_path
            cats = config.load_stock_categories()
        finally:
            config.PROJECT_ROOT = orig
        assert cats == {"Tech": ["AAPL", "MSFT"], "Energy": ["XOM"]}

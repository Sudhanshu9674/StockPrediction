"""
Tests for PERatioGenerator utility methods.
"""
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stock_ratio.stock_pe_ratio import PERatioGenerator


class TestPERatioGenerator:
    def setup_method(self):
        self.gen = PERatioGenerator(stock_symbols=[], name_mapping_file=None)

    def test_load_name_mapping_invalid_path_returns_empty_dict(self):
        result = PERatioGenerator.load_name_mapping("nonexistent_file.json")
        assert result == {}

    def test_remove_suffix_inc(self):
        result = self.gen.remove_company_suffix("Apple Inc.")
        assert "inc" not in result.lower()

    def test_remove_suffix_corporation(self):
        result = self.gen.remove_company_suffix("Microsoft Corporation")
        assert "corporation" not in result.lower()

    def test_remove_dotcom(self):
        result = self.gen.remove_company_suffix("Amazon.com")
        assert ".com" not in result.lower()

    def test_remove_suffix_converts_to_lowercase(self):
        result = self.gen.remove_company_suffix("Tesla Inc")
        assert result == result.lower()

    def test_remove_suffix_replaces_spaces_with_hyphens(self):
        result = self.gen.remove_company_suffix("Some Company Inc")
        assert " " not in result

    def test_name_in_mapping_returned_unchanged(self):
        self.gen.name_mapping = {"apple": "apple"}
        # value exists in mapping values → returned as-is
        result = self.gen.remove_company_suffix("apple")
        assert result == "apple"


class TestPERatioGeneratorWithMapping:
    def test_load_valid_json(self, tmp_path):
        import json
        mapping = {"Apple Inc": "apple"}
        f = tmp_path / "mapping.json"
        f.write_text(json.dumps(mapping))
        result = PERatioGenerator.load_name_mapping(str(f))
        assert result == mapping

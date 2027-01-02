#!/usr/bin/env python3
"""Tests for uncovered paths in api_config and api_keys."""

import os
import tempfile
from unittest.mock import patch

from audify.utils.api_config import CommercialAPIConfig
from audify.utils.api_keys import APIKeyManager


class TestCommercialAPIConfigNoKey:
    """Test CommercialAPIConfig when no API key is found."""

    def test_no_api_key_warning(self):
        """Test that missing API key results in None."""
        with patch(
            "audify.utils.api_keys.get_api_key",
            return_value=None,
        ):
            config = CommercialAPIConfig(model="deepseek-chat")
            assert config.api_key is None


class TestAPIKeyManagerLoadError:
    """Test APIKeyManager when keys file has load errors."""

    def test_load_keys_nonexistent_file(self, monkeypatch):
        """Test loading from nonexistent file."""
        # Clear environment variable that would override file key
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

        manager = APIKeyManager(keys_file="/nonexistent/.keys")
        assert manager.get_key("DEEPSEEK") is None

    def test_load_keys_permission_error(self, monkeypatch):
        """Test permission error reading keys file."""
        # Clear environment variable that would override file key
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".keys", delete=False
        ) as f:
            f.write("DEEPSEEK=test-key\n")
            path = f.name

        try:
            # Path.read_text is what the loader calls (chmod 0o000 does not
            # block root, and pathlib does not go through builtins.open).
            with patch("pathlib.Path.read_text", side_effect=PermissionError):
                manager = APIKeyManager(keys_file=path)
                assert manager.get_key("DEEPSEEK") is None
        finally:
            os.unlink(path)

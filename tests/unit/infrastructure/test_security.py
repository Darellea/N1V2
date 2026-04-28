from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from infrastructure.exceptions import ConfigError
from infrastructure.security.sanitizer import sanitize_string, sanitize_symbol, SanitizationError
from infrastructure.security.secrets import SecretRef, resolve


class TestSanitizeString:
    def test_rejects_null_bytes(self) -> None:
        with pytest.raises(SanitizationError, match="null bytes"):
            sanitize_string("hello\x00world", field_name="test")

    def test_strips_whitespace(self) -> None:
        result = sanitize_string("  hello  ", field_name="test")
        assert result == "hello"


class TestSanitizeSymbol:
    def test_rejects_invalid_symbols(self) -> None:
        with pytest.raises(SanitizationError, match="symbol"):
            sanitize_symbol("invalid symbol with spaces")

    def test_accepts_valid_symbol(self) -> None:
        result = sanitize_symbol("btc/usdt")
        assert result == "BTC/USDT"


class TestSecretRef:
    def test_construction(self) -> None:
        ref = SecretRef(env_var="MY_SECRET", required=True, redacted_hint="my_secret")
        assert ref.env_var == "MY_SECRET"
        assert ref.required is True


class TestResolve:
    def test_reads_from_environment_variable(self) -> None:
        with patch.dict(os.environ, {"MY_SECRET": "super_secret_value"}, clear=True):
            ref = SecretRef(env_var="MY_SECRET")
            result = resolve(ref)
            assert result == "super_secret_value"

    def test_raises_on_missing_required_secret(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            ref = SecretRef(env_var="MISSING_SECRET", required=True)
            with pytest.raises(ConfigError, match="MISSING_SECRET"):
                resolve(ref)
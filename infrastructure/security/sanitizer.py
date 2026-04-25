from __future__ import annotations

import re
from urllib.parse import urlparse

from infrastructure.exceptions import ErrorCode, InfrastructureError


class SanitizationError(InfrastructureError):
    """Raised when an input value fails sanitization or validation."""

    error_code: ErrorCode = ErrorCode.CONFIG_ERROR
    retryable: bool = False

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code=ErrorCode.CONFIG_ERROR, retryable=False)


_MAX_ERR_VAL_LEN = 50


def _truncate(value: str) -> str:
    if len(value) <= _MAX_ERR_VAL_LEN:
        return value
    return value[:_MAX_ERR_VAL_LEN] + "..."


def sanitize_string(
    value: str,
    max_length: int = 1024,
    field_name: str = "",
) -> str:
    """Sanitize a generic string input.

    Performs the following steps:
    1. Strips leading and trailing whitespace.
    2. Rejects null bytes (``\\x00``).
    3. Enforces *max_length*.

    Args:
        value: The raw input string.
        max_length: Maximum permitted length after stripping.
        field_name: Identifier for the field, used only in error messages.

    Returns:
        The stripped string.

    Raises:
        SanitizationError: If the value contains null bytes or exceeds
            *max_length*.
    """
    stripped = value.strip()

    if "\x00" in stripped:
        raise SanitizationError(
            f"Field '{field_name}' contains null bytes: {_truncate(stripped)!r}",
        )

    if len(stripped) > max_length:
        raise SanitizationError(
            f"Field '{field_name}' exceeds maximum length "
            f"({max_length} chars): {_truncate(stripped)!r}",
        )

    return stripped


_SYMBOL_PATTERN = re.compile(r"^[A-Z0-9/_-]{2,20}$")


def sanitize_symbol(value: str) -> str:
    """Sanitize and normalise a trading symbol.

    The symbol is upper-cased, stripped, and validated against the pattern
    ``^[A-Z0-9/_-]{2,20}$``.

    Args:
        value: Raw symbol string (e.g. ``"btc/usdt"``).

    Returns:
        The upper-cased, validated symbol.

    Raises:
        SanitizationError: If the symbol fails the pattern check.
    """
    cleaned = sanitize_string(value, max_length=20, field_name="symbol")
    upper = cleaned.upper()

    if not _SYMBOL_PATTERN.match(upper):
        raise SanitizationError(
            f"Field 'symbol' has invalid format: {_truncate(upper)!r}",
        )

    return upper


def sanitize_url(value: str) -> str:
    """Sanitize a URL string.

    Validates that the scheme is ``http`` or ``https`` and that a non-empty
    network location is present.

    Args:
        value: Raw URL string.

    Returns:
        The stripped URL.

    Raises:
        SanitizationError: If the scheme is missing/invalid or the netloc is
            empty.
    """
    cleaned = sanitize_string(value, max_length=2048, field_name="url")
    parsed = urlparse(cleaned)

    if parsed.scheme not in ("http", "https"):
        raise SanitizationError(
            f"Field 'url' has invalid scheme (must be http/https): "
            f"{_truncate(cleaned)!r}",
        )

    if not parsed.netloc:
        raise SanitizationError(
            f"Field 'url' is missing host/netloc: {_truncate(cleaned)!r}",
        )

    return cleaned


def sanitize_dict(
    data: dict,
    max_depth: int = 5,
    current_depth: int = 0,
) -> dict:
    """Recursively sanitise all string values in a dictionary.

    Creates a deep copy so the original *data* is never mutated.

    Args:
        data: The dictionary to sanitise.
        max_depth: Maximum nesting depth permitted.
        current_depth: Internal recursion tracker (callers should leave at 0).

    Returns:
        A new dictionary with all string values passed through
        :func:`sanitize_string`.

    Raises:
        SanitizationError: If *max_depth* is exceeded.
    """
    if current_depth > max_depth:
        raise SanitizationError(
            f"Dictionary nesting exceeds maximum depth ({max_depth})",
        )

    result: dict = {}
    for key, val in data.items():
        if isinstance(val, dict):
            result[key] = sanitize_dict(val, max_depth, current_depth + 1)
        elif isinstance(val, str):
            result[key] = sanitize_string(val, max_length=1024, field_name=key)
        elif isinstance(val, list):
            result[key] = [
                sanitize_dict(item, max_depth, current_depth + 1)
                if isinstance(item, dict)
                else sanitize_string(item, max_length=1024, field_name=key)
                if isinstance(item, str)
                else item
                for item in val
            ]
        else:
            result[key] = val

    return result

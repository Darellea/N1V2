from __future__ import annotations

"""Configuration loader for N1V2.

Implements the priority chain:

1. Environment variables (``N1V2_*``)
2. Explicit ``config_path`` argument
3. Environment-specific JSON (``config/{mode}.json``)
4. ``config/default.json``
5. Pydantic model defaults

All sources are deep-merged before constructing ``N1V2Config``.
"""

import json
import os
import warnings
from pathlib import Path
from typing import Any
from dotenv import load_dotenv

from infrastructure.config.env_var_schema import parse_env_overrides
from infrastructure.config.models import N1V2Config
from infrastructure.enums import TradingMode
from infrastructure.exceptions import ConfigError


_CREDENTIAL_PATTERNS: tuple[str, ...] = ("key", "secret", "password", "token")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge *override* into *base* in-place."""
    for key, value in override.items():
        if (
            isinstance(value, dict)
            and key in base
            and isinstance(base[key], dict)
        ):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def _warn_if_credentials(data: dict[str, Any], source: str) -> None:
    """Emit ``warnings.warn()`` if any key name resembles a credential field."""

    def _scan(obj: Any, path: str = "") -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                new_path = f"{path}.{k}" if path else k
                if any(pattern in k.lower() for pattern in _CREDENTIAL_PATTERNS):
                    warnings.warn(
                        (
                            f"Credential-shaped key '{new_path}' found in {source}. "
                            "Secrets should be provided via environment variables only."
                        ),
                        stacklevel=3,
                    )
                _scan(v, new_path)
        elif isinstance(obj, list):
            for item in obj:
                _scan(item, path)

    _scan(data)


def _load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file, raising :class:`ConfigError` on failure."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in {path}: {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"Failed to read {path}: {exc}") from exc


def load_config(
    config_path: str | None = None,
    mode: TradingMode | None = None,
) -> N1V2Config:
    """Load, merge, and validate the N1V2 configuration.

    Args:
        config_path: Optional explicit path to a JSON configuration file.
        mode: Trading mode used to select the environment-specific JSON file
            and to run mode-aware validation.

    Returns:
        A fully validated :class:`N1V2Config` instance.

    Raises:
        ConfigError: On JSON parse failure, missing explicit file, or
            Pydantic / mode validation failure.
    """
    load_dotenv(override=False)
    merged: dict[str, Any] = {}

    # 1. Lowest priority: config/default.json
    default_json = Path("config/default.json")
    if default_json.is_file():
        data = _load_json(default_json)
        _warn_if_credentials(data, str(default_json))
        merged = _deep_merge(merged, data)

    # 2. Environment-specific JSON: config/{mode}.json
    if mode is not None:
        mode_json = Path(f"config/{mode.value}.json")
        if mode_json.is_file():
            data = _load_json(mode_json)
            _warn_if_credentials(data, str(mode_json))
            merged = _deep_merge(merged, data)

    # 3. Explicit config_path argument
    if config_path is not None:
        explicit_path = Path(config_path)
        if not explicit_path.is_file():
            raise ConfigError(f"Configuration file not found: {config_path}")
        data = _load_json(explicit_path)
        _warn_if_credentials(data, str(explicit_path))
        merged = _deep_merge(merged, data)

    # 4. Highest priority: environment variables
    env_overrides = parse_env_overrides()
    if env_overrides:
        merged = _deep_merge(merged, env_overrides)

    # Construct and validate via Pydantic
    try:
        config = N1V2Config(**merged)
    except Exception as exc:
        raise ConfigError(f"Configuration validation failed: {exc}") from exc

    # Mode-aware validation
    if mode is not None:
        try:
            config.validate_for_mode(mode)
        except ConfigError:
            raise
        except Exception as exc:
            raise ConfigError(f"Mode validation failed: {exc}") from exc

    return config

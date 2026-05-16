from __future__ import annotations

import sys
from typing import Any

import structlog
from structlog.contextvars import bind_contextvars, clear_contextvars

from infrastructure.exceptions import ConfigError


def configure_logging(log_level: str = "INFO", mode: str = "development") -> None:
    """Configure structlog for the application.

    *development* mode uses a coloured console renderer; *production* uses JSON.
    The ``merge_contextvars`` processor is always included so that bound
    context fields appear on every log line.
    """
    valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
    upper_level = log_level.upper()
    if upper_level not in valid_levels:
        raise ConfigError(
            f"Invalid log level: {log_level!r}. Must be one of {valid_levels}",
        )

    valid_modes = {"development", "production"}
    lower_mode = mode.lower()
    if lower_mode not in valid_modes:
        raise ConfigError(
            f"Invalid logging mode: {mode!r}. Must be one of {valid_modes}",
        )

    if lower_mode == "production":
        renderer: structlog.types.Processor = structlog.processors.JSONRenderer()
    else:
        if sys.stdout.isatty():
            renderer = structlog.dev.ConsoleRenderer(colors=True)
        else:
            renderer = structlog.dev.ConsoleRenderer(
                colors=False,
                exception_formatter=structlog.dev.plain_traceback,
            )

    level_map = {
        "DEBUG": 10,
        "INFO": 20,
        "WARNING": 30,
        "ERROR": 40,
        "CRITICAL": 50,
    }

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level_map[upper_level]),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.BoundLogger:
    """Return a structlog logger bound with the given *name*."""
    return structlog.get_logger(name)


def bind_trade_context(
    correlation_id: str,
    strategy_id: str,
    symbol: str,
    trading_mode: str,
) -> None:
    """Bind the four required trade-context fields to structlog contextvars.

    These fields are automatically merged into every subsequent log record
    until :func:`clear_trade_context` is called.
    """
    bind_contextvars(
        correlation_id=correlation_id,
        strategy_id=strategy_id,
        symbol=symbol,
        trading_mode=trading_mode,
    )


def clear_trade_context() -> None:
    """Remove all structlog contextvar bindings."""
    clear_contextvars()

from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable

import structlog
import pytest
from structlog.testing import capture_logs

from infrastructure.config.models import N1V2Config
from infrastructure.enums import TradingMode
from infrastructure.events import Event
from infrastructure.observability.health import HealthRegistry
from infrastructure.observability.logger import configure_logging


# ---------------------------------------------------------------------------
# FakeEventBus
# ---------------------------------------------------------------------------


class FakeEventBus:
    """Test double for EventBus that records published events in-memory."""

    def __init__(self) -> None:
        self.published: list[Event] = []
        self._handlers: dict[str, list[Callable[[Event], Awaitable[None]]]] = {}

    def subscribe(
        self,
        event_name: str,
        handler: Callable[[Event], Awaitable[None]],
    ) -> None:
        if event_name not in self._handlers:
            self._handlers[event_name] = []
        self._handlers[event_name].append(handler)

    async def publish(self, event: Event) -> None:
        self.published.append(event)
        handlers = list(self._handlers.get(event.name, []))
        for h in handlers:
            await h(event)

    def clear(self) -> None:
        self.published.clear()
        self._handlers.clear()


# ---------------------------------------------------------------------------
# Session-scoped fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def config() -> N1V2Config:
    """Return a fully populated test config with safe defaults."""
    return N1V2Config(
        exchange={"api_key": "test_key", "api_secret": "test_secret", "base_url": "https://test.exchange"},
        trading={"mode": TradingMode.PAPER, "symbols": ["BTC/USDT"], "timeframe": "1h"},
        ml={"model_dir": "tests/fixtures/models/"},
    )


@pytest.fixture(scope="session")
def event_loop_policy() -> asyncio.AbstractEventLoopPolicy:
    """Return default policy for xdist compatibility."""
    return asyncio.DefaultEventLoopPolicy()


# ---------------------------------------------------------------------------
# Function-scoped fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def event_bus() -> FakeEventBus:
    """Return a fresh FakeEventBus per test."""
    return FakeEventBus()


@pytest.fixture
def health_registry(config: N1V2Config) -> HealthRegistry:
    """Return a fresh HealthRegistry per test."""
    return HealthRegistry()


@pytest.fixture
def structlog_capture() -> Any:
    """Capture structlog output for assertion in tests.

    Yields a context manager.  Use::

        with structlog_capture() as log_captures:
            ...  # code that logs
        assert log_captures[0]["event"] == "some_event"
    """
    configure_logging(log_level="DEBUG")
    with capture_logs() as cap:
        yield cap
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Awaitable, Callable

import numpy as np
import pandas as pd
import structlog
import pytest
from structlog.testing import capture_logs

from infrastructure.config.models import N1V2Config
from infrastructure.enums import TradingMode
from infrastructure.events import Event
from infrastructure.observability.health import HealthRegistry
from infrastructure.observability.logger import configure_logging
from tests.factories import OHLCVFactory


# ---------------------------------------------------------------------------
# FakeEventBus
# ---------------------------------------------------------------------------


class FakeEventBus:
    """Test double for EventBus that records published events in-memory."""

    def __init__(self) -> None:
        self.published: list[Event] = []
        self._handlers: dict[str, list[Callable[[Event], Awaitable[None]]]] = {}

    async def subscribe(
        self,
        event_name: str,
        handler: Callable[[Event], Awaitable[None]],
    ) -> None:
        if event_name not in self._handlers:
            self._handlers[event_name] = []
        self._handlers[event_name].append(handler)

    def unsubscribe(
        self,
        event_name: str,
        handler: Callable[[Event], Awaitable[None]],
    ) -> None:
        """Remove a handler. Silent no-op if not found — mirrors EventBus.unsubscribe()."""
        handlers = self._handlers.get(event_name)
        if handlers is None:
            return
        try:
            handlers.remove(handler)
        except ValueError:
            pass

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
        trading={"mode": TradingMode.PAPER},
        strategy={"symbols": ["BTC/USDT"], "timeframes": ["1h"]},
        ml={"model_dir": "tests/fixtures/models/"},
    )


@pytest.fixture(scope="session")
def event_loop_policy() -> asyncio.AbstractEventLoopPolicy:
    """Return default policy for xdist compatibility."""
    return asyncio.DefaultEventLoopPolicy()


# ---------------------------------------------------------------------------
# E2E fixtures (moved from tests/fixtures/conftest.py for xdist discovery)
# ---------------------------------------------------------------------------


@pytest.fixture()
def fixture_parquet_path(tmp_path: Path) -> Path:
    """Function-scoped fixture: generates a parquet file with 10 bars for BTC/USDT, 1h."""
    bars = OHLCVFactory.build_sequence(n=10)
    records = [
        {
            "timestamp": b.timestamp,
            "open": float(b.open),
            "high": float(b.high),
            "low": float(b.low),
            "close": float(b.close),
            "volume": float(b.volume),
            "symbol": "BTCUSDT",
            "exchange": "binance",
            "timeframe": "1h",
        }
        for b in bars
    ]
    df = pd.DataFrame(records)
    parquet_dir = tmp_path / "binance" / "BTCUSDT"
    parquet_dir.mkdir(parents=True, exist_ok=True)
    path = parquet_dir / "1h.parquet"
    df.to_parquet(path, index=False)
    return path


@pytest.fixture()
def fixture_model_stub(mocker):
    """Function-scoped fixture: patches joblib.load to return a minimal RandomForestClassifier stub."""
    from sklearn.ensemble import RandomForestClassifier
    rng = np.random.RandomState(42)
    X = rng.rand(10, 5)
    y = (rng.rand(10) > 0.5).astype(int)
    stub = RandomForestClassifier(n_estimators=1, random_state=42)
    stub.fit(X, y)
    mocker.patch("joblib.load", return_value=stub)
    return stub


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

    Yields a list of log dicts captured during the test.
    """
    with capture_logs() as cap:
        yield cap
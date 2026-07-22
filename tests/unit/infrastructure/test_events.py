from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import pytest

from infrastructure.events import (
    BotShutdown,
    BotShutdownRequested,
    ComponentFailed,
    ComponentUnhealthy,
    Event,
    EventBus,
    NewBarEvent,
)
from infrastructure.enums import TradingMode


class TestEventBus:
    async def test_subscribe_and_publish_calls_handler(self, event_bus: EventBus) -> None:
        events: list[Event] = []

        async def handler(event: Event) -> None:
            events.append(event)

        await event_bus.subscribe("test.event", handler)
        ev = Event(
            name="test.event",
            payload={"key": "value"},
            timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
            correlation_id="corr-001",
        )
        await event_bus.publish(ev)
        assert len(events) == 1
        assert events[0].name == "test.event"
        assert events[0].payload == {"key": "value"}

    async def test_multiple_subscribers_all_called(self, event_bus: EventBus) -> None:
        calls: list[str] = []

        async def handler_a(event: Event) -> None:
            calls.append("a")

        async def handler_b(event: Event) -> None:
            calls.append("b")

        await event_bus.subscribe("test.event", handler_a)
        await event_bus.subscribe("test.event", handler_b)
        ev = Event(
            name="test.event",
            payload=None,
            timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
            correlation_id="corr-001",
        )
        await event_bus.publish(ev)
        assert sorted(calls) == ["a", "b"]

    async def test_unknown_event_name_no_error(self, event_bus: EventBus) -> None:
        ev = Event(
            name="nonexistent",
            payload=None,
            timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
            correlation_id="corr-001",
        )
        # Should not raise
        await event_bus.publish(ev)


class TestNewBarEvent:
    def test_constructable_with_defaults(self) -> None:
        from infrastructure.types import OHLCV

        bar = OHLCV(
            symbol="BTC/USDT",
            timeframe="1h",
            timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
            open=Decimal("50000"),
            high=Decimal("50500"),
            low=Decimal("49500"),
            close=Decimal("50200"),
            volume=Decimal("100"),
        )
        evt = NewBarEvent(symbol="BTC/USDT", timeframe="1h", bar=bar)
        assert evt.symbol == "BTC/USDT"
        assert evt.timestamp.tzinfo is not None

    def test_timestamp_defaults_to_utc_aware(self) -> None:
        from infrastructure.types import OHLCV

        bar = OHLCV(
            symbol="BTC/USDT",
            timeframe="1h",
            timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
            open=Decimal("50000"),
            high=Decimal("50500"),
            low=Decimal("49500"),
            close=Decimal("50200"),
            volume=Decimal("100"),
        )
        evt = NewBarEvent(symbol="BTC/USDT", timeframe="1h", bar=bar)
        assert evt.timestamp.tzinfo is not None
        assert evt.timestamp.tzinfo.utcoffset(evt.timestamp) == timezone.utc.utcoffset(None)


class TestComponentUnhealthy:
    def test_constructable_with_defaults(self) -> None:
        evt = ComponentUnhealthy(component_name="data_feed", status="unhealthy", restart_count=1)
        assert evt.component_name == "data_feed"
        assert evt.timestamp.tzinfo is not None


class TestComponentFailed:
    def test_constructable_with_defaults(self) -> None:
        evt = ComponentFailed(component_name="data_feed", reason="too_many_restarts")
        assert evt.component_name == "data_feed"
        assert evt.timestamp.tzinfo is not None


class TestBotShutdownRequested:
    def test_constructable_with_defaults(self) -> None:
        evt = BotShutdownRequested(reason="manual")
        assert evt.reason == "manual"
        assert evt.timestamp.tzinfo is not None


class TestBotShutdown:
    def test_constructable_with_defaults(self) -> None:
        evt = BotShutdown(mode=TradingMode.PAPER)
        assert evt.mode == TradingMode.PAPER
        assert evt.timestamp.tzinfo is not None
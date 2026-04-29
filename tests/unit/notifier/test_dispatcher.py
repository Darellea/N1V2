from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

import pytest

from infrastructure.enums import TradingMode
from infrastructure.events import (
    EVENT_BOT_SHUTDOWN,
    EVENT_BOT_SHUTDOWN_REQUESTED,
    EVENT_COMPONENT_FAILED,
    EVENT_COMPONENT_UNHEALTHY,
    EVENT_TRADE_EXECUTED,
    BotShutdown,
    BotShutdownRequested,
    ComponentFailed,
    ComponentUnhealthy,
    Event,
    TradeExecuted,
)
from infrastructure.exceptions import NotifierError
from infrastructure.types import ExecutionReport
from notifier.dispatcher import NotificationDispatcher


@pytest.fixture
def notifier():
    return AsyncMock()


@pytest.fixture
def formatter():
    formatter = MagicMock()
    formatter.format_trade.return_value = {"title": "Trade"}
    formatter.format_component_failed.return_value = {"title": "Failed"}
    formatter.format_component_unhealthy.return_value = {"title": "Unhealthy"}
    formatter.format_shutdown.return_value = {"title": "Shutdown"}
    formatter.format_shutdown_requested.return_value = {"title": "ShutdownRequested"}
    return formatter


@pytest.fixture
def dispatcher(notifier, formatter, event_bus, config):
    return NotificationDispatcher(
        notifier=notifier,
        formatter=formatter,
        event_bus=event_bus,
        config=config,
    )


class TestNotificationDispatcher:
    async def test_start_subscribes_to_all_5_events(self, dispatcher, event_bus):
        await dispatcher.start()

        assert EVENT_TRADE_EXECUTED in event_bus._handlers
        assert EVENT_COMPONENT_FAILED in event_bus._handlers
        assert EVENT_COMPONENT_UNHEALTHY in event_bus._handlers
        assert EVENT_BOT_SHUTDOWN in event_bus._handlers
        assert EVENT_BOT_SHUTDOWN_REQUESTED in event_bus._handlers

    async def test_trade_executed_calls_format_and_send(self, dispatcher, notifier, formatter, event_bus):
        await dispatcher.start()

        report = ExecutionReport(
            order_id="ord-001",
            signal_idempotency_key="key-001",
            symbol="BTC/USDT",
            side="BUY",
            filled_quantity=Decimal("0.01"),
            filled_price=Decimal("50000"),
            fee=Decimal("10"),
            timestamp=datetime(2024, 1, 1, tzinfo=UTC),
            mode=TradingMode.PAPER,
        )
        event = Event(
            name=EVENT_TRADE_EXECUTED,
            payload=TradeExecuted(report=report),
            timestamp=datetime.now(UTC),
            correlation_id="test",
        )
        await event_bus.publish(event)

        formatter.format_trade.assert_called_once_with(report)
        notifier.send.assert_called_once()

    async def test_component_unhealthy_with_restart_count_1_sends(self, dispatcher, notifier, event_bus):
        await dispatcher.start()

        payload = ComponentUnhealthy(component_name="Exec", status="bad", restart_count=1)
        event = Event(
            name=EVENT_COMPONENT_UNHEALTHY,
            payload=payload,
            timestamp=datetime.now(UTC),
            correlation_id="test",
        )
        await event_bus.publish(event)

        notifier.send.assert_called_once()

    async def test_component_unhealthy_with_restart_count_2_skips(self, dispatcher, notifier, event_bus):
        await dispatcher.start()

        payload = ComponentUnhealthy(component_name="Exec", status="bad", restart_count=2)
        event = Event(
            name=EVENT_COMPONENT_UNHEALTHY,
            payload=payload,
            timestamp=datetime.now(UTC),
            correlation_id="test",
        )
        await event_bus.publish(event)

        notifier.send.assert_not_called()

    async def test_component_failed_sends_notification(self, dispatcher, notifier, event_bus):
        await dispatcher.start()

        payload = ComponentFailed(component_name="Exec", reason="crashed")
        event = Event(
            name=EVENT_COMPONENT_FAILED,
            payload=payload,
            timestamp=datetime.now(UTC),
            correlation_id="test",
        )
        await event_bus.publish(event)

        notifier.send.assert_called_once()

    async def test_bot_shutdown_sends_notification(self, dispatcher, notifier, event_bus):
        await dispatcher.start()

        payload = BotShutdown(mode=TradingMode.PAPER)
        event = Event(
            name=EVENT_BOT_SHUTDOWN,
            payload=payload,
            timestamp=datetime.now(UTC),
            correlation_id="test",
        )
        await event_bus.publish(event)

        notifier.send.assert_called_once()

    async def test_bot_shutdown_requested_sends_notification(self, dispatcher, notifier, event_bus):
        await dispatcher.start()

        payload = BotShutdownRequested(reason="manual")
        event = Event(
            name=EVENT_BOT_SHUTDOWN_REQUESTED,
            payload=payload,
            timestamp=datetime.now(UTC),
            correlation_id="test",
        )
        await event_bus.publish(event)

        notifier.send.assert_called_once()

    async def test_notifier_error_caught_loop_continues(self, dispatcher, notifier, formatter, event_bus):
        await dispatcher.start()
        notifier.send.side_effect = NotifierError("fail", retryable=True)

        report = ExecutionReport(
            order_id="ord-001",
            signal_idempotency_key="key-001",
            symbol="BTC/USDT",
            side="BUY",
            filled_quantity=Decimal("0.01"),
            filled_price=Decimal("50000"),
            fee=Decimal("10"),
            timestamp=datetime(2024, 1, 1, tzinfo=UTC),
            mode=TradingMode.PAPER,
        )
        event = Event(
            name=EVENT_TRADE_EXECUTED,
            payload=TradeExecuted(report=report),
            timestamp=datetime.now(UTC),
            correlation_id="test",
        )
        # Should not raise
        await event_bus.publish(event)

    async def test_stop_calls_notifier_close(self, dispatcher, notifier):
        await dispatcher.stop()
        notifier.close.assert_called_once()
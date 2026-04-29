from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

from infrastructure.enums import TradingMode
from infrastructure.events import (
    BotShutdown,
    BotShutdownRequested,
    ComponentFailed,
    ComponentUnhealthy,
)
from infrastructure.types import ExecutionReport
from notifier.formatter import (
    COLOR_CRITICAL,
    COLOR_INFO,
    COLOR_SUCCESS,
    COLOR_WARNING,
    NotificationFormatter,
)


class TestNotificationFormatter:
    def test_format_trade_embed_contains_required_keys(self):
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
        embed = NotificationFormatter.format_trade(report)
        assert "title" in embed
        assert "color" in embed
        assert "fields" in embed
        assert "timestamp" in embed
        assert "footer" in embed

    def test_format_trade_long_uses_bullish_emoji(self):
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
        embed = NotificationFormatter.format_trade(report)
        side_field = [f for f in embed["fields"] if f["name"] == "Side"][0]
        assert "📈" in str(side_field["value"])

    def test_format_trade_sell_uses_bearish_emoji(self):
        report = ExecutionReport(
            order_id="ord-001",
            signal_idempotency_key="key-001",
            symbol="BTC/USDT",
            side="SELL",
            filled_quantity=Decimal("0.01"),
            filled_price=Decimal("50000"),
            fee=Decimal("10"),
            timestamp=datetime(2024, 1, 1, tzinfo=UTC),
            mode=TradingMode.PAPER,
        )
        embed = NotificationFormatter.format_trade(report)
        side_field = [f for f in embed["fields"] if f["name"] == "Side"][0]
        assert "📉" in str(side_field["value"])

    def test_format_trade_financial_values_to_6_decimal_places(self):
        report = ExecutionReport(
            order_id="ord-001",
            signal_idempotency_key="key-001",
            symbol="BTC/USDT",
            side="BUY",
            filled_quantity=Decimal("0.01"),
            filled_price=Decimal("50000.123456"),
            fee=Decimal("10.5"),
            timestamp=datetime(2024, 1, 1, tzinfo=UTC),
            mode=TradingMode.PAPER,
        )
        embed = NotificationFormatter.format_trade(report)
        price_field = [f for f in embed["fields"] if f["name"] == "Fill Price"][0]
        assert isinstance(price_field["value"], str)
        assert len(price_field["value"].split(".")[1]) <= 6

    def test_format_component_unhealthy_color_is_warning(self):
        event = ComponentUnhealthy(
            component_name="Executor",
            status="degraded",
            restart_count=1,
        )
        embed = NotificationFormatter.format_component_unhealthy(event)
        assert embed["color"] == COLOR_WARNING

    def test_format_component_failed_color_is_critical(self):
        event = ComponentFailed(
            component_name="Executor",
            reason="Exceeded max restarts",
        )
        embed = NotificationFormatter.format_component_failed(event)
        assert embed["color"] == COLOR_CRITICAL

    def test_format_shutdown_color_is_info(self):
        event = BotShutdown(mode=TradingMode.PAPER)
        embed = NotificationFormatter.format_shutdown(event)
        assert embed["color"] == COLOR_INFO

    def test_format_shutdown_requested_color_is_warning(self):
        event = BotShutdownRequested(reason="User requested")
        embed = NotificationFormatter.format_shutdown_requested(event)
        assert embed["color"] == COLOR_WARNING

    def test_all_embeds_have_n1v2_footer(self):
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
        embeds = [
            NotificationFormatter.format_trade(report),
            NotificationFormatter.format_component_unhealthy(
                ComponentUnhealthy(component_name="X", status="bad", restart_count=1),
            ),
            NotificationFormatter.format_component_failed(
                ComponentFailed(component_name="X", reason="error"),
            ),
            NotificationFormatter.format_shutdown(BotShutdown(mode=TradingMode.PAPER)),
            NotificationFormatter.format_shutdown_requested(BotShutdownRequested(reason="test")),
        ]
        for embed in embeds:
            assert embed["footer"]["text"] == "N1V2 Trading System"

    def test_timestamp_ends_with_z(self):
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
        embed = NotificationFormatter.format_trade(report)
        assert embed["timestamp"].endswith("Z")
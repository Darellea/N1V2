from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from infrastructure.events import (
    BotShutdown,
    BotShutdownRequested,
    ComponentFailed,
    ComponentUnhealthy,
)
from infrastructure.types import ExecutionReport

COLOR_SUCCESS: int = 0x00FF00
COLOR_WARNING: int = 0xFFAA00
COLOR_CRITICAL: int = 0xFF0000
COLOR_INFO: int = 0x0099FF

_FOOTER: dict[str, str] = {"text": "N1V2 Trading System"}


def _fmt_decimal(value: Decimal) -> str:
    return f"{value:.6f}"


# Discord embed fields are heterogeneous dict payloads — Any is unavoidable
def _embed_base(
    title: str,
    color: int,
    fields: list[dict[str, object]],
    timestamp: datetime | None = None,
) -> dict[str, Any]:  # noqa: ANN401
    return {
        "title": title,
        "color": color,
        "fields": fields,
        "timestamp": (timestamp or datetime.now(UTC)).isoformat().replace("+00:00", "Z"),
        "footer": _FOOTER,
    }


class NotificationFormatter:
    @staticmethod
    def format_trade(report: ExecutionReport) -> dict[str, Any]:
        side = "\U0001f4c8 LONG" if report.side == "BUY" else "\U0001f4c9 SHORT"
        fields: list[dict[str, object]] = [
            {"name": "Symbol", "value": report.symbol, "inline": True},
            {"name": "Side", "value": side, "inline": True},
            {"name": "Fill Price", "value": _fmt_decimal(report.filled_price), "inline": True},
            {"name": "Fee", "value": _fmt_decimal(report.fee), "inline": True},
            {"name": "Status", "value": report.status, "inline": True},
        ]
        return _embed_base(
            title=f"Trade Executed — {report.symbol}",
            color=COLOR_SUCCESS,
            fields=fields,
            timestamp=report.timestamp,
        )

    @staticmethod
    def format_component_unhealthy(event: ComponentUnhealthy) -> dict[str, Any]:
        fields: list[dict[str, object]] = [
            {"name": "Component", "value": event.component_name, "inline": True},
            {"name": "Status", "value": event.status, "inline": True},
            {"name": "Restart Count", "value": str(event.restart_count), "inline": True},
        ]
        return _embed_base(
            title=f"Component Unhealthy — {event.component_name}",
            color=COLOR_WARNING,
            fields=fields,
            timestamp=event.timestamp,
        )

    @staticmethod
    def format_component_failed(event: ComponentFailed) -> dict[str, Any]:
        fields: list[dict[str, object]] = [
            {"name": "Component", "value": event.component_name, "inline": True},
            {"name": "Reason", "value": event.reason, "inline": False},
        ]
        return _embed_base(
            title=f"Component Failed — {event.component_name}",
            color=COLOR_CRITICAL,
            fields=fields,
            timestamp=event.timestamp,
        )

    @staticmethod
    def format_shutdown(event: BotShutdown) -> dict[str, Any]:
        fields: list[dict[str, object]] = [
            {"name": "Mode", "value": event.mode.value, "inline": True},
            {"name": "Timestamp", "value": event.timestamp.isoformat(), "inline": True},
        ]
        return _embed_base(
            title="Bot Shutdown",
            color=COLOR_INFO,
            fields=fields,
            timestamp=event.timestamp,
        )

    @staticmethod
    def format_shutdown_requested(event: BotShutdownRequested) -> dict[str, Any]:
        fields: list[dict[str, object]] = [
            {"name": "Reason", "value": event.reason, "inline": False},
            {"name": "Timestamp", "value": event.timestamp.isoformat(), "inline": True},
        ]
        return _embed_base(
            title="Shutdown Requested",
            color=COLOR_WARNING,
            fields=fields,
            timestamp=event.timestamp,
        )
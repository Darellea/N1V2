from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable
from decimal import Decimal

from infrastructure.enums import Timeframe, TradingMode
from infrastructure.exceptions import EventError
from infrastructure.types import ExecutionReport, OHLCV
from infrastructure.observability.logger import get_logger

logger = get_logger(__name__)

EVENT_SIGNAL_GENERATED = "signal.generated"
EVENT_RISK_DECISION = "risk.decision"
EVENT_ORDER_SUBMITTED = "order.submitted"
EVENT_ORDER_FILLED = "order.filled"
EVENT_CIRCUIT_BREAKER_OPEN = "circuit_breaker.open"
EVENT_CIRCUIT_BREAKER_CLOSE = "circuit_breaker.close"
EVENT_REGIME_CHANGED = "regime.changed"
EVENT_ML_PREDICTION = "ml.prediction"
EVENT_SHUTDOWN = "shutdown"
EVENT_NEW_BAR = "bar.new"
EVENT_COMPONENT_UNHEALTHY = "component.unhealthy"
EVENT_COMPONENT_FAILED = "component.failed"
EVENT_BOT_SHUTDOWN_REQUESTED = "bot.shutdown_requested"
EVENT_BOT_SHUTDOWN = "bot.shutdown"
EVENT_TRADE_EXECUTED = "trade.executed"
EVENT_PORTFOLIO_RECONCILIATION_WARNING = "portfolio.reconciliation_warning"
EVENT_POSITION_CLOSED = "position.closed"


@dataclass(frozen=True)
class Event:
    """Typed domain event emitted on the internal event bus."""

    name: str
    payload: Any
    timestamp: datetime
    correlation_id: str

    def __post_init__(self) -> None:
        if self.timestamp.tzinfo is None:
            raise EventError("Event timestamp must be timezone-aware")
        offset = self.timestamp.utcoffset()
        if offset is None or offset != timedelta(0):
            raise EventError("Event timestamp must be in UTC")


# ---------------------------------------------------------------------------
# Domain event dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NewBarEvent:
    """Emitted for each historical bar during backtest replay or live bar."""

    symbol: str
    timeframe: Timeframe
    bar: OHLCV
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(frozen=True)
class ComponentUnhealthy:
    """Emitted when a monitored component becomes unhealthy."""

    component_name: str
    status: str
    restart_count: int
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(frozen=True)
class ComponentFailed:
    """Emitted when a component exceeds its restart limit."""

    component_name: str
    reason: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(frozen=True)
class BotShutdownRequested:
    """Emitted to request a graceful bot shutdown."""

    reason: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(frozen=True)
class BotShutdown:
    """Emitted once the bot has fully stopped."""

    mode: TradingMode
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(frozen=True)
class TradeExecuted:
    """Emitted when an order is successfully filled."""

    report: ExecutionReport
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(frozen=True)
class PositionClosed:
    """Emitted when a position is fully closed with realized PnL."""

    realized_pnl: Decimal
    account: AccountSnapshot
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(frozen=True)
class PortfolioReconciliationWarning:
    """Emitted when a live portfolio reconciliation detects a mismatch."""

    symbol: str
    expected_qty: Decimal
    actual_qty: Decimal
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class EventBus:
    """Async internal event bus.

    Supports multiple handlers per event name and a wildcard (``"*"``)
    subscription that receives every event.
    """

    def __init__(self) -> None:
        self._handlers: dict[str, list[Callable[[Event], Awaitable[None]]]] = {}

    async def subscribe(
        self,
        event_name: str,
        handler: Callable[[Event], Awaitable[None]],
    ) -> None:
        """Register an async *handler* for *event_name*.

        Multiple handlers may be registered for the same event name.
        The special name ``"*"`` acts as a wildcard.
        """
        if event_name not in self._handlers:
            self._handlers[event_name] = []
        self._handlers[event_name].append(handler)

    def unsubscribe(
        self,
        event_name: str,
        handler: Callable[[Event], Awaitable[None]],
    ) -> None:
        """Remove a specific *handler* from *event_name*.

        This is a silent no-op if the handler is not found.
        """
        handlers = self._handlers.get(event_name)
        if handlers is None:
            return
        try:
            handlers.remove(handler)
        except ValueError:
            pass

    async def publish(self, event: Event) -> None:
        """Publish *event* to all matching handlers.

        Handlers registered for the event's name and for the wildcard
        (``"*"``) are invoked concurrently.  Any exception raised by a
        handler is logged and never propagated.
        """
        handlers = list(self._handlers.get(event.name, []))
        wildcard = list(self._handlers.get("*", []))
        all_handlers = handlers + wildcard

        async def _invoke(h: Callable[[Event], Awaitable[None]]) -> None:
            try:
                await h(event)
            except Exception as exc:
                logger.error(
                    "event_handler_failed",
                    event_name=event.name,
                    handler=getattr(h, "__qualname__", repr(h)),
                    error=str(exc),
                )

        if all_handlers:
            results = await asyncio.gather(
                *(_invoke(h) for h in all_handlers),
                return_exceptions=True,
            )
            cancelled: bool = False
            for result in results:
                if isinstance(result, asyncio.CancelledError):
                    cancelled = True
                elif isinstance(result, Exception):
                    logger.error(
                        "event_handler_failed",
                        event_name=event.name,
                        error=str(result),
                    )
            if cancelled:
                raise asyncio.CancelledError()

    async def publish_many(self, events: list[Event]) -> None:
        """Publish a sequence of events sequentially."""
        for event in events:
            await self.publish(event)


# Module-level singleton
_event_bus_instance: EventBus | None = None


def init_event_bus() -> EventBus:
    """Initialise the module-level event bus."""
    global _event_bus_instance
    _event_bus_instance = EventBus()
    return _event_bus_instance


def get_event_bus() -> EventBus:
    """Return the module-level event bus.

    Raises:
        EventError: If :func:`init_event_bus` has not been called.
    """
    if _event_bus_instance is None:
        raise EventError("Event bus has not been initialized. Call init_event_bus() first.")
    return _event_bus_instance

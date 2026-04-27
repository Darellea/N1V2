from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable

from infrastructure.exceptions import EventError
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


class EventBus:
    """Async internal event bus.

    Supports multiple handlers per event name and a wildcard (``"*"``)
    subscription that receives every event.
    """

    def __init__(self) -> None:
        self._handlers: dict[str, list[Callable[[Event], Awaitable[None]]]] = {}

    def subscribe(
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
            for result in results:
                if isinstance(result, BaseException):
                    logger.error(
                        "event_handler_failed",
                        event_name=event.name,
                        error=str(result),
                    )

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

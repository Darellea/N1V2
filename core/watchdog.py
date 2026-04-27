from __future__ import annotations

"""
NOTE: The following domain events must exist in ``infrastructure/events.py``:
    - ``ComponentUnhealthy``
    - ``ComponentFailed``
    - ``BotShutdownRequested``

These are NOT defined in this file.  They must be added to ``infrastructure/events.py``
before runtime.  This file imports them from that location.
"""

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime

import structlog

from infrastructure.config.models import N1V2Config
from infrastructure.events import Event, EventBus
from infrastructure.exceptions import N1V2Error
from infrastructure.observability.health import HealthRegistry

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Domain event names — must be defined in infrastructure/events.py
# ---------------------------------------------------------------------------

EVENT_COMPONENT_UNHEALTHY = "component.unhealthy"
EVENT_COMPONENT_FAILED = "component.failed"
EVENT_BOT_SHUTDOWN_REQUESTED = "bot.shutdown_requested"


class ComponentWatchdog:
    """Background health monitor that polls the :class:`HealthRegistry` and
    emits domain events when components become unhealthy.

    Components are tracked by name with a restart counter.  Once the
    counter exceeds ``config.core.max_restart_attempts`` a ``ComponentFailed``
    event is emitted and a graceful shutdown is requested.
    """

    def __init__(
        self,
        registry: HealthRegistry,
        event_bus: EventBus,
        config: N1V2Config,
    ) -> None:
        self._registry = registry
        self._event_bus = event_bus
        self._config = config

        self._restart_counts: dict[str, int] = {}
        self._monitor_task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Begin the background monitoring loop."""
        if self._monitor_task is not None:
            return  # already running — idempotent

        self._stop_event.clear()
        self._monitor_task = asyncio.create_task(self._run())
        logger.info("watchdog_started")

    async def stop(self) -> None:
        """Cancel the monitoring loop cleanly."""
        if self._monitor_task is None:
            return  # already stopped — idempotent

        self._stop_event.set()
        self._monitor_task.cancel()
        try:
            await self._monitor_task
        except asyncio.CancelledError:
            pass
        self._monitor_task = None
        logger.info("watchdog_stopped")

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    def record_recovery(self, component_name: str) -> None:
        """Reset the restart counter for *component_name*.

        Called externally when a component signals it has recovered.
        """
        self._restart_counts.pop(component_name, None)
        logger.info(
            "watchdog_recovery_recorded",
            component=component_name,
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _run(self) -> None:
        """Background polling loop."""
        interval = self._config.core.watchdog_interval_seconds

        while not self._stop_event.is_set():
            try:
                await self._check_components()
            except Exception:  # noqa: BLE001 — never raise from watchdog
                logger.exception("watchdog_check_failed")

            try:
                await asyncio.wait_for(
                    self._wait_until_next_cycle(interval),
                    timeout=interval,
                )
            except asyncio.TimeoutError:
                pass  # expected — we woke up to check
            except asyncio.CancelledError:
                break

    async def _wait_until_next_cycle(self, interval: int) -> None:
        """Wait for the configured interval or until ``stop()`` is called."""
        try:
            await asyncio.sleep(interval)
        except asyncio.CancelledError:
            raise

    async def _check_components(self) -> None:
        """Poll the health registry and act on unhealthy components."""
        _, health_map = self._registry.readiness()

        for name, info in health_map.items():
            status = info.get("status", "unknown")
            if status == "unhealthy":
                await self._handle_unhealthy(name, info)

    async def _handle_unhealthy(
        self,
        name: str,
        info: dict[str, object],
    ) -> None:
        """Process a single unhealthy component."""
        current_count = self._restart_counts.get(name, 0)
        max_attempts = self._config.core.max_restart_attempts

        logger.warning(
            "watchdog_component_unhealthy",
            component=name,
            status=info.get("status"),
            detail=info.get("detail", ""),
            restart_count=current_count,
            max_attempts=max_attempts,
        )

        if current_count < max_attempts:
            # Emit ComponentUnhealthy event — the system may attempt recovery
            await self._event_bus.publish(
                Event(
                    name=EVENT_COMPONENT_UNHEALTHY,
                    payload={
                        "component": name,
                        "status": info.get("status"),
                        "detail": info.get("detail", ""),
                        "restart_count": current_count,
                    },
                    timestamp=datetime.now(UTC),
                    correlation_id=f"watchdog-{name}",
                ),
            )
            self._restart_counts[name] = current_count + 1
            logger.info(
                "watchdog_restart_attempt",
                component=name,
                attempt=current_count + 1,
            )
        else:
            # Restart count exhausted — emit ComponentFailed and request shutdown
            await self._event_bus.publish(
                Event(
                    name=EVENT_COMPONENT_FAILED,
                    payload={
                        "component": name,
                        "status": info.get("status"),
                        "detail": info.get("detail", ""),
                        "restart_count": current_count,
                    },
                    timestamp=datetime.now(UTC),
                    correlation_id=f"watchdog-{name}",
                ),
            )
            logger.critical(
                "watchdog_component_failed",
                component=name,
                restart_count=current_count,
                message="Max restart attempts reached — requesting shutdown",
            )
            await self._event_bus.publish(
                Event(
                    name=EVENT_BOT_SHUTDOWN_REQUESTED,
                    payload={"component": name, "reason": "max_restart_attempts_reached"},
                    timestamp=datetime.now(UTC),
                    correlation_id=f"watchdog-{name}",
                ),
            )
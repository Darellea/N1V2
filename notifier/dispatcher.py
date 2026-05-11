from __future__ import annotations

import asyncio

import structlog

from infrastructure.config.models import N1V2Config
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
    EventBus,
    TradeExecuted,
)

from notifier.discord import DiscordWebhookNotifier
from notifier.formatter import NotificationFormatter

logger = structlog.get_logger(__name__)


class NotificationDispatcher:
    def __init__(
        self,
        notifier: DiscordWebhookNotifier,
        formatter: NotificationFormatter,
        event_bus: EventBus,
        config: N1V2Config,
    ) -> None:
        self._notifier = notifier
        self._formatter = formatter
        self._event_bus = event_bus
        self._config = config

    async def start(self) -> None:
        await self._event_bus.subscribe(EVENT_TRADE_EXECUTED, self._on_trade_executed)
        await self._event_bus.subscribe(EVENT_COMPONENT_FAILED, self._on_component_failed)
        await self._event_bus.subscribe(EVENT_BOT_SHUTDOWN, self._on_bot_shutdown)
        await self._event_bus.subscribe(EVENT_BOT_SHUTDOWN_REQUESTED, self._on_shutdown_requested)
        await self._event_bus.subscribe(EVENT_COMPONENT_UNHEALTHY, self._on_component_unhealthy)

    async def stop(self) -> None:
        await self._notifier.close()

    async def _on_trade_executed(self, event: Event) -> None:
        payload: TradeExecuted = event.payload
        try:
            embed = self._formatter.format_trade(payload.report)
            await self._notifier.send(embed)
            logger.info("notification_dispatched", event_type="TradeExecuted", title=embed.get("title"))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("notification_failed", event_type="TradeExecuted", error=str(exc))

    async def _on_component_failed(self, event: Event) -> None:
        payload: ComponentFailed = event.payload
        try:
            embed = self._formatter.format_component_failed(payload)
            await self._notifier.send(embed)
            logger.info("notification_dispatched", event_type="ComponentFailed", title=embed.get("title"))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("notification_failed", event_type="ComponentFailed", error=str(exc))

    async def _on_bot_shutdown(self, event: Event) -> None:
        payload: BotShutdown = event.payload
        try:
            embed = self._formatter.format_shutdown(payload)
            await self._notifier.send(embed)
            logger.info("notification_dispatched", event_type="BotShutdown", title=embed.get("title"))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("notification_failed", event_type="BotShutdown", error=str(exc))

    async def _on_shutdown_requested(self, event: Event) -> None:
        payload: BotShutdownRequested = event.payload
        try:
            embed = self._formatter.format_shutdown_requested(payload)
            await self._notifier.send(embed)
            logger.info("notification_dispatched", event_type="BotShutdownRequested", title=embed.get("title"))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("notification_failed", event_type="ShutdownRequested", error=str(exc))

    async def _on_component_unhealthy(self, event: Event) -> None:
        payload: ComponentUnhealthy = event.payload
        if payload.restart_count != 1:
            return
        try:
            embed = self._formatter.format_component_unhealthy(payload)
            await self._notifier.send(embed)
            logger.info("notification_dispatched", event_type="ComponentUnhealthy", title=embed.get("title"))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("notification_failed", event_type="ComponentUnhealthy", error=str(exc))

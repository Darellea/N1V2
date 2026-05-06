from __future__ import annotations

import threading
import time
import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

import aiohttp
import structlog


class AlertSeverity(StrEnum):
    """Severity tier for an alert."""

    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


@dataclass(frozen=True)
class Alert:
    """Immutable alert payload dispatched to external notification channels."""

    title: str
    message: str
    severity: AlertSeverity
    timestamp: datetime

    def __post_init__(self) -> None:
        if self.timestamp.tzinfo is None:
            raise ValueError("Alert.timestamp must be timezone-aware (UTC)")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _severity_color(severity: AlertSeverity) -> int:
    """Return the Discord embed colour for a given severity."""
    return {
        AlertSeverity.INFO: 0x3498DB,
        AlertSeverity.WARNING: 0xF39C12,
        AlertSeverity.CRITICAL: 0xE74C3C,
    }[severity]


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

class AlertDispatcher:
    """Send alerts to a Discord webhook with optional per-title cooldown.

    Cooldown is bypassed for :py:data:`AlertSeverity.CRITICAL` alerts.
    """

    def __init__(
        self,
        webhook_url: str,
        cooldown_seconds: int = 60,
        enabled: bool = True,
    ) -> None:
        self._webhook_url = webhook_url
        self._cooldown_seconds = cooldown_seconds
        self._enabled = enabled
        self._last_sent: dict[tuple[str, AlertSeverity], float] = {}
        self._lock = threading.Lock()
        self._logger = structlog.get_logger()

    async def send(self, alert: Alert) -> None:
        """Dispatch *alert* to the configured Discord webhook.

        Skips silently when disabled, when the webhook URL is empty, or when
        the per-*(title, severity)* cooldown has not elapsed.

        On any HTTP or network error the failure is logged and swallowed.
        """
        if not self._enabled or not self._webhook_url:
            return

        if alert.severity is not AlertSeverity.CRITICAL:
            key = (alert.title, alert.severity)
            with self._lock:
                now = time.time()
                last = self._last_sent.get(key)
                if last is not None and (now - last) < self._cooldown_seconds:
                    return
                self._last_sent[key] = now

        payload = {
            "embeds": [
                {
                    "title": alert.title,
                    "description": alert.message,
                    "color": _severity_color(alert.severity),
                    "timestamp": alert.timestamp.isoformat(),
                }
            ]
        }

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    self._webhook_url,
                    json=payload,
                    headers={"Content-Type": "application/json"},
                ) as response:
                    if response.status >= 400:
                        self._logger.warning(
                            "discord_alert_http_error",
                            status=response.status,
                            title=alert.title,
                            severity=alert.severity.value,
                        )
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:  # noqa: BLE001
            self._logger.warning(
                "discord_alert_failed",
                error=str(exc),
                title=alert.title,
                severity=alert.severity.value,
            )


# ---------------------------------------------------------------------------
# Singleton accessors
# ---------------------------------------------------------------------------

_dispatcher: AlertDispatcher | None = None
_dispatcher_lock = threading.Lock()


def init_dispatcher(
    webhook_url: str,
    cooldown_seconds: int,
    enabled: bool,
) -> AlertDispatcher:
    """Initialise the global :class:`AlertDispatcher` singleton."""
    global _dispatcher
    with _dispatcher_lock:
        if _dispatcher is not None:
            raise RuntimeError("Alert dispatcher has already been initialised")
        _dispatcher = AlertDispatcher(webhook_url, cooldown_seconds, enabled)
        return _dispatcher


def get_dispatcher() -> AlertDispatcher:
    """Return the global :class:`AlertDispatcher` singleton.

    Raises:
        RuntimeError: If :func:`init_dispatcher` has not been called.
    """
    if _dispatcher is None:
        raise RuntimeError(
            "Alert dispatcher has not been initialised. Call init_dispatcher() first."
        )
    return _dispatcher

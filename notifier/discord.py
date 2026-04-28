from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

import aiohttp
import structlog

from infrastructure.config.models import N1V2Config
from infrastructure.exceptions import NotifierError
from infrastructure.security.secrets import SecretRef, resolve

from notifier.formatter import COLOR_CRITICAL

logger = structlog.get_logger(__name__)


class DiscordWebhookNotifier:
    def __init__(self, config: N1V2Config) -> None:
        self._config = config
        self._webhook_url = self._resolve_webhook_url(config.notifier.discord_webhook_url)
        self._session: aiohttp.ClientSession | None = None
        self._cooldowns: dict[tuple[str, int], datetime] = {}

    def _resolve_webhook_url(self, raw: str) -> str:
        if raw.startswith("$"):
            env_var = raw[1:]
            return resolve(
                SecretRef(env_var=env_var, required=False, redacted_hint="discord_webhook_url"),
            )
        return raw

    async def send(self, embed: dict[str, Any]) -> None:
        title = embed.get("title", "unknown")
        color = embed.get("color", 0)

        if color != COLOR_CRITICAL:
            cooldown_key = (title, color)
            now = datetime.now(UTC)
            last_sent = self._cooldowns.get(cooldown_key)
            if last_sent is not None:
                elapsed = (now - last_sent).total_seconds()
                if elapsed < self._config.notifier.cooldown_seconds:
                    logger.debug(
                        "notifier_cooldown_skip",
                        title=title,
                        seconds_remaining=round(self._config.notifier.cooldown_seconds - elapsed, 1),
                    )
                    return
            self._cooldowns[cooldown_key] = now

        max_retries = self._config.notifier.max_retries
        base_delay = self._config.notifier.retry_base_delay_seconds

        if self._session is None:
            self._session = aiohttp.ClientSession()

        last_exc: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                async with self._session.post(
                    self._webhook_url,
                    json={"embeds": [embed]},
                ) as resp:
                    status = resp.status
                    logger.info(
                        "notifier_send_attempt",
                        title=title,
                        attempt=attempt,
                        status_code=status,
                    )

                    if status == 429:
                        retry_after = _parse_retry_after(resp)
                        await asyncio.sleep(retry_after)
                        continue

                    if 500 <= status < 600:
                        delay = base_delay * (2 ** (attempt - 1))
                        await asyncio.sleep(delay)
                        continue

                    if status >= 400:
                        logger.warning(
                            "notifier_non_retryable_status",
                            title=title,
                            status_code=status,
                        )
                        return

                    return

            except aiohttp.ClientError as exc:
                last_exc = exc
                logger.warning(
                    "notifier_send_error",
                    title=title,
                    attempt=attempt,
                    error=str(exc),
                )
                delay = base_delay * (2 ** (attempt - 1))
                await asyncio.sleep(delay)

        raise NotifierError(
            f"Failed to send Discord notification after {max_retries} attempts: {last_exc}",
            retryable=True,
        )

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
            self._session = None


def _parse_retry_after(response: aiohttp.ClientResponse) -> float:
    raw = response.headers.get("Retry-After")
    if raw is not None:
        try:
            return float(raw)
        except (ValueError, TypeError):
            pass
    return 5.0
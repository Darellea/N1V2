from __future__ import annotations

import asyncio
import os
import random
import socket
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse

import aiohttp
import structlog

from infrastructure.config.models import N1V2Config
from infrastructure.exceptions import NotifierError
from infrastructure.security.secrets import SecretRef, resolve

from notifier.formatter import COLOR_CRITICAL

# Force aiohttp to skip IPv6 and use threaded resolver — must be set before
# any aiohttp internals are imported or sessions are created.
os.environ.setdefault("AIOHTTP_NO_IPV6", "1")
os.environ.setdefault("AIODNS_USE_THREADED_RESOLVER", "1")

logger = structlog.get_logger(__name__)

# Hardcoded Discord CDN/API IPs as last-resort fallback when system DNS
# is broken (e.g. Windows with fe80::1 IPv6 DNS that does not respond).
_DISCORD_IPS: list[str] = [
    "162.159.136.232",
    "162.159.135.232",
    "162.159.138.232",
    "162.159.128.233",
    "162.159.137.232",
]


class DiscordWebhookNotifier:
    def __init__(self, config: N1V2Config) -> None:
        self._config = config
        self._webhook_url = self._resolve_webhook_url(
            config.notifier.discord_webhook_url,
        )
        self._session: aiohttp.ClientSession | None = None
        self._connector: aiohttp.TCPConnector | None = None
        self._cooldowns: dict[tuple[str, int], datetime] = {}

    def _resolve_webhook_url(self, raw: str) -> str:
        if raw.startswith("$"):
            env_var = raw[1:]
            return resolve(
                SecretRef(
                    env_var=env_var,
                    required=False,
                    redacted_hint="discord_webhook_url",
                ),
            )
        return raw

    # ------------------------------------------------------------------
    # Session lifecycle helpers
    # ------------------------------------------------------------------

    def _create_connector(self) -> tuple[aiohttp.TCPConnector, aiohttp.resolver.AsyncResolver]:
        """Build a ``TCPConnector`` with a custom DNS resolver.

        Returns:
            Tuple of ``(connector, resolver)``.  The resolver reference must
            be kept alive for the lifetime of the connector.
        """
        resolver = aiohttp.resolver.AsyncResolver(
            nameservers=[
                "8.8.8.8",     # Google DNS (primary)
                "1.1.1.1",     # Cloudflare DNS
                "8.8.4.4",     # Google DNS (secondary)
            ],
        )
        connector = aiohttp.TCPConnector(
            family=socket.AF_INET,          # IPv4 only
            resolver=resolver,               # Custom DNS — bypasses broken system DNS
            use_dns_cache=True,
            ttl_dns_cache=300,
            force_close=True,                # Release connections promptly
            enable_cleanup_closed=True,      # Gracefully handle server-side close
        )
        return connector, resolver

    async def _ensure_session(self) -> aiohttp.ClientSession:
        """Return the current session, creating a new one lazily if needed."""
        if self._session is None:
            self._connector, _ = self._create_connector()
            self._session = aiohttp.ClientSession(connector=self._connector)
        return self._session

    async def close(self) -> None:
        """Close the underlying ``aiohttp.ClientSession`` and connector."""
        if self._session is not None:
            if not self._session.closed:
                await self._session.close()
            self._session = None
        self._connector = None

    # ------------------------------------------------------------------
    # Fallback — send via hardcoded IP with Host header
    # ------------------------------------------------------------------

    async def _send_via_ip(
        self,
        embed: dict[str, Any],
        ip: str,
        http_session: aiohttp.ClientSession,
    ) -> aiohttp.ClientResponse | None:
        """POST the embed to *ip* (hardcoded Discord IP) with a ``Host`` header.

        This is a last-resort fallback when system DNS is broken.  The
        original URL's path and query are preserved; only the host part
        is replaced with the raw IP.

        Returns:
            The response object on success, or ``None`` if the low-level
            connection fails.

        Raises:
            aiohttp.ClientResponseError: On non-2xx responses.
        """
        parsed = urlparse(self._webhook_url)
        fallback_url = f"https://{ip}{parsed.path}"
        if parsed.query:
            fallback_url += f"?{parsed.query}"

        try:
            async with http_session.post(
                fallback_url,
                json={"embeds": [embed]},
                headers={"Host": parsed.netloc, "Content-Type": "application/json"},
                timeout=aiohttp.ClientTimeout(total=15),
            ) as resp:
                return resp
        except (aiohttp.ClientConnectorError, aiohttp.ServerTimeoutError):
            return None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def send(self, embed: dict[str, Any]) -> None:
        """Send a Discord embed notification with retry + DNS fallback.

        Args:
            embed: Discord embed payload dict.

        Raises:
            NotifierError: When all retries (including DNS fallback) are exhausted.
        """
        # Guard: empty webhook URL
        if not self._webhook_url:
            logger.warning(
                "notifier_webhook_url_empty",
                reason="discord_webhook_url is empty — notification skipped",
            )
            return

        title = embed.get("title", "unknown")
        color = embed.get("color", 0)

        # ------------------------------------------------------------------
        # Cooldown (skipped for CRITICAL severity)
        # ------------------------------------------------------------------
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
                        seconds_remaining=round(
                            self._config.notifier.cooldown_seconds - elapsed, 1,
                        ),
                    )
                    return
            self._cooldowns[cooldown_key] = now

        max_retries = self._config.notifier.max_retries
        base_delay = self._config.notifier.retry_base_delay_seconds

        # Ensure a live session
        http_session = await self._ensure_session()

        last_exc: Exception | None = None
        tried_ip_fallback: bool = False

        for attempt in range(1, max_retries + 1):
            try:
                async with http_session.post(
                    self._webhook_url,
                    json={"embeds": [embed]},
                    timeout=aiohttp.ClientTimeout(total=15),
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

                    # 2xx success
                    return

            except aiohttp.ClientError as exc:
                last_exc = exc
                logger.warning(
                    "notifier_send_error",
                    title=title,
                    attempt=attempt,
                    error=str(exc),
                    error_type=type(exc).__name__,
                )

                # Recreate session on DNS/connection failure to force clean state
                await self.close()
                http_session = await self._ensure_session()

                delay = base_delay * (2 ** (attempt - 1))
                await asyncio.sleep(delay)

        # ------------------------------------------------------------------
        # Last resort — hardcoded IP fallback
        # ------------------------------------------------------------------
        if last_exc is not None and not tried_ip_fallback:
            tried_ip_fallback = True
            shuffled_ips = list(_DISCORD_IPS)
            random.shuffle(shuffled_ips)

            logger.warning(
                "notifier_dns_fallback_start",
                title=title,
                ip_count=len(shuffled_ips),
                last_error=str(last_exc),
            )

            for ip in shuffled_ips:
                resp = await self._send_via_ip(embed, ip, http_session)
                if resp is not None:
                    status = resp.status
                    logger.info(
                        "notifier_dns_fallback_success",
                        title=title,
                        ip=ip,
                        status_code=status,
                    )
                    if status == 429:
                        retry_after = _parse_retry_after(resp)
                        await asyncio.sleep(retry_after)
                        continue
                    if status < 400:
                        return
                else:
                    logger.warning(
                        "notifier_dns_fallback_ip_failed",
                        title=title,
                        ip=ip,
                    )

        raise NotifierError(
            f"Failed to send Discord notification after {max_retries} attempts "
            f"and hardcoded IP fallback: {last_exc}",
            retryable=True,
        )


def _parse_retry_after(response: aiohttp.ClientResponse) -> float:
    """Extract the ``Retry-After`` header value, defaulting to 5 s."""
    raw = response.headers.get("Retry-After")
    if raw is not None:
        try:
            return float(raw)
        except (ValueError, TypeError):
            pass
    return 5.0
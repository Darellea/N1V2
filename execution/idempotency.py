from __future__ import annotations

"""Mandatory idempotency registry for order submission.

Prevents duplicate ``submit_order`` calls from creating the same position
twice.  Every ``TradingSignal`` carries an ``idempotency_key``; the registry
rejects (via ``DuplicateOrderError``) any submission whose key is already
registered and not yet expired, and supports a configurable TTL.

The registry is concurrency-safe: all mutations are serialised behind an
``asyncio.Lock`` so concurrent signal processing cannot slip two submissions
of the same key past one another.
"""

import asyncio
import time
from collections.abc import Callable

import structlog

from infrastructure.exceptions import DuplicateOrderError

logger = structlog.get_logger(__name__)

_Clock = Callable[[], float]


class IdempotencyRegistry:
    """Async-safe registry of active order idempotency keys.

    Lifecycle:
        - ``acquire(key)`` atomically registers *key*, raising
          ``DuplicateOrderError`` if it is already active (unexpired).
        - ``release(key)`` removes *key* — used when a submission fails with a
          retryable error so the same logical order may be attempted again.
        - A successful submission leaves *key* registered until it expires
          (default TTL comes from ``config.execution.idempotency_ttl_seconds``).
    """

    def __init__(self, ttl_seconds: int, clock: _Clock | None = None) -> None:
        if ttl_seconds <= 0:
            raise ValueError("idempotency TTL must be a positive number of seconds")
        self._ttl_seconds: int = ttl_seconds
        self._clock: _Clock = clock if clock is not None else time.monotonic
        self._entries: dict[str, float] = {}
        self._lock: asyncio.Lock = asyncio.Lock()

    @property
    def ttl_seconds(self) -> int:
        """The configured expiry in seconds."""
        return self._ttl_seconds

    async def acquire(self, key: str) -> None:
        """Atomically register *key* or raise if it is already active.

        Raises:
            DuplicateOrderError: If *key* is already registered and unexpired.
        """
        async with self._lock:
            now = self._clock()
            self._prune(now)
            if key in self._entries:
                raise DuplicateOrderError(
                    f"Idempotency key {key!r} is already registered and unexpired",
                )
            self._entries[key] = now

    async def release(self, key: str) -> None:
        """Drop *key* from the registry.  No-op if it is not present."""
        async with self._lock:
            self._entries.pop(key, None)

    async def contains(self, key: str) -> bool:
        """Return whether *key* is currently registered and unexpired."""
        async with self._lock:
            now = self._clock()
            self._prune(now)
            return key in self._entries

    async def active_count(self) -> int:
        """Return the number of currently-active (unexpired) keys."""
        async with self._lock:
            now = self._clock()
            self._prune(now)
            return len(self._entries)

    async def clear(self) -> None:
        """Remove all registered keys."""
        async with self._lock:
            self._entries.clear()

    def _prune(self, now: float) -> None:
        """Drop expired entries (called with ``self._lock`` held)."""
        expired = [
            key
            for key, ts in self._entries.items()
            if (now - ts) >= self._ttl_seconds
        ]
        for key in expired:
            logger.debug("idempotency_key_expired", key=key)
            del self._entries[key]


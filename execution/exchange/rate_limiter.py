from __future__ import annotations

"""Dual token-bucket rate limiter for exchange API calls.

Maintains two independent token buckets — one for order-mutating requests
(POST/DELETE) and one for read requests (GET) — with continuous time-based
refill and an ``asyncio``-friendly acquire interface.
"""

import asyncio

from infrastructure.config.models import N1V2Config
from infrastructure.exceptions import RateLimitError


class _Bucket:
    """Single token bucket with capacity, refill rate, and continuous refill."""

    __slots__ = ("capacity", "refill_rate", "tokens", "last_refill")

    def __init__(self, rate: int) -> None:
        self.capacity: float = float(rate)
        self.refill_rate: float = float(rate)  # tokens/second
        self.tokens: float = self.capacity
        self.last_refill: float = asyncio.get_event_loop().time()

    def _refill(self, now: float) -> None:
        """Add tokens accrued since the last refill."""
        elapsed = now - self.last_refill
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
        self.last_refill = now

    def try_consume(self, now: float) -> bool:
        """Refill then attempt to consume one token. Returns ``True`` if consumed."""
        self._refill(now)
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True
        return False


class RateLimiter:
    """Two-bucket rate limiter with per-bucket capacity and refill rate."""

    def __init__(self, config: N1V2Config) -> None:
        exec_cfg = config.execution
        self._order_bucket: _Bucket = _Bucket(exec_cfg.order_rate_limit)
        self._read_bucket: _Bucket = _Bucket(exec_cfg.read_rate_limit)
        self._timeout: float = float(exec_cfg.rate_limit_timeout_seconds)
        self._lock: asyncio.Lock = asyncio.Lock()

    async def acquire_order(self) -> None:
        """Block until an order-bucket token is available.

        Raises:
            RateLimitError: If the wait exceeds ``rate_limit_timeout_seconds``.
        """
        await self._acquire(self._order_bucket, "order")

    async def acquire_read(self) -> None:
        """Block until a read-bucket token is available.

        Raises:
            RateLimitError: If the wait exceeds ``rate_limit_timeout_seconds``.
        """
        await self._acquire(self._read_bucket, "read")

    async def _acquire(self, bucket: _Bucket, bucket_name: str) -> None:
        deadline = asyncio.get_event_loop().time() + self._timeout

        while True:
            now = asyncio.get_event_loop().time()
            if now >= deadline:
                raise RateLimitError(
                    f"Rate limit timeout exceeded for {bucket_name} bucket",
                    retryable=True,
                )

            async with self._lock:
                if bucket.try_consume(now):
                    return

            await asyncio.sleep(0.05)
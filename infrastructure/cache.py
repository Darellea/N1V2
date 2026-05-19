from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from infrastructure.exceptions import CacheError
from infrastructure.observability.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class CacheEntry:
    """A single entry in the in-process cache."""

    value: Any
    created_at: datetime
    ttl_seconds: int

    @property
    def is_expired(self) -> bool:
        """Return ``True`` if the entry has exceeded its TTL."""
        return datetime.now(timezone.utc) > self.created_at + timedelta(seconds=self.ttl_seconds)


class InProcessCache:
    """Async-safe in-process cache with TTL and size-based eviction."""

    def __init__(self, max_size: int = 1000, default_ttl_seconds: int = 300) -> None:
        self._max_size = max_size
        self._default_ttl_seconds = default_ttl_seconds
        self._store: dict[str, CacheEntry] = {}
        self._lock = asyncio.Lock()

    async def get(self, key: str) -> Any | None:
        """Retrieve *key* from the cache.

        Returns ``None`` if the key is missing or has expired.  Expired
        entries are deleted on access.
        """
        async with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            if entry.is_expired:
                del self._store[key]
                return None
            return entry.value

    async def set(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        """Store *value* under *key*.

        If the cache is at capacity, the oldest ~30% of entries (by
        :attr:`CacheEntry.created_at`) are evicted in a single batch.
        This avoids O(N) ``min()`` scans on every insert.
        """
        async with self._lock:
            if len(self._store) >= self._max_size and key not in self._store:
                # Evict down to 70% capacity in one pass — O(K log K) once
                # instead of O(N) per insert.
                target_size = max(1, int(self._max_size * 0.7))
                sorted_keys = sorted(
                    self._store,
                    key=lambda k: self._store[k].created_at,
                )
                excess = len(self._store) - target_size
                if excess > 0:
                    for k in sorted_keys[:excess]:
                        del self._store[k]

            ttl = ttl_seconds if ttl_seconds is not None else self._default_ttl_seconds
            self._store[key] = CacheEntry(
                value=value,
                created_at=datetime.now(timezone.utc),
                ttl_seconds=ttl,
            )

    async def delete(self, key: str) -> None:
        """Remove *key* from the cache if present."""
        async with self._lock:
            self._store.pop(key, None)

    async def clear(self) -> None:
        """Remove every entry from the cache."""
        async with self._lock:
            self._store.clear()

    async def size(self) -> int:
        """Return the current number of cached entries."""
        async with self._lock:
            return len(self._store)


# Module-level singleton
_cache_instance: InProcessCache | None = None


def init_cache(max_size: int, default_ttl_seconds: int) -> InProcessCache:
    """Initialise the module-level in-process cache."""
    global _cache_instance
    _cache_instance = InProcessCache(max_size=max_size, default_ttl_seconds=default_ttl_seconds)
    return _cache_instance


def get_cache() -> InProcessCache:
    """Return the module-level cache.

    Raises:
        CacheError: If :func:`init_cache` has not been called.
    """
    if _cache_instance is None:
        raise CacheError("Cache has not been initialized. Call init_cache() first.")
    return _cache_instance

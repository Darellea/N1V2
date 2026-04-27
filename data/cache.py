from __future__ import annotations

from typing import List

import structlog

from infrastructure.cache import InProcessCache
from infrastructure.config.models import N1V2Config
from infrastructure.enums import Timeframe
from infrastructure.types import OHLCV

logger = structlog.get_logger(__name__)


def _cache_key(symbol: str, timeframe: Timeframe) -> str:
    """Build a flat string key from a (symbol, timeframe) pair."""
    return f"{symbol}:{timeframe.value}"


class OHLCVCache:
    """In-memory OHLCV cache with per-entry TTL.

    Wraps :class:`infrastructure.cache.InProcessCache` for the underlying
    storage and TTL logic.  Entries are keyed by ``(symbol, timeframe)``
    and are lazily purged on access when expired.
    """

    def __init__(self, config: N1V2Config) -> None:
        ttl = config.cache.ttl_seconds
        max_size = config.cache.max_size
        self._cache = InProcessCache(
            max_size=max_size,
            default_ttl_seconds=ttl,
        )

    async def put(self, symbol: str, timeframe: Timeframe, bars: List[OHLCV]) -> None:
        """Store *bars* under ``(symbol, timeframe)``.

        Overwrites any existing entry for the same key.
        """
        key = _cache_key(symbol, timeframe)
        await self._cache.set(key, bars)
        logger.debug(
            "ohlcv_cache_put",
            symbol=symbol,
            timeframe=timeframe.value,
            bar_count=len(bars),
        )

    async def get(
        self, symbol: str, timeframe: Timeframe,
    ) -> List[OHLCV] | None:
        """Retrieve cached bars for ``(symbol, timeframe)``.

        Returns ``None`` on miss or if the entry has expired (lazy purge).
        """
        key = _cache_key(symbol, timeframe)
        value = await self._cache.get(key)
        if value is None:
            return None
        # InProcessCache.get() has already checked expiry and deleted the
        # entry if expired — a non-None return is guaranteed fresh.
        return value  # type: ignore[return-value]  # List[OHLCV] from cache

    async def invalidate(self, symbol: str, timeframe: Timeframe) -> None:
        """Remove the cached entry for ``(symbol, timeframe)``.

        No-op if the key does not exist.
        """
        key = _cache_key(symbol, timeframe)
        await self._cache.delete(key)
        logger.debug(
            "ohlcv_cache_invalidate",
            symbol=symbol,
            timeframe=timeframe.value,
        )
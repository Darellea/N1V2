from __future__ import annotations

"""In-memory feature vector store with TTL-based lazy eviction."""

import asyncio
from datetime import datetime, timedelta, timezone

import numpy as np

from infrastructure.config.models import N1V2Config


class FeatureStore:
    """Thread-safe in-memory store for feature vectors.

    Keyed by ``(symbol, timeframe, bar_timestamp)``.  Entries older than
    ``config.ml.feature_store_ttl_seconds`` (default: 3600s) are purged lazily
    on ``get()``.
    """

    def __init__(self, config: N1V2Config) -> None:
        self._config = config
        self._lock = asyncio.Lock()
        self._store: dict[tuple[str, str, int], tuple[np.ndarray, datetime]] = {}

    @staticmethod
    def _key(symbol: str, timeframe: str, bar_timestamp: datetime) -> tuple[str, str, int]:
        return (symbol, timeframe, int(bar_timestamp.timestamp()))

    async def put(self, symbol: str, timeframe: str, bar_timestamp: datetime, features: np.ndarray) -> None:
        """Store a feature vector."""
        async with self._lock:
            k = self._key(symbol, timeframe, bar_timestamp)
            self._store[k] = (features, datetime.now(timezone.utc))

    async def get(self, symbol: str, timeframe: str, bar_timestamp: datetime) -> np.ndarray | None:
        """Retrieve a feature vector.

        Returns ``None`` on miss or if the entry has expired (lazy eviction).
        """
        async with self._lock:
            k = self._key(symbol, timeframe, bar_timestamp)
            entry = self._store.get(k)
            if entry is None:
                return None
            features, stored_at = entry
            ttl = timedelta(seconds=self._config.ml.feature_store_ttl_seconds)
            if datetime.now(timezone.utc) - stored_at > ttl:
                del self._store[k]
                return None
            return features

    async def purge_before(self, symbol: str, timeframe: str, cutoff: datetime) -> int:
        """Remove entries older than *cutoff*.

        Returns the number of entries removed.
        """
        removed = 0
        async with self._lock:
            keys_to_delete = [
                k
                for k, (_, stored_at) in self._store.items()
                if k[0] == symbol and k[1] == timeframe and stored_at < cutoff
            ]
            for k in keys_to_delete:
                del self._store[k]
                removed += 1
        return removed
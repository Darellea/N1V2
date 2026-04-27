from __future__ import annotations

"""Prediction cache keyed by feature hash (SHA-256) with TTL-based lazy expiry."""

import asyncio
from datetime import datetime, timedelta, timezone

from infrastructure.config.models import N1V2Config
from infrastructure.types import MLPrediction


class PredictionCache:
    """Thread-safe prediction cache.

    Keyed by ``feature_hash`` (SHA-256 hex string).  Entries older than
    ``config.ml.prediction_cache_ttl_seconds`` (default: 60s) are evicted
    lazily on ``get()``.
    """

    def __init__(self, config: N1V2Config) -> None:
        self._config = config
        self._lock = asyncio.Lock()
        self._store: dict[str, tuple[MLPrediction, datetime]] = {}

    async def put(self, feature_hash: str, prediction: MLPrediction) -> None:
        """Cache a prediction."""
        async with self._lock:
            self._store[feature_hash] = (prediction, datetime.now(timezone.utc))

    async def get(self, feature_hash: str) -> MLPrediction | None:
        """Retrieve a cached prediction.

        Returns ``None`` on miss or expiry.
        """
        async with self._lock:
            entry = self._store.get(feature_hash)
            if entry is None:
                return None
            prediction, stored_at = entry
            ttl = timedelta(seconds=self._config.ml.prediction_cache_ttl_seconds)
            if datetime.now(timezone.utc) - stored_at > ttl:
                del self._store[feature_hash]
                return None
            return prediction

    async def clear(self) -> None:
        """Remove all entries."""
        async with self._lock:
            self._store.clear()
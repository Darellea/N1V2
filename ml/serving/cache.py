from __future__ import annotations

"""Prediction cache keyed by feature hash (SHA-256) with TTL-based lazy expiry."""

import asyncio
import structlog
from datetime import datetime, timedelta, timezone

from infrastructure.config.models import N1V2Config
from infrastructure.types import MLPrediction

logger = structlog.get_logger(__name__)


class PredictionCache:
    """Thread-safe prediction cache.

    Keyed by ``feature_hash`` (SHA-256 hex string).  Entries older than
    ``config.ml.prediction_cache_ttl_seconds`` (default: 3600s) are evicted
    lazily on ``get()``.  When the store exceeds ``max_size``, the oldest
    entry is evicted on ``put()``.
    """

    def __init__(self, config: N1V2Config, max_size: int | None = None) -> None:
        self._config = config
        self._max_size: int = (
            max_size
            if max_size is not None
            else int(getattr(config.ml, "prediction_cache_max_size", 1000))
        )
        self._lock = asyncio.Lock()
        self._store: dict[str, tuple[MLPrediction, datetime]] = {}
        logger.info(
            "prediction_cache_init",
            max_size=self._max_size,
            ttl_seconds=getattr(config.ml, "prediction_cache_ttl_seconds", 3600),
        )

    async def put(self, feature_hash: str, prediction: MLPrediction) -> None:
        """Cache a prediction.

        Evicts the oldest entry (by insertion order) when the store exceeds
        ``max_size``.
        """
        async with self._lock:
            self._store[feature_hash] = (prediction, datetime.now(timezone.utc))
            if len(self._store) > self._max_size:
                oldest_key = next(iter(self._store))
                del self._store[oldest_key]
                logger.debug(
                    "prediction_cache_evicted",
                    evicted_key=oldest_key,
                    cache_size=len(self._store),
                )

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

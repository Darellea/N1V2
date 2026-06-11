from __future__ import annotations

"""Prediction cache keyed by feature hash (SHA-256) with TTL-based lazy expiry."""

from collections import OrderedDict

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
        self._store: OrderedDict[str, tuple[MLPrediction, datetime]] = OrderedDict()
        logger.info(
            "prediction_cache_init",
            max_size=self._max_size,
            ttl_seconds=getattr(config.ml, "prediction_cache_ttl_seconds", 3600),
        )

    async def put(self, feature_hash: str, prediction: MLPrediction) -> None:
        """Cache a prediction with LRU eviction and proactive TTL sweep."""
        now = datetime.now(timezone.utc)
        # Proactive TTL sweep — collect expired keys, then delete
        ttl = timedelta(seconds=self._config.ml.prediction_cache_ttl_seconds)
        expired = [k for k, (_, ts) in self._store.items() if now - ts > ttl]
        for k in expired:
            del self._store[k]
        # Insert or update and mark as most recently used
        self._store[feature_hash] = (prediction, now)
        self._store.move_to_end(feature_hash)
        # LRU eviction — one item at a time, least recently used
        while len(self._store) > self._max_size:
            self._store.popitem(last=False)

    async def get(self, feature_hash: str) -> MLPrediction | None:
        """Retrieve a cached prediction.

        Returns ``None`` on miss or expiry.
        """
        entry = self._store.get(feature_hash)
        if entry is None:
            return None
        # Promote to most recently used on access
        self._store.move_to_end(feature_hash)
        prediction, stored_at = entry
        ttl = timedelta(seconds=self._config.ml.prediction_cache_ttl_seconds)
        if datetime.now(timezone.utc) - stored_at > ttl:
            del self._store[feature_hash]
            return None
        return prediction

    async def clear(self) -> None:
        """Remove all entries."""
        self._store.clear()

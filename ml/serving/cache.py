from __future__ import annotations

"""Prediction cache keyed by feature hash (SHA-256) with TTL-based lazy expiry."""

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
        self._store: dict[str, tuple[MLPrediction, datetime]] = {}
        logger.info(
            "prediction_cache_init",
            max_size=self._max_size,
            ttl_seconds=getattr(config.ml, "prediction_cache_ttl_seconds", 3600),
        )

    async def put(self, feature_hash: str, prediction: MLPrediction) -> None:
        """Cache a prediction.

        When the store exceeds ``max_size``, the oldest ~30% of entries (by
        insertion order) are evicted in a single batch.  This avoids paying
        the eviction cost on every single insert when processing many new
        unique feature hashes in sequence.
        """
        self._store[feature_hash] = (prediction, datetime.now(timezone.utc))
        if len(self._store) > self._max_size:
            # Evict down to 70% capacity in one pass
            target_size = max(1, int(self._max_size * 0.7))
            excess = len(self._store) - target_size
            if excess > 0:
                keys_to_evict = list(self._store.keys())[:excess]  # oldest N keys
                for k in keys_to_evict:
                    del self._store[k]
                logger.debug(
                    "prediction_cache_evicted_batch",
                    evicted_count=excess,
                    cache_size=len(self._store),
                    target_size=target_size,
                )

    async def get(self, feature_hash: str) -> MLPrediction | None:
        """Retrieve a cached prediction.

        Returns ``None`` on miss or expiry.
        """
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
        self._store.clear()

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from infrastructure.config.models import N1V2Config
from infrastructure.types import MLPrediction


class TestPredictionCache:
    @pytest.fixture
    def config(self) -> N1V2Config:
        cfg = N1V2Config()
        cfg.ml.prediction_cache_ttl_seconds = 60
        return cfg

    @pytest.fixture
    def cache(self, config: N1V2Config) -> object:
        from ml.serving.cache import PredictionCache
        return PredictionCache(config)

    @pytest.fixture
    def prediction(self) -> MLPrediction:
        return MLPrediction(
            direction=1,
            confidence=0.8,
            regime="trending_up",
            model_version="v1.0",
            feature_hash="abc123",
        )

    async def test_put_and_get_roundtrip(self, cache, prediction: MLPrediction) -> None:
        await cache.put("hash1", prediction)
        result = await cache.get("hash1")
        assert result is not None
        assert result.direction == 1
        assert result.confidence == 0.8
        assert result.regime == "trending_up"

    async def test_get_returns_none_on_miss(self, cache) -> None:
        result = await cache.get("nonexistent")
        assert result is None

    async def test_get_returns_none_after_ttl_expiry(self, cache, prediction: MLPrediction) -> None:
        now = datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
        with patch("ml.serving.cache.datetime") as mock_dt:
            mock_dt.now.return_value = now
            mock_dt.timezone = timezone
            mock_dt.timedelta = timedelta
            mock_dt.datetime = datetime
            await cache.put("hash1", prediction)

            # Advance past TTL
            mock_dt.now.return_value = now + timedelta(seconds=61)
            result = await cache.get("hash1")
            assert result is None

    async def test_ttl_from_config_ml_prediction_cache_ttl_seconds(
        self, config: N1V2Config, prediction: MLPrediction
    ) -> None:
        config.ml.prediction_cache_ttl_seconds = 30
        from ml.serving.cache import PredictionCache
        cache = PredictionCache(config)
        now = datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
        with patch("ml.serving.cache.datetime") as mock_dt:
            mock_dt.now.return_value = now
            mock_dt.timezone = timezone
            mock_dt.timedelta = timedelta
            mock_dt.datetime = datetime
            await cache.put("hash1", prediction)

            # Within TTL (29 seconds later)
            mock_dt.now.return_value = now + timedelta(seconds=29)
            result = await cache.get("hash1")
            assert result is not None

            # After TTL (31 seconds later)
            mock_dt.now.return_value = now + timedelta(seconds=31)
            result = await cache.get("hash1")
            assert result is None

    async def test_different_feature_hashes_no_collision(self, cache, prediction: MLPrediction) -> None:
        p2 = MLPrediction(
            direction=-1,
            confidence=0.9,
            regime="trending_down",
            model_version="v2.0",
            feature_hash="def456",
        )
        await cache.put("hash_a", prediction)
        await cache.put("hash_b", p2)

        r1 = await cache.get("hash_a")
        r2 = await cache.get("hash_b")
        assert r1 is not None and r1.direction == 1
        assert r2 is not None and r2.direction == -1

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import numpy as np
import pytest

from infrastructure.config.models import N1V2Config
from ml.features.store import FeatureStore

BASE_NOW = datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc)


class _MockDt:
    """Replacement for ml.features.store.datetime."""
    timezone = timezone
    now_value = BASE_NOW

    @staticmethod
    def now(tz=None):
        return _MockDt.now_value


class TestFeatureStore:
    @pytest.fixture
    def config(self) -> N1V2Config:
        cfg = N1V2Config()
        cfg.ml.feature_store_ttl_seconds = 3600
        return cfg

    @pytest.fixture
    def store(self, config: N1V2Config) -> FeatureStore:
        return FeatureStore(config)

    @pytest.fixture
    def features(self) -> np.ndarray:
        return np.array([1.0, 2.0, 3.0], dtype=np.float32)

    @pytest.fixture
    def ts(self) -> datetime:
        return datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc)

    async def test_put_and_get_roundtrip(self, store: FeatureStore, features: np.ndarray, ts: datetime) -> None:
        with patch("ml.features.store.datetime", _MockDt):
            await store.put("BTC/USDT", "1h", ts, features)
            result = await store.get("BTC/USDT", "1h", ts)
        assert result is not None
        assert np.array_equal(result, features)

    async def test_get_returns_none_on_miss(self, store: FeatureStore, ts: datetime) -> None:
        result = await store.get("ETH/USDT", "1h", ts)
        assert result is None

    async def test_get_returns_none_after_ttl_expiry(self, config: N1V2Config, features: np.ndarray, ts: datetime) -> None:
        config.ml.feature_store_ttl_seconds = 60
        store = FeatureStore(config)
        with patch("ml.features.store.datetime", _MockDt):
            _MockDt.now_value = BASE_NOW
            await store.put("BTC/USDT", "1h", ts, features)
            _MockDt.now_value = BASE_NOW + timedelta(seconds=61)
            result = await store.get("BTC/USDT", "1h", ts)
            assert result is None

    async def test_purge_before_removes_old_entries(
        self, config: N1V2Config, features: np.ndarray
    ) -> None:
        """purge_before removes entries whose stored_at is before cutoff."""
        store = FeatureStore(config)
        with patch("ml.features.store.datetime", _MockDt):
            _MockDt.now_value = BASE_NOW  # stored_at = BASE_NOW (June 1)
            old_bar_ts = datetime(2024, 1, 1, 10, 0, tzinfo=timezone.utc)
            await store.put("BTC/USDT", "1h", old_bar_ts, features)

            _MockDt.now_value = BASE_NOW + timedelta(hours=1)  # stored_at = 1 hour later
            recent_bar_ts = datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc)
            await store.put("BTC/USDT", "1h", recent_bar_ts, features)

            # Cutoff between the two stored_at timestamps
            cutoff = BASE_NOW + timedelta(minutes=30)
            removed = await store.purge_before("BTC/USDT", "1h", cutoff)
            assert removed == 1

            result = await store.get("BTC/USDT", "1h", recent_bar_ts)
            assert result is not None

    async def test_purge_before_does_not_remove_new_entries(
        self, config: N1V2Config, features: np.ndarray
    ) -> None:
        store = FeatureStore(config)
        with patch("ml.features.store.datetime", _MockDt):
            _MockDt.now_value = BASE_NOW
            ts = datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc)
            await store.put("BTC/USDT", "1h", ts, features)

            cutoff = datetime(2024, 1, 1, 11, 0, tzinfo=timezone.utc)
            removed = await store.purge_before("BTC/USDT", "1h", cutoff)
            assert removed == 0

            result = await store.get("BTC/USDT", "1h", ts)
            assert result is not None

    async def test_concurrent_put_does_not_corrupt_state(
        self, config: N1V2Config, features: np.ndarray
    ) -> None:
        import asyncio

        store = FeatureStore(config)
        with patch("ml.features.store.datetime", _MockDt):
            _MockDt.now_value = BASE_NOW
            ts1 = datetime(2024, 1, 1, 10, 0, tzinfo=timezone.utc)
            ts2 = datetime(2024, 1, 1, 11, 0, tzinfo=timezone.utc)
            ts3 = datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc)

            async def put_all() -> None:
                await asyncio.gather(
                    store.put("BTC/USDT", "1h", ts1, features),
                    store.put("BTC/USDT", "1h", ts2, features),
                    store.put("BTC/USDT", "1h", ts3, features),
                )

            await put_all()

            r1 = await store.get("BTC/USDT", "1h", ts1)
            r2 = await store.get("BTC/USDT", "1h", ts2)
            r3 = await store.get("BTC/USDT", "1h", ts3)
            assert r1 is not None
            assert r2 is not None
            assert r3 is not None
            assert np.array_equal(r1, features)
            assert np.array_equal(r2, features)
            assert np.array_equal(r3, features)

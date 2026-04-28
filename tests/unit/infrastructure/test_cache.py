from __future__ import annotations

from unittest.mock import patch

import pytest

from infrastructure.cache import InProcessCache


class TestInProcessCache:
    async def test_get_returns_none_on_miss(self) -> None:
        cache = InProcessCache()
        result = await cache.get("nonexistent")
        assert result is None

    async def test_set_and_get_roundtrip(self) -> None:
        cache = InProcessCache()
        await cache.set("key1", "value1")
        result = await cache.get("key1")
        assert result == "value1"

    async def test_ttl_expiry_returns_none(self) -> None:
        cache = InProcessCache(default_ttl_seconds=60)

        fixed_time = __import__("datetime").datetime(2024, 1, 1, 0, 0, 0)

        with patch("infrastructure.cache.datetime") as mock_dt:
            mock_dt.now.return_value = fixed_time
            mock_dt.side_effect = lambda *args, **kwargs: __import__("datetime").datetime(*args, **kwargs) if args else fixed_time
            await cache.set("key1", "value1", ttl_seconds=10)

        # Advance past TTL
        expired_time = __import__("datetime").datetime(2024, 1, 1, 0, 0, 11)
        with patch("infrastructure.cache.datetime") as mock_dt:
            mock_dt.now.return_value = expired_time
            mock_dt.side_effect = lambda *args, **kwargs: __import__("datetime").datetime(*args, **kwargs) if args else expired_time
            result = await cache.get("key1")
            assert result is None

    async def test_expired_entry_purged_lazily_on_get(self) -> None:
        cache = InProcessCache(default_ttl_seconds=60)

        fixed_time = __import__("datetime").datetime(2024, 1, 1, 0, 0, 0)
        with patch("infrastructure.cache.datetime") as mock_dt:
            mock_dt.now.return_value = fixed_time
            mock_dt.side_effect = lambda *args, **kwargs: __import__("datetime").datetime(*args, **kwargs) if args else fixed_time
            await cache.set("key1", "value1", ttl_seconds=10)

        size_before = await cache.size()
        assert size_before == 1  # Entry still present in store, just expired

        expired_time = __import__("datetime").datetime(2024, 1, 1, 0, 0, 11)
        with patch("infrastructure.cache.datetime") as mock_dt:
            mock_dt.now.return_value = expired_time
            mock_dt.side_effect = lambda *args, **kwargs: __import__("datetime").datetime(*args, **kwargs) if args else expired_time
            result = await cache.get("key1")
            assert result is None

        size_after = await cache.size()
        assert size_after == 0  # Purged
from __future__ import annotations

from unittest.mock import PropertyMock, patch

import pytest

from data.cache import OHLCVCache
from infrastructure.config.models import N1V2Config
from infrastructure.enums import Timeframe
from infrastructure.types import OHLCV
from tests.factories import OHLCVFactory


class TestOHLCVCache:
    @pytest.fixture
    def cache(self, config: object) -> OHLCVCache:
        return OHLCVCache(config)  # type: ignore[arg-type]

    async def test_put_and_get_roundtrip(self, cache: OHLCVCache) -> None:
        bars = [OHLCVFactory.build(offset_hours=i) for i in range(5)]
        await cache.put("BTC/USDT", Timeframe.H1, bars)
        result = await cache.get("BTC/USDT", Timeframe.H1)
        assert result == bars

    async def test_get_returns_none_on_miss(self, cache: OHLCVCache) -> None:
        result = await cache.get("NONEXISTENT", Timeframe.H1)
        assert result is None

    async def test_get_returns_none_after_ttl_expiry(self) -> None:
        cache = OHLCVCache(N1V2Config())
        bars = [OHLCVFactory.build()]
        await cache.put("BTC/USDT", Timeframe.H1, bars)

        with patch("infrastructure.cache.CacheEntry.is_expired", new_callable=PropertyMock) as mock_expired:
            mock_expired.return_value = True
            result = await cache.get("BTC/USDT", Timeframe.H1)
            assert result is None

    async def test_invalidate_removes_entry(self, cache: OHLCVCache) -> None:
        bars = [OHLCVFactory.build()]
        await cache.put("BTC/USDT", Timeframe.H1, bars)
        await cache.invalidate("BTC/USDT", Timeframe.H1)
        result = await cache.get("BTC/USDT", Timeframe.H1)
        assert result is None

    async def test_invalidate_missing_key_no_error(self, cache: OHLCVCache) -> None:
        # Should not raise
        await cache.invalidate("NONEXISTENT", Timeframe.H1)
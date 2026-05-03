"""Integration tests: ParquetDataLoader → OHLCVCache → LiveDataFeed."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from data.cache import OHLCVCache
from data.feed import LiveDataFeed
from data.loader import ParquetDataLoader
from infrastructure.config.models import N1V2Config
from infrastructure.enums import Timeframe
from tests.factories import OHLCVFactory


@pytest.fixture()
def mock_parquet_df() -> pd.DataFrame:
    """Fixture DataFrame matching ParquetDataLoader output format."""
    bars = OHLCVFactory.build_sequence(n=10)
    records = [
        {
            "timestamp": b.timestamp,
            "open": float(b.open),
            "high": float(b.high),
            "low": float(b.low),
            "close": float(b.close),
            "volume": float(b.volume),
            "symbol": "BTC/USDT",
            "exchange": "binance",
            "timeframe": "1h",
        }
        for b in bars
    ]
    return pd.DataFrame(records)


@pytest.fixture()
def config() -> N1V2Config:
    return N1V2Config()  # type: ignore[no-untyped-call]


@pytest.fixture()
def loader(mock_parquet_df, mocker, config, tmp_path) -> ParquetDataLoader:
    """ParquetDataLoader with pd.read_parquet mocked."""
    data_root = tmp_path / "binance" / "BTCUSDT" / "1h.parquet"
    data_root.parent.mkdir(parents=True, exist_ok=True)
    mocker.patch("pandas.read_parquet", return_value=mock_parquet_df)
    return ParquetDataLoader(data_root=tmp_path, config=config)


@pytest.fixture()
def cache(config) -> OHLCVCache:
    return OHLCVCache(config=config)


@pytest.fixture()
def feed() -> LiveDataFeed:
    return LiveDataFeed()


@pytest.fixture()
def start() -> datetime:
    return datetime(2024, 1, 1, tzinfo=timezone.utc)


@pytest.fixture()
def end() -> datetime:
    return datetime(2024, 1, 2, tzinfo=timezone.utc)


class TestLoaderToCache:
    """ParquetDataLoader → OHLCVCache: load, cache, retrieve."""

    async def test_load_and_cache_roundtrip(
        self, loader: ParquetDataLoader, cache: OHLCVCache, start: datetime, end: datetime
    ) -> None:
        bars = await loader.fetch("BTC/USDT", Timeframe.H1, start, end)
        assert len(bars) == 10
        await cache.put("BTC/USDT", Timeframe.H1, bars)
        cached = await cache.get("BTC/USDT", Timeframe.H1)
        assert cached is not None
        assert len(cached) == 10
        for orig, ret in zip(bars, cached):
            assert orig.timestamp == ret.timestamp
            assert orig.open == ret.open
            assert orig.high == ret.high
            assert orig.low == ret.low
            assert orig.close == ret.close
            assert orig.volume == ret.volume

    async def test_all_values_decimal(
        self, loader: ParquetDataLoader, start: datetime, end: datetime
    ) -> None:
        bars = await loader.fetch("BTC/USDT", Timeframe.H1, start, end)
        for b in bars:
            assert isinstance(b.open, Decimal)
            assert isinstance(b.high, Decimal)
            assert isinstance(b.low, Decimal)
            assert isinstance(b.close, Decimal)
            assert isinstance(b.volume, Decimal)

    async def test_all_timestamps_utc_aware(
        self, loader: ParquetDataLoader, start: datetime, end: datetime
    ) -> None:
        bars = await loader.fetch("BTC/USDT", Timeframe.H1, start, end)
        for b in bars:
            assert b.timestamp.tzinfo is not None
            assert b.timestamp.tzinfo.utcoffset(b.timestamp) == timezone.utc.utcoffset(b.timestamp)

    async def test_cache_ttl_expired_returns_none(
        self, loader: ParquetDataLoader, cache: OHLCVCache, start: datetime, end: datetime, mocker
    ) -> None:
        bars = await loader.fetch("BTC/USDT", Timeframe.H1, start, end)
        await cache.put("BTC/USDT", Timeframe.H1, bars)
        # Force TTL expiry by patching time
        mocker.patch("time.time", return_value=1_000_000_000)
        expired = await cache.get("BTC/USDT", Timeframe.H1)
        assert expired is None or len(expired) == 0


class TestLoaderToFeed:
    """ParquetDataLoader → LiveDataFeed: load, push, callback."""

    async def test_push_bars_to_feed_callback_receives_correct_bars(
        self, loader: ParquetDataLoader, feed: LiveDataFeed, start: datetime, end: datetime
    ) -> None:
        bars = await loader.fetch("BTC/USDT", Timeframe.H1, start, end)
        received: list = []
        async def callback(bar) -> None:
            received.append(bar)
        feed.subscribe("BTC/USDT", callback)
        for b in bars:
            await feed.push("BTC/USDT", b)
        assert len(received) == 10
        for orig, recv in zip(bars, received):
            assert orig.timestamp == recv.timestamp
            assert orig.close == recv.close

    async def test_feed_values_decimal(
        self, loader: ParquetDataLoader, feed: LiveDataFeed, start: datetime, end: datetime
    ) -> None:
        bars = await loader.fetch("BTC/USDT", Timeframe.H1, start, end)
        received: list = []
        async def callback(bar) -> None:
            received.append(bar)
        feed.subscribe("BTC/USDT", callback)
        for b in bars:
            await feed.push("BTC/USDT", b)
        for r in received:
            assert isinstance(r.open, Decimal)
            assert isinstance(r.high, Decimal)
            assert isinstance(r.low, Decimal)
            assert isinstance(r.close, Decimal)
            assert isinstance(r.volume, Decimal)

    async def test_feed_timestamps_utc_aware(
        self, loader: ParquetDataLoader, feed: LiveDataFeed, start: datetime, end: datetime
    ) -> None:
        bars = await loader.fetch("BTC/USDT", Timeframe.H1, start, end)
        received: list = []
        async def callback(bar) -> None:
            received.append(bar)
        feed.subscribe("BTC/USDT", callback)
        for b in bars:
            await feed.push("BTC/USDT", b)
        for r in received:
            assert r.timestamp.tzinfo is not None
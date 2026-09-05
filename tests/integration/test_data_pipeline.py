"""Integration tests: ParquetDataLoader → LiveDataFeed."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import pytest

from data.feed import LiveDataFeed
from data.loader import ParquetDataLoader
from infrastructure.config.models import N1V2Config
from infrastructure.enums import Timeframe


@pytest.fixture()
def config() -> N1V2Config:
    return N1V2Config()  # type: ignore[no-untyped-call]


@pytest.fixture()
def loader(config, tmp_path, fixture_parquet_path) -> ParquetDataLoader:
    """ParquetDataLoader wired to fixture parquet path."""
    return ParquetDataLoader(data_root=tmp_path, config=config)


@pytest.fixture()
def feed() -> LiveDataFeed:
    return LiveDataFeed()


@pytest.fixture()
def start() -> datetime:
    return datetime(2024, 1, 1, tzinfo=timezone.utc)


@pytest.fixture()
def end() -> datetime:
    return datetime(2024, 1, 2, tzinfo=timezone.utc)


class TestLoaderBasics:
    """ParquetDataLoader: basic value and timestamp invariants."""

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


class TestLoaderToFeed:
    """ParquetDataLoader → LiveDataFeed: load, push, callback."""

    async def test_push_bars_to_feed_callback_receives_correct_bars(
        self, loader: ParquetDataLoader, feed: LiveDataFeed, start: datetime, end: datetime
    ) -> None:
        bars = await loader.fetch("BTC/USDT", Timeframe.H1, start, end)
        received: list = []
        async def callback(bar_list) -> None:
            received.extend(bar_list)
        await feed.subscribe("BTC/USDT", Timeframe.H1, callback)
        for b in bars:
            await feed.push([b])
        assert len(received) == 10
        for orig, recv in zip(bars, received):
            assert orig.timestamp == recv.timestamp
            assert orig.close == recv.close

    async def test_feed_values_decimal(
        self, loader: ParquetDataLoader, feed: LiveDataFeed, start: datetime, end: datetime
    ) -> None:
        bars = await loader.fetch("BTC/USDT", Timeframe.H1, start, end)
        received: list = []
        async def callback(bar_list) -> None:
            received.extend(bar_list)
        await feed.subscribe("BTC/USDT", Timeframe.H1, callback)
        for b in bars:
            await feed.push([b])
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
        async def callback(bar_list) -> None:
            received.extend(bar_list)
        await feed.subscribe("BTC/USDT", Timeframe.H1, callback)
        for b in bars:
            await feed.push([b])
        for r in received:
            assert r.timestamp.tzinfo is not None

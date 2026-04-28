from __future__ import annotations

from typing import Any

import pytest

from data.feed import LiveDataFeed
from infrastructure.enums import Timeframe
from infrastructure.exceptions import DataFetchError
from infrastructure.types import OHLCV
from tests.factories import OHLCVFactory


class TestLiveDataFeed:
    @pytest.fixture
    def feed(self) -> LiveDataFeed:
        return LiveDataFeed()

    async def test_subscribe_registers_callback(self, feed: LiveDataFeed) -> None:
        calls: list[list[OHLCV]] = []

        async def cb(bars: list[OHLCV]) -> None:
            calls.append(bars)

        await feed.subscribe("BTC/USDT", Timeframe.H1, cb)
        bar = OHLCVFactory.build()
        await feed.push([bar])
        assert len(calls) == 1

    async def test_subscribe_raises_if_symbol_already_subscribed(self, feed: LiveDataFeed) -> None:
        async def cb(bars: list[OHLCV]) -> None:
            pass

        await feed.subscribe("BTC/USDT", Timeframe.H1, cb)
        with pytest.raises(DataFetchError, match="already subscribed"):
            await feed.subscribe("BTC/USDT", Timeframe.H1, cb)

    async def test_unsubscribe_removes_subscription(self, feed: LiveDataFeed) -> None:
        calls: list[list[OHLCV]] = []

        async def cb(bars: list[OHLCV]) -> None:
            calls.append(bars)

        await feed.subscribe("BTC/USDT", Timeframe.H1, cb)
        await feed.unsubscribe("BTC/USDT")
        bar = OHLCVFactory.build()
        await feed.push([bar])
        assert len(calls) == 0

    async def test_unsubscribe_unknown_symbol_no_error(self, feed: LiveDataFeed) -> None:
        # Should not raise
        await feed.unsubscribe("UNKNOWN/SYMBOL")

    async def test_push_delivers_bars_to_correct_subscriber(self, feed: LiveDataFeed) -> None:
        btc_calls: list[list[OHLCV]] = []
        eth_calls: list[list[OHLCV]] = []

        async def btc_cb(bars: list[OHLCV]) -> None:
            btc_calls.append(bars)

        async def eth_cb(bars: list[OHLCV]) -> None:
            eth_calls.append(bars)

        await feed.subscribe("BTC/USDT", Timeframe.H1, btc_cb)
        await feed.subscribe("ETH/USDT", Timeframe.H1, eth_cb)

        btc_bar = OHLCVFactory.build(symbol="BTC/USDT")
        eth_bar = OHLCVFactory.build(symbol="ETH/USDT")
        await feed.push([btc_bar, eth_bar])

        assert len(btc_calls) == 1
        assert len(eth_calls) == 1

    async def test_push_with_unknown_symbol_no_error(self, feed: LiveDataFeed) -> None:
        bar = OHLCVFactory.build(symbol="UNKNOWN/SYMBOL")
        # Should not raise
        await feed.push([bar])

    async def test_failing_callback_does_not_block_others(self, feed: LiveDataFeed) -> None:
        results: list[str] = []

        async def failing_cb(bars: list[OHLCV]) -> None:
            raise RuntimeError("callback failure")

        async def good_cb(bars: list[OHLCV]) -> None:
            results.append("called")

        await feed.subscribe("BTC/USDT", Timeframe.H1, failing_cb)
        await feed.subscribe("ETH/USDT", Timeframe.H1, good_cb)

        btc_bar = OHLCVFactory.build(symbol="BTC/USDT")
        eth_bar = OHLCVFactory.build(symbol="ETH/USDT")
        await feed.push([btc_bar, eth_bar])

        assert results == ["called"]

    async def test_concurrent_subscribe_and_push_thread_safe(self, feed: LiveDataFeed) -> None:
        calls: list[list[OHLCV]] = []

        async def cb(bars: list[OHLCV]) -> None:
            calls.append(bars)

        await feed.subscribe("BTC/USDT", Timeframe.H1, cb)

        import asyncio

        async def pusher() -> None:
            for _ in range(10):
                bar = OHLCVFactory.build()
                await feed.push([bar])

        async def subscriber() -> None:
            for i in range(5):
                async def dummy(bars: list[OHLCV]) -> None:
                    pass
                try:
                    await feed.subscribe(f"SYMBOL/{i}", Timeframe.H1, dummy)
                except DataFetchError:
                    pass

        await asyncio.gather(pusher(), subscriber())
        assert len(calls) > 0
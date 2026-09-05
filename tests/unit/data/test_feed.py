from __future__ import annotations

import pytest

from data.feed import LiveDataFeed
from tests.factories import OHLCVFactory


class TestLiveDataFeed:
    @pytest.fixture
    def feed(self) -> LiveDataFeed:
        return LiveDataFeed()

    async def test_push_is_noop(self, feed: LiveDataFeed) -> None:
        bar = OHLCVFactory.build()
        # Should not raise; bars flow via EventBus, push is retained as no-op.
        await feed.push([bar])

    async def test_push_with_unknown_symbol_no_error(self, feed: LiveDataFeed) -> None:
        bar = OHLCVFactory.build(symbol="UNKNOWN/SYMBOL")
        await feed.push([bar])

    async def test_push_empty_list_no_error(self, feed: LiveDataFeed) -> None:
        await feed.push([])

from __future__ import annotations

from datetime import datetime
from typing import Awaitable, Callable, List, Protocol, runtime_checkable

from infrastructure.enums import Timeframe
from infrastructure.types import OHLCV


@runtime_checkable
class IHistoricalDataProvider(Protocol):
    """Protocol for fetching historical OHLCV data from storage.

    Implementations must return bars with UTC-aware timestamps sorted in
    ascending order.  The *start* and *end* bounds are inclusive.
    """

    async def fetch(
        self,
        symbol: str,
        timeframe: Timeframe,
        start: datetime,
        end: datetime,
    ) -> List[OHLCV]:
        """Fetch historical bars for *symbol* in *timeframe* over the
        ``[start, end]`` range.

        Args:
            symbol: Trading pair, e.g. ``"BTC/USDT"``.
            timeframe: Candle granularity.
            start: Inclusive start of the query window.
            end: Inclusive end of the query window.

        Returns:
            Ascending list of OHLCV bars.  May be empty if no data exists
            in the range.

        Raises:
            DataFetchError: If the underlying data cannot be read.
        """
        ...  # pragma: no cover


@runtime_checkable
class ILiveDataProvider(Protocol):
    """Protocol for subscribing to live OHLCV data."""

    async def subscribe(
        self,
        symbol: str,
        timeframe: Timeframe,
        callback: Callable[[List[OHLCV]], Awaitable[None]],
    ) -> None:
        """Register *callback* to receive new bars for *symbol* / *timeframe*.

        Args:
            symbol: Trading pair to subscribe to.
            timeframe: Candle granularity.
            callback: Async callable invoked with new bars.

        Raises:
            DataFetchError: If *symbol* is already subscribed.
        """
        ...  # pragma: no cover

    async def unsubscribe(self, symbol: str) -> None:
        """Remove the subscription for *symbol*.

        No-op if *symbol* is not subscribed.
        """
        ...  # pragma: no cover
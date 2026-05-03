from __future__ import annotations

from collections.abc import Callable
import asyncio
from typing import Awaitable, Dict, List

import structlog

from infrastructure.enums import Timeframe
from infrastructure.exceptions import DataFetchError
from infrastructure.types import OHLCV
from data.interfaces import ILiveDataProvider

logger = structlog.get_logger(__name__)


class LiveDataFeed(ILiveDataProvider):
    """ILiveDataProvider implementation with an in-memory subscription
    registry.

    Subscriptions are keyed by symbol (one callback per symbol).  The
    :meth:`push` method is called externally to deliver new bars to all
    matching subscribers.
    """

    def __init__(self) -> None:
        self._subscriptions: Dict[str, Callable[[OHLCV], Awaitable[None]]] = {}
        self._lock = asyncio.Lock()

    async def subscribe(
        self,
        symbol: str,
        callback: Callable[[OHLCV], Awaitable[None]],
    ) -> None:
        """Register *callback* for *symbol*.

        Raises:
            DataFetchError: If *symbol* is already subscribed.
        """
        async with self._lock:
            if symbol in self._subscriptions:
                raise DataFetchError(
                    f"Symbol {symbol} is already subscribed",
                    retryable=False,
                )
            self._subscriptions[symbol] = callback
            logger.info(
                "live_data_subscribed",
                symbol=symbol,
            )

    async def unsubscribe(self, symbol: str) -> None:
        """Remove the subscription for *symbol*.

        Logs a warning if *symbol* is not subscribed; does not raise.
        """
        async with self._lock:
            if symbol not in self._subscriptions:
                logger.warning(
                    "live_data_unsubscribe_not_found",
                    symbol=symbol,
                )
                return
            del self._subscriptions[symbol]
            logger.info(
                "live_data_unsubscribed",
                symbol=symbol,
            )

    async def push(self, symbol: str, bar: OHLCV) -> None:
        """Deliver *bar* to the callback registered for *symbol*.

        If *symbol* has no subscription it is silently skipped.
        """
        # Snapshot callback under lock, invoke outside lock
        async with self._lock:
            callback = self._subscriptions.get(symbol)
        if callback is not None:
            try:
                await callback(bar)
            except Exception:
                logger.exception(
                    "live_data_callback_failed",
                    symbol=symbol,
                    bar_count=1,
                )

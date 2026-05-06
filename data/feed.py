from __future__ import annotations

from collections.abc import Callable
import asyncio
from typing import Awaitable, Dict, List, Tuple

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
        self._subscriptions: Dict[Tuple[str, Timeframe], Callable[[List[OHLCV]], Awaitable[None]]] = {}
        self._lock = asyncio.Lock()

    async def subscribe(
        self,
        symbol: str,
        timeframe: Timeframe,
        callback: Callable[[List[OHLCV]], Awaitable[None]],
    ) -> None:
        """Register *callback* for *symbol* / *timeframe*.

        Raises:
            DataFetchError: If *symbol* / *timeframe* is already subscribed.
        """
        async with self._lock:
            key = (symbol, timeframe)
            if key in self._subscriptions:
                raise DataFetchError(
                    f"Symbol {symbol} / timeframe {timeframe} is already subscribed",
                    retryable=False,
                )
            self._subscriptions[key] = callback
            logger.info(
                "live_data_subscribed",
                symbol=symbol,
                timeframe=timeframe.value,
            )

    async def unsubscribe(self, symbol: str) -> None:
        """Remove the subscription for *symbol* (all timeframes).

        Logs a warning if *symbol* has no subscriptions; does not raise.
        """
        async with self._lock:
            # Find all keys matching (symbol, *)
            to_remove = [
                key for key in self._subscriptions if key[0] == symbol
            ]
            if not to_remove:
                logger.warning(
                    "live_data_unsubscribe_not_found",
                    symbol=symbol,
                )
                return
            for key in to_remove:
                del self._subscriptions[key]
            logger.info(
                "live_data_unsubscribed",
                symbol=symbol,
                timeframe_count=len(to_remove),
            )

    async def push(self, bars: List[OHLCV]) -> None:
        """Deliver *bars* to callbacks registered for each bar's symbol/timeframe.

        Bars are grouped by (symbol, timeframe); unsubscribed pairs are skipped.
        """
        # Group bars by (symbol, timeframe)
        groups: Dict[Tuple[str, Timeframe], List[OHLCV]] = {}
        for bar in bars:
            key = (bar.symbol, bar.timeframe)
            groups.setdefault(key, []).append(bar)
        # Process each group: snapshot callback under lock, invoke outside lock
        for (symbol, timeframe), group_bars in groups.items():
            async with self._lock:
                callback = self._subscriptions.get((symbol, timeframe))
            if callback is not None:
                # Ensure ascending chronological order (WARN-01)
                sorted_bars = sorted(group_bars, key=lambda bar: bar.timestamp)
                try:
                    await callback(sorted_bars)
                except Exception as exc:  # noqa: BLE001
                    logger.exception(
                        "live_data_callback_failed",
                        symbol=symbol,
                        timeframe=timeframe.value,
                        bar_count=len(sorted_bars),
                        error=str(exc),
                    )

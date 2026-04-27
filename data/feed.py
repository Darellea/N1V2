from __future__ import annotations

import asyncio
from typing import Awaitable, Callable, Dict, List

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
        self._subscriptions: Dict[str, Callable[[List[OHLCV]], Awaitable[None]]] = {}
        self._lock = asyncio.Lock()

    async def subscribe(
        self,
        symbol: str,
        timeframe: Timeframe,  # noqa: ANN401 — kept for protocol compatibility
        callback: Callable[[List[OHLCV]], Awaitable[None]],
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
                timeframe=str(timeframe),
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

    async def push(self, bars: List[OHLCV]) -> None:
        """Deliver *bars* to the callback registered for each bar's symbol.

        Each bar's symbol is matched against the subscription registry.
        If a bar's symbol has no subscription it is silently skipped.
        """
        if not bars:
            return

        # Group bars by symbol so we invoke each callback once per batch.
        by_symbol: Dict[str, List[OHLCV]] = {}
        for bar in bars:
            by_symbol.setdefault(bar.symbol, []).append(bar)

        # Snapshot relevant callbacks under lock, then invoke outside lock
        # so a slow callback cannot block other subscribers or concurrent
        # subscribe/unsubscribe calls.
        pending: List[tuple[Callable[[List[OHLCV]], Awaitable[None]], List[OHLCV]]] = []
        async with self._lock:
            for symbol, symbol_bars in by_symbol.items():
                callback = self._subscriptions.get(symbol)
                if callback is not None:
                    pending.append((callback, symbol_bars))

        for cb, bars_for_symbol in pending:
            try:
                await cb(bars_for_symbol)
            except Exception:
                logger.exception(
                    "live_data_callback_failed",
                    symbol=bars_for_symbol[0].symbol if bars_for_symbol else "unknown",
                    bar_count=len(bars_for_symbol),
                )

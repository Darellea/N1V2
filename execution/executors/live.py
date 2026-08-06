"""Live trading executor that delegates to a ``BaseExchangeClient``.

``LiveExecutor`` implements ``BaseExecutor`` by forwarding orders to a
real exchange client and tracking fill confirmations via an async
polling callback with configurable timeout.

Each submitted order gets its own ``_PendingEntry`` keyed by idempotency
key, so concurrent submissions cannot clobber each other's fill state
(H-10).  A fill that arrives after ``submit_order`` already timed out is
reconciled — ``_on_fill`` publishes ``EVENT_ORDER_FILLED`` and
``process_pending`` surfaces the fill so ``BotEngine`` can open the
position instead of orphaning it.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal

import structlog

from infrastructure.config.models import N1V2Config
from infrastructure.enums import OrderStatus, TradingMode
from infrastructure.events import Event, EventBus, EVENT_ORDER_FILLED
from infrastructure.exceptions import ExecutionError
from infrastructure.signals import TradingSignal
from infrastructure.types import ExecutionReport, OHLCV, StopLevels

from execution.exchange.client import BaseExchangeClient
from execution.interfaces import BaseExecutor
from execution.order_manager import map_exchange_status

logger = structlog.get_logger(__name__)


@dataclass
class _PendingEntry:
    """A submitted order awaiting fill confirmation or late reconciliation."""

    signal: TradingSignal
    size: Decimal
    stops: StopLevels
    fill_event: asyncio.Event
    waiting: bool = False
    filled_report: ExecutionReport | None = None


class LiveExecutor(BaseExecutor):
    """Live executor that delegates to an exchange client."""

    def __init__(
        self,
        client: BaseExchangeClient,
        config: N1V2Config,
        event_bus: EventBus,
    ) -> None:
        self._client = client
        self._config = config
        self._event_bus = event_bus
        self._pending: dict[str, _PendingEntry] = {}
        self._subscribed = False

    async def submit_order(
        self,
        signal: TradingSignal,
        size: Decimal,
        stops: StopLevels,
    ) -> ExecutionReport:
        report = await self._client.submit_order(signal, size, stops)
        entry = _PendingEntry(signal, size, stops, asyncio.Event())
        self._pending[signal.idempotency_key] = entry
        entry.waiting = True

        if not self._subscribed:
            await self._client.subscribe_order_updates(self._on_fill)
            self._subscribed = True

        timeout = self._config.execution.fill_timeout_seconds
        start = time.monotonic()

        try:
            await asyncio.wait_for(entry.fill_event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            entry.waiting = False
            if entry.filled_report is None:
                elapsed_ms = int((time.monotonic() - start) * 1000)
                logger.warning(
                    "fill_timeout",
                    order_id=report.order_id,
                    symbol=report.symbol,
                    status="PENDING",
                    elapsed_ms=elapsed_ms,
                )
                return ExecutionReport(
                    order_id=report.order_id,
                    signal_idempotency_key=report.signal_idempotency_key,
                    symbol=report.symbol,
                    side=report.side,
                    filled_quantity=report.filled_quantity,
                    filled_price=report.filled_price,
                    fee=report.fee,
                    timestamp=datetime.now(UTC),
                    mode=TradingMode.LIVE,
                    status="PENDING",
                )
            # The fill landed as the timeout fired — treat as confirmed, not orphaned.
            report = entry.filled_report

        # Consume the entry before signalling — a concurrent _on_fill that
        # fires after this point must not double-publish.
        self._pending.pop(signal.idempotency_key, None)
        entry.waiting = False

        elapsed_ms = int((time.monotonic() - start) * 1000)
        logger.info(
            "fill_confirmed",
            order_id=report.order_id,
            symbol=report.symbol,
            status="FILLED",
            elapsed_ms=elapsed_ms,
        )

        # Emit domain event
        await self._event_bus.publish(
            Event(
                name=EVENT_ORDER_FILLED,
                payload=report,
                timestamp=datetime.now(UTC),
                correlation_id=signal.idempotency_key,
            )
        )

        return report

    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        try:
            return await self._client.cancel_order(order_id, symbol)
        except ExecutionError:
            raise ExecutionError(
                f"Failed to cancel order {order_id} for {symbol}",
                retryable=True,
            )

    async def cancel_open_orders(self) -> int:
        """Cancel every open order tracked by the exchange client (H-05).

        Called during graceful shutdown so no live orders are left on the
        exchange after the bot stops.  Per-order failures are logged but do
        not abort the shutdown sweep.  Returns the number cancelled.
        """
        open_orders = await self._client.order_manager.open_orders()
        cancelled = 0
        for record in open_orders:
            try:
                ok = await self.cancel_order(record.order_id, record.symbol)
            except ExecutionError:
                logger.warning(
                    "order_cancel_failed",
                    order_id=record.order_id,
                    symbol=record.symbol,
                )
                continue
            if ok:
                await self._client.order_manager.cancel(record.order_id)
                cancelled += 1
            logger.info(
                "order_cancel_result",
                order_id=record.order_id,
                symbol=record.symbol,
                cancelled=ok,
            )
        return cancelled

    async def process_pending(
        self,
        bars: list[OHLCV],
        symbol: str,
        entry_bar_index: int | None = None,
    ) -> list[tuple[ExecutionReport, TradingSignal, StopLevels]]:
        """Drain filled-but-unconsumed pending orders for *symbol*.

        Late fills that arrived after ``submit_order`` timed out are surfaced
        here so ``BotEngine`` can open the position — same contract as
        ``BacktestExecutor.process_pending``.  ``bars`` is unused: a real fill
        already carries its price.
        """
        results: list[tuple[ExecutionReport, TradingSignal, StopLevels]] = []
        for key, entry in list(self._pending.items()):
            if entry.signal.symbol != symbol:
                continue
            if entry.waiting or entry.filled_report is None:
                continue
            results.append((entry.filled_report, entry.signal, entry.stops))
            del self._pending[key]
        return results

    async def _on_fill(self, report: ExecutionReport) -> None:
        """Callback invoked by the client's poll loop on lifecycle changes.

        Poll reports carry raw ccxt statuses (e.g. ``"closed"``), so the
        canonical status comes from ``map_exchange_status``.  Late fills
        (entry no longer being awaited) publish ``EVENT_ORDER_FILLED`` so
        ``BotEngine`` reconciles the position.
        """
        if map_exchange_status(report.status) is not OrderStatus.FILLED:
            return

        entry = self._pending.get(report.signal_idempotency_key)
        if entry is None:
            record = await self._client.order_manager.get(report.order_id)
            if record is None:
                return
            entry = self._pending.get(record.idempotency_key)
            if entry is None:
                return

        entry.filled_report = report
        entry.fill_event.set()
        if not entry.waiting:
            await self._event_bus.publish(
                Event(
                    name=EVENT_ORDER_FILLED,
                    payload=report,
                    timestamp=datetime.now(UTC),
                    correlation_id=entry.signal.idempotency_key,
                )
            )

    @property
    def mode(self) -> TradingMode:
        return TradingMode.LIVE

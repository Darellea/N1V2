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

Fill data is attached in ONE place — ``_mark_filled`` — used by both the
instant case (create response already terminal, confirmed synchronously
without waiting) and the poll-discovered case.  ``submit_order``'s single
completion path consumes the entry, publishes once, and returns the real
fill data regardless of which route discovered it.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal

import structlog

from infrastructure.config.models import N1V2Config
from infrastructure.enums import OrderStatus, TradingMode
from infrastructure.events import Event, EventBus, EVENT_ORDER_FILLED
from infrastructure.exceptions import ExecutionError
from infrastructure.signals import TradingSignal
from infrastructure.types import BarIndex, ExecutionReport, OHLCV, StopLevels, WallClockTime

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

        # Instant fill — market orders usually return a terminal create
        # response.  The order manager already recorded FILLED from that
        # response, so the poll loop can never rediscover it (terminal orders
        # are excluded from open_orders, so _on_fill never fires) and waiting
        # would time out into a synthetic PENDING, losing the fill.  Confirm
        # it immediately through the shared _mark_filled helper instead.
        record = await self._client.order_manager.get(report.order_id)
        if record is not None and record.status is OrderStatus.FILLED:
            await self._mark_filled(entry, report)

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
                    timestamp=WallClockTime(datetime.now(UTC)),
                    mode=TradingMode.LIVE,
                    status="PENDING",
                )
            # The fill landed as the timeout fired — fall through to the single
            # completion path, which prefers the real fill data.

        # Single completion path for EVERY fill-discovery route (instant,
        # poll-discovered, timeout-edge): the returned report and the emitted
        # event carry the REAL fill data attached by _mark_filled, and the
        # pending entry is consumed exactly once.  Consuming before signalling
        # means a concurrent _on_fill after this point finds no entry and
        # cannot double-publish.
        entry.waiting = False
        self._pending.pop(signal.idempotency_key, None)
        report = entry.filled_report or report

        elapsed_ms = int((time.monotonic() - start) * 1000)
        logger.info(
            "fill_confirmed",
            order_id=report.order_id,
            symbol=report.symbol,
            status="FILLED",
            elapsed_ms=elapsed_ms,
        )

        await self._publish_fill(report, signal.idempotency_key)
        return report

    async def _mark_filled(
        self,
        entry: _PendingEntry,
        report: ExecutionReport,
    ) -> ExecutionReport:
        """Attach a discovered fill to *entry* — the single shared fill-data
        path used by BOTH the instant (create response already terminal) and
        poll-discovered cases.  Normalises the status to canonical ``"FILLED"``
        (poll reports carry raw ccxt statuses like ``"closed"``) so every
        consumer sees the same shape.  Any future completion path must route
        through here, not attach fill data on its own.
        """
        if report.status != "FILLED":
            report = replace(report, status="FILLED")
        entry.filled_report = report
        entry.fill_event.set()
        return report

    async def _publish_fill(
        self,
        report: ExecutionReport,
        correlation_key: str,
    ) -> None:
        """Emit ``EVENT_ORDER_FILLED`` (shared by both completion paths)."""
        await self._event_bus.publish(
            Event(
                name=EVENT_ORDER_FILLED,
                payload=report,
                timestamp=datetime.now(UTC),
                correlation_id=correlation_key,
            )
        )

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
        entry_bar_index: BarIndex | None = None,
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

        filled = await self._mark_filled(entry, report)
        if not entry.waiting:
            await self._publish_fill(filled, entry.signal.idempotency_key)

    @property
    def mode(self) -> TradingMode:
        return TradingMode.LIVE

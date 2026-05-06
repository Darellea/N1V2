from __future__ import annotations

"""Live trading executor that delegates to a ``BaseExchangeClient``.

``LiveExecutor`` implements ``BaseExecutor`` by forwarding orders to a
real exchange client and tracking fill confirmations via an async
polling callback with configurable timeout.
"""

import asyncio
import time
from datetime import UTC, datetime
from decimal import Decimal

import structlog

from infrastructure.config.models import N1V2Config
from infrastructure.enums import TradingMode
from infrastructure.events import Event, EventBus, EVENT_ORDER_FILLED
from infrastructure.exceptions import ExecutionError
from infrastructure.signals import TradingSignal
from infrastructure.types import ExecutionReport, StopLevels

from execution.exchange.client import BaseExchangeClient
from execution.interfaces import BaseExecutor

logger = structlog.get_logger(__name__)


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
        # TODO: Phase E — concurrent submit_order safety
        self._fill_event: asyncio.Event = asyncio.Event()
        self._pending_report: ExecutionReport | None = None

    async def submit_order(
        self,
        signal: TradingSignal,
        size: Decimal,
        stops: StopLevels,
    ) -> ExecutionReport:
        report = await self._client.submit_order(signal, size, stops)
        self._pending_report = report
        self._fill_event.clear()

        # Start polling for fill confirmation
        await self._client.subscribe_order_updates(self._on_fill)

        timeout = self._config.execution.fill_timeout_seconds
        start = time.monotonic()

        try:
            await asyncio.wait_for(self._fill_event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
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

    async def _on_fill(self, report: ExecutionReport) -> None:
        """Callback invoked by the client's poll loop when an order status
        changes."""
        if report.status == "FILLED":
            self._fill_event.set()

    @property
    def mode(self) -> TradingMode:
        return TradingMode.LIVE
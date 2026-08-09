from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from decimal import Decimal
from typing import cast
from unittest.mock import AsyncMock, patch

import pytest

from infrastructure.config.models import N1V2Config
from infrastructure.enums import TradingMode
from infrastructure.events import EVENT_ORDER_FILLED, Event, EventBus
from infrastructure.exceptions import ExecutionError
from infrastructure.signals import TradingSignal
from infrastructure.types import ExecutionReport, StopLevels
from execution.executors.live import LiveExecutor
from execution.exchange.client import BaseExchangeClient
from execution.order_manager import OrderManager
from tests.factories import TradingSignalFactory


_TS = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _make_report(
    signal: TradingSignal,
    *,
    status: str = "FILLED",
    filled_quantity: Decimal | None = None,
) -> ExecutionReport:
    return ExecutionReport(
        order_id="test-1",
        signal_idempotency_key=signal.idempotency_key,
        symbol=signal.symbol,
        side="BUY",
        filled_quantity=filled_quantity if filled_quantity is not None else Decimal("1.0"),
        filled_price=Decimal("50100"),
        fee=Decimal("10"),
        timestamp=_TS,
        mode=TradingMode.LIVE,
        status=status,
    )


class MockClient(BaseExchangeClient):
    def __init__(self) -> None:
        self._submit_order: AsyncMock = AsyncMock()
        self._subscribe_order_updates: AsyncMock = AsyncMock()
        self._cancel_order: AsyncMock = AsyncMock(return_value=True)
        self._fetch_order: AsyncMock = AsyncMock()
        self._fetch_ohlcv: AsyncMock = AsyncMock(return_value=[])
        self._fetch_positions: AsyncMock = AsyncMock(return_value=[])
        self._order_manager = OrderManager()

    async def submit_order(self, signal: TradingSignal, size: Decimal, stops: StopLevels) -> ExecutionReport:
        result = await self._submit_order(signal, size, stops)
        assert isinstance(result, ExecutionReport)
        return result

    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        result = await self._cancel_order(order_id, symbol)
        assert isinstance(result, bool)
        return result

    async def fetch_order(self, order_id: str, symbol: str) -> ExecutionReport:
        result = await self._fetch_order(order_id, symbol)
        assert isinstance(result, ExecutionReport)
        return result

    async def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int) -> list[dict[str, object]]:
        result = await self._fetch_ohlcv(symbol, timeframe, limit)
        return cast("list[dict[str, object]]", result)

    async def fetch_positions(self) -> list[dict[str, object]]:
        result = await self._fetch_positions()
        return cast("list[dict[str, object]]", result)

    async def subscribe_order_updates(self, callback: Callable[[ExecutionReport], Awaitable[None]]) -> None:
        await self._subscribe_order_updates(callback)


class RecordingBus(EventBus):
    def __init__(self) -> None:
        super().__init__()
        self.published: list[Event] = []

    async def publish(self, event: Event) -> None:
        self.published.append(event)
        await super().publish(event)


def _make_executor(fill_timeout: int = 0) -> tuple[LiveExecutor, RecordingBus]:
    cfg = N1V2Config()
    cfg.execution.fill_timeout_seconds = fill_timeout
    bus = RecordingBus()
    return LiveExecutor(MockClient(), cfg, bus), bus


def _make_cancelable() -> tuple[LiveExecutor, MockClient]:
    cfg = N1V2Config()
    client = MockClient()
    return LiveExecutor(client, cfg, RecordingBus()), client


class TestLiveExecutor:
    async def test_submit_order_confirmed_returns_filled_and_publishes(self) -> None:
        executor, bus = _make_executor(fill_timeout=5)
        signal = TradingSignalFactory.build()
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        report = _make_report(signal)

        async def _subscribe_that_fills(callback: Callable[[ExecutionReport], Awaitable[None]]) -> None:
            await callback(report)

        with patch.object(executor._client, "submit_order", new=AsyncMock(return_value=report)), \
                patch.object(executor._client, "subscribe_order_updates", new=_subscribe_that_fills):
            result = await executor.submit_order(signal, Decimal("1.0"), stops)

        assert result.status == "FILLED"
        assert len(bus.published) == 1
        assert bus.published[0].name == EVENT_ORDER_FILLED
        assert signal.idempotency_key not in executor._pending

    async def test_submit_order_calls_subscribe_order_updates_once(self) -> None:
        executor, _ = _make_executor()
        signal = TradingSignalFactory.build()
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        sub_mock = AsyncMock()
        with patch.object(executor._client, "submit_order", new=AsyncMock(return_value=_make_report(signal))), \
                patch.object(executor._client, "subscribe_order_updates", new=sub_mock):
            await executor.submit_order(signal, Decimal("1.0"), stops)
            await executor.submit_order(signal, Decimal("1.0"), stops)
        sub_mock.assert_awaited_once()

    async def test_submit_order_timeout_returns_pending_and_keeps_entry(self) -> None:
        executor, bus = _make_executor(fill_timeout=0)
        signal = TradingSignalFactory.build()
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        with patch.object(executor._client, "submit_order", new=AsyncMock(return_value=_make_report(signal))):
            report = await executor.submit_order(signal, Decimal("1.0"), stops)
        assert report.status == "PENDING"
        assert signal.idempotency_key in executor._pending
        assert bus.published == []

    async def test_slow_fill_publishes_event_and_process_pending_surfaces_it(self) -> None:
        executor, bus = _make_executor(fill_timeout=0)
        signal = TradingSignalFactory.build()
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        with patch.object(executor._client, "submit_order", new=AsyncMock(return_value=_make_report(signal))):
            pending_report = await executor.submit_order(signal, Decimal("1.0"), stops)
        assert pending_report.status == "PENDING"

        await executor._on_fill(_make_report(signal, filled_quantity=Decimal("1.0")))

        assert len(bus.published) == 1
        assert bus.published[0].name == EVENT_ORDER_FILLED

        drained = await executor.process_pending([], signal.symbol)
        assert len(drained) == 1
        drained_report, drained_signal, drained_stops = drained[0]
        assert drained_report.filled_quantity == Decimal("1.0")
        assert drained_signal is signal
        assert drained_stops is stops
        assert signal.idempotency_key not in executor._pending

    async def test_concurrent_submissions_tracked_independently(self) -> None:
        executor, bus = _make_executor(fill_timeout=0)
        sig_a = TradingSignalFactory.build(symbol="BTC/USDT")
        sig_b = TradingSignalFactory.build(symbol="ETH/USDT")
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))

        with patch.object(executor._client, "submit_order", new=AsyncMock(side_effect=lambda s, sz, st: _make_report(s))):
            r1 = await executor.submit_order(sig_a, Decimal("1.0"), stops)
            r2 = await executor.submit_order(sig_b, Decimal("2.0"), stops)

        assert r1.status == "PENDING"
        assert r2.status == "PENDING"
        assert set(executor._pending) == {sig_a.idempotency_key, sig_b.idempotency_key}

        await executor._on_fill(_make_report(sig_a))
        assert len(bus.published) == 1
        assert sig_a.idempotency_key in executor._pending
        assert sig_b.idempotency_key in executor._pending

        drained = await executor.process_pending([], "BTC/USDT")
        assert len(drained) == 1
        assert sig_a.idempotency_key not in executor._pending
        assert sig_b.idempotency_key in executor._pending

    async def test_on_fill_maps_raw_exchange_statuses(self) -> None:
        executor, bus = _make_executor(fill_timeout=0)
        signal = TradingSignalFactory.build()
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        with patch.object(executor._client, "submit_order", new=AsyncMock(return_value=_make_report(signal))):
            await executor.submit_order(signal, Decimal("1.0"), stops)

        await executor._on_fill(_make_report(signal, status="open"))
        assert bus.published == []

        await executor._on_fill(_make_report(signal, status="closed"))
        assert len(bus.published) == 1

    async def test_instant_fill_from_create_response_confirmed_and_cleaned(self) -> None:
        """A terminal create response (market orders) must be confirmed
        immediately with full fill data — never a synthetic PENDING — and
        must not leak a pending entry."""
        executor, bus = _make_executor(fill_timeout=5)
        signal = TradingSignalFactory.build()
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        create_report = _make_report(signal, status="")  # client leaves status unset on create
        om = executor._client.order_manager
        await om.create("test-1", signal.idempotency_key, signal.symbol, "BUY", Decimal("1.0"))
        await om.mark_submitted("test-1")
        await om.transition("test-1", "closed")  # terminal -> manager records FILLED

        with patch.object(executor._client, "submit_order", new=AsyncMock(return_value=create_report)), \
                patch.object(executor._client, "subscribe_order_updates", new=AsyncMock()):
            result = await executor.submit_order(signal, Decimal("1.0"), stops)

        assert result.status == "FILLED"
        assert result.filled_quantity == Decimal("1.0")
        assert len(bus.published) == 1
        assert bus.published[0].name == EVENT_ORDER_FILLED
        assert signal.idempotency_key not in executor._pending

    async def test_poll_discovered_fill_returns_real_fill_data(self) -> None:
        """A fill discovered by the poll loop must return the poll's fill data,
        not the create-response stub (filled_quantity=0) — regression for the
        slow-fill data-corruption defect."""
        executor, bus = _make_executor(fill_timeout=5)
        signal = TradingSignalFactory.build()
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        create_report = _make_report(signal, filled_quantity=Decimal("0"))
        fill_report = _make_report(signal, status="closed", filled_quantity=Decimal("1.0"))

        async def _subscribe_that_fills(callback: Callable[[ExecutionReport], Awaitable[None]]) -> None:
            await callback(fill_report)

        with patch.object(executor._client, "submit_order", new=AsyncMock(return_value=create_report)), \
                patch.object(executor._client, "subscribe_order_updates", new=_subscribe_that_fills):
            result = await executor.submit_order(signal, Decimal("1.0"), stops)

        assert result.status == "FILLED"
        assert result.filled_quantity == Decimal("1.0"), (
            "submit_order must surface the polled fill data, got "
            f"filled_quantity={result.filled_quantity}"
        )
        assert result.filled_price == Decimal("50100")
        assert len(bus.published) == 1
        assert signal.idempotency_key not in executor._pending

    async def test_instant_fill_concurrent_on_fill_cannot_double_publish(self) -> None:
        """After an instant fill is consumed, a stray poll callback for the
        same terminal order must not re-publish or double-process."""
        executor, bus = _make_executor(fill_timeout=5)
        signal = TradingSignalFactory.build()
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        om = executor._client.order_manager
        await om.create("test-1", signal.idempotency_key, signal.symbol, "BUY", Decimal("1.0"))
        await om.mark_submitted("test-1")
        await om.transition("test-1", "closed")

        with patch.object(executor._client, "submit_order", new=AsyncMock(return_value=_make_report(signal, status=""))), \
                patch.object(executor._client, "subscribe_order_updates", new=AsyncMock()):
            result = await executor.submit_order(signal, Decimal("1.0"), stops)

        assert result.status == "FILLED"
        assert len(bus.published) == 1

        await executor._on_fill(_make_report(signal, status="closed", filled_quantity=Decimal("1.0")))
        assert len(bus.published) == 1, "consumed entry must suppress a duplicate fill callback"
        assert signal.idempotency_key not in executor._pending

    async def test_cancel_order_delegates_to_client(self) -> None:
        executor, _ = _make_executor()
        with patch.object(executor._client, "cancel_order", new=AsyncMock(return_value=True)):
            result = await executor.cancel_order("test-1", "BTC/USDT")
            assert result is True

    async def test_cancel_order_raises_on_failure(self) -> None:
        executor, _ = _make_executor()
        with patch.object(executor._client, "cancel_order", new=AsyncMock(side_effect=ExecutionError("fail", retryable=True))):
            with pytest.raises(ExecutionError) as excinfo:
                await executor.cancel_order("test-1", "BTC/USDT")
            assert excinfo.value.retryable is True

    async def test_cancel_open_orders_with_none(self) -> None:
        executor, _ = _make_cancelable()
        cancelled = await executor.cancel_open_orders()
        assert cancelled == 0

    async def test_cancel_open_orders_with_multiple(self) -> None:
        executor, client = _make_cancelable()
        await client.order_manager.create("o1", "k1", "BTC/USDT", "BUY", Decimal("1.0"))
        await client.order_manager.create("o2", "k2", "ETH/USDT", "SELL", Decimal("2.0"))
        await client.order_manager.mark_submitted("o1")
        await client.order_manager.mark_submitted("o2")

        with patch.object(client, "cancel_order", new=AsyncMock(return_value=True)) as mock_cancel:
            cancelled = await executor.cancel_open_orders()

        assert cancelled == 2
        assert mock_cancel.await_count == 2
        assert {call.args[0] for call in mock_cancel.await_args_list} == {"o1", "o2"}
        assert await client.order_manager.open_orders() == []

    async def test_cancel_open_orders_tolerates_failures(self) -> None:
        executor, client = _make_cancelable()
        await client.order_manager.create("o1", "k1", "BTC/USDT", "BUY", Decimal("1.0"))
        await client.order_manager.create("o2", "k2", "ETH/USDT", "SELL", Decimal("2.0"))
        await client.order_manager.mark_submitted("o1")
        await client.order_manager.mark_submitted("o2")

        async def _flaky(order_id: str, symbol: str) -> bool:
            if order_id == "o1":
                raise ExecutionError("network", retryable=True)
            return True

        with patch.object(client, "cancel_order", new=AsyncMock(side_effect=_flaky)):
            cancelled = await executor.cancel_open_orders()

        assert cancelled == 1
        assert {record.order_id for record in await client.order_manager.open_orders()} == {"o1"}

    async def test_mode_returns_live(self) -> None:
        assert _make_executor()[0].mode == TradingMode.LIVE

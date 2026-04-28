from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from infrastructure.config.models import N1V2Config
from infrastructure.enums import TradingMode
from infrastructure.exceptions import ExecutionError
from infrastructure.signals import TradingSignal
from infrastructure.types import ExecutionReport, StopLevels
from execution.executors.live import LiveExecutor
from execution.exchange.client import BaseExchangeClient
from tests.factories import TradingSignalFactory


_TS = datetime(2024, 1, 1, tzinfo=timezone.utc)


class MockClient(BaseExchangeClient):
    def __init__(self) -> None:
        self._submit_order = AsyncMock(return_value=ExecutionReport(
            order_id="test-1",
            signal_idempotency_key="key-1",
            symbol="BTC/USDT",
            side="BUY",
            filled_quantity=Decimal("1.0"),
            filled_price=Decimal("50100"),
            fee=Decimal("10"),
            timestamp=_TS,
            mode=TradingMode.LIVE,
        ))
        self._subscribe_order_updates = AsyncMock()
        self._cancel_order = AsyncMock(return_value=True)
        self._fetch_order = AsyncMock()
        self._fetch_ohlcv = AsyncMock(return_value=[])

    async def submit_order(self, signal: TradingSignal, size: Decimal, stops: StopLevels) -> ExecutionReport:
        return await self._submit_order(signal, size, stops)

    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        return await self._cancel_order(order_id, symbol)

    async def fetch_order(self, order_id: str, symbol: str) -> ExecutionReport:
        return await self._fetch_order(order_id, symbol)

    async def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int) -> list[dict]:
        return await self._fetch_ohlcv(symbol, timeframe, limit)

    async def subscribe_order_updates(self, callback: object) -> None:
        await self._subscribe_order_updates(callback)


class MockEventBus:
    def __init__(self) -> None:
        self.published: list = []

    async def publish(self, event: object) -> None:
        self.published.append(event)

    def subscribe(self, name: str, handler: object) -> None:
        pass

    def clear(self) -> None:
        self.published.clear()


class TestLiveExecutor:
    @pytest.fixture
    def executor(self) -> LiveExecutor:
        client = MockClient()
        event_bus = MockEventBus()
        return LiveExecutor(client, N1V2Config(), event_bus)  # type: ignore[arg-type]

    async def test_submit_order_calls_client(self, executor: LiveExecutor) -> None:
        signal = TradingSignalFactory.build()
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        with patch.object(executor._client, "submit_order", new=AsyncMock(return_value=ExecutionReport(
            order_id="test-1", signal_idempotency_key="key-1", symbol="BTC/USDT",
            side="BUY", filled_quantity=Decimal("1.0"), filled_price=Decimal("50100"),
            fee=Decimal("10"), timestamp=_TS, mode=TradingMode.LIVE,
        ))) as mock_submit:
            await executor.submit_order(signal, Decimal("1.0"), stops)
            mock_submit.assert_awaited_once()

    async def test_submit_order_calls_subscribe_order_updates(self, executor: LiveExecutor) -> None:
        signal = TradingSignalFactory.build()
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        with patch.object(executor._client, "subscribe_order_updates", new=AsyncMock()) as mock_sub:
            executor._fill_event.set()  # prevent timeout
            await executor.submit_order(signal, Decimal("1.0"), stops)
            mock_sub.assert_awaited_once()

    async def test_submit_order_timeout_returns_pending(self, executor: LiveExecutor) -> None:
        signal = TradingSignalFactory.build()
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        report = await executor.submit_order(signal, Decimal("1.0"), stops)
        assert report.status == "PENDING"

    async def test_cancel_order_delegates_to_client(self, executor: LiveExecutor) -> None:
        with patch.object(executor._client, "cancel_order", new=AsyncMock(return_value=True)):
            result = await executor.cancel_order("test-1", "BTC/USDT")
            assert result is True

    async def test_cancel_order_raises_on_failure(self, executor: LiveExecutor) -> None:
        with patch.object(executor._client, "cancel_order", new=AsyncMock(side_effect=ExecutionError("fail", retryable=True))):
            with pytest.raises(ExecutionError) as excinfo:
                await executor.cancel_order("test-1", "BTC/USDT")
            assert excinfo.value.retryable is True

    async def test_mode_returns_live(self, executor: LiveExecutor) -> None:
        assert executor.mode == TradingMode.LIVE
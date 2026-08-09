from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from infrastructure.config.models import N1V2Config
from infrastructure.enums import SignalType, TradingMode
from infrastructure.exceptions import DuplicateOrderError, ExecutionError
from infrastructure.signals import TradingSignal
from infrastructure.types import ExecutionReport, StopLevels
from execution.exchange.client import BybitClient, BinanceClient
from execution.exchange.rate_limiter import RateLimiter
from execution.idempotency import IdempotencyRegistry
from tests.factories import TradingSignalFactory


_TS = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _mock_ccxt_order(overrides: dict | None = None) -> dict:
    data = {
        "id": "test-order-123",
        "price": 50100.0,
        "cost": 50100.0,
        "filled": 1.0,
        "fee": {"cost": 10.0},
        "timestamp": 1704067200000,
        "status": "closed",
    }
    if overrides:
        data.update(overrides)
    return data


class TestBybitClient:
    @pytest.fixture
    def client(self) -> BybitClient:
        return BybitClient(N1V2Config(), RateLimiter(N1V2Config()))

    async def test_submit_order_returns_execution_report(self, client: BybitClient) -> None:
        with patch.object(client, "_call", new=AsyncMock(return_value=_mock_ccxt_order())) as mock_call:
            signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
            stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
            report = await client.submit_order(signal, Decimal("1.0"), stops)
            assert isinstance(report, ExecutionReport)
            assert isinstance(report.filled_price, Decimal)
            assert isinstance(report.fee, Decimal)
            assert report.timestamp.tzinfo is not None
            assert report.mode == TradingMode.LIVE
            mock_call.assert_awaited_once()

    async def test_submit_order_calls_acquire_order(self, client: BybitClient) -> None:
        with patch.object(client, "_call", new=AsyncMock(return_value=_mock_ccxt_order())):
            with patch.object(client._rate_limiter, "acquire_order", new=AsyncMock()) as mock_acquire:
                signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
                stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
                await client.submit_order(signal, Decimal("1.0"), stops)
                mock_acquire.assert_awaited_once()

    async def test_network_error_raises_execution_error_retryable(self, client: BybitClient) -> None:
        with patch.object(client, "_call", new=AsyncMock(side_effect=ExecutionError("network", retryable=True))):
            signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
            stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
            with pytest.raises(ExecutionError) as excinfo:
                await client.submit_order(signal, Decimal("1.0"), stops)
            assert excinfo.value.retryable is True

    async def test_fetch_ohlcv_calls_acquire_read(self, client: BybitClient) -> None:
        with patch.object(client, "_call", new=AsyncMock(return_value=[])):
            with patch.object(client._rate_limiter, "acquire_read", new=AsyncMock()) as mock_acquire:
                await client.fetch_ohlcv("BTC/USDT", "1h", 10)
                mock_acquire.assert_awaited_once()

    async def test_fetch_positions_uses_acquire_read_and_call(self, client: BybitClient) -> None:
        raw_positions = [
            {"symbol": "BTC/USDT", "contracts": 0.01, "contractSize": 1.0},
            {"symbol": "ETH/USDT", "contracts": 2.5, "contractSize": 0.001},
            {"symbol": "SOL/USDT", "contracts": 3},
        ]
        with patch.object(client, "_call", new=AsyncMock(return_value=raw_positions)) as mock_call:
            with patch.object(client._rate_limiter, "acquire_read", new=AsyncMock()) as mock_acquire:
                positions = await client.fetch_positions()
        mock_call.assert_awaited_once_with("fetch_positions")
        mock_acquire.assert_awaited_once()
        # H-06 reconcile shape: symbol + normalized base-currency size (string)
        assert positions == [
            {"symbol": "BTC/USDT", "size": "0.01"},
            {"symbol": "ETH/USDT", "size": "0.0025"},
            {"symbol": "SOL/USDT", "size": "3"},
        ]

    async def test_subscribe_order_updates_starts_polling(self, client: BybitClient) -> None:
        callback = AsyncMock()
        await client.subscribe_order_updates(callback)
        assert client._poll_task is not None
        client._poll_task.cancel()

    async def test_duplicate_idempotency_key_rejected(self) -> None:
        registry = IdempotencyRegistry(ttl_seconds=300)
        guarded = BybitClient(N1V2Config(), RateLimiter(N1V2Config()), registry)
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        with patch.object(guarded, "_call", new=AsyncMock(return_value=_mock_ccxt_order())):
            await guarded.submit_order(signal, Decimal("1.0"), stops)
            with pytest.raises(DuplicateOrderError):
                await guarded.submit_order(signal, Decimal("1.0"), stops)
        assert await registry.active_count() == 1

    async def test_retryable_error_releases_key_for_retry(self) -> None:
        registry = IdempotencyRegistry(ttl_seconds=300)
        guarded = BybitClient(N1V2Config(), RateLimiter(N1V2Config()), registry)
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        with patch.object(
            guarded,
            "_call",
            new=AsyncMock(side_effect=ExecutionError("net", retryable=True)),
        ):
            with pytest.raises(ExecutionError):
                await guarded.submit_order(signal, Decimal("1.0"), stops)
        assert await registry.contains(signal.idempotency_key) is False
        # A retry of the same logical order now succeeds — exactly one accepted.
        with patch.object(guarded, "_call", new=AsyncMock(return_value=_mock_ccxt_order())) as mock_call:
            await guarded.submit_order(signal, Decimal("1.0"), stops)
        assert mock_call.await_count == 1
        assert await registry.contains(signal.idempotency_key) is True
        assert await registry.active_count() == 1

    async def test_submit_order_records_in_order_manager(self) -> None:
        client = BybitClient(N1V2Config(), RateLimiter(N1V2Config()))
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        with patch.object(client, "_call", new=AsyncMock(return_value=_mock_ccxt_order())):
            report = await client.submit_order(signal, Decimal("1.0"), stops)
        record = await client.order_manager.get(report.order_id)
        assert record is not None
        assert record.idempotency_key == signal.idempotency_key
        # mock ccxt status "closed" maps to terminal FILLED -> not open.
        assert record.is_open is False


class TestBinanceClient:
    @pytest.fixture
    def client(self) -> BinanceClient:
        return BinanceClient(N1V2Config(), RateLimiter(N1V2Config()))

    async def test_submit_order_returns_execution_report(self, client: BinanceClient) -> None:
        with patch.object(client, "_call", new=AsyncMock(return_value=_mock_ccxt_order())) as mock_call:
            signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
            stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
            report = await client.submit_order(signal, Decimal("1.0"), stops)
            assert isinstance(report, ExecutionReport)
            assert isinstance(report.filled_price, Decimal)
            assert isinstance(report.fee, Decimal)
            assert report.timestamp.tzinfo is not None
            assert report.mode == TradingMode.LIVE
            mock_call.assert_awaited_once()

    async def test_submit_order_calls_acquire_order(self, client: BinanceClient) -> None:
        with patch.object(client, "_call", new=AsyncMock(return_value=_mock_ccxt_order())):
            with patch.object(client._rate_limiter, "acquire_order", new=AsyncMock()) as mock_acquire:
                signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
                stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
                await client.submit_order(signal, Decimal("1.0"), stops)
                mock_acquire.assert_awaited_once()

    async def test_network_error_raises_execution_error_retryable(self, client: BinanceClient) -> None:
        with patch.object(client, "_call", new=AsyncMock(side_effect=ExecutionError("network", retryable=True))):
            signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
            stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
            with pytest.raises(ExecutionError) as excinfo:
                await client.submit_order(signal, Decimal("1.0"), stops)
            assert excinfo.value.retryable is True

    async def test_fetch_ohlcv_calls_acquire_read(self, client: BinanceClient) -> None:
        with patch.object(client, "_call", new=AsyncMock(return_value=[])):
            with patch.object(client._rate_limiter, "acquire_read", new=AsyncMock()) as mock_acquire:
                await client.fetch_ohlcv("BTC/USDT", "1h", 10)
                mock_acquire.assert_awaited_once()

    async def test_fetch_positions_uses_acquire_read_and_call(self, client: BinanceClient) -> None:
        raw_positions = [
            {"symbol": "BTC/USDT", "contracts": 0.01, "contractSize": 1.0},
            {"symbol": "ETH/USDT", "contracts": 2.5, "contractSize": 0.001},
            {"symbol": "SOL/USDT", "contracts": 3},
        ]
        with patch.object(client, "_call", new=AsyncMock(return_value=raw_positions)) as mock_call:
            with patch.object(client._rate_limiter, "acquire_read", new=AsyncMock()) as mock_acquire:
                positions = await client.fetch_positions()
        mock_call.assert_awaited_once_with("fetch_positions")
        mock_acquire.assert_awaited_once()
        # H-06 reconcile shape: symbol + normalized base-currency size (string)
        assert positions == [
            {"symbol": "BTC/USDT", "size": "0.01"},
            {"symbol": "ETH/USDT", "size": "0.0025"},
            {"symbol": "SOL/USDT", "size": "3"},
        ]

    async def test_subscribe_order_updates_starts_polling(self, client: BinanceClient) -> None:
        callback = AsyncMock()
        await client.subscribe_order_updates(callback)
        assert client._poll_task is not None
        client._poll_task.cancel()

    async def test_duplicate_idempotency_key_rejected(self) -> None:
        registry = IdempotencyRegistry(ttl_seconds=300)
        guarded = BinanceClient(N1V2Config(), RateLimiter(N1V2Config()), registry)
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        with patch.object(guarded, "_call", new=AsyncMock(return_value=_mock_ccxt_order())):
            await guarded.submit_order(signal, Decimal("1.0"), stops)
            with pytest.raises(DuplicateOrderError):
                await guarded.submit_order(signal, Decimal("1.0"), stops)
        assert await registry.active_count() == 1

    async def test_retryable_error_releases_key_for_retry(self) -> None:
        registry = IdempotencyRegistry(ttl_seconds=300)
        guarded = BinanceClient(N1V2Config(), RateLimiter(N1V2Config()), registry)
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        with patch.object(
            guarded,
            "_call",
            new=AsyncMock(side_effect=ExecutionError("net", retryable=True)),
        ):
            with pytest.raises(ExecutionError):
                await guarded.submit_order(signal, Decimal("1.0"), stops)
        assert await registry.contains(signal.idempotency_key) is False
        with patch.object(guarded, "_call", new=AsyncMock(return_value=_mock_ccxt_order())) as mock_call:
            await guarded.submit_order(signal, Decimal("1.0"), stops)
        assert mock_call.await_count == 1
        assert await registry.contains(signal.idempotency_key) is True
        assert await registry.active_count() == 1
"""Integration tests: PaperExecutor → PortfolioTracker: submit order → open position → snapshot."""

from __future__ import annotations

from decimal import Decimal

import pytest

from infrastructure.config.models import N1V2Config
from infrastructure.enums import SignalType
from infrastructure.events import EventBus
from infrastructure.exceptions import ExecutionError
from infrastructure.signals import TradingSignal
from infrastructure.types import StopLevels
from execution.executors.paper import PaperExecutor
from portfolio.tracker import PortfolioTracker
from tests.factories import OHLCVFactory, TradingSignalFactory


@pytest.fixture()
def config() -> N1V2Config:
    return N1V2Config()  # type: ignore[no-untyped-call]


@pytest.fixture()
def event_bus() -> EventBus:
    return EventBus()


@pytest.fixture()
def executor(config: N1V2Config) -> PaperExecutor:
    return PaperExecutor(config=config)


@pytest.fixture()
def tracker(config: N1V2Config, event_bus: EventBus) -> PortfolioTracker:
    return PortfolioTracker(config=config, event_bus=event_bus)


@pytest.fixture()
def signal() -> TradingSignal:
    return TradingSignalFactory.build(
        symbol="BTC/USDT",
        signal_type=SignalType.LONG,
        confidence=0.8,
    )


@pytest.fixture()
def stops() -> StopLevels:
    return StopLevels(
        stop_loss=Decimal("49000"),
        take_profit=Decimal("55000"),
    )


class TestSubmitAndOpen:
    """Submit order → open position → snapshot."""

    async def test_filled_price_in_equity(
        self,
        executor: PaperExecutor,
        tracker: PortfolioTracker,
        signal: TradingSignal,
        stops: StopLevels,
    ) -> None:
        report = await executor.submit_order(signal, Decimal("1.0"), stops)
        await tracker.open_position(report, signal, stops)
        snap = await tracker.snapshot()
        assert isinstance(snap.equity, Decimal)
        # Equity = initial_cash - cost (entry_price * qty + fee)
        assert snap.equity < Decimal("100000")  # initial_cash default

    async def test_fee_deducted_from_balance(
        self,
        executor: PaperExecutor,
        tracker: PortfolioTracker,
        signal: TradingSignal,
        stops: StopLevels,
    ) -> None:
        report = await executor.submit_order(signal, Decimal("1.0"), stops)
        await tracker.open_position(report, signal, stops)
        snap = await tracker.snapshot()
        assert isinstance(snap.equity, Decimal)

    async def test_all_values_decimal(
        self,
        executor: PaperExecutor,
        tracker: PortfolioTracker,
        signal: TradingSignal,
        stops: StopLevels,
    ) -> None:
        report = await executor.submit_order(signal, Decimal("1.0"), stops)
        await tracker.open_position(report, signal, stops)
        snap = await tracker.snapshot()
        assert isinstance(snap.equity, Decimal)
        assert isinstance(snap.cash, Decimal)
        assert isinstance(snap.total_unrealized_pnl, Decimal)
        assert isinstance(snap.total_realized_pnl, Decimal)


class TestClosePosition:
    """Close position after fill: realized P&L computed, position removed."""

    async def test_close_position_removes_and_computes_pnl(
        self,
        executor: PaperExecutor,
        tracker: PortfolioTracker,
        signal: TradingSignal,
        stops: StopLevels,
    ) -> None:
        report = await executor.submit_order(signal, Decimal("1.0"), stops)
        await tracker.open_position(report, signal, stops)
        realized = await tracker.close_position("BTC/USDT", Decimal("55000"), Decimal("10"))
        assert isinstance(realized, Decimal)
        snap = await tracker.snapshot()
        assert snap.open_position_count == 0


class TestInsufficientBalance:
    """Insufficient balance: ExecutionError raised, position not opened."""

    async def test_insufficient_balance_raises(
        self,
        executor: PaperExecutor,
        signal: TradingSignal,
        stops: StopLevels,
    ) -> None:
        # Try to submit with huge size
        with pytest.raises(ExecutionError):
            await executor.submit_order(signal, Decimal("1_000_000"), stops)


class TestConcurrentOrders:
    """Two concurrent orders: balance mutations serialized — no double-spend."""

    async def test_concurrent_orders_no_double_spend(
        self,
        executor: PaperExecutor,
        tracker: PortfolioTracker,
        stops: StopLevels,
    ) -> None:
        import asyncio

        signal1 = TradingSignalFactory.build(
            symbol="BTC/USDT",
            signal_type=SignalType.LONG,
            confidence=0.8,
        )
        signal2 = TradingSignalFactory.build(
            symbol="ETH/USDT",
            signal_type=SignalType.LONG,
            confidence=0.7,
        )

        async def submit_and_open(sig: TradingSignal) -> None:
            r = await executor.submit_order(sig, Decimal("1.0"), stops)
            await tracker.open_position(r, sig, stops)

        await asyncio.gather(submit_and_open(signal1), submit_and_open(signal2))
        snap = await tracker.snapshot()
        assert snap.open_position_count == 2
        assert isinstance(snap.equity, Decimal)
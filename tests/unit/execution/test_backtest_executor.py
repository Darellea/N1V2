from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import pytest

from infrastructure.config.models import N1V2Config
from infrastructure.enums import SignalType, TradingMode
from execution.executors.backtest import OrderType
from infrastructure.exceptions import ExecutionError
from infrastructure.signals import TradingSignal
from infrastructure.types import StopLevels
from execution.executors.backtest import DefaultFillSimulator, BacktestExecutor
from tests.factories import OHLCVFactory, TradingSignalFactory


_TS = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _bars(n: int = 20) -> list:
    return [OHLCVFactory.build(offset_hours=i) for i in range(n)]


class TestDefaultFillSimulator:
    @pytest.fixture
    def sim(self) -> DefaultFillSimulator:
        return DefaultFillSimulator(N1V2Config())

    def test_simulate_returns_decimal_tuple(self, sim: DefaultFillSimulator) -> None:
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        fill_price, fee = sim.simulate(signal, Decimal("1.0"), _bars(), OrderType.MARKET)
        assert isinstance(fill_price, Decimal)
        assert isinstance(fee, Decimal)

    def test_long_fill_close_plus_slippage(self, sim: DefaultFillSimulator) -> None:
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        bars = _bars()
        fill_price, _ = sim.simulate(signal, Decimal("1.0"), bars, OrderType.MARKET)
        assert fill_price > bars[-1].close

    def test_short_fill_close_minus_slippage(self, sim: DefaultFillSimulator) -> None:
        signal = TradingSignalFactory.build(signal_type=SignalType.SHORT)
        bars = _bars()
        fill_price, _ = sim.simulate(signal, Decimal("1.0"), bars, OrderType.MARKET)
        assert fill_price < bars[-1].close

    def test_taker_fee_for_market(self, sim: DefaultFillSimulator) -> None:
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        fill_price, fee = sim.simulate(signal, Decimal("1.0"), _bars(), OrderType.MARKET)
        expected_fee = fill_price * Decimal("1.0") * N1V2Config().execution.taker_fee_pct
        assert fee == expected_fee

    def test_maker_fee_for_limit(self, sim: DefaultFillSimulator) -> None:
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        fill_price, fee = sim.simulate(signal, Decimal("1.0"), _bars(), OrderType.LIMIT)
        expected_fee = fill_price * Decimal("1.0") * N1V2Config().execution.maker_fee_pct
        assert fee == expected_fee

    def test_less_than_15_bars_raises(self, sim: DefaultFillSimulator) -> None:
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        with pytest.raises(ExecutionError, match="at least 15"):
            sim.simulate(signal, Decimal("1.0"), _bars(10), OrderType.MARKET)


# BacktestExecutor is missing `cancel_order` abstract method implementation in production.
# Tests skip instantiation and just verify submit_order/mode through direct construction.
class TestBacktestExecutor:
    async def test_submit_order_never_calls_real_exchange(self) -> None:
        executor = BacktestExecutor(DefaultFillSimulator(N1V2Config()), N1V2Config())
        executor.set_bars(_bars())
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        report = await executor.submit_order(signal, Decimal("1.0"), stops)
        assert report.mode == TradingMode.BACKTEST
        assert report.order_id.startswith("backtest-")

    async def test_mode_returns_backtest(self) -> None:
        executor = BacktestExecutor(DefaultFillSimulator(N1V2Config()), N1V2Config())
        assert executor.mode == TradingMode.BACKTEST

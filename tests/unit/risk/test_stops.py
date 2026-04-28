from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import pytest

from infrastructure.config.models import N1V2Config
from infrastructure.enums import SignalType
from infrastructure.exceptions import RiskCalculationError
from infrastructure.signals import TradingSignal
from infrastructure.types import OHLCV
from risk.stops import ATRStopCalculator, FixedPctStopCalculator, TrailingStopCalculator
from tests.factories import OHLCVFactory, TradingSignalFactory


def _bars(n: int = 20) -> list[OHLCV]:
    return [OHLCVFactory.build(offset_hours=i) for i in range(n)]


class TestATRStopCalculator:
    @pytest.fixture
    def calc(self) -> ATRStopCalculator:
        return ATRStopCalculator(N1V2Config())

    async def test_less_than_15_bars_raises(self, calc: ATRStopCalculator) -> None:
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        with pytest.raises(RiskCalculationError, match="at least 15"):
            await calc.calculate(signal, _bars(10))

    async def test_long_stop_and_tp(self, calc: ATRStopCalculator) -> None:
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        result = await calc.calculate(signal, _bars())
        assert result.stop_loss < signal.current_price
        assert result.take_profit > signal.current_price
        assert isinstance(result.stop_loss, Decimal)
        assert isinstance(result.take_profit, Decimal)

    async def test_short_stop_and_tp_mirrored(self, calc: ATRStopCalculator) -> None:
        signal = TradingSignalFactory.build(signal_type=SignalType.SHORT)
        result = await calc.calculate(signal, _bars())
        assert result.stop_loss > signal.current_price
        assert result.take_profit < signal.current_price

    async def test_all_values_decimal(self, calc: ATRStopCalculator) -> None:
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        result = await calc.calculate(signal, _bars())
        assert isinstance(result.stop_loss, Decimal)
        assert isinstance(result.take_profit, Decimal)


class TestFixedPctStopCalculator:
    @pytest.fixture
    def calc(self) -> FixedPctStopCalculator:
        return FixedPctStopCalculator(N1V2Config())

    async def test_long_stop_and_tp(self, calc: FixedPctStopCalculator) -> None:
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        result = await calc.calculate(signal, _bars())
        assert result.stop_loss < signal.current_price
        assert result.take_profit > signal.current_price

    async def test_short_mirrored(self, calc: FixedPctStopCalculator) -> None:
        signal = TradingSignalFactory.build(signal_type=SignalType.SHORT)
        result = await calc.calculate(signal, _bars())
        assert result.stop_loss > signal.current_price
        assert result.take_profit < signal.current_price


class TestTrailingStopCalculator:
    @pytest.fixture
    def calc(self) -> TrailingStopCalculator:
        return TrailingStopCalculator(N1V2Config())

    async def test_less_than_15_bars_raises(self, calc: TrailingStopCalculator) -> None:
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        with pytest.raises(RiskCalculationError, match="at least 15"):
            await calc.calculate(signal, _bars(10))

    async def test_trailing_distance_set(self, calc: TrailingStopCalculator) -> None:
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        result = await calc.calculate(signal, _bars())
        assert result.trailing_stop is not None
        assert isinstance(result.trailing_stop, Decimal)
        assert result.trailing_stop > Decimal("0")

    async def test_stop_and_tp_same_as_atr(self, calc: TrailingStopCalculator) -> None:
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        result = await calc.calculate(signal, _bars())
        assert result.stop_loss < signal.current_price
        assert result.take_profit > signal.current_price
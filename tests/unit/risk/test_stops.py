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


# ------------------------------------------------------------------
# Phase D — partial take-profit tests
# ------------------------------------------------------------------

class TestPartialTakeProfit:
    """Verify partial_take_profit computation across all stop calculators."""

    @pytest.fixture
    def atr_calc(self) -> ATRStopCalculator:
        return ATRStopCalculator(N1V2Config())

    @pytest.fixture
    def fixed_calc(self) -> FixedPctStopCalculator:
        return FixedPctStopCalculator(N1V2Config())

    @pytest.fixture
    def trail_calc(self) -> TrailingStopCalculator:
        return TrailingStopCalculator(N1V2Config())

    async def test_atr_stop_includes_partial_take_profit(self, atr_calc: ATRStopCalculator) -> None:
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        result = await atr_calc.calculate(signal, _bars())
        assert result.partial_take_profit is not None
        assert isinstance(result.partial_take_profit, Decimal)

    async def test_fixed_pct_stop_includes_partial_take_profit(self, fixed_calc: FixedPctStopCalculator) -> None:
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        result = await fixed_calc.calculate(signal, _bars())
        assert result.partial_take_profit is not None
        assert isinstance(result.partial_take_profit, Decimal)

    async def test_trailing_stop_includes_partial_take_profit(self, trail_calc: TrailingStopCalculator) -> None:
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        result = await trail_calc.calculate(signal, _bars())
        assert result.partial_take_profit is not None
        assert isinstance(result.partial_take_profit, Decimal)

    async def test_partial_tp_is_midpoint_between_entry_and_full_tp_long(self, atr_calc: ATRStopCalculator) -> None:
        """Partial TP = (entry + full_tp) / 2 for long signals."""
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        result = await atr_calc.calculate(signal, _bars())
        expected = (signal.current_price + result.take_profit) / Decimal("2")
        assert result.partial_take_profit == expected

    async def test_partial_tp_is_midpoint_between_entry_and_full_tp_short(self, atr_calc: ATRStopCalculator) -> None:
        """Partial TP = (entry + full_tp) / 2 for short signals."""
        signal = TradingSignalFactory.build(signal_type=SignalType.SHORT)
        result = await atr_calc.calculate(signal, _bars())
        expected = (signal.current_price + result.take_profit) / Decimal("2")
        assert result.partial_take_profit == expected

    async def test_partial_tp_is_midpoint_between_entry_and_full_tp_fixed_pct(self, fixed_calc: FixedPctStopCalculator) -> None:
        """Partial TP = (entry + full_tp) / 2 for fixed pct long."""
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        result = await fixed_calc.calculate(signal, _bars())
        expected = (signal.current_price + result.take_profit) / Decimal("2")
        assert result.partial_take_profit == expected

    async def test_partial_tp_is_midpoint_between_entry_and_full_tp_trailing(self, trail_calc: TrailingStopCalculator) -> None:
        """Partial TP = (entry + full_tp) / 2 for trailing long."""
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        result = await trail_calc.calculate(signal, _bars())
        expected = (signal.current_price + result.take_profit) / Decimal("2")
        assert result.partial_take_profit == expected

    async def test_partial_tp_none_for_hold_signal_atr(self, atr_calc: ATRStopCalculator) -> None:
        """HOLD/NEUTRAL signal must have partial_take_profit = None."""
        signal = TradingSignalFactory.build(signal_type=SignalType.NEUTRAL)
        result = await atr_calc.calculate(signal, _bars())
        assert result.partial_take_profit is None

    async def test_partial_tp_none_for_hold_signal_fixed(self, fixed_calc: FixedPctStopCalculator) -> None:
        """HOLD/NEUTRAL signal must have partial_take_profit = None for fixed pct."""
        signal = TradingSignalFactory.build(signal_type=SignalType.NEUTRAL)
        result = await fixed_calc.calculate(signal, _bars())
        assert result.partial_take_profit is None

    async def test_partial_tp_none_for_hold_signal_trailing(self, trail_calc: TrailingStopCalculator) -> None:
        """HOLD/NEUTRAL signal must have partial_take_profit = None for trailing."""
        signal = TradingSignalFactory.build(signal_type=SignalType.NEUTRAL)
        result = await trail_calc.calculate(signal, _bars())
        assert result.partial_take_profit is None

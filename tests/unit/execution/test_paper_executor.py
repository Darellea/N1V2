from __future__ import annotations

from decimal import Decimal

import pytest

from infrastructure.config.models import N1V2Config
from infrastructure.enums import SignalType, TradingMode
from infrastructure.exceptions import ExecutionError
from infrastructure.signals import TradingSignal
from infrastructure.types import OHLCV, StopLevels
from execution.executors.paper import PaperExecutor
from strategy.indicators import atr as canonical_atr
from tests.factories import OHLCVFactory, TradingSignalFactory


class TestPaperExecutor:
    @pytest.fixture
    def executor(self) -> PaperExecutor:
        return PaperExecutor(N1V2Config())

    async def test_long_fill_price_with_atr_slippage(self, executor: PaperExecutor) -> None:
        bars = OHLCVFactory.build_sequence(n=20)
        executor.set_bars(bars)
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        report = await executor.submit_order(signal, Decimal("1.0"), stops)
        close = bars[-1].close
        high = [b.high for b in bars]
        low = [b.low for b in bars]
        close_ = [b.close for b in bars]
        atr_values = canonical_atr(high, low, close_, 14)
        atr = atr_values[-1]
        multiplier = N1V2Config().execution.backtest_slippage_atr_multiplier
        expected = close + atr * multiplier
        assert report.filled_price == expected

    async def test_short_fill_price_with_atr_slippage(self, executor: PaperExecutor) -> None:
        bars = OHLCVFactory.build_sequence(n=20)
        executor.set_bars(bars)
        signal = TradingSignalFactory.build(signal_type=SignalType.SHORT)
        stops = StopLevels(stop_loss=Decimal("51000"), take_profit=Decimal("49000"))
        report = await executor.submit_order(signal, Decimal("1.0"), stops)
        close = bars[-1].close
        high = [b.high for b in bars]
        low = [b.low for b in bars]
        close_ = [b.close for b in bars]
        atr_values = canonical_atr(high, low, close_, 14)
        atr = atr_values[-1]
        multiplier = N1V2Config().execution.backtest_slippage_atr_multiplier
        expected = close - atr * multiplier
        assert report.filled_price == expected

    async def test_fallback_to_percentage_slippage_when_few_bars(self, executor: PaperExecutor) -> None:
        bars = OHLCVFactory.build_sequence(n=5)
        executor.set_bars(bars)
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        report = await executor.submit_order(signal, Decimal("1.0"), stops)
        expected = signal.current_price * (Decimal("1") + N1V2Config().execution.paper_slippage_pct)
        assert report.filled_price == expected

    async def test_taker_fee_deducted_from_balance(self, executor: PaperExecutor) -> None:
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        report = await executor.submit_order(signal, Decimal("1.0"), stops)
        assert report.fee > Decimal("0")

    async def test_order_id_is_valid_uuid(self, executor: PaperExecutor) -> None:
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        report = await executor.submit_order(signal, Decimal("1.0"), stops)
        import uuid
        uuid.UUID(report.order_id)

    async def test_mode_returns_paper(self, executor: PaperExecutor) -> None:
        assert executor.mode == TradingMode.PAPER

    async def test_structured_log_emitted(self, executor: PaperExecutor, structlog_capture: list) -> None:
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        await executor.submit_order(signal, Decimal("1.0"), stops)
        logs = [str(c) for c in structlog_capture]
        assert any("symbol" in log and "fill_price" in log for log in logs)

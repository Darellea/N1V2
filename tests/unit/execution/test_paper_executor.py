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
        # Explicit 10K capital base — do not rely on code-default fallbacks so a
        # future change to DEFAULT_PORTFOLIO_INITIAL_CASH cannot silently alter
        # what this suite exercises (same anti-pattern that caused the 500K/10K
        # paper-balance divergence this task retires).
        return PaperExecutor(N1V2Config(portfolio={"initial_cash": "10000"}))

    async def test_long_fill_price_with_atr_slippage(self, executor: PaperExecutor) -> None:
        bars = OHLCVFactory.build_sequence(n=20)
        executor.set_bars(bars)
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        report = await executor.submit_order(signal, Decimal("0.05"), stops)
        close = bars[-1].close
        high = [b.high for b in bars]
        low = [b.low for b in bars]
        close_ = [b.close for b in bars]
        atr_values = canonical_atr(high, low, close_, 14)
        atr = atr_values[-1]
        multiplier = executor._config.execution.backtest_slippage_atr_multiplier
        expected = close + atr * multiplier
        assert report.filled_price == expected

    async def test_short_fill_price_with_atr_slippage(self, executor: PaperExecutor) -> None:
        bars = OHLCVFactory.build_sequence(n=20)
        executor.set_bars(bars)
        signal = TradingSignalFactory.build(signal_type=SignalType.SHORT)
        stops = StopLevels(stop_loss=Decimal("51000"), take_profit=Decimal("49000"))
        report = await executor.submit_order(signal, Decimal("0.05"), stops)
        close = bars[-1].close
        high = [b.high for b in bars]
        low = [b.low for b in bars]
        close_ = [b.close for b in bars]
        atr_values = canonical_atr(high, low, close_, 14)
        atr = atr_values[-1]
        multiplier = executor._config.execution.backtest_slippage_atr_multiplier
        expected = close - atr * multiplier
        assert report.filled_price == expected

    async def test_fallback_to_percentage_slippage_when_few_bars(self, executor: PaperExecutor) -> None:
        bars = OHLCVFactory.build_sequence(n=5)
        executor.set_bars(bars)
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        report = await executor.submit_order(signal, Decimal("0.05"), stops)
        expected = signal.current_price * (Decimal("1") + executor._config.execution.paper_slippage_pct)
        assert report.filled_price == expected

    async def test_taker_fee_deducted_from_balance(self, executor: PaperExecutor) -> None:
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        report = await executor.submit_order(signal, Decimal("0.05"), stops)
        assert report.fee > Decimal("0")

    async def test_order_id_is_valid_uuid(self, executor: PaperExecutor) -> None:
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        report = await executor.submit_order(signal, Decimal("0.05"), stops)
        import uuid
        uuid.UUID(report.order_id)

    async def test_mode_returns_paper(self, executor: PaperExecutor) -> None:
        assert executor.mode == TradingMode.PAPER

    async def test_simulated_balance_seeded_from_portfolio_initial_cash(self, executor: PaperExecutor) -> None:
        # Locks the canonical capital base at the 10K fixture value — not the
        # retired 500K paper_initial_balance default. Guards the wiring fix.
        assert executor._simulated_balance == Decimal("10000.00")

    async def test_order_larger_than_balance_rejected(self, executor: PaperExecutor) -> None:
        # Deliberate boundary test under the 10K base: a ~50K notional order
        # (1.0 BTC) must be rejected rather than silently overdraw the balance.
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        with pytest.raises(ExecutionError, match="Insufficient paper balance"):
            await executor.submit_order(signal, Decimal("1.0"), stops)

    async def test_structured_log_emitted(self, executor: PaperExecutor, structlog_capture: list) -> None:
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        await executor.submit_order(signal, Decimal("0.05"), stops)
        logs = [str(c) for c in structlog_capture]
        assert any("symbol" in log and "fill_price" in log for log in logs)

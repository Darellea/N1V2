from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from infrastructure.config.models import N1V2Config
from infrastructure.enums import SignalType
from infrastructure.exceptions import RiskCalculationError
from infrastructure.signals import TradingSignal
from infrastructure.types import AccountSnapshot, CircuitBreakerResult, RiskDecision, StopLevels
from risk.circuit_breaker import CircuitBreaker
from risk.interfaces import PositionSizerProtocol, StopCalculatorProtocol
from risk.manager import RiskManager
from tests.factories import TradingSignalFactory


_TS = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _account() -> AccountSnapshot:
    return AccountSnapshot(
        balance=Decimal("10000"), equity=Decimal("10000"),
        used_margin=Decimal("0"), free_margin=Decimal("10000"), timestamp=_TS,
    )


class MockSizer(PositionSizerProtocol):
    async def calculate(self, signal: TradingSignal, account: AccountSnapshot, decision: RiskDecision) -> Decimal:
        return Decimal("0.1")


class MockStopCalc(StopCalculatorProtocol):
    async def calculate(self, signal: TradingSignal, bars: list) -> StopLevels:  # type: ignore[type-arg]
        return StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))


class MockCircuitBreaker:
    async def check(self, account: AccountSnapshot, **kwargs: object) -> CircuitBreakerResult:
        return CircuitBreakerResult(tripped=False, reason="", size_multiplier=Decimal("1.0"))

    async def record_loss(self, amount: Decimal, account: AccountSnapshot, **kwargs: object) -> None:
        pass

    async def record_win(self, account: AccountSnapshot, **kwargs: object) -> None:
        pass


@pytest.fixture
def manager() -> RiskManager:
    return RiskManager(MockSizer(), MockStopCalc(), MockCircuitBreaker(), N1V2Config())


class TestRiskManager:
    async def test_evaluate_returns_not_approved_when_circuit_breaker_tripped(self) -> None:
        cb = MockCircuitBreaker()
        cb.check = AsyncMock(return_value=CircuitBreakerResult(tripped=True, reason="Circuit open", size_multiplier=Decimal("0")))  # type: ignore[assignment]
        mgr = RiskManager(MockSizer(), MockStopCalc(), cb, N1V2Config())
        signal = TradingSignalFactory.build(signal_type=SignalType.LONG)
        decision = await mgr.evaluate(signal, _account())
        assert decision.approved is False

    # ------------------------------------------------------------------
    # Diversification checks (Phase B)
    # ------------------------------------------------------------------

    async def test_evaluate_rejects_when_total_exposure_exceeded(self) -> None:
        mgr = RiskManager(MockSizer(), MockStopCalc(), MockCircuitBreaker(), N1V2Config())
        signal = TradingSignalFactory.build(confidence=0.9, signal_type=SignalType.LONG)
        acct = AccountSnapshot(
            balance=Decimal("10000"), equity=Decimal("10000"),
            used_margin=Decimal("0"), free_margin=Decimal("10000"), timestamp=_TS,
            total_exposure_pct=Decimal("0.85"),  # exceeds default 0.80
        )
        decision = await mgr.evaluate(signal, acct)
        assert decision.approved is False
        assert "Total portfolio exposure" in decision.reason

    async def test_evaluate_rejects_when_max_positions_reached(self) -> None:
        config = N1V2Config()
        config.risk.max_total_exposure_pct = Decimal("1.0")  # allow total exposure
        mgr = RiskManager(MockSizer(), MockStopCalc(), MockCircuitBreaker(), config)
        signal = TradingSignalFactory.build(confidence=0.9, signal_type=SignalType.LONG)
        acct = AccountSnapshot(
            balance=Decimal("10000"), equity=Decimal("10000"),
            used_margin=Decimal("0"), free_margin=Decimal("10000"), timestamp=_TS,
            open_position_count=5,  # equals default max_open_positions=5
        )
        decision = await mgr.evaluate(signal, acct)
        assert decision.approved is False
        assert "Max open positions" in decision.reason

    async def test_evaluate_rejects_when_symbol_exposure_exceeded(self) -> None:
        config = N1V2Config()
        config.risk.max_total_exposure_pct = Decimal("1.0")
        config.trading.max_open_positions = 10
        mgr = RiskManager(MockSizer(), MockStopCalc(), MockCircuitBreaker(), config)
        signal = TradingSignalFactory.build(confidence=0.9, signal_type=SignalType.LONG, symbol="BTC/USDT")
        acct = AccountSnapshot(
            balance=Decimal("10000"), equity=Decimal("10000"),
            used_margin=Decimal("0"), free_margin=Decimal("10000"), timestamp=_TS,
            open_position_count=1,
            exposure_by_symbol={"BTC/USDT": Decimal("0.25")},  # exceeds default 0.20
            total_exposure_pct=Decimal("0.25"),
        )
        decision = await mgr.evaluate(signal, acct)
        assert decision.approved is False
        assert "BTC/USDT exposure" in decision.reason

    async def test_evaluate_approves_when_all_exposure_checks_pass(self) -> None:
        config = N1V2Config()
        config.risk.max_total_exposure_pct = Decimal("1.0")
        config.trading.max_open_positions = 10
        config.risk.max_symbol_exposure_pct = Decimal("0.30")
        mgr = RiskManager(MockSizer(), MockStopCalc(), MockCircuitBreaker(), config)
        signal = TradingSignalFactory.build(confidence=0.9, signal_type=SignalType.LONG, symbol="BTC/USDT")
        acct = AccountSnapshot(
            balance=Decimal("10000"), equity=Decimal("10000"),
            used_margin=Decimal("0"), free_margin=Decimal("10000"), timestamp=_TS,
            open_position_count=2,
            exposure_by_symbol={"BTC/USDT": Decimal("0.15")},
            total_exposure_pct=Decimal("0.15"),
        )
        decision = await mgr.evaluate(signal, acct)
        assert decision.approved is True

    async def test_diversification_checks_run_before_hold_rejection(self) -> None:
        """Total exposure check should reject before reaching HOLD check."""
        mgr = RiskManager(MockSizer(), MockStopCalc(), MockCircuitBreaker(), N1V2Config())
        signal = TradingSignalFactory.build(confidence=0.9, signal_type=SignalType.NEUTRAL)
        acct = AccountSnapshot(
            balance=Decimal("10000"), equity=Decimal("10000"),
            used_margin=Decimal("0"), free_margin=Decimal("10000"), timestamp=_TS,
            total_exposure_pct=Decimal("0.85"),  # exceeds default 0.80 → rejected before HOLD
        )
        decision = await mgr.evaluate(signal, acct)
        assert decision.approved is False
        assert "Total portfolio exposure" in decision.reason  # diversification rejection, not HOLD

    async def test_evaluate_returns_not_approved_when_confidence_below_threshold(self, manager: RiskManager) -> None:
        signal = TradingSignalFactory.build(confidence=0.1, signal_type=SignalType.LONG)
        decision = await manager.evaluate(signal, _account())
        assert decision.approved is False
        assert "confidence" in decision.reason.lower()

    async def test_evaluate_returns_not_approved_for_neutral(self, manager: RiskManager) -> None:
        signal = TradingSignalFactory.build(signal_type=SignalType.NEUTRAL)
        decision = await manager.evaluate(signal, _account())
        assert decision.approved is False
        assert "HOLD" in decision.reason or "NEUTRAL" in decision.reason

    async def test_evaluate_returns_approved_when_all_checks_pass(self, manager: RiskManager) -> None:
        signal = TradingSignalFactory.build(confidence=0.9, signal_type=SignalType.LONG)
        decision = await manager.evaluate(signal, _account())
        assert decision.approved is True
        assert decision.reason == "All risk checks passed"
        # size_multiplier = 1.0, so max_position_size = max_position_size_pct * 1.0
        assert decision.max_position_size == N1V2Config().risk.max_position_size_pct

    async def test_evaluate_logs_structured_event(self, manager: RiskManager, structlog_capture: list) -> None:
        signal = TradingSignalFactory.build(confidence=0.9, signal_type=SignalType.LONG)
        await manager.evaluate(signal, _account())
        # structlog_capture is a list of log dicts from capture_logs()
        assert any(
            log.get("event") == "Risk decision"
            and log.get("strategy_id") is not None
            and "approved" in log
            for log in structlog_capture
        )

    async def test_size_position_returns_zero_on_sizer_exception(self) -> None:
        class FailingSizer(PositionSizerProtocol):
            async def calculate(self, signal: TradingSignal, account: AccountSnapshot, decision: RiskDecision) -> Decimal:
                raise RiskCalculationError("fail")
        mgr = RiskManager(FailingSizer(), MockStopCalc(), MockCircuitBreaker(), N1V2Config())
        signal = TradingSignalFactory.build(confidence=0.9, signal_type=SignalType.LONG)
        decision = await mgr.evaluate(signal, _account())
        result = await mgr.size_position(signal, _account(), decision)
        assert result == Decimal("0")

    async def test_compute_stops_returns_default_on_calculator_exception(self) -> None:
        class FailingStopCalc(StopCalculatorProtocol):
            async def calculate(self, signal: TradingSignal, bars: list) -> StopLevels:  # type: ignore[type-arg]
                raise RiskCalculationError("fail")
        mgr = RiskManager(MockSizer(), FailingStopCalc(), MockCircuitBreaker(), N1V2Config())
        signal = TradingSignalFactory.build(confidence=0.9, signal_type=SignalType.LONG)
        result = await mgr.compute_stops(signal, [])
        assert result.stop_loss < signal.current_price
        assert result.take_profit > signal.current_price

    async def test_evaluate_catches_exception_returns_safe_decision(self) -> None:
        cb = MockCircuitBreaker()
        cb.check = AsyncMock(side_effect=RuntimeError("unexpected"))  # type: ignore[assignment]
        mgr = RiskManager(MockSizer(), MockStopCalc(), cb, N1V2Config())
        signal = TradingSignalFactory.build(confidence=0.9, signal_type=SignalType.LONG)
        decision = await mgr.evaluate(signal, _account())
        assert decision.approved is False

    # ------------------------------------------------------------------
    # R:R quality checks (Phase C)
    # ------------------------------------------------------------------

    async def test_evaluate_rejects_signal_below_min_rr(self) -> None:
        mgr = RiskManager(MockSizer(), MockStopCalc(), MockCircuitBreaker(), N1V2Config())
        signal = TradingSignalFactory.build(confidence=0.9, signal_type=SignalType.LONG)
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("50100"))
        # risk=1000, reward=100, RR=0.1 < 1.5 * 0.95 = 1.425
        acct = AccountSnapshot(
            balance=Decimal("10000"), equity=Decimal("10000"),
            used_margin=Decimal("0"), free_margin=Decimal("10000"), timestamp=_TS,
            total_exposure_pct=Decimal("0.1"),
            open_position_count=1,
        )
        decision = await mgr.evaluate(signal, acct, stops=stops)
        assert decision.approved is False
        assert "R:R" in decision.reason
        assert decision.reward_risk_ratio == Decimal("0.1")

    async def test_evaluate_approves_signal_above_min_rr(self) -> None:
        mgr = RiskManager(MockSizer(), MockStopCalc(), MockCircuitBreaker(), N1V2Config())
        signal = TradingSignalFactory.build(confidence=0.9, signal_type=SignalType.LONG)
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("52000"))
        # risk=1000, reward=2000, RR=2.0 >= 1.5 * 0.95 = 1.425
        acct = AccountSnapshot(
            balance=Decimal("10000"), equity=Decimal("10000"),
            used_margin=Decimal("0"), free_margin=Decimal("10000"), timestamp=_TS,
            total_exposure_pct=Decimal("0.1"),
            open_position_count=1,
        )
        decision = await mgr.evaluate(signal, acct, stops=stops)
        assert decision.approved is True
        assert decision.reward_risk_ratio == Decimal("2.0")

    async def test_evaluate_accepts_signal_within_rr_tolerance_band(self) -> None:
        """R:R = min_rr * 0.96 (within 5% tolerance) -> approved."""
        cfg = N1V2Config()
        cfg.risk.min_reward_risk_ratio = Decimal("1.5")
        cfg.risk.rr_tolerance = Decimal("0.05")
        mgr = RiskManager(MockSizer(), MockStopCalc(), MockCircuitBreaker(), cfg)
        signal = TradingSignalFactory.build(confidence=0.9, signal_type=SignalType.LONG)
        # min_rr * (1 - tolerance) = 1.5 * 0.95 = 1.425
        # RR = 1.44 > 1.425 -> approved
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51440"))
        acct = AccountSnapshot(
            balance=Decimal("10000"), equity=Decimal("10000"),
            used_margin=Decimal("0"), free_margin=Decimal("10000"), timestamp=_TS,
            total_exposure_pct=Decimal("0.1"),
            open_position_count=1,
        )
        decision = await mgr.evaluate(signal, acct, stops=stops)
        assert decision.approved is True

    async def test_evaluate_rejects_signal_outside_rr_tolerance_band(self) -> None:
        """R:R = min_rr * 0.90 (outside 5% tolerance) -> rejected."""
        cfg = N1V2Config()
        cfg.risk.min_reward_risk_ratio = Decimal("1.5")
        cfg.risk.rr_tolerance = Decimal("0.05")
        mgr = RiskManager(MockSizer(), MockStopCalc(), MockCircuitBreaker(), cfg)
        signal = TradingSignalFactory.build(confidence=0.9, signal_type=SignalType.LONG)
        # min_rr * (1 - tolerance) = 1.5 * 0.95 = 1.425
        # RR = 1.35 < 1.425 -> rejected
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51350"))
        acct = AccountSnapshot(
            balance=Decimal("10000"), equity=Decimal("10000"),
            used_margin=Decimal("0"), free_margin=Decimal("10000"), timestamp=_TS,
            total_exposure_pct=Decimal("0.1"),
            open_position_count=1,
        )
        decision = await mgr.evaluate(signal, acct, stops=stops)
        assert decision.approved is False
        assert "R:R" in decision.reason

    async def test_evaluate_skips_rr_check_when_stops_not_provided(self) -> None:
        mgr = RiskManager(MockSizer(), MockStopCalc(), MockCircuitBreaker(), N1V2Config())
        signal = TradingSignalFactory.build(confidence=0.9, signal_type=SignalType.LONG)
        acct = AccountSnapshot(
            balance=Decimal("10000"), equity=Decimal("10000"),
            used_margin=Decimal("0"), free_margin=Decimal("10000"), timestamp=_TS,
            total_exposure_pct=Decimal("0.1"),
            open_position_count=1,
        )
        decision = await mgr.evaluate(signal, acct)
        assert decision.approved is True
        assert decision.reward_risk_ratio == Decimal("0")  # not computed

    async def test_evaluate_logs_reward_risk_ratio_on_every_decision(
        self, structlog_capture: list
    ) -> None:
        mgr = RiskManager(MockSizer(), MockStopCalc(), MockCircuitBreaker(), N1V2Config())
        signal = TradingSignalFactory.build(confidence=0.9, signal_type=SignalType.LONG)
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("52000"))
        acct = AccountSnapshot(
            balance=Decimal("10000"), equity=Decimal("10000"),
            used_margin=Decimal("0"), free_margin=Decimal("10000"), timestamp=_TS,
            total_exposure_pct=Decimal("0.1"),
            open_position_count=1,
        )
        await mgr.evaluate(signal, acct, stops=stops)
        assert any(
            log.get("event") == "Risk decision"
            and log.get("reward_risk_ratio") is not None
            for log in structlog_capture
        )

    async def test_evaluate_populates_reward_risk_ratio_on_approved_decision(self) -> None:
        mgr = RiskManager(MockSizer(), MockStopCalc(), MockCircuitBreaker(), N1V2Config())
        signal = TradingSignalFactory.build(confidence=0.9, signal_type=SignalType.LONG)
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("52000"))
        acct = AccountSnapshot(
            balance=Decimal("10000"), equity=Decimal("10000"),
            used_margin=Decimal("0"), free_margin=Decimal("10000"), timestamp=_TS,
            total_exposure_pct=Decimal("0.1"),
            open_position_count=1,
        )
        decision = await mgr.evaluate(signal, acct, stops=stops)
        assert decision.approved is True
        assert decision.reward_risk_ratio == Decimal("2.0")

    # ------------------------------------------------------------------
    # Phase D — circuit breaker size multiplier tests
    # ------------------------------------------------------------------

    async def test_evaluate_applies_size_multiplier_from_circuit_breaker(self) -> None:
        """drawdown at 60% of threshold -> size_multiplier=0.5 -> max_position_size = max_position_size_pct * 0.5."""
        cb = MockCircuitBreaker()
        cb.check = AsyncMock(return_value=CircuitBreakerResult(tripped=False, reason="Reduced size (50% drawdown threshold)", size_multiplier=Decimal("0.5")))  # type: ignore[assignment]
        mgr = RiskManager(MockSizer(), MockStopCalc(), cb, N1V2Config())
        signal = TradingSignalFactory.build(confidence=0.9, signal_type=SignalType.LONG)
        acct = AccountSnapshot(
            balance=Decimal("10000"), equity=Decimal("10000"),
            used_margin=Decimal("0"), free_margin=Decimal("10000"), timestamp=_TS,
            total_exposure_pct=Decimal("0.1"),
            open_position_count=1,
        )
        decision = await mgr.evaluate(signal, acct)
        assert decision.approved is True
        expected = N1V2Config().risk.max_position_size_pct * Decimal("0.5")
        assert decision.max_position_size == expected

    async def test_evaluate_fully_rejects_when_circuit_breaker_tripped(self) -> None:
        cb = MockCircuitBreaker()
        cb.check = AsyncMock(return_value=CircuitBreakerResult(tripped=True, reason="Max drawdown reached", size_multiplier=Decimal("0")))  # type: ignore[assignment]
        mgr = RiskManager(MockSizer(), MockStopCalc(), cb, N1V2Config())
        signal = TradingSignalFactory.build(confidence=0.9, signal_type=SignalType.LONG)
        decision = await mgr.evaluate(signal, _account())
        assert decision.approved is False
        assert decision.max_position_size == Decimal("0")

    async def test_evaluate_applies_zero_size_multiplier_from_circuit_breaker(self) -> None:
        """size_multiplier=0.0 with tripped=False approves the decision but caps size to 0.

        The manager treats ``size_multiplier=0`` as a graduated size reduction, not
        a hard rejection. ``approved`` stays True (no separate ``circuit_breaker_paused``
        branch exists) and ``max_position_size`` collapses to zero via the multiplier.
        """
        cb = MockCircuitBreaker()
        cb.check = AsyncMock(return_value=CircuitBreakerResult(tripped=False, reason="Paused", size_multiplier=Decimal("0")))  # type: ignore[assignment]
        mgr = RiskManager(MockSizer(), MockStopCalc(), cb, N1V2Config())
        signal = TradingSignalFactory.build(confidence=0.9, signal_type=SignalType.LONG)
        decision = await mgr.evaluate(signal, _account())
        assert decision.approved is True
        assert decision.max_position_size == Decimal("0")
        assert decision.size_multiplier == Decimal("0")
        assert decision.reason == "All risk checks passed"

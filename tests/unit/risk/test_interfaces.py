from __future__ import annotations

import inspect

from risk.interfaces import (
    RiskManagerInterface,
    PositionSizerProtocol,
    StopCalculatorProtocol,
)
from infrastructure.types import RiskDecision, StopLevels
from infrastructure.signals import TradingSignal


class CompliantRiskManager:
    async def evaluate(self, signal: TradingSignal, account: object) -> RiskDecision:
        return RiskDecision(approved=True, reason="ok", max_position_size=0, risk_score=0.0)  # type: ignore[arg-type]

    async def size_position(self, signal: TradingSignal, account: object, decision: RiskDecision) -> int:
        return 0

    async def compute_stops(self, signal: TradingSignal, bars: object) -> StopLevels:
        return StopLevels(stop_loss=1, take_profit=2)  # type: ignore[arg-type]


class CompliantSizer:
    async def calculate(self, signal: TradingSignal, account: object, decision: RiskDecision) -> int:
        return 0


class CompliantStopCalc:
    async def calculate(self, signal: TradingSignal, bars: object) -> StopLevels:
        return StopLevels(stop_loss=1, take_profit=2)  # type: ignore[arg-type]


class NonCompliant:
    pass


class TestRiskManagerInterface:
    def test_compliant_class_passes_isinstance(self) -> None:
        assert isinstance(CompliantRiskManager(), RiskManagerInterface)

    def test_non_compliant_class_fails_isinstance(self) -> None:
        assert not isinstance(NonCompliant(), RiskManagerInterface)

    def test_evaluate_signature(self) -> None:
        sig = inspect.signature(RiskManagerInterface.evaluate)
        assert "signal" in sig.parameters
        assert "account" in sig.parameters

    def test_size_position_signature(self) -> None:
        sig = inspect.signature(RiskManagerInterface.size_position)
        assert "signal" in sig.parameters
        assert "account" in sig.parameters
        assert "decision" in sig.parameters

    def test_compute_stops_signature(self) -> None:
        sig = inspect.signature(RiskManagerInterface.compute_stops)
        assert "signal" in sig.parameters
        assert "bars" in sig.parameters


class TestPositionSizerProtocol:
    def test_compliant_class_passes_isinstance(self) -> None:
        assert isinstance(CompliantSizer(), PositionSizerProtocol)

    def test_non_compliant_class_fails_isinstance(self) -> None:
        assert not isinstance(NonCompliant(), PositionSizerProtocol)


class TestStopCalculatorProtocol:
    def test_compliant_class_passes_isinstance(self) -> None:
        assert isinstance(CompliantStopCalc(), StopCalculatorProtocol)

    def test_non_compliant_class_fails_isinstance(self) -> None:
        assert not isinstance(NonCompliant(), StopCalculatorProtocol)
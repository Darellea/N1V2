"""Integration tests: FixedFractionalSizer + ATRStopCalculator + RiskManager."""

from __future__ import annotations

from decimal import Decimal

import pytest

from infrastructure.enums import RegimeLabel, SignalType
from infrastructure.signals import TradingSignal
from infrastructure.types import OHLCV, RiskDecision, StopLevels
from infrastructure.config.models import N1V2Config
from risk.circuit_breaker import CircuitBreaker
from risk.manager import RiskManager
from risk.sizing import FixedFractionalSizer
from risk.stops import ATRStopCalculator
from tests.factories import OHLCVFactory, TradingSignalFactory


@pytest.fixture()
def config() -> N1V2Config:
    return N1V2Config()  # type: ignore[no-untyped-call]


@pytest.fixture()
def sizer(config) -> FixedFractionalSizer:
    return FixedFractionalSizer(config=config)


@pytest.fixture()
def stop_calc(config) -> ATRStopCalculator:
    return ATRStopCalculator(config=config)


@pytest.fixture()
def circuit_breaker(config) -> CircuitBreaker:
    return CircuitBreaker(config=config)


@pytest.fixture()
def manager(sizer, stop_calc, circuit_breaker, config) -> RiskManager:
    return RiskManager(
        sizer=sizer,
        stop_calculator=stop_calc,
        circuit_breaker=circuit_breaker,
        config=config,
    )


@pytest.fixture()
def bars() -> list[OHLCV]:
    return OHLCVFactory.build_sequence(n=20)


@pytest.fixture()
def approved_signal() -> TradingSignal:
    return TradingSignalFactory.build(
        symbol="BTC/USDT",
        signal_type=SignalType.LONG,
        confidence=0.8,
    )


class TestFullRiskCycle:
    """Full evaluate() → size_position() → compute_stops() cycle."""

    async def test_approved_signal_returns_valid_decision(
        self, manager: RiskManager, approved_signal: TradingSignal, bars: list[OHLCV]
    ) -> None:
        decision = await manager.evaluate(approved_signal, bars)
        assert decision.approved is True
        assert isinstance(decision.size, Decimal)
        assert decision.size > Decimal("0")
        assert isinstance(decision.stops, StopLevels)
        assert decision.stops.stop_loss > Decimal("0")
        assert decision.stops.take_profit > Decimal("0")

    async def test_all_values_decimal(
        self, manager: RiskManager, approved_signal: TradingSignal, bars: list[OHLCV]
    ) -> None:
        decision = await manager.evaluate(approved_signal, bars)
        assert isinstance(decision.size, Decimal)
        assert isinstance(decision.stops.stop_loss, Decimal)
        assert isinstance(decision.stops.take_profit, Decimal)


class TestCircuitBreaker:
    """Circuit breaker tripped → evaluate() returns approved=False."""

    async def test_circuit_breaker_tripped_returns_not_approved(
        self, manager: RiskManager, approved_signal: TradingSignal, bars: list[OHLCV]
    ) -> None:
        # Trip the circuit breaker
        for _ in range(4):
            manager.circuit_breaker.record_loss(Decimal("100"))
        decision = await manager.evaluate(approved_signal, bars)
        assert decision.approved is False


class TestMLConfidence:
    """ML confidence below threshold → evaluate() returns approved=False."""

    async def test_low_confidence_returns_not_approved(
        self, manager: RiskManager, bars: list[OHLCV]
    ) -> None:
        low_conf_signal = TradingSignalFactory.build(
            symbol="BTC/USDT",
            signal_type=SignalType.LONG,
            confidence=0.1,
        )
        decision = await manager.evaluate(low_conf_signal, bars)
        assert decision.approved is False


class TestSizerException:
    """Exception in sizer → size_position() returns Decimal('0') — never propagates."""

    async def test_sizer_exception_returns_zero(
        self, manager: RiskManager, approved_signal: TradingSignal, bars: list[OHLCV], mocker
    ) -> None:
        mocker.patch.object(manager.sizer, "size_position", side_effect=ValueError("sizer failed"))
        decision = await manager.evaluate(approved_signal, bars)
        assert decision.size == Decimal("0")


class TestStopCalculatorException:
    """Exception in stop calculator → compute_stops() returns default stops — never propagates."""

    async def test_stop_exception_returns_defaults(
        self, manager: RiskManager, approved_signal: TradingSignal, bars: list[OHLCV], mocker
    ) -> None:
        mocker.patch.object(manager.stop_calculator, "compute_stops", side_effect=ValueError("stop failed"))
        decision = await manager.evaluate(approved_signal, bars)
        assert decision.stops is not None
        assert isinstance(decision.stops.stop_loss, Decimal)
        assert isinstance(decision.stops.take_profit, Decimal)
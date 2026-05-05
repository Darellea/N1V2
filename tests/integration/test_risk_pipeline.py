"""Integration tests: FixedFractionalSizer + ATRStopCalculator + RiskManager."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import pytest

from infrastructure.enums import RegimeLabel, SignalType
from infrastructure.signals import TradingSignal
from infrastructure.types import AccountSnapshot, OHLCV, RiskDecision, StopLevels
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
        metadata={"stop_price": "49000"},
    )


class TestFullRiskCycle:
    """Full evaluate() → size_position() → compute_stops() cycle."""

    async def test_approved_signal_returns_valid_decision(
        self, manager: RiskManager, approved_signal: TradingSignal, bars: list[OHLCV]
    ) -> None:
        account = AccountSnapshot(
            balance=Decimal("10000"),
            equity=Decimal("10000"),
            used_margin=Decimal("0"),
            free_margin=Decimal("10000"),
            timestamp=datetime.now(timezone.utc),
        )
        assert isinstance(account.equity, Decimal), f"account.equity type: {type(account.equity)}"
        decision = await manager.evaluate(approved_signal, account)
        assert decision.approved is True
        size = await manager.size_position(approved_signal, account, decision)
        assert isinstance(size, Decimal)
        assert size > Decimal("0")
        stops = await manager.compute_stops(approved_signal, bars)
        assert isinstance(stops, StopLevels)
        assert stops.stop_loss > Decimal("0")
        assert stops.take_profit > Decimal("0")

    async def test_all_values_decimal(
        self, manager: RiskManager, approved_signal: TradingSignal, bars: list[OHLCV]
    ) -> None:
        decision = await manager.evaluate(approved_signal, bars)
        size = await manager.size_position(approved_signal, bars, decision)
        assert isinstance(size, Decimal)
        stops = await manager.compute_stops(approved_signal, bars)
        assert isinstance(stops.stop_loss, Decimal)
        assert isinstance(stops.take_profit, Decimal)


class TestCircuitBreaker:
    """Circuit breaker tripped → evaluate() returns approved=False."""

    async def test_circuit_breaker_tripped_returns_not_approved(
        self, manager: RiskManager, approved_signal: TradingSignal, bars: list[OHLCV]
    ) -> None:
        # Trip the circuit breaker
        account = AccountSnapshot(
            balance=Decimal("10000"),
            equity=Decimal("10000"),
            used_margin=Decimal("0"),
            free_margin=Decimal("10000"),
            timestamp=datetime.now(timezone.utc),
        )
        for _ in range(4):
            await manager._circuit_breaker.record_loss(Decimal("100"), account)
        decision = await manager.evaluate(approved_signal, account)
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
        mocker.patch.object(manager._sizer, "calculate", side_effect=ValueError("sizer failed"))
        decision = await manager.evaluate(approved_signal, bars)
        size = await manager.size_position(approved_signal, bars, decision)
        assert size == Decimal("0")


class TestDiversification:
    """Portfolio diversification checks in evaluate()."""

    async def test_diversification_rejects_when_position_limit_reached(
        self, config, manager, approved_signal
    ) -> None:
        config.risk.max_total_exposure_pct = Decimal("1.0")
        account = AccountSnapshot(
            balance=Decimal("10000"),
            equity=Decimal("10000"),
            used_margin=Decimal("0"),
            free_margin=Decimal("10000"),
            timestamp=datetime.now(timezone.utc),
            open_position_count=5,
        )
        decision = await manager.evaluate(approved_signal, account)
        assert decision.approved is False
        assert "Max open positions" in decision.reason

    async def test_diversification_rejects_when_symbol_cap_exceeded(
        self, config, manager, approved_signal
    ) -> None:
        config.risk.max_total_exposure_pct = Decimal("1.0")
        config.trading.max_open_positions = 10
        account = AccountSnapshot(
            balance=Decimal("10000"),
            equity=Decimal("10000"),
            used_margin=Decimal("0"),
            free_margin=Decimal("10000"),
            timestamp=datetime.now(timezone.utc),
            open_position_count=1,
            exposure_by_symbol={"BTC/USDT": Decimal("0.25")},
            total_exposure_pct=Decimal("0.25"),
        )
        decision = await manager.evaluate(approved_signal, account)
        assert decision.approved is False
        assert "BTC/USDT exposure" in decision.reason


class TestStopCalculatorException:
    """Exception in stop calculator → compute_stops() returns default stops — never propagates."""

    async def test_stop_exception_returns_defaults(
        self, manager: RiskManager, approved_signal: TradingSignal, bars: list[OHLCV], mocker
    ) -> None:
        mocker.patch.object(manager._stop_calculator, "calculate", side_effect=ValueError("stop failed"))
        stops = await manager.compute_stops(approved_signal, bars)
        assert stops is not None
        assert isinstance(stops.stop_loss, Decimal)
        assert isinstance(stops.take_profit, Decimal)

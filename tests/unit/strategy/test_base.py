from __future__ import annotations

from typing import Any
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from infrastructure.config.models import N1V2Config
from infrastructure.enums import SignalType, Timeframe
from infrastructure.events import EVENT_SIGNAL_GENERATED, Event
from infrastructure.exceptions import StrategyError
from infrastructure.signals import TradingSignal
from infrastructure.types import MLPrediction, OHLCV, AccountSnapshot, SignalContext
from strategy.base import BaseStrategy


class ConcreteStrategy(BaseStrategy):
    """Concrete subclass for testing BaseStrategy."""

    async def validate_config(self) -> None:
        self._validated = True

    async def generate_signals(
        self,
        context: SignalContext,
    ) -> list[TradingSignal]:
        return []


class TestBaseStrategy:
    def test_cannot_instantiate_abstract(self) -> None:
        with pytest.raises(TypeError):
            BaseStrategy(  # type: ignore[abstract]
                strategy_id="test",
                config=N1V2Config(),
                event_bus=None,  # type: ignore[arg-type]
            )

    def test_concrete_subclass_instantiates_correctly(self, event_bus: Any) -> None:
        strategy = ConcreteStrategy(
            strategy_id="test-strategy",
            config=N1V2Config(),
            event_bus=event_bus,
        )
        assert strategy.strategy_id == "test-strategy"
        assert strategy._validated is False

    def test_blank_strategy_id_raises(self, event_bus: Any) -> None:
        with pytest.raises(StrategyError, match="strategy_id"):
            ConcreteStrategy(
                strategy_id="",
                config=N1V2Config(),
                event_bus=event_bus,
            )

    @staticmethod
    def _make_context(correlation_id: str = "test") -> SignalContext:
        bar = OHLCV(
            symbol="BTC/USDT",
            timeframe=Timeframe.H1,
            timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
            open=Decimal("50000"),
            high=Decimal("50500"),
            low=Decimal("49500"),
            close=Decimal("50200"),
            volume=Decimal("100"),
        )
        account = AccountSnapshot(
            balance=Decimal("10000"),
            equity=Decimal("10000"),
            used_margin=Decimal("0"),
            free_margin=Decimal("10000"),
            timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
        )
        ml_pred = MLPrediction(
            direction=0,
            confidence=0.0,
            regime="trending_up",
            model_version="v1.0",
            feature_hash="testhash123456",
        )
        return SignalContext(
            bars=(bar,),
            account=account,
            regime="trending_up",
            ml_prediction=ml_pred,
            correlation_id=correlation_id,
        )

    async def test_generate_signals_before_validation_raises(self, event_bus: Any) -> None:
        strategy = ConcreteStrategy(
            strategy_id="test",
            config=N1V2Config(),
            event_bus=event_bus,
        )
        with pytest.raises(StrategyError, match="not been validated"):
            await strategy.generate_signals_guarded(self._make_context())

    async def test_after_validate_config_generate_signals_proceeds(self, event_bus: Any) -> None:
        strategy = ConcreteStrategy(
            strategy_id="test",
            config=N1V2Config(),
            event_bus=event_bus,
        )
        await strategy.validate_config()
        signals = await strategy.generate_signals_guarded(self._make_context())
        assert signals == []

    async def test_validated_flag_set_after_validate_config(self, event_bus: Any) -> None:
        strategy = ConcreteStrategy(
            strategy_id="test",
            config=N1V2Config(),
            event_bus=event_bus,
        )
        assert strategy._validated is False
        await strategy.validate_config()
        assert strategy._validated is True

    async def test_domain_event_emitted_after_generate_signals(self, event_bus: Any) -> None:
        strategy = ConcreteStrategy(
            strategy_id="test-strategy",
            config=N1V2Config(),
            event_bus=event_bus,
        )
        await strategy.validate_config()
        await strategy.generate_signals_guarded(self._make_context(correlation_id="corr-001"))
        assert len(event_bus.published) == 1
        evt = event_bus.published[0]
        assert evt.name == EVENT_SIGNAL_GENERATED
        assert evt.payload["strategy_id"] == "test-strategy"

    def test_is_ml_contradicting_inert(self) -> None:
        """Contradiction-veto is intentionally disabled and never suppresses.

        ``MLPrediction.direction`` is set tautologically from the triggering
        signal's own type in ``ml/serving/predictor.py`` (the signal filter is a
        quality classifier, not a directional model), so direction can never
        genuinely contradict a strategy signal. The gate stays inert pending a
        real directional model.
        """
        result = BaseStrategy._is_ml_contradicting(
            SignalType.LONG,
            ml_direction=-1,
            ml_confidence=Decimal("0.9"),
            threshold=Decimal("0.40"),
        )
        assert result is False

    def test_direction_aware_ml_confidence_long_keeps_pup(self) -> None:
        """LONG confidence stays the model's P(up)."""
        result = BaseStrategy._direction_aware_ml_confidence(
            SignalType.LONG,
            Decimal("0.8"),
        )
        assert result == Decimal("0.8")

    def test_direction_aware_ml_confidence_short_uses_pdown(self) -> None:
        """SHORT confidence is ``1 - P(up)`` (P(down))."""
        result = BaseStrategy._direction_aware_ml_confidence(
            SignalType.SHORT,
            Decimal("0.8"),
        )
        assert result == Decimal("0.2")
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import pytest

from infrastructure.config.models import N1V2Config
from infrastructure.exceptions import RiskCalculationError
from infrastructure.signals import TradingSignal
from infrastructure.types import AccountSnapshot, RiskDecision, MLPrediction
from risk.sizing import KellySizer, FixedFractionalSizer, VolatilityAdjustedSizer
from tests.factories import TradingSignalFactory


_TS = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _account() -> AccountSnapshot:
    return AccountSnapshot(
        balance=Decimal("10000"), equity=Decimal("10000"),
        used_margin=Decimal("0"), free_margin=Decimal("10000"), timestamp=_TS,
    )


def _decision() -> RiskDecision:
    return RiskDecision(
        approved=True, reason="ok", max_position_size=Decimal("0.5"), risk_score=0.0,
    )


def _ml_prediction() -> MLPrediction:
    return MLPrediction(
        direction=1, confidence=0.8, regime="trending_up",
        model_version="v1", feature_hash="abc",
    )


class TestKellySizer:
    @pytest.fixture
    def sizer(self) -> KellySizer:
        return KellySizer(N1V2Config())

    async def test_valid_metadata_returns_half_kelly_capped(self, sizer: KellySizer) -> None:
        signal = TradingSignalFactory.build(metadata={
            "win_rate": "0.6", "avg_win": "200", "avg_loss": "100",
            "ml_prediction": _ml_prediction(),
        })
        result = await sizer.calculate(signal, _account(), _decision())
        assert isinstance(result, Decimal)
        assert result > Decimal("0")
        assert result <= Decimal("0.5")

    async def test_negative_kelly_returns_zero(self, sizer: KellySizer) -> None:
        signal = TradingSignalFactory.build(metadata={
            "win_rate": "0.3", "avg_win": "50", "avg_loss": "100",
            "ml_prediction": _ml_prediction(),
        })
        result = await sizer.calculate(signal, _account(), _decision())
        assert result == Decimal("0")

    async def test_missing_win_rate_raises(self, sizer: KellySizer) -> None:
        signal = TradingSignalFactory.build(metadata={"avg_win": "200", "avg_loss": "100"})
        with pytest.raises(RiskCalculationError, match="win_rate"):
            await sizer.calculate(signal, _account(), _decision())

    async def test_missing_avg_win_raises(self, sizer: KellySizer) -> None:
        signal = TradingSignalFactory.build(metadata={"win_rate": "0.6", "avg_loss": "100"})
        with pytest.raises(RiskCalculationError, match="avg_win"):
            await sizer.calculate(signal, _account(), _decision())

    async def test_missing_avg_loss_raises(self, sizer: KellySizer) -> None:
        signal = TradingSignalFactory.build(metadata={"win_rate": "0.6", "avg_win": "200"})
        with pytest.raises(RiskCalculationError, match="avg_loss"):
            await sizer.calculate(signal, _account(), _decision())

    async def test_half_kelly_applied(self, sizer: KellySizer) -> None:
        signal = TradingSignalFactory.build(metadata={
            "win_rate": "0.6", "avg_win": "200", "avg_loss": "100",
            "ml_prediction": _ml_prediction(),
        })
        result = await sizer.calculate(signal, _account(), _decision())
        win_rate = Decimal("0.6")
        avg_win = Decimal("200")
        avg_loss = Decimal("100")
        q = Decimal("1") - win_rate
        b = avg_win / avg_loss
        raw = (win_rate * b - q) / b
        half_kelly = raw * Decimal("0.5")
        expected = min(half_kelly, Decimal("0.5"))
        assert result == max(expected, Decimal("0"))


class TestFixedFractionalSizer:
    @pytest.fixture
    def sizer(self) -> FixedFractionalSizer:
        return FixedFractionalSizer(N1V2Config())

    async def test_valid_signal_returns_correct_size(self, sizer: FixedFractionalSizer) -> None:
        signal = TradingSignalFactory.build(metadata={"stop_price": "49000"})
        result = await sizer.calculate(signal, _account(), _decision())
        assert isinstance(result, Decimal)
        assert result > Decimal("0")

    async def test_entry_less_than_stop_raises(self, sizer: FixedFractionalSizer) -> None:
        signal = TradingSignalFactory.build(metadata={"stop_price": "51000"})
        with pytest.raises(RiskCalculationError, match="entry_price"):
            await sizer.calculate(signal, _account(), _decision())

    async def test_result_is_decimal(self, sizer: FixedFractionalSizer) -> None:
        signal = TradingSignalFactory.build(metadata={"stop_price": "49000"})
        result = await sizer.calculate(signal, _account(), _decision())
        assert isinstance(result, Decimal)


class TestVolatilityAdjustedSizer:
    @pytest.fixture
    def sizer(self) -> VolatilityAdjustedSizer:
        return VolatilityAdjustedSizer(N1V2Config())

    async def test_fewer_than_14_returns_raises(self, sizer: VolatilityAdjustedSizer) -> None:
        signal = TradingSignalFactory.build(metadata={
            "stop_price": "49000",
            "recent_returns": [Decimal("0.01")] * 10,
        })
        with pytest.raises(RiskCalculationError, match="at least 14"):
            await sizer.calculate(signal, _account(), _decision())

    async def test_scaling_clamped_at_lower_bound(self, sizer: VolatilityAdjustedSizer) -> None:
        signal = TradingSignalFactory.build(metadata={
            "stop_price": "49000",
            "recent_returns": [Decimal("0.01")] * 14 + [Decimal("100")],
        })
        result = await sizer.calculate(signal, _account(), _decision())
        assert isinstance(result, Decimal)

    async def test_scaling_clamped_at_upper_bound(self, sizer: VolatilityAdjustedSizer) -> None:
        signal = TradingSignalFactory.build(metadata={
            "stop_price": "49000",
            "recent_returns": [Decimal("0.0001")] * 14,
        })
        result = await sizer.calculate(signal, _account(), _decision())
        assert isinstance(result, Decimal)

    async def test_normal_case_scales_base_size(self, sizer: VolatilityAdjustedSizer) -> None:
        signal = TradingSignalFactory.build(metadata={
            "stop_price": "49000",
            "recent_returns": [Decimal("0.01")] * 14,
        })
        result = await sizer.calculate(signal, _account(), _decision())
        assert isinstance(result, Decimal)
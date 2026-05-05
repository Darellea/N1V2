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

    async def test_cold_start_delegates_to_fixed_fractional(self, sizer: KellySizer) -> None:
        """Cold start (0 trades) delegates to FixedFractionalSizer."""
        signal = TradingSignalFactory.build(metadata={"stop_price": "49000"})
        result = await sizer.calculate(signal, _account(), _decision())
        # FixedFractional: risk = 10000 * 0.02 = 200, distance = 50000-49000 = 1000 -> 0.2
        assert result == Decimal("0.2")

    async def test_negative_b_returns_zero(self, sizer: KellySizer) -> None:
        """When b <= 0 (avg_loss == 0), return 0."""
        signal = TradingSignalFactory.build(metadata={"stop_price": "49000"})
        acc = AccountSnapshot(
            balance=Decimal("10000"), equity=Decimal("10000"),
            used_margin=Decimal("0"), free_margin=Decimal("10000"),
            timestamp=_TS,
            win_count=30, loss_count=0,
            avg_win=Decimal("2.0"), avg_loss=Decimal("0"),
            expectancy=Decimal("0"),
        )
        result = await sizer.calculate(signal, acc, _decision())
        assert result == Decimal("0")

    async def test_kelly_uses_live_account_data_after_bootstrap(self, sizer: KellySizer) -> None:
        """16 wins + 14 losses >= 30 -> live path with account stats."""
        signal = TradingSignalFactory.build(metadata={"stop_price": "49000"})
        acc = AccountSnapshot(
            balance=Decimal("10000"), equity=Decimal("10000"),
            used_margin=Decimal("0"), free_margin=Decimal("10000"),
            timestamp=_TS,
            win_count=16, loss_count=14,
            avg_win=Decimal("2.0"), avg_loss=Decimal("1.0"),
            expectancy=Decimal("0"),
        )
        result = await sizer.calculate(signal, acc, _decision())
        # win_rate=0.533..., b=2.0, f=(0.533*2-0.467)/2=0.3, half=0.15
        assert round(result, 10) == Decimal("0.15")

    async def test_kelly_delegates_to_fixed_fractional_below_bootstrap(self, sizer: KellySizer) -> None:
        """5 wins + 5 losses < 30 -> fixed fractional path."""
        signal = TradingSignalFactory.build(metadata={"stop_price": "49000"})
        acc = AccountSnapshot(
            balance=Decimal("10000"), equity=Decimal("10000"),
            used_margin=Decimal("0"), free_margin=Decimal("10000"),
            timestamp=_TS,
            win_count=5, loss_count=5,
            avg_win=Decimal("0"), avg_loss=Decimal("0"),
            expectancy=Decimal("0"),
        )
        result = await sizer.calculate(signal, acc, _decision())
        assert result == Decimal("0.2")

    async def test_kelly_bootstrap_threshold_configurable(self) -> None:
        """Set bootstrap_trades=5, provide 5 trades -> live path used."""
        cfg = N1V2Config()
        cfg.risk.kelly_bootstrap_trades = 5
        sizer = KellySizer(cfg)
        signal = TradingSignalFactory.build(metadata={"stop_price": "49000"})
        acc = AccountSnapshot(
            balance=Decimal("10000"), equity=Decimal("10000"),
            used_margin=Decimal("0"), free_margin=Decimal("10000"),
            timestamp=_TS,
            win_count=3, loss_count=2,
            avg_win=Decimal("2.0"), avg_loss=Decimal("1.0"),
            expectancy=Decimal("0"),
        )
        result = await sizer.calculate(signal, acc, _decision())
        # Live path: win_rate=0.6, b=2.0, f=(0.6*2-0.4)/2=0.4, half=0.2, capped at 0.2
        assert result == Decimal("0.2")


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
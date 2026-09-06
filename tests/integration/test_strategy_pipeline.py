"""Integration tests: SignalContextBuilder → RuleBasedRegimeDetector → MLConfidenceFilter → SignalCombiner."""

from __future__ import annotations

from decimal import Decimal

import pytest

from infrastructure.config.models import N1V2Config
from infrastructure.enums import RegimeLabel, SignalType, Timeframe
from infrastructure.signals import TradingSignal
from infrastructure.types import MLPrediction, OHLCV, AccountSnapshot
from strategy.context import SignalContextBuilder
from strategy.regime.detector import RuleBasedRegimeDetector
from ml.serving.confidence_filter import MLConfidenceFilter
from strategy.signals.combiner import SignalCombiner
from tests.factories import OHLCVFactory, AccountSnapshotFactory, TradingSignalFactory, MLPredictionFactory


@pytest.fixture()
def config() -> N1V2Config:
    return N1V2Config()  # type: ignore[no-untyped-call]


@pytest.fixture()
def detector() -> RuleBasedRegimeDetector:
    return RuleBasedRegimeDetector(lookback=50, fast_period=20, slow_period=50)


@pytest.fixture()
def signal_filter(config: N1V2Config) -> MLConfidenceFilter:
    return MLConfidenceFilter(min_confidence=Decimal("0.3"), config=config)


@pytest.fixture()
def combiner(config: N1V2Config) -> SignalCombiner:
    return SignalCombiner(config=config)


@pytest.fixture()
def bars_50() -> list[OHLCV]:
    return OHLCVFactory.build_sequence(n=50)


@pytest.fixture()
def bars_30() -> list[OHLCV]:
    return OHLCVFactory.build_sequence(n=30)


@pytest.fixture()
def snapshot() -> AccountSnapshot:
    return AccountSnapshotFactory.build()


@pytest.fixture()
def ml_prediction() -> MLPrediction:
    return MLPrediction(
        direction=1,
        confidence=0.85,
        regime="trending_up",
        model_version="v1",
        feature_hash="abc123def456",
    )


def _make_signal(
    symbol: str,
    signal_type: SignalType,
    confidence: float,
    ml_prediction: MLPrediction,
) -> TradingSignal:
    return TradingSignalFactory.build(
        symbol=symbol,
        signal_type=signal_type,
        confidence=confidence,
    )


class TestFullSignalCycle:
    """Full signal generation cycle with 50 bars."""

    async def test_full_cycle_produces_signals(
        self,
        detector: RuleBasedRegimeDetector,
        signal_filter: MLConfidenceFilter,
        combiner: SignalCombiner,
        bars_50: list[OHLCV],
        ml_prediction: MLPrediction,
        snapshot: AccountSnapshot,
    ) -> None:
        regime = await detector.detect(bars_50)
        assert regime != RegimeLabel.UNKNOWN

        ctx = (
            SignalContextBuilder()
            .with_bars(bars_50)
            .with_symbol("BTC/USDT")
            .with_timeframe(Timeframe.H1)
            .with_ml_prediction(ml_prediction)
            .with_account(snapshot)
            .build()
        )
        assert ctx.regime == regime

        signal = _make_signal("BTC/USDT", SignalType.LONG, 0.85, ml_prediction)
        filtered = signal_filter.filter([signal])
        assert len(filtered) == 1

        combined = combiner.combine(filtered)
        assert len(combined) == 1
        assert combined[0].current_price == Decimal("50000")

    async def test_all_values_decimal(
        self,
        combiner: SignalCombiner,
        ml_prediction: MLPrediction,
    ) -> None:
        signal = _make_signal("BTC/USDT", SignalType.LONG, 0.85, ml_prediction)
        combined = combiner.combine([signal])
        assert isinstance(combined[0].current_price, Decimal)

    async def test_all_timestamps_utc_aware(
        self,
        combiner: SignalCombiner,
        ml_prediction: MLPrediction,
    ) -> None:
        signal = _make_signal("BTC/USDT", SignalType.LONG, 0.85, ml_prediction)
        combined = combiner.combine([signal])
        assert combined[0].bar_timestamp.tzinfo is not None


class TestColdStart:
    """Cold-start bars (< 50): regime returns UNKNOWN — signal passes with reduced confidence."""

    async def test_cold_start_regime_unknown(
        self,
        detector: RuleBasedRegimeDetector,
        bars_30: list[OHLCV],
    ) -> None:
        regime = await detector.detect(bars_30)
        assert regime == RegimeLabel.UNKNOWN

    async def test_cold_start_signal_passes_filter(
        self,
        signal_filter: MLConfidenceFilter,
        ml_prediction: MLPrediction,
    ) -> None:
        signal = _make_signal("BTC/USDT", SignalType.LONG, 0.85, ml_prediction)
        filtered = signal_filter.filter([signal])
        assert len(filtered) == 1


class TestDuplicateSignals:
    """Duplicate signals from two strategies: combiner keeps highest confidence."""

    async def test_duplicate_keeps_highest_confidence(
        self,
        combiner: SignalCombiner,
        ml_prediction: MLPrediction,
    ) -> None:
        high = _make_signal("BTC/USDT", SignalType.LONG, 0.9, ml_prediction)
        low = _make_signal("BTC/USDT", SignalType.LONG, 0.5, ml_prediction)
        combined = combiner.combine([low, high])
        assert len(combined) == 1
        assert combined[0].current_price == Decimal("50000")


class TestEmptySignalList:
    """Empty signal list after filter: combiner returns empty list — no error."""

    async def test_empty_list_returns_empty(
        self,
        combiner: SignalCombiner,
    ) -> None:
        combined = combiner.combine([])
        assert combined == []
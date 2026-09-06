from __future__ import annotations

from decimal import Decimal

import pytest

from dataclasses import replace as dataclass_replace

from infrastructure.config.models import N1V2Config
from infrastructure.enums import SignalType, SignalStrength
from infrastructure.exceptions import StrategyError
from infrastructure.signals import TradingSignal
from infrastructure.types import MLPrediction
from ml.serving.confidence_filter import MLConfidenceFilter
from tests.factories import TradingSignalFactory


class TestMLConfidenceFilter:
    @pytest.fixture
    def config(self) -> N1V2Config:
        return N1V2Config()

    def test_signal_with_sufficient_confidence_and_direction_passes(
        self, config: N1V2Config,
    ) -> None:
        filter = MLConfidenceFilter(min_confidence=Decimal("0.5"), config=config)
        signal = TradingSignalFactory.build(confidence=0.8, signal_type=SignalType.LONG)
        result = filter.filter([signal])
        assert len(result) == 1
        assert result[0] == signal

    def test_signal_with_low_confidence_dropped(self, config: N1V2Config) -> None:
        filter = MLConfidenceFilter(min_confidence=Decimal("0.5"), config=config)
        signal = TradingSignalFactory.build(confidence=0.3, signal_type=SignalType.LONG)
        result = filter.filter([signal])
        assert result == []

    def test_signal_with_direction_zero_is_filtered(self, config: N1V2Config) -> None:
        filter = MLConfidenceFilter(min_confidence=Decimal("0.5"), config=config)
        signal = TradingSignalFactory.build(confidence=0.9, signal_type=SignalType.LONG)
        ml = MLPrediction(direction=0, confidence=0.9, regime="trending_up", model_version="v1", feature_hash="abc")
        signal = dataclass_replace(signal, metadata={"ml_prediction": ml})
        result = filter.filter([signal])
        assert len(result) == 0

    def test_missing_ml_prediction_raises(self, config: N1V2Config) -> None:
        filter = MLConfidenceFilter(min_confidence=Decimal("0.5"), config=config)
        signal = TradingSignalFactory.build()
        # Bypass frozen check to strip ml_prediction from metadata
        object.__setattr__(signal, "metadata", {})
        with pytest.raises(StrategyError, match="ml_prediction"):
            filter.filter([signal])

    def test_multiple_signals_only_qualifying_returned(self, config: N1V2Config) -> None:
        filter = MLConfidenceFilter(min_confidence=Decimal("0.5"), config=config)
        good = TradingSignalFactory.build(
            confidence=0.9, signal_type=SignalType.LONG, symbol="BTC/USDT",
        )
        bad = TradingSignalFactory.build(
            confidence=0.1, signal_type=SignalType.LONG, symbol="ETH/USDT",
        )
        result = filter.filter([good, bad])
        assert len(result) == 1
        assert result[0].symbol == "BTC/USDT"

    # NOTE: The ``DIAG_signal_dropped_ml_confidence`` log call in
    # ``ml/serving/confidence_filter.py`` (around the ``continue`` for low-confidence
    # signals) is intentionally commented out — the filter drops silently in
    # production. The previous ``test_dropped_signals_logged_at_debug`` asserted
    # a ``signal_dropped`` event with a ``confidence`` key that the code never
    # emits, so it has been removed (see live-plan notes on the DIAG_ log
    # rollout being deferred to ``logger.info`` after the zero-size investigation).

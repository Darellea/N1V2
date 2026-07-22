from __future__ import annotations

import pytest

from infrastructure.config.models import N1V2Config
from infrastructure.enums import SignalType
from strategy.signals.combiner import SignalCombiner
from tests.factories import TradingSignalFactory


class TestSignalCombiner:
    @pytest.fixture
    def combiner(self) -> SignalCombiner:
        return SignalCombiner(N1V2Config())

    def test_duplicate_symbol_signal_type_highest_blended_confidence_kept(
        self, combiner: SignalCombiner,
    ) -> None:
        low_conf = TradingSignalFactory.build(
            symbol="BTC/USDT",
            signal_type=SignalType.LONG,
            blended_confidence=0.3,
        )
        high_conf = TradingSignalFactory.build(
            symbol="BTC/USDT",
            signal_type=SignalType.LONG,
            blended_confidence=0.9,
        )
        result = combiner.combine([low_conf, high_conf])
        assert len(result) == 1
        assert result[0].idempotency_key == high_conf.idempotency_key

    def test_blended_confidence_overrides_ml_raw_confidence(
        self, combiner: SignalCombiner,
    ) -> None:
        a = TradingSignalFactory.build(
            symbol="BTC/USDT",
            signal_type=SignalType.LONG,
            confidence=0.9,
            blended_confidence=0.3,
        )
        b = TradingSignalFactory.build(
            symbol="BTC/USDT",
            signal_type=SignalType.LONG,
            confidence=0.1,
            blended_confidence=0.8,
        )
        result = combiner.combine([a, b])
        assert len(result) == 1
        assert result[0].idempotency_key == b.idempotency_key

    def test_output_sorted_by_confidence_descending(
        self, combiner: SignalCombiner,
    ) -> None:
        signals = [
            TradingSignalFactory.build(symbol="A/USDT", blended_confidence=0.3),
            TradingSignalFactory.build(symbol="B/USDT", blended_confidence=0.9),
            TradingSignalFactory.build(symbol="C/USDT", blended_confidence=0.6),
        ]
        result = combiner.combine(signals)
        confidences = [
            SignalCombiner._extract_confidence(s)
            for s in result
        ]
        assert confidences == sorted(confidences, reverse=True)

    def test_output_capped_at_max_signals_per_cycle(
        self, combiner: SignalCombiner,
    ) -> None:
        signals = [
            TradingSignalFactory.build(symbol=f"PAIR/{i:03d}/USDT", confidence=0.9)
            for i in range(20)
        ]
        result = combiner.combine(signals)
        # Default max_signals_per_cycle = 10
        assert len(result) == 10

    def test_input_signals_not_mutated(
        self, combiner: SignalCombiner,
    ) -> None:
        original = [TradingSignalFactory.build(symbol="BTC/USDT")]
        copy_before = original[0]
        result = combiner.combine(original)
        assert len(original) == 1
        assert original[0] == copy_before
        assert result is not original  # different list

    def test_empty_input_returns_empty_list(
        self, combiner: SignalCombiner,
    ) -> None:
        result = combiner.combine([])
        assert result == []

    def test_single_signal_passes_through_unchanged(
        self, combiner: SignalCombiner,
    ) -> None:
        signal = TradingSignalFactory.build()
        result = combiner.combine([signal])
        assert len(result) == 1
        assert result[0] == signal
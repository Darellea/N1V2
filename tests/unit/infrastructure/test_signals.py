from __future__ import annotations

import hashlib
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal

import pytest
from dataclasses import FrozenInstanceError

from infrastructure.enums import SignalStrength, SignalType, Timeframe
from infrastructure.signals import TradingSignal
from tests.factories import MLPredictionFactory


class TestTradingSignal:
    def test_construction_with_all_required_fields(self) -> None:
        bar_ts = datetime(2024, 1, 1, tzinfo=timezone.utc)
        created_ts = datetime(2024, 1, 1, 0, 0, 1, tzinfo=timezone.utc)
        raw = f"strat-001|BTC/USDT|{SignalType.LONG.name}|{bar_ts.isoformat()}"
        key = hashlib.sha256(raw.encode()).hexdigest()
        ml = MLPredictionFactory.build()

        signal = TradingSignal(
            symbol="BTC/USDT",
            timeframe=Timeframe.H1,
            signal_type=SignalType.LONG,
            strength=SignalStrength.STRONG,
            bar_timestamp=bar_ts,
            created_at=created_ts,
            strategy_id="strat-001",
            idempotency_key=key,
            amount=Decimal("0.01"),
            current_price=Decimal("50000"),
            metadata={"ml_prediction": ml},
        )
        assert signal.symbol == "BTC/USDT"
        assert signal.signal_type == SignalType.LONG
        assert signal.idempotency_key == key

    def test_idempotency_key_computed_correctly(self) -> None:
        bar_ts = datetime(2024, 1, 1, tzinfo=timezone.utc)
        raw = f"strat-001|BTC/USDT|{SignalType.LONG.name}|{bar_ts.isoformat()}"
        expected = hashlib.sha256(raw.encode()).hexdigest()
        computed = TradingSignal.generate_idempotency_key(
            symbol="BTC/USDT",
            timeframe=Timeframe.H1,
            bar_timestamp=bar_ts,
            signal_type=SignalType.LONG,
            strategy_id="strat-001",
        )
        assert computed == expected

    def test_missing_ml_prediction_raises(self) -> None:
        bar_ts = datetime(2024, 1, 1, tzinfo=timezone.utc)
        created_ts = datetime(2024, 1, 1, 0, 0, 1, tzinfo=timezone.utc)
        raw = f"strat-001|BTC/USDT|{SignalType.LONG.name}|{bar_ts.isoformat()}"
        key = hashlib.sha256(raw.encode()).hexdigest()

        with pytest.raises(ValueError, match="ml_prediction"):
            TradingSignal(
                symbol="BTC/USDT",
                timeframe=Timeframe.H1,
                signal_type=SignalType.LONG,
                strength=SignalStrength.STRONG,
                bar_timestamp=bar_ts,
                created_at=created_ts,
                strategy_id="strat-001",
                idempotency_key=key,
                amount=Decimal("0.01"),
                current_price=Decimal("50000"),
                metadata={},
            )

    def test_frozen_prevents_direct_assignment(self) -> None:
        bar_ts = datetime(2024, 1, 1, tzinfo=timezone.utc)
        created_ts = datetime(2024, 1, 1, 0, 0, 1, tzinfo=timezone.utc)
        raw = f"strat-001|BTC/USDT|{SignalType.LONG.name}|{bar_ts.isoformat()}"
        key = hashlib.sha256(raw.encode()).hexdigest()
        ml = MLPredictionFactory.build()

        signal = TradingSignal(
            symbol="BTC/USDT",
            timeframe=Timeframe.H1,
            signal_type=SignalType.LONG,
            strength=SignalStrength.STRONG,
            bar_timestamp=bar_ts,
            created_at=created_ts,
            strategy_id="strat-001",
            idempotency_key=key,
            amount=Decimal("0.01"),
            current_price=Decimal("50000"),
            metadata={"ml_prediction": ml},
        )
        with pytest.raises(FrozenInstanceError):
            signal.symbol = "ETH/USDT"

    def test_dataclasses_replace_produces_correct_copy(self) -> None:
        bar_ts = datetime(2024, 1, 1, tzinfo=timezone.utc)
        created_ts = datetime(2024, 1, 1, 0, 0, 1, tzinfo=timezone.utc)
        raw = f"strat-001|BTC/USDT|{SignalType.LONG.name}|{bar_ts.isoformat()}"
        key = hashlib.sha256(raw.encode()).hexdigest()
        ml = MLPredictionFactory.build()

        signal = TradingSignal(
            symbol="BTC/USDT",
            timeframe=Timeframe.H1,
            signal_type=SignalType.LONG,
            strength=SignalStrength.STRONG,
            bar_timestamp=bar_ts,
            created_at=created_ts,
            strategy_id="strat-001",
            idempotency_key=key,
            amount=Decimal("0.01"),
            current_price=Decimal("50000"),
            metadata={"ml_prediction": ml},
        )
        modified = replace(signal, amount=Decimal("0.02"))
        assert modified.amount == Decimal("0.02")
        assert modified.symbol == "BTC/USDT"
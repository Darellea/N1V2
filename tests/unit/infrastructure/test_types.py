from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import pytest

from infrastructure.enums import Timeframe, TradingMode
from infrastructure.types import AccountSnapshot, ExecutionReport, MLPrediction, OHLCV


class TestOHLCV:
    def test_construction_with_valid_fields(self) -> None:
        ohlcv = OHLCV(
            symbol="BTC/USDT",
            timeframe=Timeframe.H1,
            timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
            open=Decimal("50000"),
            high=Decimal("50500"),
            low=Decimal("49500"),
            close=Decimal("50200"),
            volume=Decimal("100"),
        )
        assert ohlcv.symbol == "BTC/USDT"
        assert ohlcv.timeframe == Timeframe.H1
        assert ohlcv.open == Decimal("50000")

    def test_open_zero_rejected(self) -> None:
        with pytest.raises(ValueError, match="open must be > 0"):
            OHLCV(
                symbol="BTC/USDT",
                timeframe=Timeframe.H1,
                timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
                open=Decimal("0"),
                high=Decimal("50500"),
                low=Decimal("49500"),
                close=Decimal("50200"),
                volume=Decimal("100"),
            )

    def test_open_negative_rejected(self) -> None:
        with pytest.raises(ValueError, match="open must be > 0"):
            OHLCV(
                symbol="BTC/USDT",
                timeframe=Timeframe.H1,
                timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
                open=Decimal("-1"),
                high=Decimal("50500"),
                low=Decimal("49500"),
                close=Decimal("50200"),
                volume=Decimal("100"),
            )

    def test_high_zero_rejected(self) -> None:
        with pytest.raises(ValueError, match="high must be > 0"):
            OHLCV(
                symbol="BTC/USDT",
                timeframe=Timeframe.H1,
                timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
                open=Decimal("50000"),
                high=Decimal("0"),
                low=Decimal("49500"),
                close=Decimal("50200"),
                volume=Decimal("100"),
            )

    def test_low_zero_rejected(self) -> None:
        with pytest.raises(ValueError, match="low must be > 0"):
            OHLCV(
                symbol="BTC/USDT",
                timeframe=Timeframe.H1,
                timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
                open=Decimal("50000"),
                high=Decimal("50500"),
                low=Decimal("0"),
                close=Decimal("50200"),
                volume=Decimal("100"),
            )

    def test_close_zero_rejected(self) -> None:
        with pytest.raises(ValueError, match="close must be > 0"):
            OHLCV(
                symbol="BTC/USDT",
                timeframe=Timeframe.H1,
                timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
                open=Decimal("50000"),
                high=Decimal("50500"),
                low=Decimal("49500"),
                close=Decimal("0"),
                volume=Decimal("100"),
            )

    def test_volume_zero_accepted(self) -> None:
        ohlcv = OHLCV(
            symbol="BTC/USDT",
            timeframe=Timeframe.H1,
            timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
            open=Decimal("50000"),
            high=Decimal("50500"),
            low=Decimal("49500"),
            close=Decimal("50200"),
            volume=Decimal("0"),
        )
        assert ohlcv.volume == Decimal("0")

    def test_volume_negative_rejected(self) -> None:
        with pytest.raises(ValueError, match="volume must be >= 0"):
            OHLCV(
                symbol="BTC/USDT",
                timeframe=Timeframe.H1,
                timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
                open=Decimal("50000"),
                high=Decimal("50500"),
                low=Decimal("49500"),
                close=Decimal("50200"),
                volume=Decimal("-1"),
            )

    def test_symbol_empty_rejected(self) -> None:
        with pytest.raises(ValueError, match="symbol must be non-empty"):
            OHLCV(
                symbol="",
                timeframe=Timeframe.H1,
                timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
                open=Decimal("50000"),
                high=Decimal("50500"),
                low=Decimal("49500"),
                close=Decimal("50200"),
                volume=Decimal("100"),
            )


class TestMLPrediction:
    def test_from_dict_roundtrip(self) -> None:
        data = {
            "direction": 1,
            "confidence": 0.85,
            "regime": "trending_up",
            "model_version": "v2",
            "feature_hash": "abc123",
        }
        pred = MLPrediction.from_dict(data)
        assert pred.direction == 1
        assert pred.confidence == 0.85
        assert pred.regime == "trending_up"
        assert pred.model_version == "v2"
        assert pred.feature_hash == "abc123"

        exported = pred.to_dict()
        assert exported == {
            "direction": 1,
            "confidence": 0.85,
            "regime": "trending_up",
            "model_version": "v2",
            "feature_hash": "abc123",
        }

    def test_from_dict_invalid_direction_raises(self) -> None:
        with pytest.raises(ValueError, match="direction"):
            MLPrediction.from_dict({
                "direction": 2,
                "confidence": 0.5,
                "regime": "trending_up",
                "model_version": "v1",
                "feature_hash": "abc",
            })

    def test_from_dict_confidence_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError, match="confidence"):
            MLPrediction.from_dict({
                "direction": 1,
                "confidence": 1.5,
                "regime": "trending_up",
                "model_version": "v1",
                "feature_hash": "abc",
            })

    def test_from_dict_missing_feature_hash_raises(self) -> None:
        with pytest.raises(ValueError, match="feature_hash"):
            MLPrediction.from_dict({
                "direction": 1,
                "confidence": 0.5,
                "regime": "trending_up",
                "model_version": "v1",
            })

    def test_to_dict_returns_json_native_types(self) -> None:
        pred = MLPrediction(
            direction=-1,
            confidence=0.9,
            regime="ranging",
            model_version="v1",
            feature_hash="xyz789",
        )
        d = pred.to_dict()
        assert isinstance(d["direction"], int)
        assert isinstance(d["confidence"], float)
        assert isinstance(d["regime"], str)
        assert isinstance(d["model_version"], str)
        assert isinstance(d["feature_hash"], str)
        assert "Decimal" not in type(d["confidence"]).__name__


class TestAccountSnapshot:
    def test_construction(self) -> None:
        snap = AccountSnapshot(
            balance=Decimal("15000"),
            equity=Decimal("16000"),
            used_margin=Decimal("1000"),
            free_margin=Decimal("15000"),
            timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
        )
        assert snap.equity == Decimal("16000")
        assert snap.balance == Decimal("15000")


class TestExecutionReport:
    def test_construction_with_side_field(self) -> None:
        report = ExecutionReport(
            order_id="ord-001",
            signal_idempotency_key="sig-001",
            symbol="BTC/USDT",
            side="BUY",
            filled_quantity=Decimal("0.01"),
            filled_price=Decimal("50000"),
            fee=Decimal("10"),
            timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
            mode=TradingMode.PAPER,
        )
        assert report.side == "BUY"
        assert report.symbol == "BTC/USDT"
        assert report.filled_quantity == Decimal("0.01")
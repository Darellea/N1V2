from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from infrastructure.enums import RegimeLabel, SignalStrength, SignalType, Timeframe, TradingMode
from infrastructure.types import (
    AccountSnapshot,
    ExecutionReport,
    MLPrediction,
    OHLCV,
    SignalContext,
)
from strategy.context import SignalContextBuilder


# ---------------------------------------------------------------------------
# OHLCVFactory
# ---------------------------------------------------------------------------


class OHLCVFactory:
    """Deterministic OHLCV bar factory."""

    _base_timestamp = datetime(2024, 1, 1, tzinfo=timezone.utc)

    @staticmethod
    def build(
        symbol: str = "BTC/USDT",
        timeframe: str = "1h",
        offset_hours: int = 0,
    ) -> OHLCV:
        ts = OHLCVFactory._base_timestamp.replace(hour=0, minute=0) + __import__(
            "datetime"
        ).timedelta(hours=offset_hours)
        return OHLCV(
            symbol=symbol,
            timeframe=Timeframe(timeframe),
            timestamp=ts,
            open=Decimal("50000"),
            high=Decimal("50500"),
            low=Decimal("49500"),
            close=Decimal("50200"),
            volume=Decimal("100"),
        )

    @staticmethod
    def build_sequence(
        n: int = 50,
        symbol: str = "BTC/USDT",
        timeframe: str = "1h",
    ) -> list[OHLCV]:
        import random

        rng = random.Random(42)
        bars: list[OHLCV] = []
        close = Decimal("50000")
        for i in range(n):
            ts = OHLCVFactory._base_timestamp.replace(hour=0, minute=0) + __import__(
                "datetime"
            ).timedelta(hours=i)
            change = Decimal(str(round(rng.uniform(-200, 200), 2)))
            close += change
            if close < Decimal("10000"):
                close = Decimal("10000")
            high = close + Decimal("200")
            low = close - Decimal("200")
            bars.append(
                OHLCV(
                    symbol=symbol,
                    timeframe=Timeframe(timeframe),
                    timestamp=ts,
                    open=close - Decimal("50"),
                    high=high,
                    low=low,
                    close=close,
                    volume=Decimal("100"),
                )
            )
        return bars


# ---------------------------------------------------------------------------
# MLPredictionFactory
# ---------------------------------------------------------------------------


class MLPredictionFactory:
    """Deterministic ML prediction factory."""

    @staticmethod
    def build(
        direction: int = 1,
        confidence: float = 0.75,
        regime: str = "trending_up",
    ) -> MLPrediction:
        return MLPrediction(
            direction=direction,
            confidence=confidence,
            regime=regime,
            model_version="v1.0",
            feature_hash="a1b2c3d4e5f6",
        )


# ---------------------------------------------------------------------------
# AccountSnapshotFactory
# ---------------------------------------------------------------------------


class AccountSnapshotFactory:
    """Deterministic account snapshot factory."""

    @staticmethod
    def build(
        equity: Decimal = Decimal("10000"),
        cash: Decimal = Decimal("10000"),
    ) -> AccountSnapshot:
        return AccountSnapshot(
            balance=cash,
            equity=equity,
            used_margin=Decimal("0"),
            free_margin=equity,
            timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
        )


# ---------------------------------------------------------------------------
# ExecutionReportFactory
# ---------------------------------------------------------------------------


class ExecutionReportFactory:
    """Deterministic execution report factory."""

    @staticmethod
    def build(
        symbol: str = "BTC/USDT",
        side: str = "BUY",
    ) -> ExecutionReport:
        return ExecutionReport(
            order_id="ord-001",
            signal_idempotency_key="sig-key-001",
            symbol=symbol,
            side=side,
            filled_quantity=Decimal("0.01"),
            filled_price=Decimal("50000"),
            fee=Decimal("10"),
            timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
            mode=TradingMode.PAPER,
        )


# ---------------------------------------------------------------------------
# TradingSignalFactory
# ---------------------------------------------------------------------------


class TradingSignalFactory:
    """Deterministic trading signal factory."""

    @staticmethod
    def _make_idempotency_key(
        strategy_id: str,
        symbol: str,
        signal_type: SignalType,
        bar_timestamp: datetime,
    ) -> str:
        raw = f"{strategy_id}|{symbol}|{signal_type.name}|{bar_timestamp.isoformat()}"
        return hashlib.sha256(raw.encode()).hexdigest()

    @staticmethod
    def build(
        symbol: str = "BTC/USDT",
        signal_type: SignalType = SignalType.LONG,
        confidence: float = 0.75,
        blended_confidence: float | None = None,
        include_ml: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> "TradingSignal":
        from infrastructure.signals import TradingSignal

        bar_ts = datetime(2024, 1, 1, tzinfo=timezone.utc)
        created_ts = datetime(2024, 1, 1, 0, 0, 1, tzinfo=timezone.utc)

        default_metadata: dict[str, Any] = {}
        if include_ml:
            ml = MLPredictionFactory.build(confidence=confidence)
            default_metadata["ml_prediction"] = ml.to_dict()
        if blended_confidence is not None:
            default_metadata["blended_confidence"] = str(blended_confidence)
        if metadata is not None:
            # Merge caller metadata with defaults; caller's keys override
            merged = default_metadata.copy()
            merged.update(metadata)
            metadata = merged
        else:
            metadata = default_metadata

        key = TradingSignalFactory._make_idempotency_key(
            strategy_id="strat-001",
            symbol=symbol,
            signal_type=signal_type,
            bar_timestamp=bar_ts,
        )

        return TradingSignal(
            symbol=symbol,
            timeframe=Timeframe.H1,
            signal_type=signal_type,
            strength=SignalStrength.STRONG,
            bar_timestamp=bar_ts,
            created_at=created_ts,
            strategy_id="strat-001",
            idempotency_key=key,
            amount=Decimal("0.01"),
            current_price=Decimal("50000"),
            metadata=metadata,
        )


# ---------------------------------------------------------------------------
# SignalContextFactory
# ---------------------------------------------------------------------------


@dataclass
class SignalContextFactory:
    """Deterministic SignalContext builder wrapping SignalContextBuilder."""

    @staticmethod
    def build(
        symbol: str = "BTC/USDT",
        timeframe: Timeframe = Timeframe.H1,
    ) -> SignalContext:
        bars = OHLCVFactory.build_sequence(n=5, symbol=symbol, timeframe=timeframe.value)
        ml = MLPredictionFactory.build()
        account = AccountSnapshotFactory.build()
        return (
            SignalContextBuilder()
            .with_symbol(symbol)
            .with_timeframe(timeframe)
            .with_bars(bars)
            .with_ml_prediction(ml)
            .with_account(account)
            .build()
        )
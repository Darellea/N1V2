"""Shared primitive dataclasses for the N1V2 cryptocurrency trading framework.

This module defines the canonical set of frozen dataclasses used across all
layer boundaries.  It has a single internal dependency on
`infrastructure.enums` and must remain importable in isolation.

Exported types:
    - OHLCV
    - SignalContext
    - RiskDecision
    - StopLevels
    - AccountSnapshot
    - ExecutionReport
    - MLPrediction
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from infrastructure.enums import RegimeLabel, Timeframe, TradingMode


@dataclass(frozen=True)
class OHLCV:
    """A single candlestick / bar."""

    symbol: str
    timeframe: Timeframe
    timestamp: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal

    def __post_init__(self) -> None:
        if self.timestamp.tzinfo is None:
            raise ValueError("OHLCV.timestamp must be timezone-aware (UTC)")
        if self.high < self.low:
            raise ValueError("OHLCV.high must be >= low")
        if self.high < self.open:
            raise ValueError("OHLCV.high must be >= open")
        if self.high < self.close:
            raise ValueError("OHLCV.high must be >= close")
        if self.low > self.open:
            raise ValueError("OHLCV.low must be <= open")
        if self.low > self.close:
            raise ValueError("OHLCV.low must be <= close")


@dataclass(frozen=True)
class AccountSnapshot:
    """Point-in-time account state."""

    balance: Decimal
    equity: Decimal
    used_margin: Decimal
    free_margin: Decimal
    timestamp: datetime

    def __post_init__(self) -> None:
        if self.timestamp.tzinfo is None:
            raise ValueError("AccountSnapshot.timestamp must be timezone-aware (UTC)")


@dataclass(frozen=True)
class SignalContext:
    """Immutable context passed to strategy signal generation."""

    bars: tuple[OHLCV, ...]
    account: AccountSnapshot
    regime: RegimeLabel
    correlation_id: str

    def __post_init__(self) -> None:
        if not self.bars:
            raise ValueError("SignalContext.bars must be non-empty")


@dataclass(frozen=True)
class RiskDecision:
    """Outcome of risk-layer evaluation."""

    approved: bool
    reason: str
    max_position_size: Decimal
    risk_score: float

    def __post_init__(self) -> None:
        if not (0.0 <= self.risk_score <= 1.0):
            raise ValueError("RiskDecision.risk_score must be in [0.0, 1.0]")


@dataclass(frozen=True)
class StopLevels:
    """Stop-loss and take-profit prices computed by the risk layer."""

    stop_loss: Decimal
    take_profit: Decimal
    trailing_stop: Decimal | None = None

    def __post_init__(self) -> None:
        if self.stop_loss <= Decimal("0"):
            raise ValueError("StopLevels.stop_loss must be > 0")
        if self.take_profit <= Decimal("0"):
            raise ValueError("StopLevels.take_profit must be > 0")


@dataclass(frozen=True)
class ExecutionReport:
    """Immutable record of a filled or partially-filled order."""

    order_id: str
    signal_idempotency_key: str
    symbol: str
    filled_quantity: Decimal
    filled_price: Decimal
    fee: Decimal
    timestamp: datetime
    mode: TradingMode
    status: str = "FILLED"

    def __post_init__(self) -> None:
        if self.timestamp.tzinfo is None:
            raise ValueError("ExecutionReport.timestamp must be timezone-aware (UTC)")


@dataclass(frozen=True)
class MLPrediction:
    """Machine-learning inference result embedded in TradingSignal metadata."""

    direction: int
    confidence: float
    regime: str
    model_version: str
    feature_hash: str

    def __post_init__(self) -> None:
        if self.direction not in {-1, 0, 1}:
            raise ValueError("MLPrediction.direction must be -1, 0, or 1")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError("MLPrediction.confidence must be in [0.0, 1.0]")
        valid_regimes = {member.value for member in RegimeLabel}
        if self.regime not in valid_regimes:
            raise ValueError(
                f"MLPrediction.regime must be a valid RegimeLabel, got {self.regime!r}"
            )

    def to_dict(self) -> dict[str, str | int | float]:
        """Return a JSON-safe dictionary representation."""
        return {
            "direction": self.direction,
            "confidence": self.confidence,
            "regime": self.regime,
            "model_version": self.model_version,
            "feature_hash": self.feature_hash,
        }

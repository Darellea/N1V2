"""Primary data contract for TradingSignal in the N1V2 trading framework.

TradingSignal is the immutable message passed from the strategy layer to
risk and execution.  Every field is validated at construction time.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import Enum
from types import MappingProxyType
from typing import Any

from infrastructure.enums import SignalStrength, SignalType, Timeframe
from infrastructure.types import MarketTime, WallClockTime


def _serialize_value(obj: Any) -> Any:
    """Recursively serialize common infrastructure types."""
    if isinstance(obj, Decimal):
        return str(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, MappingProxyType):
        return {k: _serialize_value(v) for k, v in obj.items()}
    if isinstance(obj, dict):
        return {k: _serialize_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serialize_value(v) for v in obj]
    if isinstance(obj, Enum):
        return obj.value
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _serialize_value(obj.to_dict())
    return obj


@dataclass(frozen=True)
class TradingSignal:
    """Immutable trading signal produced by a strategy."""

    symbol: str
    timeframe: Timeframe
    signal_type: SignalType
    strength: SignalStrength
    bar_timestamp: MarketTime
    created_at: WallClockTime
    strategy_id: str
    idempotency_key: str
    amount: Decimal
    current_price: Decimal
    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        if not self.symbol:
            raise ValueError("TradingSignal.symbol must be non-empty")
        if not self.strategy_id:
            raise ValueError("TradingSignal.strategy_id must be non-empty")
        if self.bar_timestamp.tzinfo is None:
            raise ValueError("TradingSignal.bar_timestamp must be timezone-aware (UTC)")
        if self.created_at.tzinfo is None:
            raise ValueError("TradingSignal.created_at must be timezone-aware (UTC)")

        expected_key = TradingSignal.generate_idempotency_key(
            symbol=self.symbol,
            timeframe=self.timeframe,
            bar_timestamp=self.bar_timestamp,
            signal_type=self.signal_type,
            strategy_id=self.strategy_id,
        )
        if self.idempotency_key != expected_key:
            raise ValueError(
                f"idempotency_key mismatch: provided={self.idempotency_key!r}, "
                f"expected={expected_key!r}"
            )

        if self.current_price <= Decimal("0"):
            raise ValueError("TradingSignal.current_price must be > 0")
        if self.amount <= Decimal("0"):
            raise ValueError("TradingSignal.amount must be > 0")

        if "ml_prediction" not in self.metadata:
            raise ValueError('TradingSignal.metadata must contain "ml_prediction" key')

        object.__setattr__(
            self, "metadata", MappingProxyType(dict(self.metadata))
        )

    @staticmethod
    def generate_idempotency_key(
        symbol: str,
        timeframe: Timeframe,
        bar_timestamp: datetime,
        signal_type: SignalType,
        strategy_id: str,
    ) -> str:
        """Return the SHA-256 hex digest idempotency key for the given parameters."""
        raw = f"{strategy_id}|{symbol}|{signal_type.name}|{bar_timestamp.isoformat()}"
        return hashlib.sha256(raw.encode()).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Return a fully serializable dictionary representation."""
        return {
            "symbol": self.symbol,
            "timeframe": self.timeframe.value,
            "signal_type": self.signal_type.value,
            "strength": self.strength.value,
            "bar_timestamp": self.bar_timestamp.isoformat(),
            "created_at": self.created_at.isoformat(),
            "strategy_id": self.strategy_id,
            "idempotency_key": self.idempotency_key,
            "amount": str(self.amount),
            "current_price": str(self.current_price),
            "metadata": _serialize_value(self.metadata),
        }

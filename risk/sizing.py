from __future__ import annotations

from abc import ABC, abstractmethod
from decimal import Decimal
from math import sqrt

from infrastructure.config.models import N1V2Config
from infrastructure.exceptions import RiskCalculationError
from infrastructure.signals import TradingSignal
from infrastructure.types import AccountSnapshot, RiskDecision

logger = __import__("structlog").get_logger()


class BasePositionSizer(ABC):
    """Abstract base for all position-sizing strategies."""

    def __init__(self, config: N1V2Config) -> None:
        self._config = config

    @abstractmethod
    async def calculate(
        self,
        signal: TradingSignal,
        account: AccountSnapshot,
        decision: RiskDecision,
    ) -> Decimal:
        """Compute the position size in base currency."""
        ...


class KellySizer(BasePositionSizer):
    """Half-Kelly position sizer.

    Sourced from signal metadata keys ``win_rate``, ``avg_win``, ``avg_loss``.
    """

    async def calculate(
        self,
        signal: TradingSignal,
        account: AccountSnapshot,
        decision: RiskDecision,
    ) -> Decimal:
        metadata = signal.metadata
        try:
            win_rate = Decimal(str(metadata["win_rate"]))
            avg_win = Decimal(str(metadata["avg_win"]))
            avg_loss = Decimal(str(metadata["avg_loss"]))
        except KeyError as exc:
            raise RiskCalculationError(
                f"Missing Kelly metadata key: {exc}",
            ) from exc

        q = Decimal("1") - win_rate
        b = avg_win / avg_loss if avg_loss != Decimal("0") else Decimal("0")

        if b <= Decimal("0"):
            return Decimal("0")

        raw_fraction = (win_rate * b - q) / b
        half_kelly = raw_fraction * Decimal("0.5")

        capped = min(half_kelly, self._config.risk.max_position_size_pct)
        return max(capped, Decimal("0"))


class FixedFractionalSizer(BasePositionSizer):
    """Fixed-fractional position sizer.

    risk_amount = equity * risk_per_trade_pct
    position_size = risk_amount / (entry_price - stop_price)
    """

    async def calculate(
        self,
        signal: TradingSignal,
        account: AccountSnapshot,
        decision: RiskDecision,
    ) -> Decimal:
        risk_amount = account.equity * self._config.risk.risk_per_trade_pct
        entry_price = signal.current_price

        # stop_price sourced from signal metadata — spec: "prices from signal"
        stop_price_str: str | None = signal.metadata.get("stop_price")  # type: ignore[assignment]
        if stop_price_str is None:
            raise RiskCalculationError(
                "FixedFractionalSizer requires signal.metadata['stop_price']",
            )
        stop_price = Decimal(str(stop_price_str))

        risk_distance = entry_price - stop_price
        if risk_distance <= Decimal("0"):
            raise RiskCalculationError(
                f"entry_price ({entry_price}) must be > stop_price ({stop_price})",
            )

        position_size = risk_amount / risk_distance
        return max(position_size, Decimal("0"))


class VolatilityAdjustedSizer(FixedFractionalSizer):
    """Volatility-adjusted sizer.

    Base size from FixedFractionalSizer, scaled by target_vol / realized_vol.
    """

    async def calculate(
        self,
        signal: TradingSignal,
        account: AccountSnapshot,
        decision: RiskDecision,
    ) -> Decimal:
        base = await super().calculate(signal, account, decision)

        metadata = signal.metadata
        try:
            recent_returns = metadata["recent_returns"]
        except KeyError as exc:
            raise RiskCalculationError(
                f"Missing VolatilityAdjusted metadata key: {exc}",
            ) from exc

        if not isinstance(recent_returns, (list, tuple)):
            raise RiskCalculationError("recent_returns must be a list of Decimal values")

        if len(recent_returns) < 14:
            raise RiskCalculationError(
                f"recent_returns must have at least 14 values, got {len(recent_returns)}",
            )

        recent_decimals = [Decimal(str(r)) for r in recent_returns]
        mean = sum(recent_decimals) / Decimal(str(len(recent_decimals)))
        variance = sum((r - mean) ** Decimal("2") for r in recent_decimals) / Decimal(
            str(len(recent_decimals)),
        )
        realized_vol = Decimal(str(sqrt(float(variance))))

        target_vol = self._config.risk.target_volatility
        if realized_vol == Decimal("0"):
            return base

        scale = target_vol / realized_vol
        scale = max(Decimal("0.5"), min(scale, Decimal("2.0")))

        return base * scale
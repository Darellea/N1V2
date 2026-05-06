from __future__ import annotations

import sys
from decimal import Decimal
from typing import Protocol, runtime_checkable

if sys.version_info >= (3, 11):
    from typing import Self  # noqa: F401 — marker for runtime_checkable usage
else:
    from typing_extensions import Self  # noqa: F401

from infrastructure.signals import TradingSignal
from infrastructure.types import AccountSnapshot, OHLCV, RiskDecision, StopLevels


@runtime_checkable
class RiskManagerInterface(Protocol):
    """Three-method contract for the risk manager.

    All methods are stateless by design.  Implementations receive all required
    context as parameters.
    """

    async def evaluate(
        self,
        signal: TradingSignal,
        account: AccountSnapshot,
        stops: StopLevels | None = None,
    ) -> RiskDecision:
        """Run pre-trade risk checks.

        Returns a *RiskDecision* indicating whether the trade is approved and
        under what conditions.
        """
        ...

    async def size_position(
        self,
        signal: TradingSignal,
        account: AccountSnapshot,
        decision: RiskDecision,
    ) -> Decimal:
        """Compute the position size for an approved trade.

        Returns the quantity in base currency (e.g. BTC for BTC/USDT).
        """
        ...

    async def compute_stops(
        self,
        signal: TradingSignal,
        bars: list[OHLCV],
    ) -> StopLevels:
        """Compute stop-loss and take-profit levels for a signal."""
        ...


@runtime_checkable
class PositionSizerProtocol(Protocol):
    """Protocol for pluggable position-sizing strategies.

    Implementations are injected into the risk manager at construction time.
    """

    async def calculate(
        self,
        signal: TradingSignal,
        account: AccountSnapshot,
        decision: RiskDecision,
    ) -> Decimal:
        """Return the position size in base currency."""
        ...


@runtime_checkable
class StopCalculatorProtocol(Protocol):
    """Protocol for pluggable stop-level calculators.

    Implementations are injected into the risk manager at construction time.
    """

    async def calculate(
        self,
        signal: TradingSignal,
        bars: list[OHLCV],
    ) -> StopLevels:
        """Return stop-loss / take-profit / trailing-stop levels."""
        ...
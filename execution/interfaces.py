from __future__ import annotations

"""Abstract base contract for execution-layer executors.

All executors (backtest, paper, live) implement ``BaseExecutor``.
The exchange client hierarchy is defined in ``execution/exchange/client.py``.
"""

from abc import ABC, abstractmethod
from decimal import Decimal

from infrastructure.enums import TradingMode
from infrastructure.signals import TradingSignal
from infrastructure.types import ExecutionReport, StopLevels


class BaseExecutor(ABC):
    """Contract for order submission across all trading modes."""

    @abstractmethod
    async def submit_order(
        self,
        signal: TradingSignal,
        size: Decimal,
        stops: StopLevels,
    ) -> ExecutionReport:
        """Submit an order derived from *signal* with a given *size* and *stops*.

        Returns an ``ExecutionReport`` that is final for the order.
        """

    @abstractmethod
    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        """Cancel an open order.

        Returns ``True`` if the order was successfully cancelled.
        Raises ``ExecutionError`` on communication failures.
        """

    @property
    @abstractmethod
    def mode(self) -> TradingMode:
        """Return the trading mode this executor operates in."""

from __future__ import annotations

"""Backtest executor with ATR-based fill simulation.

``BacktestExecutor`` implements ``BaseExecutor`` by delegating order fill
logic to a pluggable ``FillSimulatorProtocol``.
"""

import asyncio
from abc import abstractmethod
from datetime import UTC, datetime
from decimal import Decimal
from enum import Enum
from typing import Protocol, runtime_checkable

from infrastructure.config.models import N1V2Config
from infrastructure.enums import SignalType, TradingMode
from infrastructure.exceptions import ExecutionError
from infrastructure.signals import TradingSignal
from infrastructure.types import ExecutionReport, OHLCV, StopLevels

from execution.interfaces import BaseExecutor


class OrderType(Enum):
    """Order type used for fee computation in backtest fills."""

    MARKET = "market"
    LIMIT = "limit"


# ---------------------------------------------------------------------------
# Fill simulator
# ---------------------------------------------------------------------------


@runtime_checkable
class FillSimulatorProtocol(Protocol):
    """Protocol for pluggable fill-price simulators."""

    @abstractmethod
    def simulate(
        self,
        signal: TradingSignal,
        size: Decimal,
        bars: list[OHLCV],
        order_type: OrderType,
    ) -> tuple[Decimal, Decimal]:
        """Return ``(fill_price, fee)`` for the given signal and bars."""


class DefaultFillSimulator:
    """Default ATR-based fill simulator.

    Fill price is the bar close price plus an ATR(14) slippage component.
    Fee is computed as ``fill_price * size * fee_rate`` where the fee rate
    depends on the order type (taker vs maker).
    """

    def __init__(self, config: N1V2Config) -> None:
        self._config = config

    @staticmethod
    def _compute_atr(bars: list[OHLCV], period: int = 14) -> Decimal:
        """Compute ATR(*period*) from the last ``period + 1`` bars."""
        if len(bars) < period + 1:
            raise ExecutionError(
                f"Need at least {period + 1} bars for ATR({period}), got {len(bars)}",
                retryable=False,
            )

        tail = bars[-(period + 1):]
        tr_values: list[Decimal] = []
        for i in range(1, period + 1):
            prev_close = tail[i - 1].close
            high = tail[i].high
            low = tail[i].low
            tr = max(
                high - low,
                abs(high - prev_close),
                abs(low - prev_close),
            )
            tr_values.append(tr)

        return sum(tr_values) / Decimal(str(period))

    def simulate(
        self,
        signal: TradingSignal,
        size: Decimal,
        bars: list[OHLCV],
        order_type: OrderType,
    ) -> tuple[Decimal, Decimal]:
        if len(bars) < 15:
            raise ExecutionError(
                f"Need at least 15 bars for ATR(14), got {len(bars)}",
                retryable=False,
            )

        close = bars[-1].close
        atr = self._compute_atr(bars)
        slippage = atr * self._config.execution.backtest_slippage_atr_multiplier

        if signal.signal_type is SignalType.LONG:
            fill_price = close + slippage
        else:
            fill_price = close - slippage

        fee_rate = (
            self._config.execution.taker_fee_pct
            if order_type == OrderType.MARKET
            else self._config.execution.maker_fee_pct
        )
        fee = fill_price * size * fee_rate

        return fill_price, fee


# ---------------------------------------------------------------------------
# BacktestExecutor
# ---------------------------------------------------------------------------


class BacktestExecutor(BaseExecutor):
    """Simulated executor that uses a ``FillSimulatorProtocol`` for pricing."""

    def __init__(
        self,
        fill_simulator: FillSimulatorProtocol,
        config: N1V2Config,
    ) -> None:
        self._fill_simulator = fill_simulator
        self._config = config
        self._bars: list[OHLCV] = []

    def set_bars(self, bars: list[OHLCV]) -> None:
        """Set the historical bars used by the fill simulator."""
        self._bars = bars

    async def submit_order(
        self,
        signal: TradingSignal,
        size: Decimal,
        stops: StopLevels,
    ) -> ExecutionReport:
        fill_price, fee = await asyncio.to_thread(
            self._fill_simulator.simulate,
            signal,
            size,
            self._bars,
            OrderType.MARKET,
        )

        side = "BUY" if signal.signal_type is SignalType.LONG else "SELL"
        return ExecutionReport(
            order_id=f"backtest-{signal.idempotency_key[:16]}",
            signal_idempotency_key=signal.idempotency_key,
            symbol=signal.symbol,
            side=side,
            filled_quantity=size,
            filled_price=fill_price,
            fee=fee,
            timestamp=datetime.now(UTC),
            mode=TradingMode.BACKTEST,
        )

    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        """Backtest executor — orders are simulated and immediately filled,
        so cancellation returns False silently."""
        return False

    @property
    def mode(self) -> TradingMode:
        return TradingMode.BACKTEST

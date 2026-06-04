from __future__ import annotations

"""Paper-trading executor with simulated balance, slippage, and fees.

``PaperExecutor`` implements ``BaseExecutor`` with no external exchange dependency.
All fills are priced using ATR-based slippage (same model as ``BacktestExecutor``)
applied to the bar close price, with taker fees deducted from an internal
simulated balance.

.. note::
   ``config.execution.paper_slippage_pct`` is **superseded** by the ATR-based
   model.  It is retained in the config schema for backward compatibility and
   serves as a fallback when fewer than 15 bars are available.
"""

import asyncio
import uuid
from datetime import UTC, datetime
from decimal import Decimal

import structlog

from infrastructure.config.models import N1V2Config
from infrastructure.enums import SignalType, TradingMode
from infrastructure.exceptions import ExecutionError
from infrastructure.signals import TradingSignal
from infrastructure.types import ExecutionReport, OHLCV, StopLevels

from execution.interfaces import BaseExecutor

logger = structlog.get_logger(__name__)


class PaperExecutor(BaseExecutor):
    """Simulated trading executor with virtual balance management."""

    def __init__(self, config: N1V2Config) -> None:
        self._config = config
        self._simulated_balance: Decimal = Decimal(str(config.execution.paper_initial_balance))
        self._lock: asyncio.Lock = asyncio.Lock()
        self._bars: list[OHLCV] = []

    def set_bars(self, bars: list[OHLCV]) -> None:
        """Set the current bar window used for ATR-based slippage computation."""
        self._bars = bars

    @staticmethod
    def _compute_atr(bars: list[OHLCV], period: int = 14) -> Decimal:
        """Compute ATR(*period*) from the last ``period + 1`` bars."""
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

    async def submit_order(
        self,
        signal: TradingSignal,
        size: Decimal,
        stops: StopLevels,
    ) -> ExecutionReport:
        bars = self._bars

        if len(bars) >= 15:
            close = bars[-1].close
            atr = self._compute_atr(bars)
            slippage = atr * self._config.execution.backtest_slippage_atr_multiplier
            if signal.signal_type is SignalType.LONG:
                fill_price = close + slippage
            else:
                fill_price = close - slippage
        else:
            # Fallback: fewer than 15 bars — use fixed percentage model
            # NOTE: paper_slippage_pct is superseded by ATR-based model above
            slippage_pct = Decimal(str(self._config.execution.paper_slippage_pct))
            entry = signal.current_price
            if signal.signal_type is SignalType.LONG:
                fill_price = entry * (Decimal("1") + slippage_pct)
            else:
                fill_price = entry * (Decimal("1") - slippage_pct)

        fee_rate = Decimal(str(self._config.execution.taker_fee_pct))
        fee = fill_price * size * fee_rate

        async with self._lock:
            cost = fill_price * size + fee
            if cost > self._simulated_balance:
                logger.warning(
                    "paper_rejected_insufficient_balance",
                    balance=str(self._simulated_balance),
                    cost=str(cost),
                )
                raise ExecutionError(
                    f"Insufficient paper balance: {self._simulated_balance} < {cost}",
                    retryable=False,
                )
            self._simulated_balance -= cost

        side = "BUY" if signal.signal_type is SignalType.LONG else "SELL"
        report = ExecutionReport(
            order_id=str(uuid.uuid4()),
            signal_idempotency_key=signal.idempotency_key,
            symbol=signal.symbol,
            side=side,
            filled_quantity=size,
            filled_price=fill_price,
            fee=fee,
            timestamp=datetime.now(UTC),
            mode=TradingMode.PAPER,
        )

        logger.info(
            "paper_fill",
            symbol=signal.symbol,
            fill_price=str(fill_price),
            fee=str(fee),
            simulated_balance=str(self._simulated_balance),
        )

        return report

    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        """Paper executor — orders are simulated and immediately filled,
        so cancellation returns False silently."""
        return False

    @property
    def mode(self) -> TradingMode:
        return TradingMode.PAPER

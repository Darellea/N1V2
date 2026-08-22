from __future__ import annotations

"""Backtest executor with deliberately asymmetric entry/exit fill simulation.

**Design asymmetry — entry vs exit fills:**
Entry orders use a next-bar LIMIT fill at the open price with *maker fee*
and *no adverse slippage*.  This simulates a patient limit-order entry that
captures the open of the bar following signal generation (avoiding
look-ahead bias).  Entry is explicitly *not* penalised with slippage or
taker fees because the strategy generates signals on the *current* bar and
entries queue for the *next* bar — there is no way to predict the next
open, so no adverse selection penalty is warranted.

Stop-loss exits use ATR-based adverse slippage with *taker fee* (see
``_evaluate_exits`` in ``BotEngine``).  Take-profit exits fill at the
exact trigger price with *maker fee*.  This asymmetry is intentional:
stop-losses are market orders that suffer adverse selection when liquidity
evaporates during a gap move, while take-profits are effectively limit
orders that fill at a known price level.  Unifying slippage/fee behaviour
between entry and exit would misrepresent either the cost of entry liquidity
(too expensive) or the cost of emergency exits (too cheap).

See also ``core/bot_engine.py::_evaluate_exits``.
"""

import asyncio
from abc import abstractmethod
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from enum import Enum
from typing import Protocol, runtime_checkable

from infrastructure.config.models import N1V2Config
from infrastructure.enums import SignalType, TradingMode
from infrastructure.exceptions import ExecutionError
from infrastructure.signals import TradingSignal
from infrastructure.types import BarIndex, ExecutionReport, OHLCV, StopLevels, WallClockTime

from strategy.indicators import atr as canonical_atr

from execution.interfaces import BaseExecutor


class OrderType(Enum):
    """Order type used for fee computation in backtest fills."""

    MARKET = "market"
    LIMIT = "limit"


# ---------------------------------------------------------------------------
# FillSimulatorProtocol  (unchanged)
# ---------------------------------------------------------------------------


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
        high = [b.high for b in bars]
        low = [b.low for b in bars]
        close_ = [b.close for b in bars]
        atr_values = canonical_atr(high, low, close_, 14)
        atr = atr_values[-1]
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
# Pending order — used for next-bar LIMIT fill to avoid look-ahead bias
# ---------------------------------------------------------------------------


@dataclass
class PendingOrder:
    """An entry LIMIT order queued for fill at the next bar's open.

    ``entry_bar_index`` is the per-symbol bar index at which the strategy
    actually GENERATED the signal, captured at ``submit_order`` time.  The
    LIMIT fill itself only happens at a later bar's open via
    ``process_pending`` (usually the very next bar, but later if the symbol
    has missing/mid-window gap bars, since pending orders are only drained on
    existing timestamps).  Retaining the *signal* bar index here — rather than
    the *fill* bar index — is what lets ``Position.entry_bar_index`` record
    the signal bar (leakage-safe for downstream ML feature recomputation)
    regardless of how many bars later the order actually filled.
    """

    signal: TradingSignal
    size: Decimal
    stops: StopLevels
    entry_bar_index: BarIndex


# ---------------------------------------------------------------------------
# BacktestExecutor
# ---------------------------------------------------------------------------


class BacktestExecutor(BaseExecutor):
    """Simulated executor that uses a ``FillSimulatorProtocol`` for pricing.

    Entry orders use next-bar LIMIT fill to avoid look-ahead bias.
    The order is queued as pending on ``submit_order()`` and filled at
    the following bar's open when ``process_pending()`` is called.
    """

    def __init__(
        self,
        fill_simulator: FillSimulatorProtocol,
        config: N1V2Config,
    ) -> None:
        self._fill_simulator = fill_simulator
        self._config = config
        self._bars: list[OHLCV] = []
        self._pending_orders: dict[str, PendingOrder] = {}

    def set_bars(self, bars: list[OHLCV]) -> None:
        """Set the historical bars used by the fill simulator."""
        self._bars = bars

    async def submit_order(
        self,
        signal: TradingSignal,
        size: Decimal,
        stops: StopLevels,
        entry_bar_index: BarIndex | None = None,
    ) -> ExecutionReport:
        # Queue as pending — fill deferred to the next existing bar's open via
        # process_pending().  entry_bar_index is the SIGNAL bar captured by
        # BotEngine at signal-generation time; it travels with the order so that
        # when the position opens (possibly several bars later), the portfolio
        # records the signal bar rather than the fill bar.  It falls back to 0
        # only for direct callers that do not supply it (e.g. unit tests).
        self._pending_orders[signal.idempotency_key] = PendingOrder(
            signal=signal,
            size=size,
            stops=stops,
            entry_bar_index=(
                entry_bar_index if entry_bar_index is not None else BarIndex(0)
            ),
        )

        side = "BUY" if signal.signal_type is SignalType.LONG else "SELL"
        return ExecutionReport(
            order_id=f"backtest-{signal.idempotency_key[:16]}",
            signal_idempotency_key=signal.idempotency_key,
            symbol=signal.symbol,
            side=side,
            filled_quantity=Decimal("0"),
            filled_price=Decimal("0"),
            fee=Decimal("0"),
            timestamp=WallClockTime(datetime.now(UTC)),
            mode=TradingMode.BACKTEST,
            status="PENDING",
        )

    async def process_pending(
        self,
        bars: list[OHLCV],
        symbol: str,
    ) -> list[tuple[ExecutionReport, TradingSignal, StopLevels, BarIndex]]:
        """Fill pending entry orders for *symbol* at the current bar's open.

        Only fills pending orders whose ``signal.symbol == symbol``, preventing
        cross-symbol price contamination when called once per symbol per
        timestamp in the time-synchronised backtest loop.

        **Asymmetry note:** entry fills use *maker fee* (``maker_fee_pct``)
        and *no adverse slippage*.  This is deliberate: entries are
        queued on the previous bar and filled at the next bar's open as
        limit orders.  There is no look-ahead advantage that would warrant
        applying slippage or taker fees.  Stop/TP exits apply slippage
        and taker/maker fees asymmetrically — see ``_evaluate_exits`` in
        ``core/bot_engine.py``.

        Returns a list of ``(report, signal, stops, signal_bar_index)`` tuples
        so the caller (``BotEngine``) can open each position via the portfolio
        tracker.  The fourth element is the per-symbol index of the bar at which
        the strategy GENERATED the signal (carried on the ``PendingOrder`` at
        submit time) — NOT the current fill bar — which is what must be recorded
        as ``Position.entry_bar_index`` for downstream ML-leakage safety.
        Pending orders that cannot be filled (no bars) are silently skipped.
        """
        if not bars or not self._pending_orders:
            return []

        fill_price = bars[-1].open
        fee_rate = self._config.execution.maker_fee_pct
        results: list[tuple[ExecutionReport, TradingSignal, StopLevels, BarIndex]] = []

        for key, pending in list(self._pending_orders.items()):
            if pending.signal.symbol != symbol:
                continue
            fee = fill_price * pending.size * fee_rate
            report = ExecutionReport(
                order_id=f"backtest-{pending.signal.idempotency_key[:16]}",
                signal_idempotency_key=pending.signal.idempotency_key,
                symbol=pending.signal.symbol,
                side="BUY" if pending.signal.signal_type is SignalType.LONG else "SELL",
                filled_quantity=pending.size,
                filled_price=fill_price,
                fee=fee,
                timestamp=WallClockTime(datetime.now(UTC)),
                mode=TradingMode.BACKTEST,
                status="FILLED",
            )
            results.append((report, pending.signal, pending.stops, pending.entry_bar_index))
            del self._pending_orders[key]

        return results

    def clear_pending(self) -> None:
        """Drop all pending orders.  Called at the start of each backtest run
        to prevent state leakage between optimizer trials."""
        self._pending_orders.clear()

    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        """Backtest executor — orders are simulated and immediately filled,
        so cancellation returns False silently."""
        return False

    @property
    def mode(self) -> TradingMode:
        return TradingMode.BACKTEST

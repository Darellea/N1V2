from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import structlog

from infrastructure.config.models import N1V2Config
from infrastructure.enums import SignalType
from infrastructure.events import (
    EVENT_ORDER_FILLED,
    EVENT_POSITION_CLOSED,
    EVENT_PORTFOLIO_RECONCILIATION_WARNING,
    Event,
    EventBus,
    PortfolioReconciliationWarning,
    PositionClosed,
)
from infrastructure.exceptions import PortfolioError
from infrastructure.signals import TradingSignal
from infrastructure.types import (
    AccountSnapshot,
    BarIndex,
    CircuitBreakerProjection,
    ExecutionReport,
    PortfolioDecisionState,
    SizingStats,
    StopLevels,
    WallClockTime,
)

from portfolio.snapshot import AccountSnapshotBuilder, PortfolioSnapshot, Position

logger = structlog.get_logger(__name__)


class PortfolioTracker:
    """Tracks open positions, cash, and P&L for the trading system.

    Provides a real-time view of the portfolio state and reconciles
    against the exchange on a configurable interval.
    """

    def __init__(
        self,
        config: N1V2Config,
        event_bus: EventBus,
        client: Any | None = None,  # noqa: ANN401 — BaseExchangeClient or None
    ) -> None:
        self._config = config
        self._event_bus = event_bus
        self._client = client

        self._positions: dict[str, Position] = {}
        self._cash: Decimal = Decimal(str(config.portfolio.initial_cash))
        self._realized_pnl: Decimal = Decimal("0")
        self._peak_equity: Decimal = Decimal(str(config.portfolio.initial_cash))
        self._last_reconciliation: datetime = datetime.now(UTC)

        # R-multiple tracking for expectancy engine
        self._r_history: list[Decimal] = []
        self._r_history_by_symbol: dict[str, list[Decimal]] = {}
        self._win_count: int = 0
        self._loss_count: int = 0
        self._total_win_r: Decimal = Decimal("0")
        self._total_loss_r: Decimal = Decimal("0")

        # Per-symbol closed trade records for breakdown reporting
        self._closed_trades: list[dict] = []

        # Fix 15a — per-symbol trailing stop watermarks for per-bar trailing updates
        self._trailing_watermarks: dict[str, Decimal] = {}

        # Fix 2a — total fees paid accumulator (entry + exit)
        self._total_fees_paid: Decimal = Decimal("0")



        self._lock = asyncio.Lock()
        self._recon_task: asyncio.Task[None] | None = None
        self._running = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def peak_equity(self) -> Decimal:
        """Bar-level accurate peak equity — updated on every snapshot() call."""
        return self._peak_equity

    def get_r_history(self) -> list[Decimal]:
        """Return a copy of closed-trade R-multiples in close order."""
        return list(self._r_history)

    def get_total_fees_paid(self) -> Decimal:
        """Return total fees paid across all trades (entry + exit)."""
        return self._total_fees_paid

    def get_closed_trades(self) -> list[dict]:
        """Return a copy of all closed trade records with symbol metadata."""
        return list(self._closed_trades)

    async def open_position(
        self,
        report: ExecutionReport,
        signal: TradingSignal,
        stops: StopLevels,
        entry_bar_index: BarIndex = BarIndex(0),
    ) -> None:
        """Open a new position from a fill report.

        Deducts ``fill_price * quantity + fee`` from ``_cash``.
        Raises ``PortfolioError`` if a position already exists for the symbol.
        """
        async with self._lock:
            if report.symbol in self._positions:
                raise PortfolioError(
                    f"Position already open for {report.symbol}",
                )

            side = signal.signal_type
            if side not in (SignalType.LONG, SignalType.SHORT):
                raise PortfolioError(
                    f"Cannot open position with signal type {side!r}",
                )

            entry_price = report.filled_price
            quantity = report.filled_quantity
            fee = report.fee

            # Track entry fee in total fees paid
            self._total_fees_paid += fee

            # Fix 25a: side-aware cash flow — LONG debits cost, SHORT credits proceeds.
            # Verified formula: equity = cash + Σ(sign × current_price × quantity)
            # where sign = +1 for LONG, -1 for SHORT.  Fixing cash flow alone is
            # insufficient — must be applied together with Fix 25c (snapshot equity).
            if side is SignalType.LONG:
                cost = entry_price * quantity + fee
                if cost > self._cash:
                    raise PortfolioError(
                        f"Insufficient cash to open LONG {report.symbol}: "
                        f"cost={cost} > cash={self._cash}",
                    )
                self._cash -= cost
            else:  # SHORT
                proceeds = entry_price * quantity - fee
                self._cash += proceeds

            unrealized = Position.compute_unrealized_pnl(
                side=side,
                entry_price=entry_price,
                current_price=entry_price,
                quantity=quantity,
            )

            position = Position(
                symbol=report.symbol,
                side=side,
                quantity=quantity,
                entry_price=entry_price,
                current_price=entry_price,
                unrealized_pnl=unrealized,
                stop_loss=stops.stop_loss,
                take_profit=stops.take_profit,
                opened_at=report.timestamp,
                entry_fee=fee,
                entry_confidence=Decimal(
                    str(signal.metadata.get("ml_prediction", {}).get("confidence", 0))
                ),
                entry_bar_index=entry_bar_index,
                strategy_id=signal.strategy_id,
                original_quantity=quantity,
                original_stop_loss=stops.stop_loss,
                partial_take_profit_price=stops.partial_take_profit,
                partial_tp_taken=False,
                banked_realized_pnl=Decimal("0"),
            )
            self._positions[report.symbol] = position

            logger.info(
                "position_opened",
                symbol=report.symbol,
                side=side.value,
                quantity=str(quantity),
                entry_price=str(entry_price),
            )

    async def reduce_position(self, symbol: str, fill_price: Decimal, fee: Decimal) -> None:
        """Partially close a position at partial_take_profit.

        Does NOT remove from _positions, does NOT touch _r_history/_closed_trades/
        win_count/loss_count/circuit-breaker event — those are recorded once,
        at final close only.
        """
        async with self._lock:
            # Guard: no-op if disabled or symbol not open or already taken
            if not self._config.risk.partial_take_profit_enabled:
                return
            position = self._positions.get(symbol)
            if position is None:
                return
            if position.partial_tp_taken:
                return

            closed_qty = position.original_quantity * self._config.risk.partial_take_profit_fraction
            remaining_qty = position.quantity - closed_qty

            if position.side is SignalType.LONG:
                partial_realized = (fill_price - position.entry_price) * closed_qty
            else:
                partial_realized = (position.entry_price - fill_price) * closed_qty

            partial_net = partial_realized - fee
            if position.side is SignalType.LONG:
                self._cash += fill_price * closed_qty - fee
            else:
                self._cash -= fill_price * closed_qty + fee
            self._total_fees_paid += fee

            # Move stop to breakeven, ratcheted safely
            entry_price = position.entry_price
            old_stop = position.stop_loss
            if position.side is SignalType.LONG:
                new_stop = max(old_stop, entry_price)
            else:
                new_stop = min(old_stop, entry_price)

            self._positions[symbol] = replace(
                position,
                quantity=remaining_qty,
                stop_loss=new_stop,
                partial_tp_taken=True,
                banked_realized_pnl=position.banked_realized_pnl + partial_net,
            )

            logger.info(
                "position_partial_closed",
                symbol=symbol,
                closed_qty=str(closed_qty),
                remaining_qty=str(remaining_qty),
                fill_price=str(fill_price),
                partial_net=str(partial_net),
            )

    async def close_position(self, symbol: str, fill_price: Decimal, fee: Decimal, reason: str) -> Decimal:
        """Close an open position.

        Computes realized P&L, updates ``_cash``, removes the position.
        Returns the realized P&L.
        Raises ``PortfolioError`` if no position is open for *symbol*.

        *reason* is a free-form tag (e.g. ``"stop_loss"``, ``"take_profit"``,
        ``"signal_replacement"``, ``"backtest_end"``) stored in the
        ``_closed_trades`` dict entry for post-hoc analysis.
        """
        async with self._lock:
            position = self._positions.pop(symbol, None)
            if position is None:
                raise PortfolioError(f"No open position for {symbol}")

            # Fix 15a — clear trailing watermark so a future position on the same
            # symbol does not inherit a stale watermark from the closed position.
            self.clear_trailing_watermark(symbol)

            # Realized P&L = (fill_price - entry_price) * quantity for LONG, negated for SHORT
            if position.side is SignalType.LONG:
                realized = (fill_price - position.entry_price) * position.quantity
            else:
                realized = (position.entry_price - fill_price) * position.quantity

            # Fix 11: subtract both entry and exit fees from realized PnL so the
            # _realized_pnl accumulator reflects net PnL after all frictional costs.
            # Previously only the exit fee was subtracted, which understated the
            # total fee drag on realized PnL.  The entry fee (position.entry_fee)
            # was already paid at open time (deducted from _cash) but was not
            # reflected in the _realized_pnl accumulator.
            # _cash accounting is unchanged (entry fee deducted at open, exit fee
            # deducted here) — the correction is isolated to the _realized_pnl
            # accumulator.  The R-multiple formula (lines below) already correctly
            # uses total_fee = fee + position.entry_fee.
            total_fee = fee + position.entry_fee
            realized_after_fee = realized - total_fee

            # Fix 17f: combine any banked realized PnL from partial take-profit
            # with the final close PnL for a single accurate total on the full trade.
            combined_net = position.banked_realized_pnl + realized_after_fee
            self._realized_pnl += combined_net

            # Fix 25b: side-aware cash flow on close — LONG credits proceeds,
            # SHORT debits cost.  Must be applied together with Fix 25a (open)
            # and Fix 25c (snapshot equity) for correctness.
            if position.side is SignalType.LONG:
                self._cash += fill_price * position.quantity - fee
            else:  # SHORT
                self._cash -= fill_price * position.quantity + fee
            self._total_fees_paid += fee

            # R-multiple: use original_quantity and original_stop_loss so R
            # is based on the initial risk capital — unaffected by partial
            # reduction.  Use combined_net (banked + final) for the numerator.
            risk_amount = (
                abs(position.entry_price - position.original_stop_loss) * position.original_quantity
            )
            realized_net = combined_net
            risk_capital = risk_amount + position.entry_fee
            r_multiple = (
                realized_net / risk_capital
                if risk_capital > Decimal("0")
                else Decimal("0")
            )
            self._r_history.append(r_multiple)
            self._r_history_by_symbol.setdefault(symbol, []).append(r_multiple)
            if r_multiple > Decimal("0"):
                self._win_count += 1
                self._total_win_r += r_multiple
            else:
                # zero R classified as loss (conservative)
                self._loss_count += 1
                self._total_loss_r += abs(r_multiple)

            # Record closed trade with symbol metadata for per-symbol breakdown
            self._closed_trades.append({
                "symbol": symbol,
                "side": position.side.value,
                "entry_price": str(position.entry_price),
                "exit_price": str(fill_price),
                "quantity": str(position.quantity),
                "r_multiple": str(r_multiple),
                "pnl": str(combined_net),
                "total_fee": str(total_fee),
                "close_time": WallClockTime(datetime.now(UTC)).isoformat(),
                "reason": reason,
                "partial_take_profit_applied": position.partial_tp_taken,
                "strategy_id": position.strategy_id,
                "entry_bar_index": position.entry_bar_index,
                # NOTE: in backtest mode, opened_at is SIMULATED WALL-CLOCK time
                # (set at execution, not the market/simulated bar time of entry).
                # Do NOT use it for temporal ordering or retroactive analysis —
                # entry_bar_index is the correct field for that.
                "opened_at": position.opened_at.isoformat(),
            })

            # Capture values needed for event emission (outside lock)
            _realized_pnl = combined_net

            logger.info(
                "position_closed",
                symbol=symbol,
                side=position.side.value,
                quantity=str(position.quantity),
                entry_price=str(position.entry_price),
                fill_price=str(fill_price),
                realized_pnl=str(realized_after_fee),
                r_multiple=str(r_multiple),
                reason=reason,
            )

        # Emit position closed event outside the lock to avoid deadlock on snapshot()
        snapshot = await self.snapshot()
        await self._event_bus.publish(
            Event(
                name=EVENT_POSITION_CLOSED,
                payload=PositionClosed(
                    realized_pnl=_realized_pnl,
                    account=snapshot,
                ),
                timestamp=datetime.now(UTC),
                correlation_id=f"close-{symbol}",
            ),
        )

        return _realized_pnl

    async def restore_state(
        self,
        positions: dict[str, Position],
        cash: Decimal,
    ) -> None:
        """Restore portfolio state from a persisted snapshot (paper mode only).

        Directly sets internal state without deducting cash through
        ``open_position()`` — the cash value already reflects prior deductions.
        """
        async with self._lock:
            self._positions = positions
            self._cash = cash
            self._realized_pnl = Decimal("0")
            self._peak_equity = cash
            self._last_reconciliation = datetime.now(UTC)
            self._r_history = []
            self._r_history_by_symbol = {}
            self._win_count = 0
            self._loss_count = 0
            self._total_win_r = Decimal("0")
            self._total_loss_r = Decimal("0")
            self._closed_trades = []
            self._trailing_watermarks = {}
            self._total_fees_paid = Decimal("0")
            logger.info(
                "portfolio_state_restored",
                position_count=len(positions),
                cash=str(cash),
            )

    async def get_open_positions(self) -> dict[str, Position]:
        """Return a snapshot of current open positions keyed by symbol.

        Returns a shallow copy so callers cannot mutate internal state.
        """
        return dict(self._positions)

    async def update_prices(self, prices: dict[str, Decimal]) -> None:
        """Update current prices on all open positions.

        Recomputes ``unrealized_pnl`` via ``dataclasses.replace()``.
        """
        async with self._lock:
            for symbol, price in prices.items():
                pos = self._positions.get(symbol)
                if pos is None:
                    continue

                new_unrealized = Position.compute_unrealized_pnl(
                    side=pos.side,
                    entry_price=pos.entry_price,
                    current_price=price,
                    quantity=pos.quantity,
                )
                self._positions[symbol] = replace(
                    pos,
                    current_price=price,
                    unrealized_pnl=new_unrealized,
                )

    # ------------------------------------------------------------------
    # Fix 15a — trailing stop per-bar updates
    # ------------------------------------------------------------------

    def update_trailing_stop(
        self,
        symbol: str,
        current_price: Decimal,
        atr: Decimal,
    ) -> None:
        """Per-bar trailing stop update — ratchets stop-loss toward price.

        No-op if ``stop_calculator != "trailing"`` or *symbol* has no open
        position.  Gating is internal so call sites invoke unconditionally.
        """
        # Gate 1 — only active when trailing stop calculator is configured
        if self._config.risk.stop_calculator != "trailing":
            return

        position = self._positions.get(symbol)
        if position is None:
            return

        entry_price = position.entry_price
        is_long = position.side is SignalType.LONG

        # Gate 2 — initialise watermark on first call for this symbol
        if symbol not in self._trailing_watermarks:
            self._trailing_watermarks[symbol] = entry_price

        watermark = self._trailing_watermarks[symbol]

        # Step 1 — update watermark to the extreme price seen so far
        if is_long:
            watermark = max(watermark, current_price)
        else:
            watermark = min(watermark, current_price)
        self._trailing_watermarks[symbol] = watermark

        # Step 2 — check activation threshold
        if is_long:
            move_pct = (watermark - entry_price) / entry_price
        else:
            move_pct = (entry_price - watermark) / entry_price

        if move_pct < self._config.risk.trailing_stop_activation_pct:
            return  # not yet activated — watermark tracking only

        # Step 3 — compute candidate trailing stop
        trailing_distance = atr * self._config.risk.trailing_stop_atr_multiplier
        if is_long:
            candidate_stop = watermark - trailing_distance
        else:
            candidate_stop = watermark + trailing_distance

        # Step 4 — ratchet: never loosen the stop
        old_stop = position.stop_loss
        if is_long:
            new_stop = max(old_stop, candidate_stop)
        else:
            new_stop = min(old_stop, candidate_stop)

        if new_stop == old_stop:
            return  # no change

        # Step 5 — replace position with updated stop_loss
        self._positions[symbol] = replace(position, stop_loss=new_stop)

        logger.info(
            "trailing_stop_updated",
            symbol=symbol,
            old_stop=str(old_stop),
            new_stop=str(new_stop),
            watermark=str(watermark),
        )

    def clear_trailing_watermark(self, symbol: str) -> None:
        """Remove trailing watermark for *symbol* — called when a position closes.

        Prevents stale watermarks from leaking into a future position on the
        same symbol.
        """
        self._trailing_watermarks.pop(symbol, None)

    async def snapshot(self, symbol: str | None = None) -> AccountSnapshot:
        """Build and return the current ``AccountSnapshot``.

        If *symbol* is provided, win/loss stats are computed only from that
        symbol's closed trades (per-symbol Kelly diagnostic).  Otherwise the
        pooled cross-symbol stats are used.
        """
        async with self._lock:
            positions = tuple(self._positions.values())
            total_unrealized = sum(p.unrealized_pnl for p in positions)

            # Fix 25c: side-aware position valuation — LONG adds, SHORT subtracts.
            # Verified formula: equity = cash + Σ(sign × current_price × quantity)
            # where sign = +1 for LONG, -1 for SHORT.  This is the third leg of
            # the combined fix (25a + 25b + 25c) — none is independently correct.
            equity = self._cash + sum(
                (p.current_price * p.quantity if p.side is SignalType.LONG else -(p.current_price * p.quantity))
                for p in self._positions.values()
            )

            if equity > self._peak_equity:
                self._peak_equity = equity

            # Compute exposure using entry price (not mark price) for stable, deterministic valuation
            if equity > Decimal("0"):
                exposure_by_symbol = {
                    pos.symbol: (pos.quantity * pos.entry_price) / equity
                    for pos in positions
                }
                total_exposure_pct = sum(exposure_by_symbol.values(), Decimal("0"))
            else:
                exposure_by_symbol = {}
                total_exposure_pct = Decimal("0")

            # Per-symbol Kelly diagnostic — filter R-history to one symbol
            sizing = self._compute_sizing_stats(symbol)
            win_count = sizing.win_count
            loss_count = sizing.loss_count
            avg_win = sizing.avg_win
            avg_loss = sizing.avg_loss
            expectancy = sizing.expectancy

            portfolio_snapshot = PortfolioSnapshot(
                positions=positions,
                equity=equity,
                cash=self._cash,
                total_unrealized_pnl=total_unrealized,
                total_realized_pnl=self._realized_pnl,
                open_position_count=len(positions),
                win_count=win_count,
                loss_count=loss_count,
                avg_win=avg_win,
                avg_loss=avg_loss,
                expectancy=expectancy,
                exposure_by_symbol=exposure_by_symbol,
                total_exposure_pct=total_exposure_pct,
                timestamp=WallClockTime(datetime.now(UTC)),
            )

            return AccountSnapshotBuilder.build(portfolio_snapshot)

    def _compute_sizing_stats(self, symbol: str | None) -> SizingStats:
        """Derive sizing stats from the R-history accumulators.

        Caller must hold ``self._lock``.  Extracted verbatim from the inline
        block that previously lived in ``snapshot()`` so ``snapshot()`` and
        ``sizing_stats()`` share a single implementation (identical math).
        """
        if symbol is not None:
            r_hist = self._r_history_by_symbol.get(symbol, [])
            win_count = sum(1 for r in r_hist if r > Decimal("0"))
            loss_count = len(r_hist) - win_count
            total_win_r = sum(r for r in r_hist if r > Decimal("0"))
            total_loss_r = sum(abs(r) for r in r_hist if r <= Decimal("0"))
            avg_win = total_win_r / Decimal(win_count) if win_count > 0 else Decimal("0")
            avg_loss = total_loss_r / Decimal(loss_count) if loss_count > 0 else Decimal("0")
            total = win_count + loss_count
            if total > 0:
                wr = Decimal(win_count) / Decimal(total)
                lr = Decimal(1) - wr
                expectancy = (wr * avg_win) - (lr * avg_loss)
            else:
                expectancy = Decimal("0")
            return SizingStats(
                scope="per_symbol",
                symbol=symbol,
                win_count=win_count,
                loss_count=loss_count,
                avg_win=avg_win,
                avg_loss=avg_loss,
                expectancy=expectancy,
            )
        return SizingStats(
            scope="pooled",
            symbol=None,
            win_count=self._win_count,
            loss_count=self._loss_count,
            avg_win=(
                self._total_win_r / Decimal(self._win_count)
                if self._win_count > 0
                else Decimal("0")
            ),
            avg_loss=(
                self._total_loss_r / Decimal(self._loss_count)
                if self._loss_count > 0
                else Decimal("0")
            ),
            expectancy=self._compute_expectancy(),
        )

    async def sizing_stats(self, symbol: str | None = None) -> SizingStats:
        """Return the derived sizing stats (pooled view by default, per-symbol
        when *symbol* is given) — the typed projection consumed by position
        sizing."""
        async with self._lock:
            return self._compute_sizing_stats(symbol)

    async def decision_state(
        self,
        breaker: CircuitBreakerProjection | None = None,
        as_of: datetime | None = None,
    ) -> PortfolioDecisionState:
        """Compose the R3 ``PortfolioDecisionState`` decision-surface value.

        Ledger fields come from this tracker under its lock; the breaker
        projection is supplied by the caller (fetched from
        ``CircuitBreaker.projection()``) so the tracker never depends on the
        risk layer.  *as_of* defaults to wall-clock processing time; callers
        in BACKTEST should pass the current bar's timestamp instead.

        Surface-building only — no engine coordinator consumes this yet.
        """
        account = await self.snapshot()
        sizing_pooled = await self.sizing_stats()
        return PortfolioDecisionState(
            account=account,
            peak_equity=self.peak_equity,
            sizing_pooled=sizing_pooled,
            total_fees_paid=self._total_fees_paid,
            breaker=breaker
            if breaker is not None
            else CircuitBreakerProjection(
                peak_equity=None,
                consecutive_losses=0,
                daily_loss_usdt=Decimal("0"),
                last_reset_date=None,
            ),
            as_of=as_of if as_of is not None else datetime.now(UTC),
        )

    async def reconcile(self) -> None:
        """Reconcile tracked positions against the exchange.

        If ``client`` is ``None``, returns immediately.
        Fetches open positions from the exchange via
        ``client.fetch_positions()`` (async, rate-limited),
        compares against ``_positions``, logs discrepancies.
        Does **not** auto-correct — logs only and emits
        ``PortfolioReconciliationWarning`` event on mismatch.
        """
        if self._client is None:
            return

        async with self._lock:
            try:
                # Fetch positions from the exchange client (async, rate-limited)
                exchange_positions: dict[str, dict[str, Any]] = (
                    await self._fetch_exchange_positions()
                )

                for symbol, tracked_pos in list(self._positions.items()):
                    exchange_data = exchange_positions.get(symbol)
                    if exchange_data is None:
                        # Position tracked locally but not on exchange
                        expected_qty = tracked_pos.quantity
                        actual_qty = Decimal("0")
                        await self._emit_reconciliation_warning(
                            symbol=symbol,
                            expected_qty=expected_qty,
                            actual_qty=actual_qty,
                        )
                        continue

                    exchange_qty = Decimal(str(exchange_data.get("size", "0")))
                    if exchange_qty != tracked_pos.quantity:
                        await self._emit_reconciliation_warning(
                            symbol=symbol,
                            expected_qty=tracked_pos.quantity,
                            actual_qty=exchange_qty,
                        )

                self._last_reconciliation = datetime.now(UTC)

            except Exception as exc:  # noqa: BLE001 — never crash on reconciliation
                logger.warning(
                    "portfolio_reconciliation_failed",
                    error=str(exc),
                )

    async def start(self) -> None:
        """Start the background reconciliation loop and subscribe to fills."""
        self._running = True

        # Subscribe to ExecutionReport events for auto-update on fill
        await self._event_bus.subscribe(EVENT_ORDER_FILLED, self._on_order_filled)

        # Start background reconciliation loop
        interval = self._config.portfolio.reconciliation_interval_seconds
        self._recon_task = asyncio.create_task(self._reconciliation_loop(interval))

        logger.info(
            "portfolio_tracker_started",
            reconciliation_interval_seconds=interval,
        )

    async def stop(self) -> None:
        """Stop the background reconciliation loop."""
        self._running = False
        if self._recon_task is not None:
            self._recon_task.cancel()
            try:
                await self._recon_task
            except asyncio.CancelledError:
                pass
            self._recon_task = None

        # Unsubscribe from order fill events — symmetric with start()'s subscribe call.
        self._event_bus.unsubscribe(EVENT_ORDER_FILLED, self._on_order_filled)

        logger.info("portfolio_tracker_stopped")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_expectancy(self) -> Decimal:
        total = self._win_count + self._loss_count
        if total == 0:
            return Decimal("0")
        win_rate = Decimal(self._win_count) / Decimal(total)
        loss_rate = Decimal(1) - win_rate
        avg_win = (
            self._total_win_r / Decimal(self._win_count)
            if self._win_count > 0 else Decimal("0")
        )
        avg_loss = (
            self._total_loss_r / Decimal(self._loss_count)
            if self._loss_count > 0 else Decimal("0")
        )
        return (win_rate * avg_win) - (loss_rate * avg_loss)

    async def _on_order_filled(self, event: Event) -> None:
        """Handle ``ExecutionReport`` events from the event bus."""
        report: ExecutionReport = event.payload
        # The tracker only updates prices on fill events — position
        # management is done via explicit open_position/close_position calls.
        async with self._lock:
            pos = self._positions.get(report.symbol)
            if pos is None:
                return
            new_unrealized = Position.compute_unrealized_pnl(
                side=pos.side,
                entry_price=pos.entry_price,
                current_price=report.filled_price,
                quantity=pos.quantity,
            )
            self._positions[report.symbol] = replace(
                pos,
                current_price=report.filled_price,
                unrealized_pnl=new_unrealized,
            )

    async def _reconciliation_loop(self, interval: int) -> None:
        """Background loop that calls ``reconcile()`` periodically."""
        while self._running:
            await asyncio.sleep(interval)
            await self.reconcile()

    async def _fetch_exchange_positions(self) -> dict[str, dict[str, Any]]:  # noqa: ANN401
        """Fetch positions from the exchange client via its async ``fetch_positions``.

        Returns a dict keyed by symbol with position data.
        """
        # Exchange position payloads are untyped dict responses from external API — Any is unavoidable
        if not hasattr(self._client, "fetch_positions"):
            return {}
        # The exchange client's fetch_positions is the async ccxt wrapper
        # (rate-limited, retry-classified via ExecutionError).
        raw = await self._client.fetch_positions()  # type: ignore[union-attr]
        result: dict[str, dict[str, Any]] = {}
        for item in raw:
            sym: str = item.get("symbol", "")
            result[sym] = item
        return result

    async def _emit_reconciliation_warning(
        self,
        symbol: str,
        expected_qty: Decimal,
        actual_qty: Decimal,
    ) -> None:
        """Log and emit a ``PortfolioReconciliationWarning`` event."""
        logger.warning(
            "portfolio_reconciliation_mismatch",
            symbol=symbol,
            expected_qty=str(expected_qty),
            actual_qty=str(actual_qty),
        )
        warning = PortfolioReconciliationWarning(
            symbol=symbol,
            expected_qty=expected_qty,
            actual_qty=actual_qty,
        )
        await self._event_bus.publish(
            Event(
                name=EVENT_PORTFOLIO_RECONCILIATION_WARNING,
                payload=warning,
                timestamp=datetime.now(UTC),
                correlation_id="portfolio-reconciliation",
            ),
        )
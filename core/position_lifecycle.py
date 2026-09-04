from __future__ import annotations

from collections import deque
from decimal import Decimal
from typing import Any

import structlog

from infrastructure.config.models import N1V2Config
from infrastructure.enums import SignalType, TradingMode
from infrastructure.exceptions import PortfolioError
from infrastructure.types import OHLCV
from strategy.indicators import atr as atr_indicator
from notifier.formatter import COLOR_INFO

logger = structlog.get_logger(__name__)


class PositionLifecycleCoordinator:
    """Owns position-lifecycle EO and drives position state transitions.

    Owns ``_today_trades`` (appended inside ``evaluate_exits`` on PAPER,
    read via ``today_trades`` by ``AlertingCoordinator.maybe_fire_daily_summary``)
    and four position-lifecycle methods:

    * ``handle_pending_fills`` — pending fill + open_position + fill-bar anchor (dep 7)
    * ``evaluate_exits`` — stop-before-TP, ATR slippage vs maker-fee asymmetry, partial-TP
    * ``handle_trailing_and_prices`` — per-bar trailing ATR update + mark-to-market
    * ``force_close_positions`` — backtest-end force-close at last bar close + terminal snapshot

    Composed by :class:`core.bot_engine.BotEngine` as ``self._position_lifecycle``;
    :class:`core.bar_orchestrator.BarOrchestrator` calls its methods via the
    four injected callables set at ``BotEngine.__init__`` time.

    ``_bar_buffers`` and ``_backtest_fill_bar_by_symbol`` are **not** owned here;
    both are passed explicitly into the respective methods (see
    ``BarOrchestrator``).  ``_fill_bar_by_symbol`` is **not** stored by
    reference because ``BarOrchestrator`` rebinds the dict at backtest start
    (``self._backtest_fill_bar_by_symbol = {}``), which would stale a stored
    reference.
    """

    def __init__(
        self,
        config: N1V2Config,
        mode: TradingMode,
        portfolio_tracker: Any,
        executor: Any,
        alerting: Any,
    ) -> None:
        self._config = config
        self._mode = mode
        self._portfolio_tracker = portfolio_tracker
        self._executor = executor
        self._alerting = alerting
        self._today_trades: list[bool] = []

    # ------------------------------------------------------------------
    # _today_trades ownership
    # ------------------------------------------------------------------

    @property
    def today_trades(self) -> list[bool]:
        """Live list of today's win/loss booleans (appended on PAPER closes)."""
        return self._today_trades

    @property
    def _today_trades_proxy(self) -> list[bool]:
        # Alias for internal parity; tests may use either name.
        return self._today_trades

    # ------------------------------------------------------------------
    # Pending fills (backtest)
    # ------------------------------------------------------------------

    async def handle_pending_fills(
        self,
        key: tuple[str, str],
        idx: int,
        all_bars: dict[tuple[str, str], list[OHLCV]],
        fill_bar_by_symbol: dict[str, int] | None = None,
    ) -> None:
        """Process pending fills for *key* at per-symbol index *idx*.

        Preserves dependency 7 fill-bar anchoring: on successful open,
        ``fill_bar_by_symbol[symbol] = idx`` is written so the
        replacement veto counts from the fill bar, not the signal bar.
        ``fill_bar_by_symbol`` must be the live dict owned by
        ``BarOrchestrator`` (passed explicitly each call) — we do not store
        a reference because the orchestrator rebinds it at backtest start.
        """
        if not hasattr(self._executor, "process_pending"):
            return
        symbol = key[0]
        pending_results = await self._executor.process_pending(
            all_bars[key][: idx + 1],
            symbol=symbol,
        )
        for report, pending_signal, pending_stops, signal_bar_index in pending_results:
            logger.info(
                "pending_order_filled",
                symbol=pending_signal.symbol,
                signal_id=pending_signal.idempotency_key,
                fill_price=str(report.filled_price),
                size=str(report.filled_quantity),
                bar_index=idx,
                signal_bar_index=signal_bar_index,
                signal_timestamp=pending_signal.bar_timestamp.isoformat(),
            )
            try:
                await self._portfolio_tracker.open_position(
                    report, pending_signal, pending_stops,
                    entry_bar_index=signal_bar_index,
                )
                if fill_bar_by_symbol is not None:
                    fill_bar_by_symbol[pending_signal.symbol] = idx
            except PortfolioError as exc:
                logger.warning(
                    "pending_order_skipped",
                    symbol=pending_signal.symbol,
                    error=str(exc),
                )

    # Backwards-compat alias for BotEngine's old private name
    async def _handle_pending_fills(
        self,
        key: tuple[str, str],
        idx: int,
        all_bars: dict[tuple[str, str], list[OHLCV]],
        fill_bar_by_symbol: dict[str, int] | None = None,
    ) -> None:
        await self.handle_pending_fills(key, idx, all_bars, fill_bar_by_symbol)

    # ------------------------------------------------------------------
    # Trailing + mark-to-market
    # ------------------------------------------------------------------

    async def handle_trailing_and_prices(
        self,
        bar: OHLCV,
        key: tuple[str, str],
        bar_buffers: dict[tuple[str, str], deque[OHLCV] | list[OHLCV]] | None = None,
        bars: list[OHLCV] | None = None,
    ) -> None:
        """Per-bar trailing stop update + mark-to-market.

        Two call sites share this callable:

        * backtest — ``bar_buffers`` is the orchestrator's per-pair deque dict
          (``key -> deque[OHLCV]``); we look up ``bar_buffers[key]`` and
          compute ATR from that buffer when len >= 15.
        * live — ``bars`` is the full bar list for the symbol (the
          ``NewBarEvent`` payload); we compute ATR from ``bars`` directly
          when len >= 15 and then update prices for all symbols in ``bars``
          (which collapses to one symbol in practice).

        Preserves the exact fallback branching that lived in
        ``BarOrchestrator`` before extraction so the canonical backtest stays
        byte-identical.  The method also handles the degenerate case where
        neither buffer nor bars is supplied (e.g. a test calling the two-arg
        form) by falling back to a single-bar price update with no trailing.
        """
        # Live path: bars list supplied — mirrors BarOrchestrator live fallback
        if bars is not None:
            if len(bars) >= 15:
                highs = [b.high for b in bars]
                lows = [b.low for b in bars]
                closes = [b.close for b in bars]
                atr_values = atr_indicator(highs, lows, closes, 14)
                atr_value = atr_values[-1] if atr_values else Decimal("0")
                latest_bar = bars[-1]
                self._portfolio_tracker.update_trailing_stop(
                    symbol=latest_bar.symbol,
                    current_price=latest_bar.close,
                    atr=atr_value,
                )
            prices = {b.symbol: b.close for b in bars}
            # bars contains duplicates of the same symbol; last close wins — same as fallback
            # Deduplicate to single update per symbol to match fallback's dict construction
            await self._portfolio_tracker.update_prices(prices)
            return

        # Backtest path: bar_buffers dict supplied
        if bar_buffers is not None:
            buffer: Any = bar_buffers.get(key, [])
            remaining_positions = await self._portfolio_tracker.get_open_positions()
            if bar.symbol in remaining_positions:
                if len(buffer) >= 15:
                    highs = [b.high for b in buffer]
                    lows = [b.low for b in buffer]
                    closes = [b.close for b in buffer]
                    atr_values = atr_indicator(highs, lows, closes, 14)
                    atr_value = atr_values[-1] if atr_values else Decimal("0")
                    self._portfolio_tracker.update_trailing_stop(
                        symbol=bar.symbol,
                        current_price=bar.close,
                        atr=atr_value,
                    )
                await self._portfolio_tracker.update_prices({bar.symbol: bar.close})
            else:
                await self._portfolio_tracker.update_prices({bar.symbol: bar.close})
            return

        # Fallback two-arg form (tests or degenerate caller) — single price update, no trailing
        # Mirrors BotEngine._handle_trailing_and_prices when buffer is empty
        remaining_positions = await self._portfolio_tracker.get_open_positions()
        # No buffer available to compute ATR, so trailing is skipped
        await self._portfolio_tracker.update_prices({bar.symbol: bar.close})

    async def _handle_trailing_and_prices(
        self,
        bar: OHLCV,
        key: tuple[str, str],
        bar_buffers: dict[tuple[str, str], Any] | None = None,
        bars: list[OHLCV] | None = None,
    ) -> None:
        await self.handle_trailing_and_prices(bar, key, bar_buffers, bars)

    # ------------------------------------------------------------------
    # Exit evaluation (stop-before-TP, fee asymmetry, partial-TP)
    # ------------------------------------------------------------------

    async def evaluate_exits(
        self,
        bar: OHLCV,
        bar_buffers: dict[tuple[str, str], Any] | None = None,
    ) -> None:
        """Check all open positions against the current bar OHLC for stop/TP hits.

        Called once per bar during backtest, **before** ``_process_bars()``.
        Stop-loss is evaluated before take-profit so that a gap bar triggering
        both exits at the (conservative) stop price.

        **Asymmetry note — exit fills vs entry fills:**
        Stop-loss exits apply ATR-based adverse slippage and *taker fee*
        (``taker_fee_pct``).  Take-profit exits fill at the exact trigger
        price with *maker fee* (``maker_fee_pct``).  This is deliberate:
        stop-losses are market orders that suffer adverse selection when
        liquidity evaporates during a gap move, while take-profits are
        effectively limit orders that fill at a known price level.

        Entry fills (see ``BacktestExecutor.process_pending``) use *maker
        fee* and *no adverse slippage* — entries are queued as limit orders
        on the previous bar and filled at the next bar's open.  Unifying
        slippage/fee behaviour between entry and exit would misrepresent
        either the cost of entry liquidity (too expensive) or the cost of
        emergency exits (too cheap).
        """
        positions = await self._portfolio_tracker.get_open_positions()
        symbol = bar.symbol
        position = positions.get(symbol)
        if position is None:
            return

        fill_price: Decimal | None = None
        reason: str | None = None

        # Stop-loss checked before take-profit (conservative — gap bar priority)
        if position.side is SignalType.LONG:
            if bar.low <= position.stop_loss:
                fill_price = position.stop_loss
                reason = "stop_loss"
            elif bar.high >= position.take_profit:
                fill_price = position.take_profit
                reason = "take_profit"
        else:  # SHORT
            if bar.high >= position.stop_loss:
                fill_price = position.stop_loss
                reason = "stop_loss"
            elif bar.low <= position.take_profit:
                fill_price = position.take_profit
                reason = "take_profit"

        # Partial take-profit — checked only if stop-loss and take-profit both miss.
        # Uses maker_fee_pct (TP-like fill).  Must not fall through to any other
        # exit logic this bar after a partial fires.
        if fill_price is None and reason is None:
            if (
                self._config.risk.partial_take_profit_enabled
                and not position.partial_tp_taken
                and position.partial_take_profit_price is not None
            ):
                if position.side is SignalType.LONG:
                    if bar.high >= position.partial_take_profit_price:
                        fill_price = position.partial_take_profit_price
                        reason = "partial_take_profit"
                else:  # SHORT
                    if bar.low <= position.partial_take_profit_price:
                        fill_price = position.partial_take_profit_price
                        reason = "partial_take_profit"

        if fill_price is None or reason is None:
            return

        if reason == "partial_take_profit":
            # Partial take-profit — compute fee and delegate to reduce_position.
            # Fee uses maker_fee_pct (TP-like fill convention).
            fee_rate = self._config.execution.maker_fee_pct
            close_fee = fee_rate * (position.original_quantity * self._config.risk.partial_take_profit_fraction) * fill_price
            await self._portfolio_tracker.reduce_position(symbol=symbol, fill_price=fill_price, fee=close_fee)
            return

        # Apply ATR-based adverse slippage for stop-loss exits only.
        # This is deliberate asymmetry: stop-losses are market orders that
        # suffer adverse selection during gap moves.  Take-profit exits
        # fill at the exact trigger price with no slippage because
        # they are effectively limit orders.  Entry fills (process_pending)
        # use no slippage and maker fee — see docstring above.
        # Fix 1 — Apply ATR-based slippage in backtest mode only (adverse direction)
        if self._mode is TradingMode.BACKTEST and reason == "stop_loss":
            key = (symbol, bar.timeframe.value)
            # bar_buffers is the explicit parameter from BarOrchestrator; fall back to empty
            buf: Any = (bar_buffers.get(key, []) if bar_buffers is not None else [])
            if len(buf) >= 15:
                highs = [b.high for b in buf]
                lows = [b.low for b in buf]
                closes = [b.close for b in buf]
                atr_values = atr_indicator(highs, lows, closes, 14)
                atr_value = atr_values[-1] if atr_values else Decimal("0")
                slippage = atr_value * self._config.execution.backtest_slippage_atr_multiplier
                if position.side is SignalType.LONG:
                    fill_price = fill_price - slippage
                else:
                    fill_price = fill_price + slippage
                fill_price = max(fill_price, Decimal("0.01"))
        # TP: fill at exact trigger price, no adverse slippage (deliberate asymmetry —
        # take-profits are limit orders that fill at a known price level).

        # Fee on close: commission × quantity × fill_price
        # TP exits fill at maker fee rate (no adverse slippage); SL exits use taker rate
        # (deliberate asymmetry — see docstring above).
        fee_rate = (
            self._config.execution.maker_fee_pct
            if reason == "take_profit"
            else self._config.execution.taker_fee_pct
        )
        close_fee = fee_rate * position.quantity * fill_price
        realized_pnl = await self._portfolio_tracker.close_position(
            symbol=symbol,
            fill_price=fill_price,
            fee=close_fee,
            reason=reason,
        )

        # C-02 — record today's win/loss (paper mode only) for the daily summary
        if self._mode == TradingMode.PAPER:
            self._today_trades.append(realized_pnl > Decimal("0"))

        # Alert: position closed via stop-loss / take-profit (paper mode only)
        try:
            post_close_snapshot = await self._portfolio_tracker.snapshot()
            self._alerting.fire_paper_alert(
                event_type="position_closed",
                symbol=symbol,
                equity=post_close_snapshot.equity,
                extra_fields=[
                    {"name": "Side", "value": position.side.name, "inline": True},
                    {"name": "Entry Price", "value": f"{position.entry_price:.6f}", "inline": True},
                    {"name": "Size", "value": f"{position.quantity:.6f}", "inline": True},
                    {"name": "PnL", "value": f"{realized_pnl:.6f}", "inline": True},
                    {"name": "Exit Reason", "value": str(reason), "inline": False},
                ],
                color=COLOR_INFO,
            )
        except Exception:  # noqa: BLE001 — alerting must never block trading
            logger.exception("paper_alert_position_closed_failed", symbol=symbol)

    async def _evaluate_exits(
        self,
        bar: OHLCV,
        bar_buffers: dict[tuple[str, str], Any] | None = None,
    ) -> None:
        await self.evaluate_exits(bar, bar_buffers)

    # ------------------------------------------------------------------
    # Force-close at backtest end (Phase 5)
    # ------------------------------------------------------------------

    async def force_close_positions(
        self,
        bar_buffers: dict[tuple[str, str], Any],
        snapshots: list[Any],
    ) -> None:
        """Force-close all open positions at the last bar's close price.

        Called once at backtest end, before report generation.  Mirrors the
        Phase 5 loop that previously lived inline in ``BarOrchestrator``:

        * iterates ``portfolio_tracker.get_open_positions()``
        * finds the last bar per-symbol from ``bar_buffers`` (buf[-1])
        * closes at ``last_bar.close`` with ``taker_fee_pct`` fee, reason
          ``backtest_end``, then appends a terminal snapshot

        ``bar_buffers`` and ``snapshots`` are the live objects owned by
        ``BarOrchestrator`` (passed explicitly each call) — same pattern as
        ``handle_pending_fills``/``evaluate_exits`` to avoid stale references.
        No-ops if no open positions; skips a symbol if its buffer is missing.
        """
        open_positions = await self._portfolio_tracker.get_open_positions()
        if not open_positions:
            return
        for symbol, position in open_positions.items():
            last_bar: OHLCV | None = None
            for (sym, _tf), buf in bar_buffers.items():
                if sym == symbol and buf:
                    last_bar = buf[-1]
                    break
            if last_bar is None:
                logger.warning(
                    "backtest_force_close_no_bar",
                    symbol=symbol,
                    reason="no_bar_buffer_found",
                )
                continue
            fill_price = last_bar.close
            close_fee = (
                self._config.execution.taker_fee_pct
                * position.quantity
                * fill_price
            )
            await self._portfolio_tracker.close_position(
                symbol=symbol,
                fill_price=fill_price,
                fee=close_fee,
                reason="backtest_end",
            )
            logger.info(
                "backtest_position_force_closed",
                symbol=symbol,
                fill_price=str(fill_price),
                reason="backtest_end",
            )
        final_snapshot = await self._portfolio_tracker.snapshot()
        snapshots.append(final_snapshot)

    async def _force_close_positions(
        self,
        bar_buffers: dict[tuple[str, str], Any],
        snapshots: list[Any],
    ) -> None:
        await self.force_close_positions(bar_buffers, snapshots)

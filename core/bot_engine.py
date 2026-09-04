"""
NOTE: The following domain events must exist in ``infrastructure/events.py``:
    - ``NewBarEvent``
    - ``BotShutdown``
    - ``BotShutdownRequested``

These are NOT defined in this file.  They must be added to
``infrastructure/events.py`` before runtime.  This file imports their
event-name constants from :mod:`events` (or uses string literals for
subscription).  The ``BotEngine`` subscribes to ``BotShutdownRequested``
on its own event bus to trigger a graceful stop.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
from dataclasses import asdict, replace
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Coroutine

from collections import deque, defaultdict

import structlog
from structlog.contextvars import bind_contextvars, clear_contextvars

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from backtest.report import BacktestReport
from infrastructure.config.models import N1V2Config
from infrastructure.enums import SignalType, Timeframe, TradingMode
from strategy.indicators import atr as atr_indicator
from infrastructure.events import (
    BotShutdown,
    Event,
    EventBus,
    EVENT_ORDER_FILLED,
    EVENT_POSITION_CLOSED,
    PositionClosed,
)
from infrastructure.exceptions import (
    BacktestError,
    DataFetchError,
    ExecutionError,
    MLError,
    N1V2Error,
    PortfolioError,
    RiskCalculationError,
    StrategyError,
)
from infrastructure.observability.health import HealthRegistry
from infrastructure.signals import TradingSignal
from infrastructure.types import AccountSnapshot, BarIndex, ExecutionReport, MarketTime, OHLCV, StopLevels, WallClockTime

from portfolio.snapshot import Position
from portfolio.tracker import PortfolioTracker

from core.alerting import AlertingCoordinator
from core.bar_orchestrator import BarOrchestrator
from core.position_lifecycle import PositionLifecycleCoordinator
from core.runtime import RuntimeCoordinator
from core.signal_decision import SignalDecisionCoordinator

from core.watchdog import (
    ComponentWatchdog,
    EVENT_BOT_SHUTDOWN_REQUESTED,
    EVENT_COMPONENT_FAILED,
    EVENT_COMPONENT_UNHEALTHY,
)

from data.cache import OHLCVCache
from data.feed import LiveDataFeed
from data.loader import ParquetDataLoader

from execution.exchange.client import BaseExchangeClient
from execution.interfaces import BaseExecutor

from notifier.discord import DiscordWebhookNotifier
from notifier.formatter import COLOR_CRITICAL, COLOR_INFO, COLOR_SUCCESS, COLOR_WARNING

from ml.serving.predictor import MLPredictor

from risk.circuit_breaker import CircuitBreaker
from risk.manager import RiskManager

from strategy.base import BaseStrategy
from strategy.context import SignalContextBuilder
from strategy.signals.combiner import SignalCombiner
from strategy.signals.filter import MLConfidenceFilter

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BACKTEST_WARMUP_BARS: int = 50

# Bar polling disconnect detection — number of *consecutive* failed
# ``fetch_ohlcv`` calls before the engine fires an ``exchange_disconnected``
# alert.  At 30s poll interval the default threshold corresponds to 90s
# of sustained polling failures.
_POLL_FAILURE_THRESHOLD: int = 3

# Paper trading state persistence
_PAPER_STATE_DIR = Path(__file__).parent.parent / "state"
_PAPER_STATE_FILE = _PAPER_STATE_DIR / "paper_state.json"

# Order submission retry — bounded backoff applied only to retryable
# ``ExecutionError``s (C-04).  Every attempt reuses the same idempotency
# key, so the client's ``IdempotencyRegistry`` rejects a retry that already
# reached the exchange (``DuplicateOrderError``, non-retryable) instead of
# double-filling.
_ORDER_SUBMIT_RETRY_DELAYS_SECONDS: tuple[float, ...] = (1.0, 2.0, 4.0)

# ---------------------------------------------------------------------------
# Domain event names for the trading loop
# ---------------------------------------------------------------------------

EVENT_NEW_BAR = "bar.new"
EVENT_BOT_SHUTDOWN = "bot.shutdown"


# ---------------------------------------------------------------------------
# Paper state persistence helpers (sync — run via asyncio.to_thread)
# ---------------------------------------------------------------------------

def _write_json_atomic(tmp_path: Path, final_path: Path, data: dict[str, Any]) -> None:
    """Write *data* as JSON to *tmp_path* then atomically rename to *final_path*.

    Uses ``os.replace()`` which is atomic on POSIX and Windows (Python 3.3+).
    """
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    os.replace(str(tmp_path), str(final_path))


def _read_json(path: Path) -> dict[str, Any]:
    """Read and return parsed JSON from *path*."""
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)  # type: ignore[no-any-return]


# Re-export for backwards compat — canonical impl lives in core.runtime
from core.runtime import install_signal_handlers  # noqa: F401, E402


class BotEngine:
    """Composition root that owns the full trading lifecycle.

    The :meth:`start` method enters a trading loop that differs slightly
    between LIVE/PAPER (event-driven) and BACKTEST (historical bar
    iteration).  :meth:`stop` performs a graceful shutdown.
    """

    def __init__(
        self,
        mode: TradingMode,
        config: N1V2Config,
        event_bus: EventBus,
        strategies: list[BaseStrategy],
        risk_manager: RiskManager,
        executor: BaseExecutor,
        signal_combiner: SignalCombiner,
        ml_confidence_filter: MLConfidenceFilter,
        ml_predictor: MLPredictor,
        data_loader: ParquetDataLoader | None,
        data_cache: OHLCVCache | None,
        live_feed: LiveDataFeed | None,
        watchdog: ComponentWatchdog,
        health_registry: HealthRegistry,
        portfolio_tracker: PortfolioTracker,
        circuit_breaker: CircuitBreaker | None = None,
        exchange_client: BaseExchangeClient | None = None,
        notifier: DiscordWebhookNotifier | None = None,
    ) -> None:
        self._mode = mode
        self._config = config
        self._event_bus = event_bus
        self._strategies = strategies
        self._risk_manager = risk_manager
        self._executor = executor
        self._signal_combiner = signal_combiner
        self._ml_confidence_filter = ml_confidence_filter
        self._ml_predictor = ml_predictor
        self._data_loader = data_loader
        self._data_cache = data_cache
        self._live_feed = live_feed
        self._watchdog = watchdog
        self._health_registry = health_registry
        self._portfolio_tracker = portfolio_tracker
        self._circuit_breaker = circuit_breaker
        self._exchange_client = exchange_client
        self._notifier = notifier
        self._alerting = AlertingCoordinator(
            config=config,
            portfolio_tracker=portfolio_tracker,
            mode=mode,
            notifier=notifier,
        )
        self._runtime = RuntimeCoordinator(
            mode=mode,
            config=config,
            event_bus=event_bus,
            watchdog=watchdog,
            portfolio_tracker=portfolio_tracker,
            executor=executor,
            alerting=self._alerting,
            circuit_breaker=circuit_breaker,
        )
        # BarOrchestrator owns all 9 bar-timing fields — see core/bar_orchestrator.py
        self._bar_orchestrator = BarOrchestrator(
            config=config,
            mode=mode,
            event_bus=event_bus,
            data_loader=data_loader,
            exchange_client=exchange_client,
            live_feed=live_feed,
            portfolio_tracker=portfolio_tracker,
            executor=executor,
            alerting=self._alerting,
            runtime=self._runtime,
            circuit_breaker=circuit_breaker,
        )
        # SignalDecisionCoordinator owns the 7 DIAG counters and the full
        # signal pipeline (CB prologue → ML predict → context → fan-out →
        # filter → combine → sequential per-signal loop).  BarOrchestrator's
        # process_signals callable is repointed at it, and the replacement
        # veto reads BarOrchestrator via its explicit read-only accessor
        # (dep 7 read side).
        self._signal_decision = SignalDecisionCoordinator(
            config=config,
            mode=mode,
            portfolio_tracker=portfolio_tracker,
            circuit_breaker=circuit_breaker,
            strategies=strategies,
            ml_predictor=ml_predictor,
            signal_combiner=signal_combiner,
            ml_confidence_filter=ml_confidence_filter,
            executor=executor,
            alerting=self._alerting,
            runtime=self._runtime,
            bar_orchestrator=self._bar_orchestrator,
            risk_manager=risk_manager,
        )

        # PositionLifecycleCoordinator owns _today_trades and position-lifecycle
        # methods (see core/position_lifecycle.py).  The fill-bar dict is
        # passed explicitly on each handle_pending_fills call (not stored) to
        # avoid a stale reference after BarOrchestrator rebinds it at backtest
        # start.
        self._position_lifecycle = PositionLifecycleCoordinator(
            config=config,
            mode=mode,
            portfolio_tracker=portfolio_tracker,
            executor=executor,
            alerting=self._alerting,
        )
        # Wire injected callables — handle_pending_fills / evaluate_exits /
        # update_trailing_and_prices cover position lifecycle;
        # process_signals covers the signal pipeline (now owned by
        # SignalDecisionCoordinator).
        # Tests inject spies via BarOrchestrator.set_callables(...) explicitly.
        self._bar_orchestrator.set_callables(
            handle_pending_fills=lambda key, idx, all_bars: self._position_lifecycle.handle_pending_fills(
                key, idx, all_bars, self._bar_orchestrator._backtest_fill_bar_by_symbol
            ),
            evaluate_exits=lambda bar, bar_buffers=None: self._position_lifecycle.evaluate_exits(
                bar, bar_buffers if bar_buffers is not None else self._bar_orchestrator._bar_buffers
            ),
            update_trailing_and_prices=lambda bar, key, bar_buffers=None, bars=None: self._position_lifecycle.handle_trailing_and_prices(
                bar, key, bar_buffers=bar_buffers, bars=bars
            ),
            process_signals=lambda bars: self._signal_decision.process_bars(bars),
            on_backtest_start=lambda: self._signal_decision.on_backtest_start(),
            get_today_trades=lambda: self._position_lifecycle.today_trades,
            fire_paper_alert=lambda *a, **kw: self._fire_paper_alert(*a, **kw),
            force_close_positions=lambda bar_buffers, snapshots: self._position_lifecycle.force_close_positions(
                bar_buffers, snapshots
            ),
        )

    # Alerting latches are owned by AlertingCoordinator but exposed as
    # BotEngine proxies for backwards compat (tests may read/write them).
    @property
    def _drawdown_warn_emitted(self) -> bool:
        return self._alerting._drawdown_warn_emitted

    @_drawdown_warn_emitted.setter
    def _drawdown_warn_emitted(self, value: bool) -> None:
        self._alerting._drawdown_warn_emitted = value

    @property
    def _last_daily_summary_date(self) -> date | None:
        return self._alerting._last_daily_summary_date

    @_last_daily_summary_date.setter
    def _last_daily_summary_date(self, value: date | None) -> None:
        self._alerting._last_daily_summary_date = value

    # Runtime fields are owned by RuntimeCoordinator but exposed as
    # BotEngine proxies for backwards compat (tests direct access).
    @property
    def _shutdown_event(self) -> asyncio.Event:
        return self._runtime._shutdown_event

    @_shutdown_event.setter
    def _shutdown_event(self, value: asyncio.Event) -> None:
        self._runtime._shutdown_event = value

    @property
    def _running(self) -> bool:
        return self._runtime._running

    @_running.setter
    def _running(self, value: bool) -> None:
        self._runtime._running = value

    @property
    def _bar_poll_task(self) -> asyncio.Task[None] | None:
        return self._runtime._bar_poll_task

    @_bar_poll_task.setter
    def _bar_poll_task(self, value: asyncio.Task[None] | None) -> None:
        self._runtime._bar_poll_task = value

    @property
    def _last_report(self) -> BacktestReport | None:
        return self._runtime._last_report

    @_last_report.setter
    def _last_report(self, value: BacktestReport | None) -> None:
        self._runtime._last_report = value

    # BarOrchestrator fields are owned by BarOrchestrator but exposed as
    # BotEngine proxies for backwards compat (tests direct access).
    @property
    def _warmup_complete(self) -> bool:
        return self._bar_orchestrator._warmup_complete

    @_warmup_complete.setter
    def _warmup_complete(self, value: bool) -> None:
        self._bar_orchestrator._warmup_complete = value

    @property
    def _last_processed_bar_ts(self) -> dict[str, datetime]:
        return self._bar_orchestrator._last_processed_bar_ts

    @_last_processed_bar_ts.setter
    def _last_processed_bar_ts(self, value: dict[str, datetime]) -> None:
        self._bar_orchestrator._last_processed_bar_ts = value

    @property
    def _current_bar_timestamp(self) -> datetime | None:
        return self._bar_orchestrator._current_bar_timestamp

    @_current_bar_timestamp.setter
    def _current_bar_timestamp(self, value: datetime | None) -> None:
        self._bar_orchestrator._current_bar_timestamp = value

    @property
    def _current_bar_index(self) -> int | None:
        return self._bar_orchestrator._current_bar_index

    @_current_bar_index.setter
    def _current_bar_index(self, value: int | None) -> None:
        self._bar_orchestrator._current_bar_index = value

    @property
    def _current_per_symbol_bar_index(self) -> int | None:
        return self._bar_orchestrator._current_per_symbol_bar_index

    @_current_per_symbol_bar_index.setter
    def _current_per_symbol_bar_index(self, value: int | None) -> None:
        self._bar_orchestrator._current_per_symbol_bar_index = value

    @property
    def _backtest_fill_bar_by_symbol(self) -> dict[str, int]:
        return self._bar_orchestrator._backtest_fill_bar_by_symbol

    @_backtest_fill_bar_by_symbol.setter
    def _backtest_fill_bar_by_symbol(self, value: dict[str, int]) -> None:
        self._bar_orchestrator._backtest_fill_bar_by_symbol = value

    @property
    def _bar_buffers(self) -> dict[tuple[str, str], Any]:
        return self._bar_orchestrator._bar_buffers

    @_bar_buffers.setter
    def _bar_buffers(self, value: dict[tuple[str, str], Any]) -> None:
        self._bar_orchestrator._bar_buffers = value

    @property
    def _consecutive_poll_failures(self) -> int:
        return self._bar_orchestrator._consecutive_poll_failures

    @_consecutive_poll_failures.setter
    def _consecutive_poll_failures(self, value: int) -> None:
        self._bar_orchestrator._consecutive_poll_failures = value

    @property
    def _is_disconnected(self) -> bool:
        return self._bar_orchestrator._is_disconnected

    @_is_disconnected.setter
    def _is_disconnected(self, value: bool) -> None:
        self._bar_orchestrator._is_disconnected = value

    # PositionLifecycleCoordinator fields are owned by PositionLifecycleCoordinator
    # but exposed as BotEngine proxies for backwards compat (tests direct access).
    @property
    def _today_trades(self) -> list[bool]:
        return self._position_lifecycle.today_trades

    @_today_trades.setter
    def _today_trades(self, value: list[bool]) -> None:
        # Replace contents of the live list so existing references stay valid;
        # assignment via BotEngine proxy (e.g. engine._today_trades = []) is
        # expected to mutate the coordinator's list in place.
        self._position_lifecycle.today_trades.clear()
        self._position_lifecycle.today_trades.extend(value)

    # SignalDecisionCoordinator DIAG fields are owned by SignalDecisionCoordinator
    # but exposed as BotEngine proxies for backwards compat (tests direct access).
    @property
    def _diag_signals_generated(self) -> int:
        return self._signal_decision._diag_signals_generated

    @_diag_signals_generated.setter
    def _diag_signals_generated(self, value: int) -> None:
        self._signal_decision._diag_signals_generated = value

    @property
    def _diag_dropped_ml_confidence(self) -> int:
        return self._signal_decision._diag_dropped_ml_confidence

    @_diag_dropped_ml_confidence.setter
    def _diag_dropped_ml_confidence(self, value: int) -> None:
        self._signal_decision._diag_dropped_ml_confidence = value

    @property
    def _diag_dropped_rr_ratio(self) -> int:
        return self._signal_decision._diag_dropped_rr_ratio

    @_diag_dropped_rr_ratio.setter
    def _diag_dropped_rr_ratio(self, value: int) -> None:
        self._signal_decision._diag_dropped_rr_ratio = value

    @property
    def _diag_dropped_cb_tripped(self) -> int:
        return self._signal_decision._diag_dropped_cb_tripped

    @_diag_dropped_cb_tripped.setter
    def _diag_dropped_cb_tripped(self, value: int) -> None:
        self._signal_decision._diag_dropped_cb_tripped = value

    @property
    def _diag_dropped_exposure(self) -> int:
        return self._signal_decision._diag_dropped_exposure

    @_diag_dropped_exposure.setter
    def _diag_dropped_exposure(self, value: int) -> None:
        self._signal_decision._diag_dropped_exposure = value

    @property
    def _diag_dropped_zero_size(self) -> int:
        return self._signal_decision._diag_dropped_zero_size

    @_diag_dropped_zero_size.setter
    def _diag_dropped_zero_size(self, value: int) -> None:
        self._signal_decision._diag_dropped_zero_size = value

    @property
    def _diag_dropped_existing_position(self) -> int:
        return self._signal_decision._diag_dropped_existing_position

    @_diag_dropped_existing_position.setter
    def _diag_dropped_existing_position(self, value: int) -> None:
        self._signal_decision._diag_dropped_existing_position = value

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Entry point — delegates coherent lifecycle sequence to RuntimeCoordinator.

        Dispatch ownership: sequence lives in RuntimeCoordinator (see
        core/runtime.py docstring). BotEngine supplies loop callables so
        RuntimeCoordinator can call back without reaching into BotEngine
        private state. This keeps the only place that sees both the
        CancelledError path and ``finally: _shutdown()`` inside the owner of
        ``_running``/``_shutdown_event``/``_bar_poll_task`` liveness.
        """
        await self._runtime.start(
            backtest_loop=self._bar_orchestrator.backtest_loop,
            live_loop=self._bar_orchestrator.live_paper_loop,
            bar_poll_loop=self._bar_orchestrator.bar_polling_loop,
            on_position_closed=self._on_position_closed if self._circuit_breaker is not None else None,
            on_order_filled=self._on_order_filled,
            strategy_count=len(self._strategies),
            symbols=self._config.strategy.symbols,
        )

    async def stop(self) -> None:
        await self._runtime.stop()

    @property
    def last_report(self) -> BacktestReport | None:
        return self._runtime.last_report

    # ------------------------------------------------------------------
    # Paper trading state persistence — delegated to AlertingCoordinator
    # ------------------------------------------------------------------

    async def _save_paper_state(self) -> None:
        import core.alerting as _am

        # Sync monkeypatched state file (tests patch bot_engine's var)
        if _PAPER_STATE_FILE != _am._PAPER_STATE_FILE:
            _am._PAPER_STATE_FILE = _PAPER_STATE_FILE
            _am._PAPER_STATE_DIR = _PAPER_STATE_DIR
        await self._alerting.save_paper_state()

    async def _load_paper_state(self) -> None:
        import core.alerting as _am

        if _PAPER_STATE_FILE != _am._PAPER_STATE_FILE:
            _am._PAPER_STATE_FILE = _PAPER_STATE_FILE
            _am._PAPER_STATE_DIR = _PAPER_STATE_DIR
        await self._alerting.load_paper_state()

    async def _write_paper_report(self) -> None:
        await self._alerting.write_paper_report()

    # ------------------------------------------------------------------
    # Trading loops — delegated to BarOrchestrator (owns 9 bar-timing fields)
    # ------------------------------------------------------------------

    # Thin wrappers preserved for backwards-compat (tests may call these)
    async def _live_paper_loop(self) -> None:
        await self._bar_orchestrator.live_paper_loop()

    async def _backtest_loop(self) -> None:
        await self._bar_orchestrator.backtest_loop()

    async def _bar_polling_loop(self) -> None:
        await self._bar_orchestrator.bar_polling_loop()

    # Injected callables for BarOrchestrator
    # process_exits_and_fills covers pending+exits+trailing (position lifecycle),
    # process_signals covers the signal pipeline (signal decision).
    # Naming makes it obvious at the call site what still lives in BotEngine.

    async def _on_backtest_start(self) -> None:
        """Thin wrapper delegating to SignalDecisionCoordinator for backwards compat."""
        await self._signal_decision.on_backtest_start()

    async def _handle_pending_fills(
        self,
        key: tuple[str, str],
        idx: int,
        all_bars: dict[tuple[str, str], list[OHLCV]],
    ) -> None:
        """Thin wrapper delegating to PositionLifecycleCoordinator for backwards compat.

        Preserves dependency 7 fill-bar anchoring via explicit dict passing.
        """
        await self._position_lifecycle.handle_pending_fills(
            key, idx, all_bars, self._bar_orchestrator._backtest_fill_bar_by_symbol
        )

    async def _handle_trailing_and_prices(
        self,
        bar: OHLCV,
        key: tuple[str, str],
        bar_buffers: dict[tuple[str, str], Any] | None = None,
        bars: list[OHLCV] | None = None,
    ) -> None:
        """Thin wrapper delegating to PositionLifecycleCoordinator for backwards compat."""
        await self._position_lifecycle.handle_trailing_and_prices(
            bar, key, bar_buffers=bar_buffers, bars=bars
        )

    # ------------------------------------------------------------------
    # Core pipeline — delegated to SignalDecisionCoordinator (deps 2/5/6/7)
    # ------------------------------------------------------------------

    async def _process_bars(self, bars: list[OHLCV]) -> None:
        """Thin wrapper delegating to SignalDecisionCoordinator for backwards compat."""
        await self._signal_decision.process_bars(bars)

    async def _submit_order_with_retry(
        self,
        signal: TradingSignal,
        size: Decimal,
        stops: StopLevels,
        entry_bar_index: BarIndex | None = None,
    ) -> ExecutionReport:
        """Thin wrapper delegating to SignalDecisionCoordinator for backwards compat."""
        return await self._signal_decision.submit_order_with_retry(signal, size, stops, entry_bar_index)

    async def _process_signal(
        self,
        signal: TradingSignal,
        bars: list[OHLCV],
    ) -> None:
        """Thin wrapper delegating to SignalDecisionCoordinator for backwards compat."""
        await self._signal_decision.process_signal(signal, bars)

    # ------------------------------------------------------------------
    # Backtest exit evaluation — delegated to PositionLifecycleCoordinator
    # ------------------------------------------------------------------

    async def _evaluate_exits(
        self,
        bar: OHLCV,
        bar_buffers: dict[tuple[str, str], Any] | None = None,
    ) -> None:
        """Thin wrapper delegating to PositionLifecycleCoordinator for backwards compat.

        Stop-before-TP ordering, ATR slippage vs maker-fee asymmetry, and the
        partial-TP branch are preserved byte-for-byte inside the coordinator.
        """
        await self._position_lifecycle.evaluate_exits(
            bar, bar_buffers if bar_buffers is not None else self._bar_orchestrator._bar_buffers
        )

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    async def _shutdown(self) -> None:
        await self._runtime._shutdown()

    async def _on_position_closed(self, event: Event) -> None:
        """Handle ``PositionClosed`` event — update circuit breaker with realized PnL."""
        cb = self._circuit_breaker
        if cb is None:
            return

        payload: PositionClosed = event.payload
        if payload.realized_pnl > Decimal("0"):
            await cb.record_win(payload.account, current_time=self._current_bar_timestamp)
        else:
            await cb.record_loss(abs(payload.realized_pnl), payload.account, current_time=self._current_bar_timestamp)

    async def _on_order_filled(self, event: Event) -> None:
        """Reconcile a late fill into an open position (H-10).

        ``LiveExecutor`` publishes ``EVENT_ORDER_FILLED`` when a fill arrives
        after ``submit_order`` already returned ``PENDING``.  Drain the
        executor's pending fill and open the position.  On the synchronous
        path the position is already opened directly in ``_process_signal``,
        so the already-open guard makes the open happen exactly once.
        """
        if not hasattr(self._executor, "process_pending"):
            return
        report: ExecutionReport = event.payload
        pending = await self._executor.process_pending([], report.symbol)
        for fill_report, signal, stops in pending:
            open_positions = await self._portfolio_tracker.get_open_positions()
            if fill_report.symbol in open_positions:
                continue
            try:
                await self._portfolio_tracker.open_position(
                    fill_report,
                    signal,
                    stops,
                    entry_bar_index=BarIndex(0),
                )
                logger.info(
                    "late_fill_position_opened",
                    symbol=fill_report.symbol,
                    signal_id=signal.idempotency_key,
                )
            except PortfolioError as exc:
                logger.warning(
                    "late_fill_position_skipped",
                    symbol=fill_report.symbol,
                    error=str(exc),
                )

    async def _on_shutdown_requested(self, event: Event) -> None:
        await self._runtime._on_shutdown_requested(event)

    async def _signal_handler(self, sig: signal.Signals) -> None:
        await self._runtime._signal_handler(sig)

    # ------------------------------------------------------------------
    # Alerting — delegated to AlertingCoordinator (composition)
    # ------------------------------------------------------------------

    def _build_alert_embed(
        self,
        event_type: str,
        symbol: str,
        equity: Decimal,
        extra_fields: list[dict[str, object]] | None = None,
        color: int = COLOR_INFO,
    ) -> dict[str, Any]:  # noqa: ANN401
        return self._alerting.build_alert_embed(
            event_type=event_type,
            symbol=symbol,
            equity=equity,
            extra_fields=extra_fields,
            color=color,
        )

    def _fire_paper_alert(
        self,
        event_type: str,
        symbol: str,
        equity: Decimal,
        extra_fields: list[dict[str, object]] | None = None,
        color: int = COLOR_INFO,
    ) -> None:
        return self._alerting.fire_paper_alert(
            event_type=event_type,
            symbol=symbol,
            equity=equity,
            extra_fields=extra_fields,
            color=color,
        )

    async def _check_drawdown_warning(self, bars: list[OHLCV]) -> None:
        await self._alerting.check_drawdown_warning(bars)

    async def _maybe_fire_daily_summary(self, bars: list[OHLCV]) -> None:
        await self._alerting.maybe_fire_daily_summary(bars, self._position_lifecycle.today_trades)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_signal_confidence(signal: TradingSignal) -> Decimal:
        """Thin wrapper delegating to SignalDecisionCoordinator for backwards compat."""
        from core.signal_decision import SignalDecisionCoordinator

        return SignalDecisionCoordinator._extract_signal_confidence(signal)

    async def _signal_qualifies_for_replacement(
        self,
        signal: TradingSignal,
        existing: Position,
    ) -> bool:
        """Thin wrapper delegating to SignalDecisionCoordinator for backwards compat."""
        return await self._signal_decision.signal_qualifies_for_replacement(signal, existing)

    @staticmethod
    def _config_error_code() -> Any:  # noqa: ANN401 — ErrorCode import would create cycle
        """Lazy import to avoid circular dependency at module level."""
        from infrastructure.exceptions import ErrorCode
        return ErrorCode.CONFIGURATION_ERROR

    @staticmethod
    def _config_strategy_signal_type() -> Any:  # noqa: ANN401 — import postponed
        """Lazy import of SignalType for the dummy predictor signal."""
        from infrastructure.enums import SignalType
        return SignalType.NEUTRAL

    @staticmethod
    def _config_strategy_strength() -> Any:  # noqa: ANN401 — import postponed
        """Lazy import of SignalStrength."""
        from infrastructure.enums import SignalStrength
        return SignalStrength.WEAK
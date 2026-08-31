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
from core.runtime import RuntimeCoordinator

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
        # Position-lifecycle (process_pending fill, _evaluate_exits, trailing/
        # update_prices, force-close) and signal-decision (_process_bars)
        # stay in BotEngine for now and are passed as injected callables
        # (precedent: RuntimeCoordinator receives backtest_loop/live_loop).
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
        # DIAG counters — temporary diagnostic counters for signal pipeline analysis
        self._diag_signals_generated: int = 0
        self._diag_dropped_ml_confidence: int = 0
        self._diag_dropped_rr_ratio: int = 0
        self._diag_dropped_cb_tripped: int = 0
        self._diag_dropped_exposure: int = 0
        self._diag_dropped_zero_size: int = 0
        self._diag_dropped_existing_position: int = 0

        # C-02 — per-day win/loss tracker for the daily summary alert.
        # Each closed position appends ``True`` (R-multiple > 0) or ``False``;
        # the list is reset at midnight UTC in ``AlertingCoordinator.maybe_fire_daily_summary``.
        self._today_trades: list[bool] = []
        # Wire injected callables — same positions as original inline calls
        # process_exits_and_fills (handle_pending_fills + evaluate_exits) covers
        # position lifecycle; process_signals covers the signal pipeline.
        # Trailing/update_prices stays inside BarOrchestrator via fallback to
        # preserve exact live/backtest buffer handling without extra glue.
        # Use dynamic wrappers so tests that reassign engine._process_bars
        # or engine._portfolio_tracker after construction are reflected in
        # the orchestrator (the orchestrator holds references captured at
        # init time; without this, spy reassignment would not be observed).
        self._bar_orchestrator.set_callables(
            handle_pending_fills=lambda key, idx, all_bars: self._handle_pending_fills(key, idx, all_bars),
            evaluate_exits=lambda bar: self._evaluate_exits(bar),
            process_signals=lambda bars: self._process_bars(bars),
            on_backtest_start=lambda: self._on_backtest_start(),
            get_today_trades=lambda: self._today_trades,
            fire_paper_alert=lambda *a, **kw: self._fire_paper_alert(*a, **kw),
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

    def __setattr__(self, name: str, value: object) -> None:
        # Propagate reassignments that tests perform after construction
        # (e.g. engine._process_bars = spy, engine._portfolio_tracker = mock).
        # The orchestrator captures references at init; without this, spies
        # would not be observed and snapshot cadence would diverge.
        object.__setattr__(self, name, value)
        if name == "_bar_orchestrator":
            return
        try:
            orch = object.__getattribute__(self, "_bar_orchestrator")
        except AttributeError:
            return
        if name == "_portfolio_tracker":
            orch._portfolio_tracker = value
        elif name == "_executor":
            orch._executor = value
        elif name == "_data_loader":
            orch._data_loader = value
        elif name == "_exchange_client":
            orch._exchange_client = value
        elif name == "_live_feed":
            orch._live_feed = value
        elif name == "_fire_paper_alert":
            # Test spy reassignment: update orchestrator's fire callable to the new spy
            orch._fire_paper_alert = value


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
        """Reset circuit breaker and DIAG counters at backtest start."""
        if self._circuit_breaker is not None:
            await self._circuit_breaker.reset()
        self._diag_signals_generated = 0
        self._diag_dropped_ml_confidence = 0
        self._diag_dropped_rr_ratio = 0
        self._diag_dropped_cb_tripped = 0
        self._diag_dropped_exposure = 0
        self._diag_dropped_zero_size = 0
        self._diag_dropped_existing_position = 0

    async def _handle_pending_fills(
        self,
        key: tuple[str, str],
        idx: int,
        all_bars: dict[tuple[str, str], list[OHLCV]],
    ) -> None:
        """Process pending fills for *key* at per-symbol index *idx*.

        Preserves dependency 7 fill-bar anchoring: on successful open,
        ``_backtest_fill_bar_by_symbol[symbol] = idx`` is written so the
        replacement veto counts from the fill bar, not the signal bar.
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
                self._backtest_fill_bar_by_symbol[
                    pending_signal.symbol
                ] = idx
            except PortfolioError as exc:
                logger.warning(
                    "pending_order_skipped",
                    symbol=pending_signal.symbol,
                    error=str(exc),
                )

    async def _handle_trailing_and_prices(
        self,
        bar: OHLCV,
        key: tuple[str, str],
    ) -> None:
        """Per-bar trailing stop update + mark-to-market."""
        buffer: Any = self._bar_buffers.get(key, [])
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

    # ------------------------------------------------------------------
    # Core pipeline
    # ------------------------------------------------------------------

    async def _process_bars(self, bars: list[OHLCV]) -> None:
        """Run the full trading pipeline for a set of bars."""
        if not bars:
            return

        bar = bars[-1]
        symbol = bar.symbol
        timeframe = bar.timeframe

        logger.info(
            "cycle_start",
            symbol=symbol,
            timeframe=timeframe.value,
            bar_timestamp=bar.timestamp.isoformat(),
        )

        try:
            # 1a. Reset daily counters before checking — in backtest mode, also
            #     reset peak equity each day so that drawdown is measured per-day.
            if self._circuit_breaker is not None:
                await self._circuit_breaker.reset_daily_state(
                    current_time=bar.timestamp,
                    reset_peak=self._mode == TradingMode.BACKTEST,
                )

            # 1b. Sync bar-level peak equity from portfolio tracker (live/paper only)
            #     In backtest mode, _update_peak_equity() inside check() handles
            #     peak tracking from current equity on every bar.  The portfolio
            #     tracker's peak_equity is the all-time peak and would defeat the
            #     daily _peak_equity reset.
            if self._circuit_breaker is not None and self._mode != TradingMode.BACKTEST:
                await self._circuit_breaker.sync_peak_equity(
                    self._portfolio_tracker.peak_equity
                )

            # 1c. Check circuit breaker on every bar — not just when signals exist
            if self._circuit_breaker is not None:
                account = await self._portfolio_tracker.snapshot()
                cb_result = await self._circuit_breaker.check(
                    account, current_time=bar.timestamp
                )
                if cb_result.tripped:
                    logger.warning(
                        "circuit_breaker_tripped_no_signal",
                        reason=cb_result.reason,
                        equity=str(account.equity),
                    )
                    # Alert: circuit breaker tripped (paper mode only)
                    try:
                        self._fire_paper_alert(
                            event_type="circuit_breaker_tripped",
                            symbol=symbol,
                            equity=account.equity,
                            extra_fields=[
                                {"name": "Reason", "value": str(cb_result.reason), "inline": False},
                            ],
                            color=COLOR_CRITICAL,
                        )
                    except Exception:  # noqa: BLE001 — alerting must never block trading
                        logger.exception("paper_alert_cb_tripped_failed", symbol=symbol)
                    return

            # 1. Build signal context
            account = await self._portfolio_tracker.snapshot()

            # Get ML prediction
            dummy_signal = TradingSignal(
                symbol=symbol,
                timeframe=timeframe,
                signal_type=self._config_strategy_signal_type(),
                strength=self._config_strategy_strength(),
                bar_timestamp=MarketTime(bar.timestamp),
                created_at=WallClockTime(datetime.now(UTC)),
                strategy_id="_predictor",
                idempotency_key=TradingSignal.generate_idempotency_key(
                    symbol=symbol,
                    timeframe=timeframe,
                    bar_timestamp=bar.timestamp,
                    signal_type=self._config_strategy_signal_type(),
                    strategy_id="_predictor",
                ),
                amount=Decimal("1"),
                current_price=bar.close,
                metadata={"ml_prediction": {"direction": 0, "confidence": 0.0, "regime": "unknown", "model_version": "0", "feature_hash": ""}},
            )
            prediction = await self._ml_predictor.predict(bars, dummy_signal)

            context = (
                SignalContextBuilder()
                .with_bars(bars)
                .with_symbol(symbol)
                .with_timeframe(timeframe)
                .with_ml_prediction(prediction)
                .with_account(account)
                .build()
            )
            correlation_id = context.correlation_id
            bind_contextvars(correlation_id=correlation_id)

            # 2. Run strategies concurrently
            all_signals: list[TradingSignal] = []
            tasks = [s.generate_signals_guarded(context) for s in self._strategies]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            for result in results:
                if isinstance(result, BaseException):
                    logger.error("strategy_error", error=str(result))
                else:
                    all_signals.extend(result)

            if not all_signals:
                logger.info("cycle_no_signals", symbol=symbol)
                return

            # 3. Filter then combine signals (F-03: filter before combine)
            filtered = self._ml_confidence_filter.filter(all_signals)
            combined = self._signal_combiner.combine(filtered)

            # DIAG: count signals entering pipeline
            self._diag_signals_generated += len(all_signals)
            self._diag_dropped_ml_confidence += len(all_signals) - len(combined)

            logger.info(
                "cycle_signals",
                symbol=symbol,
                signals_generated=len(all_signals),
                signals_approved=len(combined),
            )

            # 4. Process each approved signal
            for signal in combined:
                if self._shutdown_event.is_set():
                    return
                await self._process_signal(signal, bars)

        except (DataFetchError, StrategyError, MLError, RiskCalculationError) as exc:
            logger.error("cycle_error", error=str(exc), error_type=type(exc).__name__, symbol=symbol, timeframe=timeframe.value)
        except Exception as exc:  # noqa: BLE001 — truly unexpected, log + re-raise
            logger.critical("cycle_error_unexpected", error=str(exc), error_type=type(exc).__name__, symbol=symbol, timeframe=timeframe.value)
            raise
        finally:
            clear_contextvars()

    async def _submit_order_with_retry(
        self,
        signal: TradingSignal,
        size: Decimal,
        stops: StopLevels,
        entry_bar_index: BarIndex | None = None,
    ) -> ExecutionReport:
        """Submit an order with bounded retries on transient failures (C-04).

        Only ``ExecutionError``s flagged ``retryable=True`` are retried with
        backoff.  All attempts carry the same idempotency key, so a retry
        after a network timeout that actually reached the exchange is
        rejected by the registry (``DuplicateOrderError`` is non-retryable)
        rather than double-filled.  Exhausting retries re-raises the last
        error for the caller's generic handler.

        ``entry_bar_index`` (optional) is the signal-time per-symbol bar index
        that must thread through to the executor so the backtest ``PendingOrder``
        can record the SIGNAL bar (leakage-safe for ML) rather than the fill
        bar.  It is only forwarded to the executor when supplied by the caller;
        non-backtest executors are never sent it.
        """
        delays: list[float] = [0.0, *_ORDER_SUBMIT_RETRY_DELAYS_SECONDS]
        last_exc: ExecutionError | None = None
        for attempt, delay in enumerate(delays):
            if delay > 0.0:
                logger.warning(
                    "order_submit_retry",
                    signal_id=signal.idempotency_key,
                    attempt=attempt,
                    delay_seconds=delay,
                )
                await asyncio.sleep(delay)
            try:
                if entry_bar_index is not None:
                    return await self._executor.submit_order(  # type: ignore[call-arg]
                        signal, size, stops, entry_bar_index=entry_bar_index,
                    )
                return await self._executor.submit_order(signal, size, stops)
            except ExecutionError as exc:
                if not exc.retryable:
                    raise
                last_exc = exc
                continue
        assert last_exc is not None
        raise last_exc

    async def _process_signal(
        self,
        signal: TradingSignal,
        bars: list[OHLCV],
    ) -> None:
        """Evaluate risk, compute stops, size position, and submit order."""
        try:
            # 1. Risk evaluation — compute stops FIRST to enable R:R gating
            account = await self._portfolio_tracker.snapshot()
            stops = await self._risk_manager.compute_stops(signal, bars)
            decision = await self._risk_manager.evaluate(signal, account, stops=stops, current_time=self._current_bar_timestamp)
            if not decision.approved:
                # DIAG: classify rejection reason and increment corresponding counter
                reason_lower = decision.reason.lower()
                if "circuit breaker" in reason_lower:
                    self._diag_dropped_cb_tripped += 1
                elif "rr" in reason_lower or "reward" in reason_lower:
                    self._diag_dropped_rr_ratio += 1
                elif "exposure" in reason_lower or "max open" in reason_lower:
                    self._diag_dropped_exposure += 1
                elif "ml confidence" in reason_lower:
                    self._diag_dropped_ml_confidence += 1
                # HOLD/NEUTRAL signals are expected, not a pipeline loss — no counter
                logger.debug(
                    "DIAG_signal_rejected_by_risk",
                    symbol=signal.symbol,
                    strategy_id=signal.strategy_id,
                    reason=decision.reason,
                )
                return

            # 2. Inject stop prices into signal metadata so the position
            #    sizer can read signal.metadata["stop_price"].
            enriched_metadata = dict(signal.metadata)
            enriched_metadata["stop_price"] = str(stops.stop_loss)
            enriched_metadata["take_profit_price"] = str(stops.take_profit)
            signal = replace(signal, metadata=enriched_metadata)

            # 3. Size position — per-symbol R-history so one symbol's trades
            #    don't infect every other symbol's Kelly fraction.
            per_symbol_account = await self._portfolio_tracker.snapshot(signal.symbol)
            size = await self._risk_manager.size_position(signal, per_symbol_account, decision)
            logger.info(
                "size_transform",
                stage="after_size_position_return",
                size=str(size),
                symbol=signal.symbol,
                strategy_id=signal.strategy_id,
                signal_type=signal.signal_type.value,
                decision_max_position_size=str(decision.max_position_size),
                decision_size_multiplier=str(decision.size_multiplier),
            )
            if size <= Decimal("0"):
                self._diag_dropped_zero_size += 1
                logger.info(
                    "DIAG_zero_size_increment",
                    size_returned=str(size),
                    signal_symbol=signal.symbol,
                    signal_strategy=signal.strategy_id,
                    path="size_position_returned_zero",
                    signal_type=signal.signal_type.value,
                )
                return

            # 3a. Guard: skip or replace if position already open for this symbol
            open_positions = await self._portfolio_tracker.get_open_positions()
            if signal.symbol in open_positions:
                existing = open_positions[signal.symbol]
                if await self._signal_qualifies_for_replacement(signal, existing):
                    # Close existing position at current bar price
                    fill_price = signal.current_price
                    close_fee = (
                        self._config.execution.taker_fee_pct
                        * existing.quantity
                        * fill_price
                    )
                    realized_pnl = await self._portfolio_tracker.close_position(
                        symbol=signal.symbol,
                        fill_price=fill_price,
                        fee=close_fee,
                        reason="signal_replacement",
                    )
                    logger.info(
                        "signal_replaced",
                        symbol=signal.symbol,
                        old_strategy=existing.strategy_id,
                        new_strategy=signal.strategy_id,
                        old_confidence=str(existing.entry_confidence),
                        new_confidence=str(self._extract_signal_confidence(signal)),
                        realized_pnl=str(realized_pnl),
                    )
                    # Alert: position closed due to signal replacement (paper mode only)
                    try:
                        post_replace_snapshot = await self._portfolio_tracker.snapshot()
                        self._fire_paper_alert(
                            event_type="position_closed",
                            symbol=signal.symbol,
                            equity=post_replace_snapshot.equity,
                            extra_fields=[
                                {"name": "Side", "value": existing.side.name, "inline": True},
                                {"name": "Entry Price", "value": f"{existing.entry_price:.6f}", "inline": True},
                                {"name": "Size", "value": f"{existing.quantity:.6f}", "inline": True},
                                {"name": "PnL", "value": f"{realized_pnl:.6f}", "inline": True},
                                {"name": "Exit Reason", "value": "signal_replacement", "inline": False},
                            ],
                            color=COLOR_WARNING,
                        )
                    except Exception:  # noqa: BLE001 — alerting must never block trading
                        logger.exception("paper_alert_position_closed_replace_failed", symbol=signal.symbol)
                    # Fall through to open new position
                else:
                    self._diag_dropped_existing_position += 1
                    logger.debug(
                        "DIAG_dropped_existing_position",
                        symbol=signal.symbol,
                        strategy_id=signal.strategy_id,
                        reason="replacement_not_stronger",
                    )
                    return

            # 3b. Submit order (C-04) — bounded retry on retryable failures.
            # Capture the signal-time per-symbol bar index so the backtest
            # executor can carry the TRUE SIGNAL bar (not the later fill bar)
            # into Position.entry_bar_index for ML-leakage safety.  In backtest
            # this is set (per-pair) just before _process_bars; elsewhere None.
            if self._mode == TradingMode.BACKTEST and self._current_per_symbol_bar_index is not None:
                signal_bar_idx: int | None = self._current_per_symbol_bar_index
            else:
                signal_bar_idx = None
            report = await self._submit_order_with_retry(
                signal, size, stops,
                entry_bar_index=None if signal_bar_idx is None else BarIndex(signal_bar_idx),
            )

            # 4. Track position in portfolio (skip pending orders — filled via process_pending)
            if report.status != "PENDING":
                # Fix 6: Use per-symbol bar index so entry_bar_index is consistent
                # with the per-symbol counter used in replacement checks.
                per_sym_idx = self._current_per_symbol_bar_index if self._mode == TradingMode.BACKTEST else self._current_bar_index
                await self._portfolio_tracker.open_position(
                    report, signal, stops,
                    # Non-backtest modes have no per-symbol bar index.  Mirror the
                    # _on_order_filled placeholder convention (BarIndex(0)) rather
                    # than writing None, which would serialize to a null "bars_held"
                    # and crash paper-state restore on the next restart.
                    entry_bar_index=BarIndex(0) if per_sym_idx is None else BarIndex(per_sym_idx),
                )
                logger.info(
                    "order_submitted",
                    symbol=signal.symbol,
                    signal_id=signal.idempotency_key,
                    size=str(size),
                    fill_price=str(report.filled_price),
                )
            else:
                logger.info(
                    "order_pending_next_bar",
                    symbol=signal.symbol,
                    signal_id=signal.idempotency_key,
                    size=str(size),
                )

            # Alert: position opened (paper mode only)
            try:
                post_open_snapshot = await self._portfolio_tracker.snapshot()
                self._fire_paper_alert(
                    event_type="position_opened",
                    symbol=signal.symbol,
                    equity=post_open_snapshot.equity,
                    extra_fields=[
                        {"name": "Side", "value": signal.signal_type.name, "inline": True},
                        {"name": "Entry Price", "value": f"{report.filled_price:.6f}", "inline": True},
                        {"name": "Size", "value": f"{size:.6f}", "inline": True},
                    ],
                    color=COLOR_SUCCESS,
                )
            except Exception:  # noqa: BLE001 — alerting must never block trading
                logger.exception("paper_alert_position_opened_failed", symbol=signal.symbol)

        except Exception:  # noqa: BLE001 — per-signal, never crash loop
            logger.exception(
                "signal_processing_error",
                symbol=signal.symbol,
                signal_id=signal.idempotency_key,
            )

    # ------------------------------------------------------------------
    # Backtest exit evaluation
    # ------------------------------------------------------------------

    async def _evaluate_exits(self, bar: OHLCV) -> None:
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
            buffer: Any = self._bar_buffers.get(key, [])
            if len(buffer) >= 15:
                highs = [b.high for b in buffer]
                lows = [b.low for b in buffer]
                closes = [b.close for b in buffer]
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
            self._fire_paper_alert(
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
        await self._alerting.maybe_fire_daily_summary(bars, self._today_trades)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_signal_confidence(signal: TradingSignal) -> Decimal:
        """Extract raw ml_prediction confidence from signal metadata as Decimal."""
        ml_raw = signal.metadata.get("ml_prediction", {})
        if isinstance(ml_raw, dict):
            return Decimal(str(ml_raw.get("confidence", "0")))
        return Decimal("0")

    async def _signal_qualifies_for_replacement(
        self,
        signal: TradingSignal,
        existing: Position,
    ) -> bool:
        """Check whether *signal* is strong enough to replace *existing* position."""
        # 1. Config gate
        if not self._config.execution.signal_replacement_enabled:
            return False

        # 2. Confidence delta check
        new_conf = self._extract_signal_confidence(signal)
        min_delta = self._config.execution.signal_replacement_min_confidence_delta
        if new_conf < existing.entry_confidence + min_delta:
            return False

        # 3. Minimum holding bars (backtest only — per-symbol bar index available)
        if self._mode == TradingMode.BACKTEST and self._current_per_symbol_bar_index is not None:
            min_bars = self._config.execution.signal_replacement_min_holding_bars
            # Position.entry_bar_index now records the SIGNAL bar (leakage-safe
            # for ML export).  The min-holding veto must keep counting bars held
            # since the position OPENED (fill bar) — not since the signal fired —
            # otherwise a fill delay would shift replacement timing and alter
            # trading decisions.  The fill bar is preserved per-symbol by the
            # backtest fill path; fall back to entry_bar_index only defensively.
            position_fill_bar = self._backtest_fill_bar_by_symbol.get(
                signal.symbol, existing.entry_bar_index,
            )
            bars_held = self._current_per_symbol_bar_index - position_fill_bar
            logger.debug(
                "replacement_min_bars_check",
                symbol=signal.symbol,
                bars_held=bars_held,
                min_bars=min_bars,
                would_block=(bars_held < min_bars),
                current_per_symbol_bar_index=self._current_per_symbol_bar_index,
                entry_bar_index=existing.entry_bar_index,
                position_fill_bar=position_fill_bar,
            )
            if bars_held < min_bars:
                logger.debug(
                    "replacement_blocked_min_bars",
                    symbol=signal.symbol,
                    bars_held=bars_held,
                    min_bars=min_bars,
                )
                return False

        return True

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
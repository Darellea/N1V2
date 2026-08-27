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


def install_signal_handlers(
    loop: asyncio.AbstractEventLoop,
    handler: Callable[[signal.Signals], Coroutine[Any, Any, None]],
) -> None:
    """Register SIGTERM/SIGINT shutdown handlers with a Windows-safe fallback.

    On POSIX this uses ``loop.add_signal_handler``, so Linux behavior is
    unchanged and the fallback path is never reached.  On Windows
    ``loop.add_signal_handler`` raises ``NotImplementedError``; we fall back
    to ``signal.signal`` with a synchronous callback that bridges the OS
    signal handoff back into the running event loop via
    ``loop.call_soon_threadsafe`` — running the exact same async shutdown
    coroutine on the loop thread.
    """

    def _schedule(sig: signal.Signals) -> None:
        asyncio.create_task(handler(sig))

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            # add_signal_handler invokes the callback with the *args it was given
            loop.add_signal_handler(sig, _schedule, sig)
        except NotImplementedError:
            # Windows: add_signal_handler is not implemented. Bridge the
            # stdlib signal.signal callback into the event loop.

            def _sync_shutdown(
                _signum: int,
                _frame: object,
                *,
                s: signal.Signals = sig,
            ) -> None:
                loop.call_soon_threadsafe(_schedule, s)

            try:
                signal.signal(sig, _sync_shutdown)
            except (NotImplementedError, ValueError):
                # Signal delivery not supported on this platform — log and
                # continue; KeyboardInterrupt (Ctrl+C) remains the backstop.
                logger.warning(
                    "signal_handler_fallback_unavailable",
                    signal=sig.name,
                )
        except ValueError:
            # add_signal_handler raised ValueError (loop not running in the
            # main thread); signal.signal would hit the same limitation.
            logger.warning(
                "signal_handler_unavailable",
                signal=sig.name,
            )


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
        # Tracks whether the drawdown_warning has been emitted for the current
        # drawdown excursion.  Reset to False when drawdown falls back below
        # the warn threshold so a new warning can fire on the next excursion.
        self._drawdown_warn_emitted: bool = False
        self._warmup_complete: bool = False
        self._last_processed_bar_ts: dict[str, datetime] = {}

        self._shutdown_event = asyncio.Event()
        self._running = False
        self._bar_poll_task: asyncio.Task[None] | None = None
        self._current_bar_timestamp: datetime | None = None
        self._current_bar_index: int | None = None
        self._current_per_symbol_bar_index: int | None = None
        # Backtest only — maps symbol -> per-symbol bar index at which the
        # CURRENTLY open position actually FILLED (i.e. opened).  Kept distinct
        # from Position.entry_bar_index, which now records the SIGNAL bar (for
        # ML-leakage safety on the exported field).  The signal-replacement
        # min-holding veto must keep counting bars held since the position
        # OPENED (fill bar), not since the signal fired, so this fill-bar basis
        # is preserved here to keep the veto trading-inert.
        self._backtest_fill_bar_by_symbol: dict[str, int] = {}
        self._last_report: BacktestReport | None = None
        self._bar_buffers: dict[tuple[str, str], list[OHLCV]] = {}

        # DIAG counters — temporary diagnostic counters for signal pipeline analysis
        self._diag_signals_generated: int = 0
        self._diag_dropped_ml_confidence: int = 0
        self._diag_dropped_rr_ratio: int = 0
        self._diag_dropped_cb_tripped: int = 0
        self._diag_dropped_exposure: int = 0
        self._diag_dropped_zero_size: int = 0
        self._diag_dropped_existing_position: int = 0

        # Disconnect tracking — counter increments on each bar_poll_error;
        # reset on successful poll.  When counter reaches _POLL_FAILURE_THRESHOLD
        # the engine fires an ``exchange_disconnected`` alert and latches
        # ``_is_disconnected`` until polling recovers.
        self._consecutive_poll_failures: int = 0
        self._is_disconnected: bool = False

        # Daily summary — tracks the last UTC date a ``daily_summary`` alert was
        # emitted so it fires at most once per calendar day (paper mode only).
        self._last_daily_summary_date: date | None = None
        # C-02 — per-day win/loss tracker for the daily summary alert.
        # Each closed position appends ``True`` (R-multiple > 0) or ``False``;
        # the list is reset at midnight UTC in ``_maybe_fire_daily_summary``.
        self._today_trades: list[bool] = []

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Entry point — validate config, start watchdog, enter trading loop."""
        self._config.validate_for_mode(self._mode)

        bind_contextvars(trading_mode=self._mode.value, mode=self._mode.value)

        self._shutdown_event.clear()
        self._running = True

        # Subscribe to BotShutdownRequested for external shutdown triggers
        await self._event_bus.subscribe(
            EVENT_BOT_SHUTDOWN_REQUESTED,
            self._on_shutdown_requested,
        )

        # Subscribe to position closed events for circuit breaker recording
        if self._circuit_breaker is not None:
            await self._event_bus.subscribe(
                EVENT_POSITION_CLOSED,
                self._on_position_closed,
            )

        # Reconcile late fills (H-10) — LiveExecutor publishes this only when
        # a fill arrives after submit_order already returned PENDING.
        await self._event_bus.subscribe(
            EVENT_ORDER_FILLED,
            self._on_order_filled,
        )

        # Register signal handlers for graceful termination (POSIX + Windows)
        loop = asyncio.get_running_loop()
        install_signal_handlers(loop, self._signal_handler)

        # Start watchdog monitoring
        await self._watchdog.start()

        # Start portfolio tracker
        await self._portfolio_tracker.start()

        logger.info(
            "bot_started",
            mode=self._mode.value,
            strategy_count=len(self._strategies),
            symbols=self._config.strategy.symbols,
        )

        # Start bar polling for LIVE/PAPER modes only
        if self._mode not in (TradingMode.BACKTEST, TradingMode.OPTIMIZE):
            self._bar_poll_task = asyncio.create_task(self._bar_polling_loop())

        try:
            if self._mode in (TradingMode.BACKTEST, TradingMode.OPTIMIZE):
                await self._backtest_loop()
            else:
                await self._live_paper_loop()
        except asyncio.CancelledError:
            logger.info("bot_loop_cancelled")
        finally:
            await self._shutdown()

    async def stop(self) -> None:
        """Request a graceful shutdown — finishes current cycle then stops."""
        if self._shutdown_event.is_set():
            return
        self._shutdown_event.set()
        logger.info("bot_stop_requested")

    @property
    def last_report(self) -> BacktestReport | None:
        """BacktestReport from the most recent _backtest_loop() run. None if not yet run."""
        return self._last_report

    # ------------------------------------------------------------------
    # Paper trading state persistence
    # ------------------------------------------------------------------

    async def _save_paper_state(self) -> None:
        """Persist open positions and equity to disk (paper mode only).

        Writes to a temporary file then atomically renames to prevent
        corrupt reads on crash mid-write.  Uses ``asyncio.to_thread()``
        to avoid blocking the event loop.
        """
        if self._mode != TradingMode.PAPER:
            return

        try:
            snapshot = await self._portfolio_tracker.snapshot()
            positions = await self._portfolio_tracker.get_open_positions()

            state: dict[str, Any] = {
                "equity": str(snapshot.equity),
                "cash": str(snapshot.balance),
                "positions": [
                    {
                        "symbol": p.symbol,
                        "side": p.side.name,
                        "quantity": str(p.quantity),
                        "entry_price": str(p.entry_price),
                        "stop_loss": str(p.stop_loss),
                        "take_profit": str(p.take_profit),
                        "entry_fee": str(p.entry_fee),
                        "bars_held": p.entry_bar_index,
                    }
                    for p in positions.values()
                ],
                "timestamp": datetime.now(UTC).isoformat(),
                "mode": "paper",
            }

            _PAPER_STATE_DIR.mkdir(parents=True, exist_ok=True)
            tmp_path = _PAPER_STATE_FILE.with_suffix(".json.tmp")
            await asyncio.to_thread(_write_json_atomic, tmp_path, _PAPER_STATE_FILE, state)

            logger.debug(
                "paper_state_saved",
                position_count=len(state["positions"]),
                equity=state["equity"],
            )
        except Exception:  # noqa: BLE001 — never crash the loop on save failure
            logger.exception("paper_state_save_failed")

    async def _load_paper_state(self) -> None:
        """Restore portfolio state from persisted snapshot (paper mode only).

        If the state file exists, reconstructs ``Position`` objects and calls
        ``portfolio_tracker.restore_state()``.  Logs ``paper_state_restored``
        with position count and equity.  Skips individual positions that fail
        to restore and logs a warning for each.
        """
        if self._mode != TradingMode.PAPER:
            return

        if not _PAPER_STATE_FILE.exists():
            return

        try:
            raw: dict[str, Any] = await asyncio.to_thread(_read_json, _PAPER_STATE_FILE)

            cash = Decimal(raw["cash"])
            restored_positions: dict[str, Position] = {}

            for pos_data in raw.get("positions", []):
                try:
                    side = SignalType[pos_data["side"]]
                    position = Position(
                        symbol=pos_data["symbol"],
                        side=side,
                        quantity=Decimal(pos_data["quantity"]),
                        entry_price=Decimal(pos_data["entry_price"]),
                        current_price=Decimal(pos_data["entry_price"]),
                        unrealized_pnl=Decimal("0"),
                        stop_loss=Decimal(pos_data["stop_loss"]),
                        take_profit=Decimal(pos_data["take_profit"]),
                        opened_at=WallClockTime(datetime.now(UTC)),
                        entry_fee=Decimal(pos_data.get("entry_fee", "0")),
                        # Tolerate legacy state files that serialized entry_bar_index
                        # as null (pre-fix instant-fill writes) — default to BarIndex(0).
                        # Non-numeric non-null values still fail loudly via int().
                        entry_bar_index=BarIndex(int(pos_data.get("bars_held") or 0)),
                    )
                    restored_positions[position.symbol] = position
                except (KeyError, ValueError, TypeError) as exc:
                    logger.warning(
                        "paper_state_position_restore_failed",
                        symbol=pos_data.get("symbol", "unknown"),
                        error=str(exc),
                    )
                    continue

            await self._portfolio_tracker.restore_state(restored_positions, cash)

            logger.warning(
                "paper_state_restored",
                position_count=len(restored_positions),
                equity=raw.get("equity", "0"),
            )
        except Exception:  # noqa: BLE001 — never crash the loop on load failure
            logger.exception("paper_state_load_failed")

    # ------------------------------------------------------------------
    # Paper trading end-of-run report
    # ------------------------------------------------------------------

    async def _write_paper_report(self) -> None:
        """Generate and persist end-of-run paper trading report.

        Only runs in PAPER mode.  Builds a ``BacktestResult`` with a single
        snapshot (the current portfolio state) and delegates to
        ``BacktestReportGenerator`` for metric computation.  Writes the
        report to ``reports/paper_report_{timestamp}.json``.
        """
        if self._mode != TradingMode.PAPER:
            return

        r_history = self._portfolio_tracker.get_r_history()
        if not r_history:
            logger.warning("paper_report_skipped", reason="no_closed_trades")
            return

        try:
            from backtest.report import BacktestReport, BacktestReportGenerator, _compute_annualization_factor

            # Take a final snapshot for the equity curve
            snapshot = await self._portfolio_tracker.snapshot()
            equity_curve = [snapshot.equity]

            generator = BacktestReportGenerator(
                config=self._config,
                tracker=self._portfolio_tracker,
            )
            trade_stats = generator._compute_trade_stats()
            # Paper report has a single snapshot → len < 2, sharpe/sortino = 0.
            # Factor passed for signature correctness only.
            _paper_tf = [tf.value for tf in self._config.strategy.timeframes]
            _paper_factor = _compute_annualization_factor(_paper_tf)
            report = BacktestReport(
                total_return_pct=BacktestReportGenerator._compute_total_return(equity_curve),
                max_drawdown_pct=BacktestReportGenerator._compute_max_drawdown(equity_curve),
                sharpe_ratio=BacktestReportGenerator._compute_sharpe(equity_curve, _paper_factor),
                sortino_ratio=BacktestReportGenerator._compute_sortino(equity_curve, _paper_factor),
                total_trades=trade_stats["total_trades"],
                win_rate=trade_stats["win_rate"],
                avg_win_r=trade_stats["avg_win_r"],
                avg_loss_r=trade_stats["avg_loss_r"],
                profit_factor=trade_stats["profit_factor"],
                expectancy=trade_stats["expectancy"],
                total_fees_paid=self._portfolio_tracker.get_total_fees_paid(),
                equity_curve=equity_curve,
            )

            # Serialize to reports/ directory
            reports_dir = Path(__file__).parent.parent / "reports"
            reports_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
            report_path = reports_dir / f"paper_report_{timestamp}.json"

            class _PaperReportEncoder(json.JSONEncoder):
                """JSON encoder that converts ``Decimal`` to ``str`` and
                ``datetime`` to ISO 8601 ``str``.
                """

                def default(self, o: object) -> object:  # noqa: ANN401 — JSON-native types only
                    if isinstance(o, Decimal):
                        return str(o)
                    if isinstance(o, datetime):
                        return o.isoformat()
                    return super().default(o)

            report_data = asdict(report)
            await asyncio.to_thread(
                lambda: report_path.write_text(
                    json.dumps(report_data, cls=_PaperReportEncoder, indent=2),
                    encoding="utf-8",
                ),
            )

            logger.info(
                "paper_report_written",
                path=str(report_path),
                trades=len(r_history),
            )
        except Exception:  # noqa: BLE001 — never crash shutdown on report failure
            logger.exception("paper_report_generation_failed")

    # ------------------------------------------------------------------
    # Trading loops
    # ------------------------------------------------------------------

    async def _live_paper_loop(self) -> None:
        """Event-driven loop for LIVE and PAPER modes.

        Subscribes to ``NewBarEvent`` and runs the full pipeline on each bar.
        In PAPER mode, persists portfolio state to disk after each bar so that
        open positions survive a process restart.
        """
        # Restore persisted state on startup (paper mode only)
        await self._load_paper_state()

        bar_queue: asyncio.Queue[list[OHLCV]] = asyncio.Queue()

        async def _on_new_bar(event: Event) -> None:
            bars: list[OHLCV] = event.payload["bars"]
            await bar_queue.put(bars)

        await self._event_bus.subscribe(EVENT_NEW_BAR, _on_new_bar)

        while not self._shutdown_event.is_set():
            try:
                bars = await asyncio.wait_for(
                    bar_queue.get(),
                    timeout=1.0,
                )
                if bars:
                    # Minimum bar count guard (paper mode only) — skip processing
                    # until the buffer has enough bars for indicator warmup.
                    if self._mode == TradingMode.PAPER and len(bars) < BACKTEST_WARMUP_BARS:
                        logger.debug("waiting_for_warmup_bars", current=len(bars), required=BACKTEST_WARMUP_BARS)
                        continue
                    if self._mode == TradingMode.PAPER and not self._warmup_complete:
                        logger.info("warmup_complete", bars=len(bars))
                        self._warmup_complete = True
                    # 0. Update fill simulator with current bars (ATR-based slippage)
                    if hasattr(self._executor, "set_bars"):
                        self._executor.set_bars(bars)  # type: ignore[union-attr]
                    # 1. Evaluate stop-loss / take-profit exits before new signal processing
                    #    PAPER/LIVE: only the newest bar — iterating all historical bars would
                    #    re-evaluate exits on stale data (Finding 6 / Fix 9).
                    await self._evaluate_exits(bars[-1])
                    # 1a. Per-bar trailing stop update (Fix 15b) — computed from the full bar
                    #     buffer (period 14, min 15 bars).  No-op internally when
                    #     stop_calculator != "trailing".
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
                    # 2. Mark-to-market all open positions
                    prices = {bar.symbol: bar.close for bar in bars}
                    await self._portfolio_tracker.update_prices(prices)
                    # 3. Bar timestamp deduplication (paper mode only)
                    #     Skip signal processing if this bar was already processed.
                    symbol = bars[-1].symbol
                    last_bar_ts = bars[-1].timestamp
                    _should_process_signals = True
                    if self._mode == TradingMode.PAPER:
                        if last_bar_ts == self._last_processed_bar_ts.get(symbol):
                            logger.debug("bar_already_processed", symbol=symbol, bar_ts=last_bar_ts)
                            _should_process_signals = False
                        else:
                            logger.info("new_bar_detected", symbol=symbol, bar_ts=last_bar_ts, bars_in_buffer=len(bars))
                            self._last_processed_bar_ts[symbol] = last_bar_ts
                    # 4. Process new signals / strategy logic (skipped on duplicate bars)
                    if _should_process_signals:
                        await self._process_bars(bars)
                    # 5. Persist state after each bar (paper mode only)
                    await self._save_paper_state()
                    # 6. Drawdown warning check (paper mode only)
                    await self._check_drawdown_warning(bars)
                    # 7. Daily summary alert (paper mode only, once per UTC day)
                    await self._maybe_fire_daily_summary(bars)
            except asyncio.TimeoutError:
                continue
            except (StrategyError, RiskCalculationError, ExecutionError, DataFetchError) as exc:
                logger.error("trading_loop_error", error=str(exc), error_type=type(exc).__name__)
                # Alert: paper-trading loop caught a known error (fire-and-forget)
                self._fire_paper_alert(
                    event_type="paper_exception",
                    symbol="PORTFOLIO",
                    equity=Decimal("0"),
                    extra_fields=[
                        {"name": "Error Type", "value": type(exc).__name__, "inline": True},
                        {"name": "Error", "value": str(exc)[:500], "inline": False},
                    ],
                    color=COLOR_WARNING,
                )
            except Exception as exc:  # noqa: BLE001 — truly unexpected, log + re-raise
                logger.critical("unexpected_trading_loop_error", error=str(exc), error_type=type(exc).__name__)
                # Alert: paper-trading loop caught an UNHANDLED exception (critical)
                self._fire_paper_alert(
                    event_type="paper_exception",
                    symbol="PORTFOLIO",
                    equity=Decimal("0"),
                    extra_fields=[
                        {"name": "Error Type", "value": type(exc).__name__, "inline": True},
                        {"name": "Error", "value": str(exc)[:500], "inline": False},
                        {"name": "Severity", "value": "unhandled", "inline": True},
                    ],
                    color=COLOR_CRITICAL,
                )
                raise

    async def _backtest_loop(self) -> None:
        """Historical bar iteration for BACKTEST mode — time-synchronised.

        Fix 4: Replaces symbol-sequential iteration with time-synchronised
        iteration so that all symbols are revalued at the same simulated
        timestamp before any snapshot is taken.

        Algorithm:
        1. Pre-fetch bars for every (symbol, timeframe) pair into ``all_bars``.
        2. Build a sorted union of all distinct timestamps (``all_timestamps``).
        3. Build a per-pair ``timestamp → bar`` index for O(1) lookup.
        4. Iterate ``for timestamp in all_timestamps``, processing every pair
           that has a bar at that timestamp, then taking **one** snapshot.
        5. Force-close and report generation are unchanged.
        """
        if self._data_loader is None:
            raise N1V2Error(
                "BACKTEST mode requires a ParquetDataLoader",
                error_code=self._config_error_code(),
                retryable=False,
            )

        symbols = self._config.strategy.symbols
        timeframes = self._config.strategy.timeframes
        start = self._config.backtest.start_date
        end = self._config.backtest.end_date

        if start is None or end is None:
            raise N1V2Error(
                "BACKTEST mode requires backtest.start_date and backtest.end_date",
                error_code=self._config_error_code(),
                retryable=False,
            )

        # Reset circuit breaker so each backtest run starts with clean state
        if self._circuit_breaker is not None:
            await self._circuit_breaker.reset()

        # Reset DIAG counters at start of each backtest run
        self._diag_signals_generated = 0
        self._diag_dropped_ml_confidence = 0
        self._diag_dropped_rr_ratio = 0
        self._diag_dropped_cb_tripped = 0
        self._diag_dropped_exposure = 0
        self._diag_dropped_zero_size = 0
        self._diag_dropped_existing_position = 0

        snapshots: list[AccountSnapshot] = []
        all_symbols_processed: set[str] = set()
        all_timeframes_processed: set[str] = set()
        total_bars: int = 0
        bar_buffers: dict[tuple[str, str], deque[OHLCV]] = defaultdict(lambda: deque(maxlen=200))

        # ------------------------------------------------------------------
        # Phase 1 — Pre-fetch all bars
        # ------------------------------------------------------------------
        all_bars: dict[tuple[str, str], list[OHLCV]] = {}
        for symbol in symbols:
            for timeframe in timeframes:
                logger.info(
                    "backtest_iterating",
                    symbol=symbol,
                    timeframe=timeframe.value,
                    start=start.isoformat(),
                    end=end.isoformat(),
                )

                bars = await self._data_loader.fetch(
                    symbol=symbol,
                    timeframe=timeframe,
                    start=start,
                    end=end,
                )

                if not bars:
                    logger.warning(
                        "backtest_no_data",
                        symbol=symbol,
                        timeframe=timeframe.value,
                    )
                    continue

                all_symbols_processed.add(symbol)
                all_timeframes_processed.add(timeframe.value)
                total_bars += len(bars)
                all_bars[(symbol, timeframe.value)] = bars

        if not all_bars:
            logger.warning(
                "backtest_no_data",
                reason="No bars loaded for any symbol/timeframe combination",
            )
            return

        # ------------------------------------------------------------------
        # Phase 2 — Build sorted union of all distinct timestamps
        # ------------------------------------------------------------------
        all_timestamps: list[datetime] = sorted(
            {bar.timestamp for bars in all_bars.values() for bar in bars}
        )

        # ------------------------------------------------------------------
        # Phase 3 — Build per-pair timestamp → bar index (O(1) lookup)
        # ------------------------------------------------------------------
        bar_index: dict[tuple[str, str], dict[datetime, OHLCV]] = {}
        for key, bars in all_bars.items():
            bar_index[key] = {bar.timestamp: bar for bar in bars}

        # Per-pair bar-position tracker for set_bars / process_pending slices
        pair_current_idx: dict[tuple[str, str], int] = defaultdict(int)

        # Clear pending orders once before the main loop (not per-pair)
        if hasattr(self._executor, "clear_pending"):
            self._executor.clear_pending()  # type: ignore[union-attr]
        self._backtest_fill_bar_by_symbol = {}

        # ------------------------------------------------------------------
        # Phase 4 — Time-synchronised main loop
        # ------------------------------------------------------------------
        for ts_idx, timestamp in enumerate(all_timestamps):
            if self._shutdown_event.is_set():
                return

            self._current_bar_timestamp = timestamp
            # NOTE: _current_bar_index is the global tick index (ts_idx).
            # _current_per_symbol_bar_index is set per-pair inside the
            # symbol/timeframe loop and is used for position-open &
            # signal-replacement min-holding-bars checks (Fix 6).
            self._current_bar_index = ts_idx

            for symbol in symbols:
                for timeframe in timeframes:
                    key = (symbol, timeframe.value)
                    if key not in bar_index:
                        # Pair had zero bars — skip entirely
                        continue

                    bar = bar_index[key].get(timestamp)
                    if bar is None:
                        # Gap or later listing date — no bar at this timestamp.
                        # Do NOT append to buffer, do NOT run pipeline.
                        # Existing position keeps its last-set current_price.
                        continue

                    # --- Bar exists at this timestamp — run pipeline ---
                    bar_buffers[key].append(bar)
                    self._bar_buffers = bar_buffers

                    idx = pair_current_idx[key]
                    if len(bar_buffers[key]) <= BACKTEST_WARMUP_BARS:
                        pair_current_idx[key] += 1
                        continue

                    # 0. Fill pending entry orders from previous bar at this bar's open
                    if hasattr(self._executor, "process_pending"):
                        pending_results = await self._executor.process_pending(
                            all_bars[key][: idx + 1],
                            symbol=symbol,
                        )  # type: ignore[union-attr]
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
                                # Preserve the FILL (open) bar separately for the
                                # signal-replacement min-holding veto — see
                                # _signal_qualifies_for_replacement.  entry_bar_index
                                # on the Position now records the SIGNAL bar.
                                self._backtest_fill_bar_by_symbol[
                                    pending_signal.symbol
                                ] = idx
                            except PortfolioError as exc:
                                logger.warning(
                                    "pending_order_skipped",
                                    symbol=pending_signal.symbol,
                                    error=str(exc),
                                )

                    # 1. Evaluate stop-loss / take-profit exits before new signal processing
                    await self._evaluate_exits(bar)
                    # 2. Per-bar trailing stop update (Fix 15b) — only for symbols still holding
                    #    positions after exit evaluation.  No-op internally when
                    #    stop_calculator != "trailing".  ATR computed from bar buffer
                    #    (period 14, min 15 bars) — same pattern as _evaluate_exits() slippage.
                    remaining_positions = await self._portfolio_tracker.get_open_positions()
                    if symbol in remaining_positions:
                        buffer = bar_buffers.get(key, [])
                        if len(buffer) >= 15:
                            highs = [b.high for b in buffer]
                            lows = [b.low for b in buffer]
                            closes = [b.close for b in buffer]
                            atr_values = atr_indicator(highs, lows, closes, 14)
                            atr_value = atr_values[-1] if atr_values else Decimal("0")
                            self._portfolio_tracker.update_trailing_stop(
                                symbol=symbol,
                                current_price=bar.close,
                                atr=atr_value,
                            )
                        await self._portfolio_tracker.update_prices({symbol: bar.close})
                    else:
                        await self._portfolio_tracker.update_prices({symbol: bar.close})
                    # 3. Process new signals / strategy logic
                    # Update fill simulator with bars up to current index (no look-ahead)
                    if hasattr(self._executor, "set_bars"):
                        self._executor.set_bars(all_bars[key][: idx + 1])  # type: ignore[union-attr]

                    # Fix 6: Set per-symbol bar index before signal pipeline so
                    # _signal_qualifies_for_replacement and position-open use per-symbol
                    # bar count, not the global ts_idx counter.
                    self._current_per_symbol_bar_index = idx

                    await self._process_bars(list(bar_buffers[key]))
                    pair_current_idx[key] += 1

            # --- Snapshot once after all pairs processed at this timestamp ---
            snapshot = await self._portfolio_tracker.snapshot()
            snapshots.append(snapshot)

        # ------------------------------------------------------------------
        # Phase 5 — Force-close open positions at backtest end (unchanged)
        # ------------------------------------------------------------------
        if snapshots:
            try:
                open_positions = await self._portfolio_tracker.get_open_positions()
                if open_positions:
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

                # ------------------------------------------------------------------
                # Phase 6 — Report generation (unchanged)
                # ------------------------------------------------------------------
                from backtest.report import BacktestReportGenerator
                from backtest.data_manifest import BacktestResult

                result = BacktestResult(
                    snapshots=snapshots,
                    start=start,
                    end=end,
                    symbols=list(all_symbols_processed),
                    timeframes=list(all_timeframes_processed),
                    total_bars=total_bars,
                )
                report_generator = BacktestReportGenerator(
                    config=self._config,
                    tracker=self._portfolio_tracker,
                )
                report = await report_generator.generate(result)
                self._last_report = report
                logger.info(
                    "backtest_complete",
                    total_bars=total_bars,
                    total_return_pct=str(report.total_return_pct),
                    max_drawdown_pct=str(report.max_drawdown_pct),
                    sharpe_ratio=str(report.sharpe_ratio),
                    win_rate=str(report.win_rate),
                    total_trades=report.total_trades,
                )
            except BacktestError as exc:
                logger.error("backtest_report_failed", error=str(exc))
        else:
            logger.warning(
                "backtest_no_data",
                reason="No bars loaded for any symbol/timeframe combination",
            )

    # ------------------------------------------------------------------
    # Bar polling (LIVE/PAPER only)
    # ------------------------------------------------------------------

    async def _bar_polling_loop(self) -> None:
        """Poll exchange for new bars and publish EVENT_NEW_BAR for each symbol.

        Runs as an ``asyncio.Task`` in LIVE and PAPER modes only.
        Sourced no-op in BACKTEST mode (task not created).
        """
        if self._live_feed is None:
            logger.warning("bar_poll_skipped", reason="live_feed_not_initialized")
            return

        if self._exchange_client is None:
            logger.warning("bar_poll_skipped", reason="no_exchange_client")
            return

        exchange_client = self._exchange_client
        interval = float(self._config.execution.ws_poll_interval_seconds)
        timeframe = self._config.trading.timeframe

        # C-07 — retry on transient exchange errors before counting a failure
        _RETRY_DELAYS_SECONDS: list[float] = [1.0, 2.0, 4.0]

        while not self._shutdown_event.is_set():
            for symbol in self._config.trading.symbols:
                raw_bars: list[dict[str, Any]] | None = None
                for attempt, delay in enumerate([0.0, *_RETRY_DELAYS_SECONDS], start=0):
                    if delay > 0.0:
                        logger.warning(
                            "bar_poll_retry",
                            symbol=symbol,
                            attempt=attempt,
                            delay_seconds=delay,
                            error=last_exc_str,
                        )
                        await asyncio.sleep(delay)
                    try:
                        # Fetch OHLCV through the SAME exchange client that order
                        # execution uses (Bybit in LIVE, Binance in PAPER), so the
                        # price feed always matches the execution venue instead of
                        # being hardcoded to a public Binance client.  fetch_ohlcv
                        # is already async and offloads the blocking ccxt call to a
                        # thread internally, and raises ExecutionError (retryable
                        # classified) which the retry logic below handles.
                        raw_bars = await exchange_client.fetch_ohlcv(symbol, timeframe, 200)
                        last_exc_str = ""
                        break
                    except asyncio.CancelledError:
                        raise
                    except ExecutionError as exc:
                        if not exc.retryable:
                            last_exc_str = str(exc)
                            raw_bars = None
                            break
                        last_exc_str = str(exc)
                        continue
                try:
                    if raw_bars is None:
                        raise RuntimeError(f"fetch_ohlcv failed for {symbol}: {last_exc_str}")
                    if not raw_bars:
                        continue

                    ohlcv_list: list[OHLCV] = []
                    for raw in raw_bars:
                        try:
                            ohlcv_list.append(OHLCV(
                                symbol=symbol,
                                timeframe=Timeframe(timeframe),
                                timestamp=datetime.fromtimestamp(raw["timestamp"] / 1000, tz=UTC),
                                open=Decimal(str(raw["open"])),
                                high=Decimal(str(raw["high"])),
                                low=Decimal(str(raw["low"])),
                                close=Decimal(str(raw["close"])),
                                volume=Decimal(str(raw["volume"])),
                            ))
                        except ValueError as exc:
                            logger.warning("bar_data_invalid", symbol=symbol, error=str(exc))
                            continue

                    if ohlcv_list:
                        await self._event_bus.publish(Event(
                            name=EVENT_NEW_BAR,
                            payload={"bars": ohlcv_list},
                            timestamp=datetime.now(UTC),
                            correlation_id=f"bar-poll-{symbol}",
                        ))
                        logger.debug("bar_poll_cycle", symbol=symbol, bar_count=len(ohlcv_list))

                        if self._live_feed is not None:
                            try:
                                await self._live_feed.push(ohlcv_list)
                            except Exception as exc:
                                logger.error("live_feed_push_failed", error=str(exc))

                        # Successful poll — reset disconnect tracking.  If we
                        # had previously latched a disconnect, fire the
                        # ``exchange_reconnected`` alert with the number of
                        # consecutive failed polls that preceded recovery.
                        if self._is_disconnected:
                            downtime_polls = self._consecutive_poll_failures
                            self._consecutive_poll_failures = 0
                            self._is_disconnected = False
                            logger.warning(
                                "exchange_reconnected",
                                downtime_polls=downtime_polls,
                                symbol=symbol,
                            )
                            self._fire_paper_alert(
                                event_type="exchange_reconnected",
                                symbol=symbol,
                                equity=Decimal("0"),
                                extra_fields=[
                                    {"name": "Downtime Polls", "value": str(downtime_polls), "inline": True},
                                ],
                                color=COLOR_SUCCESS,
                            )
                        else:
                            self._consecutive_poll_failures = 0
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    logger.warning("bar_poll_error", symbol=symbol, error=str(exc))
                    # Increment the consecutive-failure counter; once the
                    # threshold is reached, latch the disconnect state and
                    # fire a single ``exchange_disconnected`` alert.
                    self._consecutive_poll_failures += 1
                    if (
                        not self._is_disconnected
                        and self._consecutive_poll_failures >= _POLL_FAILURE_THRESHOLD
                    ):
                        self._is_disconnected = True
                        logger.error(
                            "exchange_disconnected",
                            consecutive_failures=self._consecutive_poll_failures,
                            threshold=_POLL_FAILURE_THRESHOLD,
                            last_error=str(exc),
                        )
                        self._fire_paper_alert(
                            event_type="exchange_disconnected",
                            symbol=symbol,
                            equity=Decimal("0"),
                            extra_fields=[
                                {"name": "Consecutive Failures", "value": str(self._consecutive_poll_failures), "inline": True},
                                {"name": "Last Error", "value": str(exc)[:500], "inline": False},
                            ],
                            color=COLOR_CRITICAL,
                        )

            try:
                await asyncio.wait_for(
                    asyncio.sleep(interval),
                    timeout=interval + 1,
                )
            except asyncio.TimeoutError:
                # Sleep was interrupted by shutdown — let loop check flag
                continue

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
                    return await self._executor.submit_order(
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
            buffer = self._bar_buffers.get(key, [])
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
        """Graceful shutdown steps."""
        if not self._running:
            return
        self._running = False

        logger.info("bot_shutdown_starting")

        # Cancel pending orders (H-05) — LiveExecutor sweeps its exchange
        # client's open orders; per-order failures never abort shutdown.
        if hasattr(self._executor, "cancel_open_orders"):
            try:
                cancelled = await self._executor.cancel_open_orders()
                logger.info("pending_orders_cancelled", count=cancelled)
            except Exception:
                logger.exception("cancel_pending_orders_error")

        # Cancel bar polling task
        if self._bar_poll_task is not None:
            self._bar_poll_task.cancel()
            await asyncio.gather(self._bar_poll_task, return_exceptions=True)
            self._bar_poll_task = None

        # Emit BotShutdown event
        await self._event_bus.publish(
            Event(
                name=EVENT_BOT_SHUTDOWN,
                payload=BotShutdown(mode=self._mode),
                timestamp=datetime.now(UTC),
                correlation_id="bot-shutdown",
            ),
        )

        # Generate and persist paper trading report (PAPER mode only)
        await self._write_paper_report()

        # Stop portfolio tracker
        await self._portfolio_tracker.stop()

        # Stop watchdog
        await self._watchdog.stop()

        # Clear structlog context
        clear_contextvars()

        logger.info("bot_shutdown_complete", mode=self._mode.value)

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
        """Handle ``BotShutdownRequested`` event from the watchdog."""
        logger.warning(
            "bot_shutdown_requested_by_watchdog",
            component=event.payload.get("component"),
            reason=event.payload.get("reason"),
        )
        self._shutdown_event.set()

    async def _signal_handler(self, sig: signal.Signals) -> None:
        """Handle OS signals by requesting shutdown."""
        logger.info(
            "signal_received",
            signal=sig.name,
            mode=self._mode.value,
        )
        await self.stop()

    # ------------------------------------------------------------------
    # Paper trading alerts (fire-and-forget Discord notifications)
    # ------------------------------------------------------------------

    def _build_alert_embed(
        self,
        event_type: str,
        symbol: str,
        equity: Decimal,
        extra_fields: list[dict[str, object]] | None = None,
        color: int = COLOR_INFO,
    ) -> dict[str, Any]:  # noqa: ANN401
        """Build a Discord embed dict for a paper-trading alert.

        Required fields: symbol, event_type, equity, timestamp.
        *extra_fields* are appended to the embed's fields list (position alerts
        append side/entry_price/size/pnl there).
        """
        fields: list[dict[str, object]] = [
            {"name": "Event", "value": event_type, "inline": True},
            {"name": "Symbol", "value": symbol, "inline": True},
            {"name": "Equity", "value": f"{equity:.6f}", "inline": True},
        ]
        if extra_fields:
            fields.extend(extra_fields)
        return {
            "title": f"Paper Alert — {event_type} — {symbol}",
            "color": color,
            "fields": fields,
            "timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "footer": {"text": "N1V2 Paper Trading"},
        }

    def _fire_paper_alert(
        self,
        event_type: str,
        symbol: str,
        equity: Decimal,
        extra_fields: list[dict[str, object]] | None = None,
        color: int = COLOR_INFO,
    ) -> None:
        """Fire-and-forget Discord alert (paper mode only).

        Guards:
            1. ``self._mode != TradingMode.PAPER`` — silently skip in any other mode.
            2. ``self._notifier is None`` — silently skip when no notifier wired.
            3. ``self._config.notifier.discord_webhook_url`` empty — silently skip.
            4. ``self._config.notifier.enabled is False`` — silently skip.

        On all guards passing, schedules ``self._notifier.send(embed)`` via
        ``asyncio.create_task()`` so the trading loop never blocks on the
        alert transport.  Task exceptions are logged but never re-raised.
        """
        # Guard 1 — paper mode only (per task spec)
        if self._mode != TradingMode.PAPER:
            return
        # Guard 2 — notifier must be wired
        if self._notifier is None:
            return
        # Guard 3 — webhook URL must be configured
        webhook_url = self._config.notifier.discord_webhook_url
        if not webhook_url:
            return
        # Guard 4 — notifier enabled flag
        if not self._config.notifier.enabled:
            return

        embed = self._build_alert_embed(
            event_type=event_type,
            symbol=symbol,
            equity=equity,
            extra_fields=extra_fields,
            color=color,
        )

        async def _send_and_log() -> None:
            try:
                await self._notifier.send(embed)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 — never crash loop on alert failure
                logger.warning(
                    "paper_alert_send_failed",
                    event_type=event_type,
                    symbol=symbol,
                    error=str(exc),
                )

        try:
            asyncio.create_task(_send_and_log())
        except RuntimeError:
            # No running event loop — fall back to synchronous skip with a log
            logger.debug("paper_alert_skipped_no_loop", event_type=event_type, symbol=symbol)

    async def _check_drawdown_warning(self, bars: list[OHLCV]) -> None:
        """Emit a paper-trading drawdown warning when DD exceeds 50% of the limit.

        Compares current equity to ``portfolio_tracker.peak_equity`` and warns
        when drawdown has crossed half of ``risk.max_drawdown_pct``.  Uses
        ``_drawdown_warn_emitted`` as a one-shot latch so the warning is only
        fired once per excursion — it resets to ``False`` when drawdown
        retreats below the warn threshold.
        """
        try:
            max_dd_pct = self._config.risk.max_drawdown_pct
            if max_dd_pct <= Decimal("0"):
                return
            warn_threshold = max_dd_pct * Decimal("0.5")

            snapshot = await self._portfolio_tracker.snapshot()
            peak = self._portfolio_tracker.peak_equity
            if peak <= Decimal("0"):
                return

            current_dd_pct = (peak - snapshot.equity) / peak * Decimal("100")

            if current_dd_pct >= warn_threshold:
                if not self._drawdown_warn_emitted:
                    self._drawdown_warn_emitted = True
                    logger.warning(
                        "drawdown_warning",
                        current_dd_pct=f"{current_dd_pct:.4f}",
                        warn_threshold_pct=f"{warn_threshold:.4f}",
                        max_dd_pct=f"{max_dd_pct:.4f}",
                        equity=str(snapshot.equity),
                        peak=str(peak),
                    )
                    primary_symbol = bars[0].symbol if bars else "PORTFOLIO"
                    self._fire_paper_alert(
                        event_type="drawdown_warning",
                        symbol=primary_symbol,
                        equity=snapshot.equity,
                        extra_fields=[
                            {"name": "Current DD %", "value": f"{current_dd_pct:.4f}", "inline": True},
                            {"name": "Warn Threshold %", "value": f"{warn_threshold:.4f}", "inline": True},
                            {"name": "Max DD %", "value": f"{max_dd_pct:.4f}", "inline": True},
                            {"name": "Peak Equity", "value": f"{peak:.6f}", "inline": True},
                        ],
                        color=COLOR_WARNING,
                    )
            else:
                # Reset latch so a new excursion can re-trigger the warning
                self._drawdown_warn_emitted = False
        except Exception:  # noqa: BLE001 — drawdown check must never crash loop
            logger.exception("drawdown_check_failed")

    async def _maybe_fire_daily_summary(self, bars: list[OHLCV]) -> None:
        """Emit a once-per-UTC-day ``daily_summary`` Discord alert (paper mode).

        Fired on the first bar processed after midnight UTC.  Gated by
        ``TradingMode.PAPER`` so it can never run in backtest or optimize mode.
        Uses ``portfolio_tracker`` for equity / peak / open position count and
        ``self._today_trades`` (per-day win/loss list populated by
        ``_evaluate_exits``) to compute trades-today / win-rate-today.
        """
        # C-03 — set the date gate *immediately* as the first line of the
        # method so that even if any later step (snapshot fetch, Discord call)
        # raises, the date is marked and we don't retry the summary every bar.
        today = datetime.now(UTC).date()
        self._last_daily_summary_date = today

        # Guard — paper mode only, and only after the first bar in a new UTC day
        if self._mode != TradingMode.PAPER:
            return
        if not bars:
            return
        if self._last_daily_summary_date != today:
            # Defensive: should never trigger because we just set it above,
            # but keeps the semantic gate explicit if the set is ever moved.
            return

        try:
            # C-02 — reset the per-day win/loss list for the new day before
            # reading its length, so the summary reports TODAY's count.
            self._today_trades = []
            now_utc = datetime.now(UTC)

            snapshot = await self._portfolio_tracker.snapshot()
            peak = self._portfolio_tracker.peak_equity
            open_positions = await self._portfolio_tracker.get_open_positions()

            # Drawdown % from peak
            if peak > Decimal("0"):
                drawdown_pct = (peak - snapshot.equity) / peak * Decimal("100")
                drawdown_pct_str = f"{drawdown_pct:.4f}"
            else:
                drawdown_pct_str = "0.0000"

            r_history = self._portfolio_tracker.get_r_history()
            total_trades = len(r_history)
            trades_today = len(self._today_trades)
            wins_today = sum(self._today_trades)
            if trades_today > 0:
                win_rate_today = f"{(Decimal(wins_today) / Decimal(trades_today) * Decimal("100")):.2f}"
            else:
                win_rate_today = "N/A"

            primary_symbol = bars[0].symbol if bars else "PORTFOLIO"
            logger.info(
                "daily_summary",
                equity=str(snapshot.equity),
                peak_equity=str(peak),
                drawdown_pct=drawdown_pct_str,
                open_positions=len(open_positions),
                trades_today=trades_today,
                win_rate_today=win_rate_today,
                total_trades=total_trades,
                timestamp=now_utc.isoformat(),
            )
            self._fire_paper_alert(
                event_type="daily_summary",
                symbol=primary_symbol,
                equity=snapshot.equity,
                extra_fields=[
                    {"name": "Equity", "value": f"{snapshot.equity:.6f}", "inline": True},
                    {"name": "Peak Equity", "value": f"{peak:.6f}", "inline": True},
                    {"name": "Drawdown %", "value": drawdown_pct_str, "inline": True},
                    {"name": "Open Positions", "value": str(len(open_positions)), "inline": True},
                    {"name": "Trades Today", "value": str(trades_today), "inline": True},
                    {"name": "Win Rate Today", "value": win_rate_today, "inline": True},
                    {"name": "Total Trades", "value": str(total_trades), "inline": True},
                    {"name": "Timestamp", "value": now_utc.isoformat().replace("+00:00", "Z"), "inline": False},
                ],
                color=COLOR_INFO,
            )
        except Exception:  # noqa: BLE001 — daily summary must never crash loop
            logger.exception("daily_summary_failed")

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
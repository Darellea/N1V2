from __future__ import annotations

import asyncio
import signal
from datetime import UTC, datetime
from typing import Any, Callable, Coroutine

import structlog
from structlog.contextvars import bind_contextvars, clear_contextvars

from infrastructure.config.models import N1V2Config
from infrastructure.enums import TradingMode
from infrastructure.events import (
    BotShutdown,
    Event,
    EventBus,
    EVENT_ORDER_FILLED,
    EVENT_POSITION_CLOSED,
)
from core.watchdog import EVENT_BOT_SHUTDOWN_REQUESTED

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# install_signal_handlers — moved verbatim from core/bot_engine.py
# Preserves both POSIX and Windows branches exactly.
# ---------------------------------------------------------------------------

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


class RuntimeCoordinator:
    """Owns lifecycle EO + signal/handler wiring, drives start/stop/shutdown.

    Composed by :class:`core.bot_engine.BotEngine` as ``self._runtime``;
    BotEngine delegates via thin wrappers so the single coherent
    ``start()`` sequence (validate → bind → subscribe → handlers → watchdog/
    tracker → poll task → dispatch → finally shutdown) lives here, while
    the dispatch targets (``_backtest_loop``/``_live_paper_loop``/``_bar_polling_loop``)
    remain BotEngine callables passed as constructor/call-time params.

    Dispatch ownership choice: **sequence lives in RuntimeCoordinator**,
    BotEngine calls back via injected loop callables. Rationale: keeps the
    only place that sees both the ``CancelledError`` path and ``finally:
    _shutdown()`` inside the owner of ``_running``/``_shutdown_event``/``
    _bar_poll_task`` liveness, avoiding split-state where BotEngine would
    need to reach into Runtime private state to decide ``CancelledError``
    handling or to clear ``_bar_poll_task`` after ``_shutdown``.
    """

    def __init__(
        self,
        mode: TradingMode,
        config: N1V2Config,
        event_bus: EventBus,
        watchdog: Any,  # ComponentWatchdog
        portfolio_tracker: Any,  # PortfolioTracker
        executor: Any,  # BaseExecutor
        alerting: Any,  # AlertingCoordinator
        circuit_breaker: Any | None = None,
    ) -> None:
        self._mode = mode
        self._config = config
        self._event_bus = event_bus
        self._watchdog = watchdog
        self._portfolio_tracker = portfolio_tracker
        self._executor = executor
        self._alerting = alerting
        self._circuit_breaker = circuit_breaker

        self._shutdown_event = asyncio.Event()
        self._running = False
        self._bar_poll_task: asyncio.Task[None] | None = None
        self._last_report: Any | None = None  # BacktestReport

    @property
    def last_report(self) -> Any | None:
        return self._last_report

    @last_report.setter
    def last_report(self, value: Any | None) -> None:
        self._last_report = value

    async def start(
        self,
        backtest_loop: Callable[[], Coroutine[Any, Any, None]],
        live_loop: Callable[[], Coroutine[Any, Any, None]],
        bar_poll_loop: Callable[[], Coroutine[Any, Any, None]],
        on_position_closed: Callable[[Event], Coroutine[Any, Any, None]] | None,
        on_order_filled: Callable[[Event], Coroutine[Any, Any, None]],
        strategy_count: int,
        symbols: list[str],
    ) -> None:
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
        if self._circuit_breaker is not None and on_position_closed is not None:
            await self._event_bus.subscribe(
                EVENT_POSITION_CLOSED,
                on_position_closed,
            )

        # Reconcile late fills (H-10) — LiveExecutor publishes this only when
        # a fill arrives after submit_order already returned PENDING.
        await self._event_bus.subscribe(
            EVENT_ORDER_FILLED,
            on_order_filled,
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
            strategy_count=strategy_count,
            symbols=symbols,
        )

        # Start bar polling for LIVE/PAPER modes only
        if self._mode not in (TradingMode.BACKTEST, TradingMode.OPTIMIZE):
            self._bar_poll_task = asyncio.create_task(bar_poll_loop())

        try:
            if self._mode in (TradingMode.BACKTEST, TradingMode.OPTIMIZE):
                await backtest_loop()
            else:
                await live_loop()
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
                name="bot.shutdown",
                payload=BotShutdown(mode=self._mode),
                timestamp=datetime.now(UTC),
                correlation_id="bot-shutdown",
            ),
        )

        # Generate and persist paper trading report (PAPER mode only)
        await self._alerting.write_paper_report()

        # Stop portfolio tracker
        await self._portfolio_tracker.stop()

        # Stop watchdog
        await self._watchdog.stop()

        # Clear structlog context
        clear_contextvars()

        logger.info("bot_shutdown_complete", mode=self._mode.value)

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

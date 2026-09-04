from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Awaitable, Callable

import structlog

from infrastructure.config.models import N1V2Config
from infrastructure.enums import Timeframe, TradingMode
from infrastructure.events import Event
from infrastructure.exceptions import BacktestError, N1V2Error
from infrastructure.types import OHLCV
from strategy.indicators import atr as atr_indicator

logger = structlog.get_logger(__name__)

BACKTEST_WARMUP_BARS: int = 50
_POLL_FAILURE_THRESHOLD: int = 3
EVENT_NEW_BAR = "bar.new"


class BarOrchestrator:
    """Owns bar-timing state and drives iteration / snapshot cadence.

    Owns the 9 bar-timing EO fields from the R1 inspection:
    ``_current_bar_timestamp``, ``_current_bar_index``,
    ``_current_per_symbol_bar_index``, ``_backtest_fill_bar_by_symbol``,
    ``_bar_buffers``, ``_warmup_complete``, ``_last_processed_bar_ts``,
    ``_consecutive_poll_failures``, ``_is_disconnected``.

    The three loop methods (``_backtest_loop``, ``_live_paper_loop``,
    ``_bar_polling_loop``) are moved verbatim from ``BotEngine`` so that
    ordering dependencies 1/2/3/4/6/7 are preserved at the exact same call
    positions.  Position-lifecycle and signal-decision work is injected as
    callables — the methods that will become ``PositionLifecycleCoordinator``
    and ``SignalDecisionCoordinator`` stay in ``BotEngine`` for now and are
    passed in at construction (same precedent as ``RuntimeCoordinator``).

    Callable naming makes it obvious at the call site what still lives in
    ``BotEngine``:

    * ``handle_pending_fills`` — process_pending fill + open_position +
      fill-bar anchor (dep 7 write)
    * ``evaluate_exits`` — ``BotEngine._evaluate_exits``
    * ``update_trailing_and_prices`` — trailing ATR update + mark-to-market
    * ``process_signals`` — ``BotEngine._process_bars`` signal pipeline
    * ``on_backtest_start`` — circuit-breaker + DIAG reset
    """

    def __init__(
        self,
        config: N1V2Config,
        mode: TradingMode,
        event_bus: Any,
        data_loader: Any | None,
        exchange_client: Any | None,
        live_feed: Any | None,
        portfolio_tracker: Any,
        executor: Any,
        alerting: Any,
        runtime: Any,
        circuit_breaker: Any | None = None,
        # Injected position-lifecycle / signal-decision callables
        handle_pending_fills: Callable[[tuple[str, str], int, dict[tuple[str, str], list[OHLCV]]], Awaitable[None]] | None = None,
        evaluate_exits: Callable[..., Awaitable[None]] | None = None,
        update_trailing_and_prices: Callable[..., Awaitable[None]] | None = None,
        process_signals: Callable[[list[OHLCV]], Awaitable[None]] | None = None,
        on_backtest_start: Callable[[], Awaitable[None]] | None = None,
        get_today_trades: Callable[[], list[bool]] | None = None,
        fire_paper_alert: Callable[..., None] | None = None,
        force_close_positions: Callable[[dict[tuple[str, str], Any], list[Any]], Awaitable[None]] | None = None,
    ) -> None:
        self._config = config
        self._mode = mode
        self._event_bus = event_bus
        self._data_loader = data_loader
        self._exchange_client = exchange_client
        self._live_feed = live_feed
        self._portfolio_tracker = portfolio_tracker
        self._executor = executor
        self._alerting = alerting
        self._runtime = runtime
        self._circuit_breaker = circuit_breaker

        # Injected callables
        self._handle_pending_fills = handle_pending_fills
        self._evaluate_exits = evaluate_exits
        self._update_trailing_and_prices = update_trailing_and_prices
        self._process_signals = process_signals
        self._on_backtest_start = on_backtest_start
        self._get_today_trades = get_today_trades
        self._fire_paper_alert = fire_paper_alert
        self._force_close_positions = force_close_positions

        # --- The 9 owned EO fields ---
        self._warmup_complete: bool = False
        self._last_processed_bar_ts: dict[str, datetime] = {}
        self._current_bar_timestamp: datetime | None = None
        self._current_bar_index: int | None = None
        self._current_per_symbol_bar_index: int | None = None
        self._backtest_fill_bar_by_symbol: dict[str, int] = {}
        self._bar_buffers: dict[tuple[str, str], deque[OHLCV]] = {}
        self._consecutive_poll_failures: int = 0
        self._is_disconnected: bool = False

    # ------------------------------------------------------------------
    # Helpers for BotEngine to set injected callables post-construction
    # (avoids circular reference at __init__ time)
    # ------------------------------------------------------------------

    def set_callables(
        self,
        *,
        handle_pending_fills: Callable[[tuple[str, str], int, dict[tuple[str, str], list[OHLCV]]], Awaitable[None]] | None = None,
        evaluate_exits: Callable[..., Awaitable[None]] | None = None,
        update_trailing_and_prices: Callable[..., Awaitable[None]] | None = None,
        process_signals: Callable[[list[OHLCV]], Awaitable[None]] | None = None,
        on_backtest_start: Callable[[], Awaitable[None]] | None = None,
        get_today_trades: Callable[[], list[bool]] | None = None,
        fire_paper_alert: Callable[..., None] | None = None,
        force_close_positions: Callable[[dict[tuple[str, str], Any], list[Any]], Awaitable[None]] | None = None,
    ) -> None:
        if handle_pending_fills is not None:
            self._handle_pending_fills = handle_pending_fills
        if evaluate_exits is not None:
            self._evaluate_exits = evaluate_exits
        if update_trailing_and_prices is not None:
            self._update_trailing_and_prices = update_trailing_and_prices
        if process_signals is not None:
            self._process_signals = process_signals
        if on_backtest_start is not None:
            self._on_backtest_start = on_backtest_start
        if get_today_trades is not None:
            self._get_today_trades = get_today_trades
        if fire_paper_alert is not None:
            self._fire_paper_alert = fire_paper_alert
        if force_close_positions is not None:
            self._force_close_positions = force_close_positions
        self._fire_paper_alert = fire_paper_alert

    # ------------------------------------------------------------------
    # Live / paper loop
    # ------------------------------------------------------------------

    async def live_paper_loop(self) -> None:
        """Event-driven loop for LIVE and PAPER modes.

        Sequence on each NewBarEvent payload is preserved exactly as in
        ``BotEngine._live_paper_loop`` — warmup gate, set_bars,
        evaluate_exits, trailing+prices, dedup, process_signals,
        save_paper_state, drawdown, daily summary.  Dependency 4
        (per-bar stage order) and dependency 6 (mode-dependent daily reset
        inside process_signals) are enforced by staying sequential.
        """
        # Restore persisted state on startup (paper mode only)
        await self._alerting.load_paper_state()

        bar_queue: asyncio.Queue[list[OHLCV]] = asyncio.Queue()

        async def _on_new_bar(event: Event) -> None:
            bars: list[OHLCV] = event.payload["bars"]
            await bar_queue.put(bars)

        await self._event_bus.subscribe(EVENT_NEW_BAR, _on_new_bar)

        while not self._runtime._shutdown_event.is_set():
            try:
                bars = await asyncio.wait_for(
                    bar_queue.get(),
                    timeout=1.0,
                )
                if bars:
                    if self._mode == TradingMode.PAPER and len(bars) < BACKTEST_WARMUP_BARS:
                        logger.debug("waiting_for_warmup_bars", current=len(bars), required=BACKTEST_WARMUP_BARS)
                        continue
                    if self._mode == TradingMode.PAPER and not self._warmup_complete:
                        logger.info("warmup_complete", bars=len(bars))
                        self._warmup_complete = True
                    # 0. Update fill simulator with current bars (ATR-based slippage)
                    if hasattr(self._executor, "set_bars"):
                        self._executor.set_bars(bars)  # noqa
                    # 1. Evaluate stop-loss / take-profit exits before new signal processing
                    if self._evaluate_exits is not None:
                        await self._evaluate_exits(bars[-1], self._bar_buffers)
                    else:
                        # Fallback direct (should not happen when wired via BotEngine)
                        pass
                    # 1a. Per-bar trailing stop update (Fix 15b)
                    if self._update_trailing_and_prices is not None:
                        await self._update_trailing_and_prices(
                            bars[-1],
                            (bars[-1].symbol, bars[-1].timeframe.value),
                            self._bar_buffers,
                            bars,
                        )
                    else:
                        # Inline fallback preserving original live-loop trailing+prices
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
                        prices = {bar.symbol: bar.close for bar in bars}
                        await self._portfolio_tracker.update_prices(prices)
                    # 2. Bar timestamp deduplication (paper mode only)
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
                    # 3. Process new signals / strategy logic (skipped on duplicate bars)
                    if _should_process_signals:
                        if self._process_signals is not None:
                            await self._process_signals(bars)
                    # 4. Persist state after each bar (paper mode only)
                    await self._alerting.save_paper_state()
                    # 5. Drawdown warning check (paper mode only)
                    await self._alerting.check_drawdown_warning(bars)
                    # 6. Daily summary alert (paper mode only, once per UTC day)
                    # _today_trades is owned by BotEngine (position-lifecycle)
                    # and passed explicitly — BarOrchestrator fetches it via
                    # injected getter so the write/read coupling stays in the
                    # future PositionLifecycleCoordinator's domain.
                    today_trades: list[bool] = self._get_today_trades() if self._get_today_trades is not None else []
                    await self._alerting.maybe_fire_daily_summary(bars, today_trades)
            except asyncio.TimeoutError:
                continue
            except Exception as exc:  # noqa: BLE001
                # Preserve original error classification
                from infrastructure.exceptions import DataFetchError, ExecutionError, MLError, RiskCalculationError, StrategyError
                from notifier.formatter import COLOR_CRITICAL, COLOR_WARNING

                if isinstance(exc, (StrategyError, RiskCalculationError, ExecutionError, DataFetchError)):
                    logger.error("trading_loop_error", error=str(exc), error_type=type(exc).__name__)
                    self._fire_alert(
                        event_type="paper_exception",
                        symbol="PORTFOLIO",
                        equity=Decimal("0"),
                        extra_fields=[
                            {"name": "Error Type", "value": type(exc).__name__, "inline": True},
                            {"name": "Error", "value": str(exc)[:500], "inline": False},
                        ],
                        color=COLOR_WARNING,
                    )
                else:
                    logger.critical("unexpected_trading_loop_error", error=str(exc), error_type=type(exc).__name__)
                    self._fire_alert(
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

    # ------------------------------------------------------------------
    # Backtest loop
    # ------------------------------------------------------------------

    async def backtest_loop(self) -> None:
        """Historical bar iteration for BACKTEST mode — time-synchronised.

        Preserves dependencies:
        1. iteration order = config order (for symbol in symbols: for timeframe)
        2. FCFS exposure — stays sequential (no parallel fan-out)
        3. one snapshot per timestamp + terminal snapshot
        4. per-bar stage order: pending fill → evaluate_exits → trailing+prices → process_signals
        7. fill-bar anchoring (write at pending fill, read via injected signal pipeline)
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

        # Delegated start hook: circuit breaker reset + DIAG counters
        if self._on_backtest_start is not None:
            await self._on_backtest_start()
        else:
            if self._circuit_breaker is not None:
                await self._circuit_breaker.reset()

        from infrastructure.types import AccountSnapshot

        snapshots: list[AccountSnapshot] = []
        all_symbols_processed: set[str] = set()
        all_timeframes_processed: set[str] = set()
        total_bars: int = 0
        bar_buffers: dict[tuple[str, str], deque[OHLCV]] = defaultdict(lambda: deque(maxlen=200))

        # Phase 1 — Pre-fetch all bars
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

        # Phase 2 — Build sorted union of all distinct timestamps
        all_timestamps: list[datetime] = sorted(
            {bar.timestamp for bars in all_bars.values() for bar in bars}
        )

        # Phase 3 — Build per-pair timestamp → bar index (O(1) lookup)
        bar_index: dict[tuple[str, str], dict[datetime, OHLCV]] = {}
        for key, bars in all_bars.items():
            bar_index[key] = {bar.timestamp: bar for bar in bars}

        pair_current_idx: dict[tuple[str, str], int] = defaultdict(int)

        if hasattr(self._executor, "clear_pending"):
            self._executor.clear_pending()  # noqa
        self._backtest_fill_bar_by_symbol = {}

        # Phase 4 — Time-synchronised main loop
        for ts_idx, timestamp in enumerate(all_timestamps):
            if self._runtime._shutdown_event.is_set():
                return

            self._current_bar_timestamp = timestamp
            self._current_bar_index = ts_idx

            for symbol in symbols:
                for timeframe in timeframes:
                    key = (symbol, timeframe.value)
                    if key not in bar_index:
                        continue

                    bar = bar_index[key].get(timestamp)
                    if bar is None:
                        continue

                    bar_buffers[key].append(bar)
                    self._bar_buffers = bar_buffers

                    idx = pair_current_idx[key]
                    if len(bar_buffers[key]) <= BACKTEST_WARMUP_BARS:
                        pair_current_idx[key] += 1
                        continue

                    # 0. Fill pending entry orders from previous bar at this bar's open
                    if self._handle_pending_fills is not None:
                        await self._handle_pending_fills(key, idx, all_bars)
                    else:
                        if hasattr(self._executor, "process_pending"):
                            pending_results = await self._executor.process_pending(
                                all_bars[key][: idx + 1],
                                symbol=symbol,
                            )  # noqa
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
                                except Exception as exc:  # PortfolioError
                                    logger.warning(
                                        "pending_order_skipped",
                                        symbol=pending_signal.symbol,
                                        error=str(exc),
                                    )

                    # 1. Evaluate stop-loss / take-profit exits before new signal processing
                    if self._evaluate_exits is not None:
                        await self._evaluate_exits(bar, bar_buffers)
                    # 2. Per-bar trailing stop update + mark-to-market
                    if self._update_trailing_and_prices is not None:
                        await self._update_trailing_and_prices(bar, key, bar_buffers)
                    else:
                        remaining_positions = await self._portfolio_tracker.get_open_positions()
                        if symbol in remaining_positions:
                            buffer: Any = bar_buffers.get(key, deque())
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
                    if hasattr(self._executor, "set_bars"):
                        self._executor.set_bars(all_bars[key][: idx + 1])  # noqa

                    self._current_per_symbol_bar_index = idx

                    if self._process_signals is not None:
                        await self._process_signals(list(bar_buffers[key]))
                    pair_current_idx[key] += 1

            # --- Snapshot once after all pairs processed at this timestamp ---
            snapshot = await self._portfolio_tracker.snapshot()
            snapshots.append(snapshot)

        # Phase 5 — Force-close open positions at backtest end
        if snapshots:
            try:
                if self._force_close_positions is not None:
                    await self._force_close_positions(bar_buffers, snapshots)
                else:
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

                # Phase 6 — Report generation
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
                self._runtime._last_report = report  # noqa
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

    async def bar_polling_loop(self) -> None:
        """Poll exchange for new bars and publish EVENT_NEW_BAR per symbol.

        Preserves _consecutive_poll_failures / _is_disconnected latch
        and retry semantics exactly as in BotEngine._bar_polling_loop.
        """
        if self._live_feed is None:
            logger.warning("bar_poll_skipped", reason="live_feed_not_initialized")
            return

        if self._exchange_client is None:
            logger.warning("bar_poll_skipped", reason="no_exchange_client")
            return

        exchange_client = self._exchange_client
        interval = float(self._config.execution.ws_poll_interval_seconds)
        symbols = self._config.strategy.symbols
        timeframes = self._config.strategy.timeframes

        _RETRY_DELAYS_SECONDS: list[float] = [1.0, 2.0, 4.0]

        while not self._runtime._shutdown_event.is_set():
            for symbol in symbols:
                for timeframe in timeframes:
                    raw_bars: list[dict[str, Any]] | None = None
                    last_exc_str = ""
                    for attempt, delay in enumerate([0.0, *_RETRY_DELAYS_SECONDS], start=0):
                        if delay > 0.0:
                            logger.warning(
                                "bar_poll_retry",
                                symbol=symbol,
                                timeframe=timeframe.value if isinstance(timeframe, Timeframe) else str(timeframe),
                                attempt=attempt,
                                delay_seconds=delay,
                                error=last_exc_str,
                            )
                            await asyncio.sleep(delay)
                        try:
                            raw_bars = await exchange_client.fetch_ohlcv(symbol, timeframe, 200)
                            last_exc_str = ""
                            break
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:  # ExecutionError etc
                            # Mirror BotEngine retry classification for ExecutionError
                            from infrastructure.exceptions import ExecutionError

                            if isinstance(exc, ExecutionError) and not exc.retryable:
                                last_exc_str = str(exc)
                                raw_bars = None
                                break
                            last_exc_str = str(exc)
                            continue
                    try:
                        if raw_bars is None:
                            raise RuntimeError(f"fetch_ohlcv failed for {symbol} {timeframe}: {last_exc_str}")
                        if not raw_bars:
                            continue

                        ohlcv_list: list[OHLCV] = []
                        for raw in raw_bars:
                            try:
                                tf = timeframe if isinstance(timeframe, Timeframe) else Timeframe(timeframe)
                                ohlcv_list.append(OHLCV(
                                    symbol=symbol,
                                    timeframe=tf,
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
                            tf_str = timeframe.value if isinstance(timeframe, Timeframe) else str(timeframe)
                            await self._event_bus.publish(Event(
                                name=EVENT_NEW_BAR,
                                payload={"bars": ohlcv_list},
                                timestamp=datetime.now(UTC),
                                correlation_id=f"bar-poll-{symbol}-{tf_str}",
                            ))
                            logger.debug("bar_poll_cycle", symbol=symbol, timeframe=tf_str, bar_count=len(ohlcv_list))

                            if self._live_feed is not None:
                                try:
                                    await self._live_feed.push(ohlcv_list)
                                except Exception as exc:
                                    logger.error("live_feed_push_failed", error=str(exc))

                            if self._is_disconnected:
                                downtime_polls = self._consecutive_poll_failures
                                self._consecutive_poll_failures = 0
                                self._is_disconnected = False
                                logger.warning(
                                    "exchange_reconnected",
                                    downtime_polls=downtime_polls,
                                    symbol=symbol,
                                )
                                self._fire_alert(
                                    event_type="exchange_reconnected",
                                    symbol=symbol,
                                    equity=Decimal("0"),
                                    extra_fields=[
                                        {"name": "Downtime Polls", "value": str(downtime_polls), "inline": True},
                                    ],
                                    color=__import__("notifier.formatter", fromlist=["COLOR_SUCCESS"]).COLOR_SUCCESS,
                                )
                            else:
                                self._consecutive_poll_failures = 0
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("bar_poll_error", symbol=symbol, error=str(exc))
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
                            self._fire_alert(
                                event_type="exchange_disconnected",
                                symbol=symbol,
                                equity=Decimal("0"),
                                extra_fields=[
                                    {"name": "Consecutive Failures", "value": str(self._consecutive_poll_failures), "inline": True},
                                    {"name": "Last Error", "value": str(exc)[:500], "inline": False},
                                ],
                                color=__import__("notifier.formatter", fromlist=["COLOR_CRITICAL"]).COLOR_CRITICAL,
                            )

            try:
                await asyncio.wait_for(
                    asyncio.sleep(interval),
                    timeout=interval + 1,
                )
            except asyncio.TimeoutError:
                continue

    # ------------------------------------------------------------------
    # Read-only accessors for SignalDecisionCoordinator (dep 7 read side + 5/6)
    # ------------------------------------------------------------------

    def get_current_bar_timestamp(self) -> datetime | None:
        """Return current bar timestamp (None in LIVE/PAPER by design)."""
        return self._current_bar_timestamp

    def get_current_bar_index(self) -> int | None:
        """Return global tick index (BACKTEST only)."""
        return self._current_bar_index

    def get_current_per_symbol_bar_index(self) -> int | None:
        """Return per-symbol bar index (BACKTEST only)."""
        return self._current_per_symbol_bar_index

    def get_backtest_fill_bar_by_symbol(self) -> dict[str, int]:
        """Return a *copy* of the fill-bar map — read-only for replacement veto."""
        return dict(self._backtest_fill_bar_by_symbol)

    def _fire_alert(self, *args, **kwargs) -> None:  # type: ignore[no-untyped-def]
        if self._fire_paper_alert is not None:
            self._fire_paper_alert(*args, **kwargs)
        else:
            self._fire_alert(*args, **kwargs)

    @staticmethod
    def _config_error_code() -> Any:  # noqa: ANN401
        from infrastructure.exceptions import ErrorCode
        return ErrorCode.CONFIGURATION_ERROR

    # Backwards-compat aliases so BotEngine call sites don't break
    async def _backtest_loop(self) -> None:
        await self.backtest_loop()

    async def _live_paper_loop(self) -> None:
        await self.live_paper_loop()

    async def _bar_polling_loop(self) -> None:
        await self.bar_polling_loop()

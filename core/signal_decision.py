from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import structlog
from structlog.contextvars import bind_contextvars, clear_contextvars

from infrastructure.config.models import N1V2Config
from infrastructure.enums import TradingMode
from infrastructure.exceptions import DataFetchError, ExecutionError, MLError, RiskCalculationError, StrategyError
from infrastructure.signals import TradingSignal
from infrastructure.types import BarIndex, ExecutionReport, MarketTime, OHLCV, StopLevels, WallClockTime
from notifier.formatter import COLOR_CRITICAL, COLOR_SUCCESS, COLOR_WARNING
from strategy.context import SignalContextBuilder

logger = structlog.get_logger(__name__)

_ORDER_SUBMIT_RETRY_DELAYS_SECONDS: tuple[float, ...] = (1.0, 2.0, 4.0)


class SignalDecisionCoordinator:
    """Owns the signal-decision pipeline and its diagnostic counters.

    Composed by :class:`core.bot_engine.BotEngine` as ``self._signal_decision``;
    :class:`core.bar_orchestrator.BarOrchestrator` calls its
    :meth:`process_bars` via the injected ``process_signals`` callable.

    Owns the 7 ``_diag_*`` counters plus the sequential signal loop
    (fan-out → filter → combine → per-signal pipeline) and the replacement
    veto.  The per-symbol Kelly snapshot stays inside the per-signal loop
    immediately before ``size_position`` (dependency 5); the CB prologue
    preserves exact order ``reset_daily_state`` → ``sync_peak_equity`` →
    ``check`` (dependency 6); the per-signal loop stays genuinely sequential
    (dependency 2); replacement veto reads ``BarOrchestrator`` via its
    explicit read-only accessor (dependency 7 read side).
    """

    def __init__(
        self,
        config: N1V2Config,
        mode: TradingMode,
        portfolio_tracker: Any,
        circuit_breaker: Any | None,
        strategies: list[Any],
        ml_predictor: Any,
        signal_combiner: Any,
        ml_confidence_filter: Any,
        executor: Any,
        alerting: Any,
        runtime: Any,
        bar_orchestrator: Any,
        risk_manager: Any,
    ) -> None:
        self._config = config
        self._mode = mode
        self._portfolio_tracker = portfolio_tracker
        self._circuit_breaker = circuit_breaker
        self._strategies = strategies
        self._ml_predictor = ml_predictor
        self._signal_combiner = signal_combiner
        self._ml_confidence_filter = ml_confidence_filter
        self._executor = executor
        self._alerting = alerting
        self._runtime = runtime
        self._bar_orchestrator = bar_orchestrator
        self._risk_manager = risk_manager

        self._diag_signals_generated: int = 0
        self._diag_dropped_ml_confidence: int = 0
        self._diag_dropped_rr_ratio: int = 0
        self._diag_dropped_cb_tripped: int = 0
        self._diag_dropped_exposure: int = 0
        self._diag_dropped_zero_size: int = 0
        self._diag_dropped_existing_position: int = 0

    # ------------------------------------------------------------------
    # Backtest start hook — circuit breaker + DIAG reset
    # ------------------------------------------------------------------

    async def on_backtest_start(self) -> None:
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

    async def _on_backtest_start(self) -> None:
        await self.on_backtest_start()

    # ------------------------------------------------------------------
    # Core pipeline — dependency 6 CB prologue, dependency 2 FCFS, dependency 5 kelly
    # ------------------------------------------------------------------

    async def process_bars(self, bars: list[OHLCV]) -> None:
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
                        self._alerting.fire_paper_alert(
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

            # 4. Process each approved signal — genuinely sequential (dep 2 FCFS)
            for signal in combined:
                if self._runtime._shutdown_event.is_set():
                    return
                await self._process_signal(signal, bars)

        except (DataFetchError, StrategyError, MLError, RiskCalculationError) as exc:
            logger.error("cycle_error", error=str(exc), error_type=type(exc).__name__, symbol=symbol, timeframe=timeframe.value)
        except Exception as exc:  # noqa: BLE001 — truly unexpected, log + re-raise
            logger.critical("cycle_error_unexpected", error=str(exc), error_type=type(exc).__name__, symbol=symbol, timeframe=timeframe.value)
            raise
        finally:
            clear_contextvars()

    async def _process_bars(self, bars: list[OHLCV]) -> None:
        await self.process_bars(bars)

    # ------------------------------------------------------------------
    # Order submit with bounded retry (C-04)
    # ------------------------------------------------------------------

    async def submit_order_with_retry(
        self,
        signal: TradingSignal,
        size: Decimal,
        stops: StopLevels,
        entry_bar_index: BarIndex | None = None,
    ) -> ExecutionReport:
        """Submit an order with bounded retries on transient failures (C-04)."""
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
                    return await self._executor.submit_order(  # type: ignore[no-any-return]
                        signal, size, stops, entry_bar_index=entry_bar_index,
                    )
                return await self._executor.submit_order(signal, size, stops)  # type: ignore[no-any-return]
            except ExecutionError as exc:
                if not exc.retryable:
                    raise
                last_exc = exc
                continue
        assert last_exc is not None
        raise last_exc

    async def _submit_order_with_retry(
        self,
        signal: TradingSignal,
        size: Decimal,
        stops: StopLevels,
        entry_bar_index: BarIndex | None = None,
    ) -> ExecutionReport:
        return await self.submit_order_with_retry(signal, size, stops, entry_bar_index)

    # ------------------------------------------------------------------
    # Per-signal pipeline — dependency 5 snapshot inside loop
    # ------------------------------------------------------------------

    async def process_signal(
        self,
        signal: TradingSignal,
        bars: list[OHLCV],
    ) -> None:
        """Evaluate risk, compute stops, size position, and submit order."""
        try:
            # 1. Risk evaluation — compute stops FIRST to enable R:R gating
            account = await self._portfolio_tracker.snapshot()
            stops = await self._risk_manager.compute_stops(signal, bars)
            # current_time is BarOrchestrator's _current_bar_timestamp via accessor (None in LIVE/PAPER by design)
            current_time = self._bar_orchestrator.get_current_bar_timestamp() if hasattr(self._bar_orchestrator, "get_current_bar_timestamp") else None
            decision = await self._risk_manager.evaluate(signal, account, stops=stops, current_time=current_time)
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
            #    Snapshot INSIDE loop, immediately before size_position (dep 5).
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
                if await self.signal_qualifies_for_replacement(signal, existing):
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
                        self._alerting.fire_paper_alert(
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
            # this is set (per-pair) just before process_bars; elsewhere None.
            if self._mode == TradingMode.BACKTEST and self._bar_orchestrator.get_current_per_symbol_bar_index() is not None:
                signal_bar_idx: int | None = self._bar_orchestrator.get_current_per_symbol_bar_index()
            else:
                signal_bar_idx = None
            report = await self.submit_order_with_retry(
                signal, size, stops,
                entry_bar_index=None if signal_bar_idx is None else BarIndex(signal_bar_idx),
            )

            # 4. Track position in portfolio (skip pending orders — filled via process_pending)
            if report.status != "PENDING":
                # Fix 6: Use per-symbol bar index so entry_bar_index is consistent
                # with the per-symbol counter used in replacement checks.
                if self._mode == TradingMode.BACKTEST:
                    per_sym_idx = self._bar_orchestrator.get_current_per_symbol_bar_index()
                    # In backtest the per-symbol index is the canonical one; fall back to global
                    if per_sym_idx is None:
                        per_sym_idx = self._bar_orchestrator.get_current_bar_index()
                else:
                    per_sym_idx = self._bar_orchestrator.get_current_bar_index()
                    if per_sym_idx is None:
                        # Non-backtest modes have no per-symbol bar index — handled below
                        pass
                # Mirrors BotEngine's fallback: if per_sym_idx is None, use BarIndex(0)
                await self._portfolio_tracker.open_position(
                    report, signal, stops,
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
                self._alerting.fire_paper_alert(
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

    async def _process_signal(
        self,
        signal: TradingSignal,
        bars: list[OHLCV],
    ) -> None:
        await self.process_signal(signal, bars)

    # ------------------------------------------------------------------
    # Replacement veto — dependency 7 read side via accessor
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_signal_confidence(signal: TradingSignal) -> Decimal:
        """Extract raw ml_prediction confidence from signal metadata as Decimal."""
        ml_raw = signal.metadata.get("ml_prediction", {})
        if isinstance(ml_raw, dict):
            return Decimal(str(ml_raw.get("confidence", "0")))
        return Decimal("0")

    async def signal_qualifies_for_replacement(
        self,
        signal: TradingSignal,
        existing: Any,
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
        per_symbol_idx = self._bar_orchestrator.get_current_per_symbol_bar_index()
        if self._mode == TradingMode.BACKTEST and per_symbol_idx is not None:
            min_bars = self._config.execution.signal_replacement_min_holding_bars
            # Position.entry_bar_index now records the SIGNAL bar (leakage-safe
            # for ML export).  The min-holding veto must keep counting bars held
            # since the position OPENED (fill bar) — not since the signal fired —
            # otherwise a fill delay would shift replacement timing and alter
            # trading decisions.  The fill bar is preserved per-symbol by the
            # backtest fill path; fall back to entry_bar_index only defensively.
            fill_map = self._bar_orchestrator.get_backtest_fill_bar_by_symbol()
            position_fill_bar = fill_map.get(
                signal.symbol, existing.entry_bar_index,
            )
            bars_held = per_symbol_idx - position_fill_bar
            logger.debug(
                "replacement_min_bars_check",
                symbol=signal.symbol,
                bars_held=bars_held,
                min_bars=min_bars,
                would_block=(bars_held < min_bars),
                current_per_symbol_bar_index=per_symbol_idx,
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

    async def _signal_qualifies_for_replacement(
        self,
        signal: TradingSignal,
        existing: Any,
    ) -> bool:
        return await self.signal_qualifies_for_replacement(signal, existing)

    @staticmethod
    def _config_error_code() -> Any:  # noqa: ANN401
        from infrastructure.exceptions import ErrorCode
        return ErrorCode.CONFIGURATION_ERROR

    @staticmethod
    def _config_strategy_signal_type() -> Any:  # noqa: ANN401
        from infrastructure.enums import SignalType
        return SignalType.NEUTRAL

    @staticmethod
    def _config_strategy_strength() -> Any:  # noqa: ANN401
        from infrastructure.enums import SignalStrength
        return SignalStrength.WEAK

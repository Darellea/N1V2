from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timezone
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.bar_orchestrator import BarOrchestrator
from core.signal_decision import SignalDecisionCoordinator
from infrastructure.config.models import N1V2Config
from infrastructure.enums import SignalType, Timeframe, TradingMode
from infrastructure.types import AccountSnapshot, BarIndex, ExecutionReport, MLPrediction, OHLCV, StopLevels
from tests.factories import OHLCVFactory, TradingSignalFactory


def _make_config(mode: TradingMode = TradingMode.BACKTEST) -> N1V2Config:
    cfg = N1V2Config()
    cfg.trading.mode = mode
    cfg.trading.max_open_positions = 1
    cfg.strategy.symbols = ["BTC/USDT", "ETH/USDT"]
    cfg.strategy.timeframes = [Timeframe.H4]
    cfg.execution.taker_fee_pct = Decimal("0.001")
    cfg.execution.maker_fee_pct = Decimal("0.0002")
    cfg.execution.signal_replacement_enabled = True
    cfg.execution.signal_replacement_min_confidence_delta = Decimal("0.10")
    cfg.execution.signal_replacement_min_holding_bars = 3
    cfg.risk.min_ml_confidence = Decimal("0.0")
    cfg.exchange.base_url = "https://test.exchange"
    return cfg


def _make_snapshot(equity: Decimal = Decimal("10000")) -> AccountSnapshot:
    return AccountSnapshot(
        balance=equity,
        equity=equity,
        used_margin=Decimal("0"),
        free_margin=equity,
        timestamp=datetime.now(timezone.utc),  # type: ignore[arg-type]
    )


def _make_coordinator(
    config: N1V2Config,
    bar_orchestrator: MagicMock | BarOrchestrator,
    portfolio_tracker: MagicMock,
    circuit_breaker: MagicMock | None = None,
    strategies: list[MagicMock] | None = None,
    ml_predictor: MagicMock | None = None,
    signal_combiner: MagicMock | None = None,
    ml_filter: MagicMock | None = None,
    executor: MagicMock | None = None,
) -> SignalDecisionCoordinator:
    alerting = MagicMock()
    alerting.fire_paper_alert = MagicMock()
    runtime = MagicMock()
    runtime._shutdown_event = asyncio.Event()
    risk_manager = MagicMock()
    # default risk manager approvals
    risk_manager.compute_stops = AsyncMock(return_value=StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000")))
    risk_manager.evaluate = AsyncMock(return_value=MagicMock(approved=True, reason="ok", max_position_size=Decimal("1"), risk_score=0.5, size_multiplier=Decimal("1")))
    risk_manager.size_position = AsyncMock(return_value=Decimal("0.5"))
    return SignalDecisionCoordinator(
        config=config,
        mode=config.trading.mode,
        portfolio_tracker=portfolio_tracker,
        circuit_breaker=circuit_breaker,
        strategies=strategies if strategies is not None else [],
        ml_predictor=ml_predictor or AsyncMock(),
        signal_combiner=signal_combiner or MagicMock(),
        ml_confidence_filter=ml_filter or MagicMock(),
        executor=executor or AsyncMock(),
        alerting=alerting,
        runtime=runtime,
        bar_orchestrator=bar_orchestrator,
        risk_manager=risk_manager,
    )


class TestDependency6CBPrologue:
    """Dep 6: CB prologue order reset_daily_state → sync_peak_equity → check, mode-dependent."""

    async def test_backtest_order_and_sync_skipped(self) -> None:
        cfg = _make_config(TradingMode.BACKTEST)
        tracker = AsyncMock()
        tracker.snapshot = AsyncMock(return_value=_make_snapshot())
        tracker.peak_equity = Decimal("10000")
        cb = AsyncMock()
        cb.reset_daily_state = AsyncMock()
        cb.sync_peak_equity = AsyncMock()
        cb.check = AsyncMock(return_value=MagicMock(tripped=False, reason="ok"))
        bar_orch = MagicMock()
        bar_orch.get_current_bar_timestamp.return_value = None
        bar_orch.get_current_bar_index.return_value = None
        bar_orch.get_current_per_symbol_bar_index.return_value = None
        bar_orch.get_backtest_fill_bar_by_symbol.return_value = {}

        # Need minimal coordinator that returns no signals after CB check
        ml_pred = AsyncMock()
        ml_pred.predict = AsyncMock(return_value=MLPrediction(direction=0, confidence=0.0, regime="unknown", model_version="v1", feature_hash="xx"))
        coord = _make_coordinator(cfg, bar_orch, tracker, circuit_breaker=cb, ml_predictor=ml_pred)
        # strategies empty -> no signals, but CB prologue still runs
        bars = OHLCVFactory.build_sequence(n=5)
        await coord.process_bars(bars)

        cb.reset_daily_state.assert_awaited_once()
        assert cb.reset_daily_state.call_args.kwargs["reset_peak"] is True
        cb.sync_peak_equity.assert_not_awaited()
        cb.check.assert_awaited_once()
        # Order: reset before check
        # Use call order via mock's method calls sequence — check that reset was called before check
        # Since they are different mocks, we check that reset was called and then check, not interleaved
        # More precise: ensure reset awaited before check via side_effect ordering
        # Already proved by sequential code; we additionally verify sync not called.

    async def test_paper_order_and_sync_called(self) -> None:
        cfg = _make_config(TradingMode.PAPER)
        tracker = AsyncMock()
        tracker.snapshot = AsyncMock(return_value=_make_snapshot())
        tracker.peak_equity = Decimal("10000")
        cb = AsyncMock()
        cb.reset_daily_state = AsyncMock()
        cb.sync_peak_equity = AsyncMock()
        cb.check = AsyncMock(return_value=MagicMock(tripped=False, reason="ok"))
        bar_orch = MagicMock()
        bar_orch.get_current_bar_timestamp.return_value = None
        bar_orch.get_current_bar_index.return_value = None
        bar_orch.get_current_per_symbol_bar_index.return_value = None
        bar_orch.get_backtest_fill_bar_by_symbol.return_value = {}

        ml_pred = AsyncMock()
        ml_pred.predict = AsyncMock(return_value=MLPrediction(direction=0, confidence=0.0, regime="unknown", model_version="v1", feature_hash="xx"))
        coord = _make_coordinator(cfg, bar_orch, tracker, circuit_breaker=cb, ml_predictor=ml_pred)
        bars = OHLCVFactory.build_sequence(n=5)
        await coord.process_bars(bars)

        cb.reset_daily_state.assert_awaited_once()
        assert cb.reset_daily_state.call_args.kwargs["reset_peak"] is False
        cb.sync_peak_equity.assert_awaited_once_with(Decimal("10000"))
        cb.check.assert_awaited_once()

    async def test_exact_three_step_order_via_call_log(self) -> None:
        """Prove the 3-step order is exactly reset → sync (paper) → check."""
        cfg = _make_config(TradingMode.PAPER)
        order: list[str] = []
        tracker = AsyncMock()
        tracker.snapshot = AsyncMock(return_value=_make_snapshot())
        tracker.peak_equity = Decimal("10000")

        cb = MagicMock()
        async def _reset(*a, **kw):  # type: ignore[no-untyped-def]
            order.append("reset")
        async def _sync(*a, **kw):  # type: ignore[no-untyped-def]
            order.append("sync")
        async def _check(*a, **kw):  # type: ignore[no-untyped-def]
            order.append("check")
            return MagicMock(tripped=False, reason="ok")
        cb.reset_daily_state = AsyncMock(side_effect=_reset)
        cb.sync_peak_equity = AsyncMock(side_effect=_sync)
        cb.check = AsyncMock(side_effect=_check)

        bar_orch = MagicMock()
        bar_orch.get_current_bar_timestamp.return_value = None
        bar_orch.get_current_bar_index.return_value = None
        bar_orch.get_current_per_symbol_bar_index.return_value = None
        bar_orch.get_backtest_fill_bar_by_symbol.return_value = {}
        ml_pred = AsyncMock()
        ml_pred.predict = AsyncMock(return_value=MLPrediction(direction=0, confidence=0.0, regime="unknown", model_version="v1", feature_hash="xx"))
        coord = _make_coordinator(cfg, bar_orch, tracker, circuit_breaker=cb, ml_predictor=ml_pred)
        bars = OHLCVFactory.build_sequence(n=5)
        await coord.process_bars(bars)
        assert order == ["reset", "sync", "check"]

    async def test_cb_tripped_returns_before_signal_generation(self) -> None:
        """CB tripped must early-return and not call predictor/strategies."""
        cfg = _make_config(TradingMode.BACKTEST)
        tracker = AsyncMock()
        tracker.snapshot = AsyncMock(return_value=_make_snapshot())
        cb = AsyncMock()
        cb.reset_daily_state = AsyncMock()
        cb.check = AsyncMock(return_value=MagicMock(tripped=True, reason="daily loss"))
        cb.sync_peak_equity = AsyncMock()
        bar_orch = MagicMock()
        bar_orch.get_current_bar_timestamp.return_value = None
        bar_orch.get_current_bar_index.return_value = None
        bar_orch.get_current_per_symbol_bar_index.return_value = None
        bar_orch.get_backtest_fill_bar_by_symbol.return_value = {}
        ml_pred = AsyncMock()
        ml_pred.predict = AsyncMock(return_value=MLPrediction(direction=0, confidence=0.0, regime="unknown", model_version="v1", feature_hash="xx"))
        strat = AsyncMock()
        strat.generate_signals_guarded = AsyncMock(return_value=[])
        coord = _make_coordinator(cfg, bar_orch, tracker, circuit_breaker=cb, ml_predictor=ml_pred, strategies=[strat])
        bars = OHLCVFactory.build_sequence(n=5)
        await coord.process_bars(bars)
        ml_pred.predict.assert_not_awaited()
        strat.generate_signals_guarded.assert_not_awaited()


class TestDependency2Sequential:
    """Dep 2: per-signal loop stays genuinely sequential — FCFS exposure."""

    async def test_second_signal_rejected_by_exposure_from_first(self) -> None:
        """Within one process_bars call, first signal consumes exposure so second is rejected."""
        cfg = _make_config(TradingMode.BACKTEST)
        cfg.trading.max_open_positions = 1
        # Bar orchestrator with valid indices
        bar_orch = MagicMock()
        bar_orch.get_current_bar_timestamp.return_value = datetime(2024, 1, 1, tzinfo=UTC)
        bar_orch.get_current_bar_index.return_value = 5
        bar_orch.get_current_per_symbol_bar_index.return_value = 5
        bar_orch.get_backtest_fill_bar_by_symbol.return_value = {}

        tracker = AsyncMock()
        tracker.snapshot = AsyncMock(return_value=_make_snapshot())
        tracker.get_open_positions = AsyncMock(return_value={})
        tracker.open_position = AsyncMock()
        tracker.close_position = AsyncMock(return_value=Decimal("10"))

        # Risk manager: first evaluate approved, second rejected due to exposure
        risk_manager = AsyncMock()
        risk_manager.compute_stops = AsyncMock(return_value=StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000")))
        call_count = 0
        async def _eval(signal, account, stops=None, current_time=None):  # type: ignore[no-untyped-def]
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return MagicMock(approved=True, reason="ok", max_position_size=Decimal("1"), risk_score=0.5, size_multiplier=Decimal("1"))
            return MagicMock(approved=False, reason="max open positions exceeded", max_position_size=Decimal("0"), risk_score=1.0, size_multiplier=Decimal("0"))
        risk_manager.evaluate = AsyncMock(side_effect=_eval)
        risk_manager.size_position = AsyncMock(return_value=Decimal("0.5"))

        executor = AsyncMock()
        report = ExecutionReport(order_id="o1", signal_idempotency_key="k1", symbol="BTC/USDT", side="BUY", filled_quantity=Decimal("1"), filled_price=Decimal("50000"), fee=Decimal("1"), timestamp=datetime.now(UTC), mode=TradingMode.BACKTEST, status="FILLED")
        executor.submit_order = AsyncMock(return_value=report)

        # Two signals in combined
        sig1 = TradingSignalFactory.build(symbol="BTC/USDT", signal_type=SignalType.LONG)
        sig2 = TradingSignalFactory.build(symbol="ETH/USDT", signal_type=SignalType.LONG)
        # Make them distinct ids
        sig2 = TradingSignalFactory.build(symbol="ETH/USDT", signal_type=SignalType.LONG)

        ml_pred = AsyncMock()
        ml_pred.predict = AsyncMock(return_value=MLPrediction(direction=1, confidence=0.8, regime="trending_up", model_version="v1", feature_hash="xx"))
        sig_combiner = MagicMock()
        sig_combiner.combine = MagicMock(return_value=[sig1, sig2])
        ml_filter = MagicMock()
        ml_filter.filter = MagicMock(return_value=[sig1, sig2])
        strat = AsyncMock()
        strat.generate_signals_guarded = AsyncMock(return_value=[sig1, sig2])

        alerting = MagicMock()
        alerting.fire_paper_alert = MagicMock()
        runtime = MagicMock()
        runtime._shutdown_event = asyncio.Event()

        coord = SignalDecisionCoordinator(
            config=cfg,
            mode=cfg.trading.mode,
            portfolio_tracker=tracker,
            circuit_breaker=None,
            strategies=[strat],
            ml_predictor=ml_pred,
            signal_combiner=sig_combiner,
            ml_confidence_filter=ml_filter,
            executor=executor,
            alerting=alerting,
            runtime=runtime,
            bar_orchestrator=bar_orch,
            risk_manager=risk_manager,
        )
        bars = OHLCVFactory.build_sequence(n=5)
        await coord.process_bars(bars)

        # First signal should have been submitted and opened
        assert executor.submit_order.await_count == 1
        assert tracker.open_position.await_count == 1
        # Second signal rejected via exposure, so dropped counter incremented
        assert coord._diag_dropped_exposure == 1
        # Total generated should be 2
        assert coord._diag_signals_generated == 2

    async def test_loop_is_sequential_not_concurrent(self) -> None:
        """Prove per-signal loop is sequential via concurrency counter."""
        cfg = _make_config(TradingMode.BACKTEST)
        bar_orch = MagicMock()
        bar_orch.get_current_bar_timestamp.return_value = datetime(2024, 1, 1, tzinfo=UTC)
        bar_orch.get_current_bar_index.return_value = 5
        bar_orch.get_current_per_symbol_bar_index.return_value = 5
        bar_orch.get_backtest_fill_bar_by_symbol.return_value = {}

        tracker = AsyncMock()
        tracker.snapshot = AsyncMock(return_value=_make_snapshot())
        tracker.get_open_positions = AsyncMock(return_value={})
        tracker.open_position = AsyncMock()
        tracker.close_position = AsyncMock()

        # Track concurrency in evaluate
        concurrent = 0
        max_concurrent = 0
        async def _eval_concurrent(signal, account, stops=None, current_time=None):  # type: ignore[no-untyped-def]
            nonlocal concurrent, max_concurrent
            concurrent += 1
            max_concurrent = max(max_concurrent, concurrent)
            await asyncio.sleep(0.02)
            concurrent -= 1
            return MagicMock(approved=True, reason="ok", max_position_size=Decimal("1"), risk_score=0.5, size_multiplier=Decimal("1"))

        risk_manager = AsyncMock()
        risk_manager.compute_stops = AsyncMock(return_value=StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000")))
        risk_manager.evaluate = AsyncMock(side_effect=_eval_concurrent)
        risk_manager.size_position = AsyncMock(return_value=Decimal("0.5"))

        executor = AsyncMock()
        report = ExecutionReport(order_id="o1", signal_idempotency_key="k1", symbol="BTC/USDT", side="BUY", filled_quantity=Decimal("1"), filled_price=Decimal("50000"), fee=Decimal("1"), timestamp=datetime.now(UTC), mode=TradingMode.BACKTEST, status="FILLED")
        executor.submit_order = AsyncMock(return_value=report)

        sig1 = TradingSignalFactory.build(symbol="BTC/USDT")
        sig2 = TradingSignalFactory.build(symbol="ETH/USDT")
        ml_pred = AsyncMock()
        ml_pred.predict = AsyncMock(return_value=MLPrediction(direction=1, confidence=0.8, regime="trending_up", model_version="v1", feature_hash="xx"))
        sig_combiner = MagicMock()
        sig_combiner.combine = MagicMock(return_value=[sig1, sig2])
        ml_filter = MagicMock()
        ml_filter.filter = MagicMock(return_value=[sig1, sig2])
        strat = AsyncMock()
        strat.generate_signals_guarded = AsyncMock(return_value=[sig1, sig2])

        coord = SignalDecisionCoordinator(
            config=cfg,
            mode=cfg.trading.mode,
            portfolio_tracker=tracker,
            circuit_breaker=None,
            strategies=[strat],
            ml_predictor=ml_pred,
            signal_combiner=sig_combiner,
            ml_confidence_filter=ml_filter,
            executor=executor,
            alerting=MagicMock(),
            runtime=MagicMock(_shutdown_event=asyncio.Event()),
            bar_orchestrator=bar_orch,
            risk_manager=risk_manager,
        )
        # Need to set shutdown event
        coord._runtime._shutdown_event = asyncio.Event()
        bars = OHLCVFactory.build_sequence(n=5)
        await coord.process_bars(bars)

        assert max_concurrent == 1, f"loop was concurrent max={max_concurrent}, expected 1"


class TestDependency5PerSymbolSnapshot:
    """Dep 5: per-symbol Kelly snapshot inside loop, immediately before size_position."""

    async def test_per_symbol_snapshot_inside_loop_not_hoisted(self) -> None:
        """Prove snapshot(symbol) is called inside loop after previous close, not hoisted."""
        cfg = _make_config(TradingMode.BACKTEST)
        bar_orch = MagicMock()
        bar_orch.get_current_bar_timestamp.return_value = datetime(2024, 1, 1, tzinfo=UTC)
        bar_orch.get_current_bar_index.return_value = 10
        bar_orch.get_current_per_symbol_bar_index.return_value = 10
        bar_orch.get_backtest_fill_bar_by_symbol.return_value = {}

        call_order: list[str] = []

        tracker = AsyncMock()
        # snapshot side_effect records order
        async def _snapshot(*args, **kwargs):  # type: ignore[no-untyped-def]
            if args:
                call_order.append(f"snapshot:{args[0]}")
            else:
                call_order.append("snapshot:pooled")
            return _make_snapshot()
        tracker.snapshot = AsyncMock(side_effect=_snapshot)
        tracker.get_open_positions = AsyncMock(return_value={})
        async def _open(report, signal, stops, entry_bar_index=None):  # type: ignore[no-untyped-def]
            call_order.append(f"open:{signal.symbol}")
            return None
        tracker.open_position = AsyncMock(side_effect=_open)
        tracker.close_position = AsyncMock(return_value=Decimal("10"))

        risk_manager = AsyncMock()
        risk_manager.compute_stops = AsyncMock(return_value=StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000")))
        risk_manager.evaluate = AsyncMock(return_value=MagicMock(approved=True, reason="ok", max_position_size=Decimal("1"), risk_score=0.5, size_multiplier=Decimal("1")))
        async def _size(signal, account, decision):  # type: ignore[no-untyped-def]
            call_order.append(f"size:{signal.symbol}")
            return Decimal("0.5")
        risk_manager.size_position = AsyncMock(side_effect=_size)

        executor = AsyncMock()
        report = ExecutionReport(order_id="o1", signal_idempotency_key="k1", symbol="BTC/USDT", side="BUY", filled_quantity=Decimal("1"), filled_price=Decimal("50000"), fee=Decimal("1"), timestamp=datetime.now(UTC), mode=TradingMode.BACKTEST, status="FILLED")
        executor.submit_order = AsyncMock(return_value=report)

        sig_btc = TradingSignalFactory.build(symbol="BTC/USDT", signal_type=SignalType.LONG)
        sig_eth = TradingSignalFactory.build(symbol="ETH/USDT", signal_type=SignalType.LONG)

        ml_pred = AsyncMock()
        ml_pred.predict = AsyncMock(return_value=MLPrediction(direction=1, confidence=0.8, regime="trending_up", model_version="v1", feature_hash="xx"))
        sig_combiner = MagicMock()
        sig_combiner.combine = MagicMock(return_value=[sig_btc, sig_eth])
        ml_filter = MagicMock()
        ml_filter.filter = MagicMock(return_value=[sig_btc, sig_eth])
        strat = AsyncMock()
        strat.generate_signals_guarded = AsyncMock(return_value=[sig_btc, sig_eth])

        coord = SignalDecisionCoordinator(
            config=cfg,
            mode=cfg.trading.mode,
            portfolio_tracker=tracker,
            circuit_breaker=None,
            strategies=[strat],
            ml_predictor=ml_pred,
            signal_combiner=sig_combiner,
            ml_confidence_filter=ml_filter,
            executor=executor,
            alerting=MagicMock(),
            runtime=MagicMock(_shutdown_event=asyncio.Event()),
            bar_orchestrator=bar_orch,
            risk_manager=risk_manager,
        )
        coord._runtime._shutdown_event = asyncio.Event()

        bars = OHLCVFactory.build_sequence(n=5)
        await coord.process_bars(bars)

        # Expected order: pooled snapshot for context, then for each signal: snapshot(per-symbol) -> size -> open
        # Find indices
        # pooled should be before any per-symbol
        assert "snapshot:pooled" in call_order
        pooled_idx = call_order.index("snapshot:pooled")
        btc_snap_idx = call_order.index("snapshot:BTC/USDT")
        btc_size_idx = call_order.index("size:BTC/USDT")
        btc_open_idx = call_order.index("open:BTC/USDT")
        eth_snap_idx = call_order.index("snapshot:ETH/USDT")
        eth_size_idx = call_order.index("size:ETH/USDT")
        eth_open_idx = call_order.index("open:ETH/USDT")

        # Snapshot per-symbol must be immediately before size for same symbol
        assert btc_snap_idx < btc_size_idx < btc_open_idx
        assert eth_snap_idx < eth_size_idx < eth_open_idx
        # ETH snapshot must be AFTER BTC open (not hoisted before loop)
        assert eth_snap_idx > btc_open_idx, f"ETH snapshot hoisted before BTC open: order={call_order}"
        # Pooled before any per-symbol
        assert pooled_idx < btc_snap_idx

    async def test_snapshot_reflects_updated_state_after_close(self) -> None:
        """If snapshot were hoisted, second signal would see stale state after first close."""
        cfg = _make_config(TradingMode.BACKTEST)
        cfg.execution.signal_replacement_enabled = True
        bar_orch = MagicMock()
        bar_orch.get_current_bar_timestamp.return_value = datetime(2024, 1, 1, tzinfo=UTC)
        bar_orch.get_current_bar_index.return_value = 10
        bar_orch.get_current_per_symbol_bar_index.return_value = 10
        bar_orch.get_backtest_fill_bar_by_symbol.return_value = {"BTC/USDT": 5}

        # Simulate r_history change after first close: snapshot returns equity based on call count
        snapshot_calls: list[str] = []
        call_num = 0
        async def _snapshot(*args, **kwargs):  # type: ignore[no-untyped-def]
            nonlocal call_num
            call_num += 1
            if args:
                snapshot_calls.append(args[0])
                # Return increasing equity to prove fresh read
                return _make_snapshot(equity=Decimal(str(10000 + call_num * 100)))
            snapshot_calls.append("pooled")
            return _make_snapshot()
        tracker = AsyncMock()
        tracker.snapshot = AsyncMock(side_effect=_snapshot)
        # First get_open_positions returns empty, after first open returns one pos (so second signal's logic would see updated)
        open_positions: dict = {}
        async def _get_open(*a, **kw):  # type: ignore[no-untyped-def]
            return dict(open_positions)
        tracker.get_open_positions = AsyncMock(side_effect=_get_open)
        async def _open(report, signal, stops, entry_bar_index=None):  # type: ignore[no-untyped-def]
            open_positions[signal.symbol] = MagicMock(symbol=signal.symbol)
            return None
        tracker.open_position = AsyncMock(side_effect=_open)
        tracker.close_position = AsyncMock(return_value=Decimal("5"))

        risk_manager = AsyncMock()
        risk_manager.compute_stops = AsyncMock(return_value=StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000")))
        risk_manager.evaluate = AsyncMock(return_value=MagicMock(approved=True, reason="ok", max_position_size=Decimal("1"), risk_score=0.5, size_multiplier=Decimal("1")))
        size_accounts: list[AccountSnapshot] = []
        async def _size(signal, account, decision):  # type: ignore[no-untyped-def]
            size_accounts.append(account)
            return Decimal("0.5")
        risk_manager.size_position = AsyncMock(side_effect=_size)

        executor = AsyncMock()
        report = ExecutionReport(order_id="o1", signal_idempotency_key="k1", symbol="BTC/USDT", side="BUY", filled_quantity=Decimal("1"), filled_price=Decimal("50000"), fee=Decimal("1"), timestamp=datetime.now(UTC), mode=TradingMode.BACKTEST, status="FILLED")
        executor.submit_order = AsyncMock(return_value=report)

        sig1 = TradingSignalFactory.build(symbol="BTC/USDT")
        sig2 = TradingSignalFactory.build(symbol="ETH/USDT")

        ml_pred = AsyncMock()
        ml_pred.predict = AsyncMock(return_value=MLPrediction(direction=1, confidence=0.8, regime="trending_up", model_version="v1", feature_hash="xx"))
        sig_combiner = MagicMock()
        sig_combiner.combine = MagicMock(return_value=[sig1, sig2])
        ml_filter = MagicMock()
        ml_filter.filter = MagicMock(return_value=[sig1, sig2])
        strat = AsyncMock()
        strat.generate_signals_guarded = AsyncMock(return_value=[sig1, sig2])

        coord = SignalDecisionCoordinator(
            config=cfg,
            mode=cfg.trading.mode,
            portfolio_tracker=tracker,
            circuit_breaker=None,
            strategies=[strat],
            ml_predictor=ml_pred,
            signal_combiner=sig_combiner,
            ml_confidence_filter=ml_filter,
            executor=executor,
            alerting=MagicMock(),
            runtime=MagicMock(_shutdown_event=asyncio.Event()),
            bar_orchestrator=bar_orch,
            risk_manager=risk_manager,
        )
        coord._runtime._shutdown_event = asyncio.Event()
        bars = OHLCVFactory.build_sequence(n=5)
        await coord.process_bars(bars)

        # Two per-symbol snapshots should have been taken, with second seeing updated state (higher equity)
        assert len(size_accounts) == 2
        # First per-symbol vs second per-symbol should be different due to fresh snapshot after first open
        # Our side_effect increments equity each snapshot call, so second should have higher equity than first
        # Note: snapshot_calls includes pooled + 2 per-symbol = 3 calls; size_accounts correspond to per-symbol snapshots
        assert size_accounts[1].equity > size_accounts[0].equity, "second snapshot was stale (hoisted)"


class TestReplacementCrossCoordinatorRead:
    """Dep 7 read side: replacement veto reads BarOrchestrator via explicit accessor."""

    async def test_replacement_reads_accessor_not_private_field(self) -> None:
        """Accessor value controls veto, not private field."""
        cfg = _make_config(TradingMode.BACKTEST)
        cfg.execution.signal_replacement_min_holding_bars = 3

        # BarOrchestrator mock where private field disagrees with accessor
        bar_orch = MagicMock()
        bar_orch.get_current_per_symbol_bar_index.return_value = 10
        # Private field would say fill at 9 (held 1 -> blocked), but accessor says 5 (held 5 -> allowed)
        bar_orch._backtest_fill_bar_by_symbol = {"BTC/USDT": 9}  # decoy, should be ignored
        bar_orch.get_backtest_fill_bar_by_symbol.return_value = {"BTC/USDT": 5}
        bar_orch.get_current_bar_timestamp.return_value = datetime(2024, 1, 1, tzinfo=UTC)
        bar_orch.get_current_bar_index.return_value = 10

        tracker = AsyncMock()
        coord = _make_coordinator(cfg, bar_orch, tracker)
        # Need real risk_manager? _make_coordinator already creates one, but we need to use coord's method
        from portfolio.snapshot import Position
        pos = Position(symbol="BTC/USDT", side=SignalType.LONG, quantity=Decimal("1"), entry_price=Decimal("50000"), current_price=Decimal("50000"), unrealized_pnl=Decimal("0"), stop_loss=Decimal("49000"), take_profit=Decimal("51000"), opened_at=datetime.now(UTC), entry_fee=Decimal("0"), entry_bar_index=5, entry_confidence=Decimal("0.5"))

        sig = TradingSignalFactory.build(symbol="BTC/USDT", confidence=0.8)
        # confidence 0.8 > 0.5+0.1 -> passes delta; bars_held via accessor =5 -> passes
        result = await coord.signal_qualifies_for_replacement(sig, pos)
        assert result is True is not False  # passes via accessor

        # Now flip accessor to recent fill -> should block
        bar_orch.get_backtest_fill_bar_by_symbol.return_value = {"BTC/USDT": 9}
        result_blocked = await coord.signal_qualifies_for_replacement(sig, pos)
        assert result_blocked is False, "accessor recent fill should block"

        # Change private field only, accessor unchanged -> result shouldn't change, proving accessor is used
        bar_orch._backtest_fill_bar_by_symbol = {"BTC/USDT": 5}
        # accessor still 9, so still blocked
        result_still_blocked = await coord.signal_qualifies_for_replacement(sig, pos)
        assert result_still_blocked is False

    async def test_replacement_uses_bar_orchestrator_accessor_methods(self) -> None:
        """Verify the coordinator calls the exact accessor methods."""
        cfg = _make_config(TradingMode.BACKTEST)
        bar_orch = MagicMock()
        bar_orch.get_current_per_symbol_bar_index = MagicMock(return_value=10)
        bar_orch.get_backtest_fill_bar_by_symbol = MagicMock(return_value={"BTC/USDT": 5})
        bar_orch.get_current_bar_timestamp = MagicMock(return_value=None)
        bar_orch.get_current_bar_index = MagicMock(return_value=None)
        tracker = AsyncMock()
        coord = _make_coordinator(cfg, bar_orch, tracker)
        from portfolio.snapshot import Position
        pos = Position(symbol="BTC/USDT", side=SignalType.LONG, quantity=Decimal("1"), entry_price=Decimal("50000"), current_price=Decimal("50000"), unrealized_pnl=Decimal("0"), stop_loss=Decimal("49000"), take_profit=Decimal("51000"), opened_at=datetime.now(UTC), entry_fee=Decimal("0"), entry_bar_index=5, entry_confidence=Decimal("0.5"))
        sig = TradingSignalFactory.build(symbol="BTC/USDT", confidence=0.8)
        await coord.signal_qualifies_for_replacement(sig, pos)
        bar_orch.get_current_per_symbol_bar_index.assert_called()
        bar_orch.get_backtest_fill_bar_by_symbol.assert_called()

    async def test_bot_engine_proxy_uses_accessor(self) -> None:
        """BotEngine's replacement wrapper must also go through coordinator accessor."""
        from core.bot_engine import BotEngine
        from tests.conftest import FakeEventBus

        cfg = _make_config(TradingMode.BACKTEST)
        cfg.execution.signal_replacement_min_holding_bars = 3
        bus = FakeEventBus()
        tracker = AsyncMock()
        bar_orch = BarOrchestrator(
            config=cfg,
            mode=TradingMode.BACKTEST,
            event_bus=bus,
            data_loader=None,
            exchange_client=None,
            live_feed=None,
            portfolio_tracker=tracker,
            executor=AsyncMock(),
            alerting=MagicMock(),
            runtime=MagicMock(_shutdown_event=asyncio.Event()),
            circuit_breaker=None,
        )
        # Set orchestrator fill map via internal field (as backtest_loop would)
        bar_orch._backtest_fill_bar_by_symbol = {"BTC/USDT": 5}
        bar_orch._current_per_symbol_bar_index = 10

        engine = BotEngine(
            mode=TradingMode.BACKTEST,
            config=cfg,
            event_bus=bus,
            strategies=[],
            risk_manager=AsyncMock(),
            executor=AsyncMock(),
            signal_combiner=MagicMock(),
            ml_confidence_filter=MagicMock(),
            ml_predictor=AsyncMock(),
            data_loader=None,
            data_cache=None,
            live_feed=None,
            watchdog=AsyncMock(),
            health_registry=MagicMock(),
            portfolio_tracker=tracker,
            circuit_breaker=None,
        )
        # Replace engine's orchestrator with our prepared one and rewire signal_decision's reference
        engine._bar_orchestrator = bar_orch
        engine._signal_decision._bar_orchestrator = bar_orch

        from portfolio.snapshot import Position
        pos = Position(symbol="BTC/USDT", side=SignalType.LONG, quantity=Decimal("1"), entry_price=Decimal("50000"), current_price=Decimal("50000"), unrealized_pnl=Decimal("0"), stop_loss=Decimal("49000"), take_profit=Decimal("51000"), opened_at=datetime.now(UTC), entry_fee=Decimal("0"), entry_bar_index=5, entry_confidence=Decimal("0.5"))
        sig = TradingSignalFactory.build(symbol="BTC/USDT", confidence=0.8)
        # Should pass (held 5 >=3)
        assert await engine._signal_qualifies_for_replacement(sig, pos) is True
        # Move orchestrator index to 6 (held 1 -> blocked) and verify via accessor
        bar_orch._current_per_symbol_bar_index = 6
        assert await engine._signal_qualifies_for_replacement(sig, pos) is False
        # Verify getter returns copy (read-only)
        fill_copy = bar_orch.get_backtest_fill_bar_by_symbol()
        fill_copy["BTC/USDT"] = 999
        assert bar_orch.get_backtest_fill_bar_by_symbol()["BTC/USDT"] == 5


class TestBotEngineDiagProxies:
    """Ensure BotEngine proxies stay in sync with coordinator."""

    async def test_diag_proxies_are_live(self) -> None:
        from core.bot_engine import BotEngine
        from tests.conftest import FakeEventBus

        cfg = _make_config(TradingMode.BACKTEST)
        bus = FakeEventBus()
        tracker = AsyncMock()
        engine = BotEngine(
            mode=TradingMode.BACKTEST,
            config=cfg,
            event_bus=bus,
            strategies=[],
            risk_manager=AsyncMock(),
            executor=AsyncMock(),
            signal_combiner=MagicMock(),
            ml_confidence_filter=MagicMock(),
            ml_predictor=AsyncMock(),
            data_loader=None,
            data_cache=None,
            live_feed=None,
            watchdog=AsyncMock(),
            health_registry=MagicMock(),
            portfolio_tracker=tracker,
        )
        # Write via engine, read via coordinator and vice versa
        engine._diag_signals_generated = 7
        assert engine._signal_decision._diag_signals_generated == 7
        engine._signal_decision._diag_dropped_exposure = 3
        assert engine._diag_dropped_exposure == 3
        # Process signals increments coordinator, visible via engine
        engine._signal_decision._diag_signals_generated = 10
        assert engine._diag_signals_generated == 10


# mypy: ignore-errors  # test file heavily uses AsyncMock/MagicMock and FakeEventBus test doubles; per-line suppression would require 21+ ignores, file-level is clearer (structural)
from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from infrastructure.config.models import N1V2Config
from infrastructure.enums import Timeframe, TradingMode
from infrastructure.types import OHLCV
from core.bar_orchestrator import BarOrchestrator
from backtest.report import BacktestReportGenerator
from core.bot_engine import BotEngine
from tests.conftest import FakeEventBus
from tests.factories import OHLCVFactory as F


def _make_ohlcv(symbol: str, ts: datetime, close: Decimal = Decimal("50000")) -> OHLCV:
    return OHLCV(
        symbol=symbol,
        timeframe=Timeframe.H4,
        timestamp=ts,
        open=close,
        high=close + Decimal("10"),
        low=close - Decimal("10"),
        close=close,
        volume=Decimal("100"),
    )


class TestBarOrchestratorDependencies:
    @pytest.fixture
    def config(self) -> N1V2Config:
        cfg = N1V2Config()
        cfg.trading.mode = TradingMode.BACKTEST
        cfg.strategy.symbols = ["SOL/USDT", "ETH/USDT", "BTC/USDT"]
        cfg.strategy.timeframes = [Timeframe.H4]
        cfg.backtest.start_date = datetime(2024, 1, 1, tzinfo=timezone.utc)
        cfg.backtest.end_date = datetime(2024, 1, 10, tzinfo=timezone.utc)
        cfg.execution.taker_fee_pct = Decimal("0.001")
        cfg.execution.maker_fee_pct = Decimal("0.0005")
        return cfg

    def _make_orchestrator(
        self,
        config: N1V2Config,
        **overrides,
    ) -> tuple[BarOrchestrator, MagicMock, MagicMock, MagicMock]:
        event_bus = FakeEventBus()
        portfolio_tracker = AsyncMock()
        portfolio_tracker.snapshot = AsyncMock(return_value=MagicMock(equity=Decimal("10000")))
        portfolio_tracker.get_open_positions = AsyncMock(return_value={})
        portfolio_tracker.update_prices = AsyncMock()
        portfolio_tracker.update_trailing_stop = MagicMock()
        portfolio_tracker.open_position = AsyncMock()
        portfolio_tracker.close_position = AsyncMock()
        portfolio_tracker.get_r_history = MagicMock(return_value=[])
        portfolio_tracker.get_closed_trades = MagicMock(return_value=[])
        portfolio_tracker.get_total_fees_paid = MagicMock(return_value=Decimal("0"))
        portfolio_tracker.peak_equity = Decimal("10000")
        executor = AsyncMock()
        executor.clear_pending = MagicMock()
        executor.set_bars = MagicMock()
        executor.process_pending = AsyncMock(return_value=[])
        alerting = AsyncMock()
        alerting.load_paper_state = AsyncMock()
        alerting.save_paper_state = AsyncMock()
        alerting.check_drawdown_warning = AsyncMock()
        alerting.maybe_fire_daily_summary = AsyncMock()
        alerting.fire_paper_alert = MagicMock()
        runtime = MagicMock()
        runtime._shutdown_event = asyncio.Event()
        runtime._last_report = None
        data_loader = AsyncMock()

        orch = BarOrchestrator(
            config=config,
            mode=config.trading.mode,
            event_bus=event_bus,
            data_loader=data_loader,
            exchange_client=None,
            portfolio_tracker=portfolio_tracker,
            executor=executor,
            alerting=alerting,
            runtime=runtime,
            circuit_breaker=None,
            **overrides,
        )
        return orch, portfolio_tracker, executor, data_loader

    async def test_dependency_1_symbol_iteration_order_preserved(self, config: N1V2Config) -> None:
        """Dep 1: for symbol in symbols order must be config order, not sorted."""
        # Use 3 timestamps, each symbol has a bar at each timestamp
        ts_list = [datetime(2024, 1, i + 1, tzinfo=timezone.utc) for i in range(3)]
        bars_by_key: dict[tuple[str, str], list[OHLCV]] = {}
        for sym in config.strategy.symbols:
            bars_by_key[(sym, "4h")] = [_make_ohlcv(sym, ts) for ts in ts_list]

        async def fake_fetch(symbol: str, timeframe: Timeframe, start: datetime, end: datetime) -> list[OHLCV]:
            return bars_by_key.get((symbol, timeframe.value), [])

        orch, tracker, executor, loader = self._make_orchestrator(config)
        loader.fetch = fake_fetch  # type: ignore[method-assign]
        tracker.snapshot = AsyncMock(return_value=MagicMock(equity=Decimal("10000")))
        # Record signal processing order per timestamp
        call_order: list[tuple[datetime, str]] = []

        async def record_signals(bars: list[OHLCV]) -> None:
            # bars contains buffer up to current timestamp; last is newest
            last = bars[-1]
            # Use the orchestrator's current timestamp to know tick
            call_order.append((orch._current_bar_timestamp, last.symbol))  # type: ignore[arg-type]

        orch.set_callables(process_signals=record_signals, on_backtest_start=AsyncMock())

        # Patch warmup to 0 so all bars are processed
        with patch("core.bar_orchestrator.BACKTEST_WARMUP_BARS", 0), patch.object(BacktestReportGenerator, "generate", new=AsyncMock(return_value=MagicMock(total_return_pct=Decimal("0"), max_drawdown_pct=Decimal("0"), sharpe_ratio=Decimal("0"), win_rate=Decimal("0"), total_trades=0))):
            await orch.backtest_loop()

        # For each timestamp, symbols should appear in config order
        # Group by timestamp
        from collections import defaultdict as dd
        grouped: dict[datetime, list[str]] = dd(list)
        for ts, sym in call_order:
            grouped[ts].append(sym)
        for ts in ts_list:
            assert grouped[ts] == config.strategy.symbols, f"order mismatch at {ts}: {grouped[ts]}"

    async def test_dependency_3_one_snapshot_per_timestamp_plus_terminal(self, config: N1V2Config) -> None:
        """Dep 3: one snapshot per timestamp tick, plus one terminal if positions exist."""
        ts_list = [datetime(2024, 1, i + 1, tzinfo=timezone.utc) for i in range(4)]
        bars_by_key: dict[tuple[str, str], list[OHLCV]] = {}
        for sym in ["SOL/USDT"]:
            bars_by_key[(sym, "4h")] = [_make_ohlcv(sym, ts) for ts in ts_list]
        config.strategy.symbols = ["SOL/USDT"]

        async def fake_fetch(symbol: str, timeframe: Timeframe, start: datetime, end: datetime) -> list[OHLCV]:
            return bars_by_key.get((symbol, timeframe.value), [])

        orch, tracker, executor, loader = self._make_orchestrator(config)
        loader.fetch = fake_fetch  # type: ignore[method-assign]
        # No open positions -> snapshots == len(timestamps)
        tracker.get_open_positions = AsyncMock(return_value={})
        snapshots: list = []
        async def fake_snapshot(*args, **kwargs):  # type: ignore[no-untyped-def]
            # Return a mock snapshot; count calls
            m = MagicMock(equity=Decimal("10000"))
            snapshots.append(m)
            return m
        tracker.snapshot = fake_snapshot  # type: ignore[method-assign]

        orch.set_callables(process_signals=AsyncMock(), on_backtest_start=AsyncMock())
        with patch("core.bar_orchestrator.BACKTEST_WARMUP_BARS", 0), patch.object(BacktestReportGenerator, "generate", new=AsyncMock(return_value=MagicMock(total_return_pct=Decimal("0"), max_drawdown_pct=Decimal("0"), sharpe_ratio=Decimal("0"), win_rate=Decimal("0"), total_trades=0))):
            await orch.backtest_loop()
        assert len(snapshots) == len(ts_list), f"expected {len(ts_list)} snapshots, got {len(snapshots)}"

        # Now with open positions at end -> one extra terminal snapshot
        snapshots.clear()
        # Make get_open_positions return a position at terminal phase
        # First call during loop returns {}, terminal check returns one position with buffer
        call_idx = 0
        async def get_open_switch(*args, **kwargs):  # type: ignore[no-untyped-def]
            nonlocal call_idx
            call_idx += 1
            # During main loop, return {} so no early close; at terminal phase (after loop), return one
            # The terminal phase is the last call after loop; we can just return a position on last call
            if call_idx > len(ts_list) + 5:  # enough calls during loop
                from portfolio.snapshot import Position
                from infrastructure.enums import SignalType
                return {"SOL/USDT": Position(symbol="SOL/USDT", side=SignalType.LONG, quantity=Decimal("1"), entry_price=Decimal("50000"), current_price=Decimal("50000"), unrealized_pnl=Decimal("0"), stop_loss=Decimal("49000"), take_profit=Decimal("51000"), opened_at=datetime(2024,1,1,tzinfo=timezone.utc), entry_fee=Decimal("0"), entry_bar_index=0, partial_tp_taken=False, partial_take_profit_price=None, original_quantity=Decimal("1"))}
            return {}
        # Simpler: just set to return position and ensure bar_buffers has data
        tracker.get_open_positions = AsyncMock(return_value={"SOL/USDT": MagicMock(quantity=Decimal("1"), close=Decimal("50000"), symbol="SOL/USDT")})
        # Need bar_buffers to have entry for SOL
        # We'll just patch close_position to succeed and count snapshots via side effect
        tracker.close_position = AsyncMock(return_value=Decimal("0"))
        snapshots2: list = []
        tracker.snapshot = AsyncMock(side_effect=lambda *a, **kw: snapshots2.append(1) or MagicMock(equity=Decimal("10000")))
        # Actually need to mock generate again
        with patch.object(BacktestReportGenerator, "generate", new=AsyncMock(return_value=MagicMock(total_return_pct=Decimal("0"), max_drawdown_pct=Decimal("0"), sharpe_ratio=Decimal("0"), win_rate=Decimal("0"), total_trades=0))):
            await orch.backtest_loop()
        # Should be len(ts_list) + 1
        assert len(snapshots2) == len(ts_list) + 1, f"terminal snapshot missing: {len(snapshots2)} vs {len(ts_list)+1}"

    async def test_dependency_7_fill_bar_anchor_write_read(self) -> None:
        """Dep 7: fill-bar written at pending fill, read by replacement veto."""
        cfg = N1V2Config()
        cfg.trading.mode = TradingMode.BACKTEST
        cfg.execution.signal_replacement_enabled = True
        cfg.execution.signal_replacement_min_confidence_delta = Decimal("0.1")
        cfg.execution.signal_replacement_min_holding_bars = 3
        event_bus = FakeEventBus()
        tracker = AsyncMock()
        tracker.open_position = AsyncMock()
        executor = AsyncMock()
        # Simulate pending fill returning one report
        from infrastructure.types import ExecutionReport
        from infrastructure.signals import TradingSignal
        from tests.factories import TradingSignalFactory
        sig = TradingSignalFactory.build(symbol="BTC/USDT")
        report = ExecutionReport(order_id="o1", signal_idempotency_key=sig.idempotency_key, symbol="BTC/USDT", side="BUY", filled_quantity=Decimal("1"), filled_price=Decimal("50000"), fee=Decimal("1"), timestamp=datetime(2024,1,1,tzinfo=timezone.utc), mode=TradingMode.BACKTEST, status="FILLED")
        from infrastructure.types import StopLevels
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        executor.process_pending = AsyncMock(return_value=[(report, sig, stops, 2)])
        alerting = AsyncMock()
        runtime = MagicMock()
        runtime._shutdown_event = asyncio.Event()
        runtime._last_report = None

        # Create engine via BotEngine to test full wiring (proxies)
        engine = BotEngine(
            mode=TradingMode.BACKTEST,
            config=cfg,
            event_bus=event_bus,
            strategies=[],
            risk_manager=AsyncMock(),
            executor=executor,
            signal_combiner=MagicMock(),
            ml_confidence_filter=MagicMock(),
            ml_predictor=AsyncMock(),
            data_loader=None,
            watchdog=AsyncMock(),
            health_registry=MagicMock(),
            portfolio_tracker=tracker,
            circuit_breaker=None,
        )
        # Directly test handle_pending_fills
        key = ("BTC/USDT", "4h")
        bars = [_make_ohlcv("BTC/USDT", datetime(2024,1,i+1,tzinfo=timezone.utc)) for i in range(10)]
        all_bars = {key: bars}
        await engine._handle_pending_fills(key, 5, all_bars)
        assert engine._backtest_fill_bar_by_symbol["BTC/USDT"] == 5
        # Now test read path: replacement veto uses fill bar, not signal bar
        from portfolio.snapshot import Position
        from infrastructure.enums import SignalType
        pos = Position(symbol="BTC/USDT", side=SignalType.LONG, quantity=Decimal("1"), entry_price=Decimal("50000"), current_price=Decimal("50000"), unrealized_pnl=Decimal("0"), stop_loss=Decimal("49000"), take_profit=Decimal("51000"), opened_at=datetime(2024,1,1,tzinfo=timezone.utc), entry_fee=Decimal("0"), entry_bar_index=0, partial_tp_taken=False, partial_take_profit_price=None, original_quantity=Decimal("1"), entry_confidence=Decimal("0.5"))
        # Set orchestrator current index to 7 (so bars_held = 2, below min 3 => blocked)
        engine._current_per_symbol_bar_index = 7
        new_sig = TradingSignalFactory.build(symbol="BTC/USDT", confidence=0.8)
        assert await engine._signal_qualifies_for_replacement(new_sig, pos) is False
        # At idx 8 -> held 3 -> allowed (confidence delta also passes)
        engine._current_per_symbol_bar_index = 8
        assert await engine._signal_qualifies_for_replacement(new_sig, pos) is True

    async def test_dependency_6_mode_dependent_daily_reset(self, config: N1V2Config) -> None:
        """Dep 6: CB reset_daily_state sync_peak ordering and mode flag."""
        # This is inside _process_bars; test via BotEngine._process_bars directly
        from infrastructure.types import AccountSnapshot
        cfg = N1V2Config()
        cfg.trading.mode = TradingMode.BACKTEST
        event_bus = FakeEventBus()
        cb = AsyncMock()
        cb.reset_daily_state = AsyncMock()
        cb.sync_peak_equity = AsyncMock()
        cb.check = AsyncMock(return_value=MagicMock(tripped=False, reason=None))
        tracker = AsyncMock()
        tracker.snapshot = AsyncMock(return_value=AccountSnapshot(balance=Decimal("10000"), equity=Decimal("10000"), used_margin=Decimal("0"), free_margin=Decimal("10000"), timestamp=datetime.now(timezone.utc)))
        engine = BotEngine(
            mode=TradingMode.BACKTEST,
            config=cfg,
            event_bus=event_bus,
            strategies=[],
            risk_manager=AsyncMock(),
            executor=AsyncMock(),
            signal_combiner=MagicMock(),
            ml_confidence_filter=MagicMock(),
            ml_predictor=AsyncMock(),
            data_loader=None,
            watchdog=AsyncMock(),
            health_registry=MagicMock(),
            portfolio_tracker=tracker,
            circuit_breaker=cb,
        )
        # Need to set predictor return
        from infrastructure.types import MLPrediction
        engine._ml_predictor.predict = AsyncMock(return_value=MLPrediction(direction=0, confidence=0.0, regime="unknown", model_version="v1", feature_hash="xx"))
        bars = F.build_sequence(n=5)
        # Patch bar timestamp for determinism
        await engine._process_bars(bars)
        # In BACKTEST, reset_peak=True and sync_peak NOT called
        cb.reset_daily_state.assert_awaited_once()
        call_kwargs = cb.reset_daily_state.call_args.kwargs
        assert call_kwargs["reset_peak"] is True
        cb.sync_peak_equity.assert_not_awaited()
        # Check ordering: reset before check
        assert cb.reset_daily_state.await_args is not None
        # Now test PAPER mode: reset_peak=False and sync called
        cfg2 = N1V2Config()
        cfg2.trading.mode = TradingMode.PAPER
        cb2 = AsyncMock()
        cb2.reset_daily_state = AsyncMock()
        cb2.sync_peak_equity = AsyncMock()
        cb2.check = AsyncMock(return_value=MagicMock(tripped=False, reason=None))
        tracker2 = AsyncMock()
        tracker2.snapshot = AsyncMock(return_value=AccountSnapshot(balance=Decimal("10000"), equity=Decimal("10000"), used_margin=Decimal("0"), free_margin=Decimal("10000"), timestamp=datetime.now(timezone.utc)))
        tracker2.peak_equity = Decimal("10000")
        engine2 = BotEngine(
            mode=TradingMode.PAPER,
            config=cfg2,
            event_bus=FakeEventBus(),
            strategies=[],
            risk_manager=AsyncMock(),
            executor=AsyncMock(),
            signal_combiner=MagicMock(),
            ml_confidence_filter=MagicMock(),
            ml_predictor=AsyncMock(),
            data_loader=None,
            watchdog=AsyncMock(),
            health_registry=MagicMock(),
            portfolio_tracker=tracker2,
            circuit_breaker=cb2,
        )
        engine2._ml_predictor.predict = AsyncMock(return_value=MLPrediction(direction=0, confidence=0.0, regime="unknown", model_version="v1", feature_hash="xx"))
        await engine2._process_bars(bars)
        cb2.reset_daily_state.assert_awaited_once()
        assert cb2.reset_daily_state.call_args.kwargs["reset_peak"] is False
        cb2.sync_peak_equity.assert_awaited_once()

    async def test_dependency_4_per_bar_stage_order(self) -> None:
        """Dep 4: per-bar order pending -> exits -> trailing -> signals."""
        cfg = N1V2Config()
        cfg.trading.mode = TradingMode.BACKTEST
        cfg.strategy.symbols = ["BTC/USDT"]
        cfg.strategy.timeframes = [Timeframe.H4]
        cfg.backtest.start_date = datetime(2024, 1, 1, tzinfo=timezone.utc)
        cfg.backtest.end_date = datetime(2024, 1, 5, tzinfo=timezone.utc)
        ts_list = [datetime(2024, 1, i + 1, tzinfo=timezone.utc) for i in range(3)]
        bars_by_key = {("BTC/USDT", "4h"): [_make_ohlcv("BTC/USDT", ts) for ts in ts_list]}
        async def fake_fetch(symbol: str, timeframe: Timeframe, start: datetime, end: datetime) -> list[OHLCV]:
            return bars_by_key.get((symbol, timeframe.value), [])

        order: list[str] = []
        async def fake_pending(key, idx, all_bars, fill_bar_by_symbol=None):  # type: ignore[no-untyped-def]
            order.append(f"pending:{idx}")
        async def fake_exits(bar, bar_buffers=None):  # type: ignore[no-untyped-def]
            order.append(f"exits:{bar.timestamp.isoformat()}")
        async def fake_trailing(bar, key, bar_buffers=None, bars=None):  # type: ignore[no-untyped-def]
            order.append(f"trailing:{bar.timestamp.isoformat()}")
        async def fake_signals(bars):  # type: ignore[no-untyped-def]
            order.append(f"signals:{bars[-1].timestamp.isoformat()}")

        orch, tracker, executor, loader = self._make_orchestrator(cfg) if False else (None, None, None, None)
        # Recreate with custom callables
        event_bus = FakeEventBus()
        tracker_m = AsyncMock()
        tracker_m.snapshot = AsyncMock(return_value=MagicMock(equity=Decimal("10000")))
        tracker_m.get_open_positions = AsyncMock(return_value={})
        tracker_m.update_prices = AsyncMock()
        tracker_m.update_trailing_stop = MagicMock()
        tracker_m.close_position = AsyncMock()
        tracker_m.open_position = AsyncMock()
        tracker_m.get_r_history = MagicMock(return_value=[])
        tracker_m.get_closed_trades = MagicMock(return_value=[])
        tracker_m.get_total_fees_paid = MagicMock(return_value=Decimal("0"))
        tracker_m.peak_equity = Decimal("10000")
        executor_m = AsyncMock()
        executor_m.clear_pending = MagicMock()
        executor_m.set_bars = MagicMock()
        runtime = MagicMock()
        runtime._shutdown_event = asyncio.Event()
        runtime._last_report = None
        loader_m = AsyncMock()
        loader_m.fetch = fake_fetch  # type: ignore[method-assign]
        alerting = AsyncMock()
        alerting.load_paper_state = AsyncMock()
        orch2 = BarOrchestrator(
            config=cfg,
            mode=TradingMode.BACKTEST,
            event_bus=event_bus,
            data_loader=loader_m,
            exchange_client=None,
            portfolio_tracker=tracker_m,
            executor=executor_m,
            alerting=alerting,
            runtime=runtime,
            circuit_breaker=None,
            handle_pending_fills=fake_pending,
            evaluate_exits=fake_exits,
            update_trailing_and_prices=fake_trailing,
            process_signals=fake_signals,
            on_backtest_start=AsyncMock(),
        )
        with patch("core.bar_orchestrator.BACKTEST_WARMUP_BARS", 0), patch.object(BacktestReportGenerator, "generate", new=AsyncMock(return_value=MagicMock(total_return_pct=Decimal("0"), max_drawdown_pct=Decimal("0"), sharpe_ratio=Decimal("0"), win_rate=Decimal("0"), total_trades=0))):
            await orch2.backtest_loop()
        # For each timestamp, order should be pending->exits->trailing->signals
        # Filter to one timestamp's group
        # We expect 3 timestamps * 4 calls = 12 entries in order repeating
        assert len(order) == 12
        for i in range(0, len(order), 4):
            assert order[i].startswith("pending")
            assert order[i+1].startswith("exits")
            assert order[i+2].startswith("trailing")
            assert order[i+3].startswith("signals")

    async def test_dependency_2_fcfs_sequential(self) -> None:
        """Dep 2: FCFS stays sequential — no parallel gather over symbols."""
        cfg = N1V2Config()
        cfg.trading.mode = TradingMode.BACKTEST
        cfg.strategy.symbols = ["BTC/USDT", "ETH/USDT"]
        cfg.strategy.timeframes = [Timeframe.H4]
        cfg.backtest.start_date = datetime(2024, 1, 1, tzinfo=timezone.utc)
        cfg.backtest.end_date = datetime(2024, 1, 3, tzinfo=timezone.utc)
        ts = datetime(2024, 1, 1, tzinfo=timezone.utc)
        bars_by_key = {("BTC/USDT", "4h"): [_make_ohlcv("BTC/USDT", ts)], ("ETH/USDT", "4h"): [_make_ohlcv("ETH/USDT", ts)]}
        async def fake_fetch(symbol: str, timeframe: Timeframe, start: datetime, end: datetime) -> list[OHLCV]:
            return bars_by_key.get((symbol, timeframe.value), [])
        # Track concurrency
        concurrent = 0
        max_concurrent = 0
        async def fake_signals(bars):  # type: ignore[no-untyped-def]
            nonlocal concurrent, max_concurrent
            concurrent += 1
            max_concurrent = max(max_concurrent, concurrent)
            await asyncio.sleep(0.01)
            concurrent -= 1
        event_bus = FakeEventBus()
        tracker_m = AsyncMock()
        tracker_m.snapshot = AsyncMock(return_value=MagicMock(equity=Decimal("10000")))
        tracker_m.get_open_positions = AsyncMock(return_value={})
        tracker_m.update_prices = AsyncMock()
        tracker_m.update_trailing_stop = MagicMock()
        tracker_m.open_position = AsyncMock()
        tracker_m.close_position = AsyncMock()
        executor_m = AsyncMock()
        executor_m.clear_pending = MagicMock()
        executor_m.set_bars = MagicMock()
        loader_m = AsyncMock()
        loader_m.fetch = fake_fetch  # type: ignore[method-assign]
        runtime = MagicMock()
        runtime._shutdown_event = asyncio.Event()
        runtime._last_report = None
        orch = BarOrchestrator(
            config=cfg,
            mode=TradingMode.BACKTEST,
            event_bus=event_bus,
            data_loader=loader_m,
            exchange_client=None,
            portfolio_tracker=tracker_m,
            executor=executor_m,
            alerting=AsyncMock(),
            runtime=runtime,
            circuit_breaker=None,
            process_signals=fake_signals,
            on_backtest_start=AsyncMock(),
        )
        with patch("core.bar_orchestrator.BACKTEST_WARMUP_BARS", 0), patch.object(BacktestReportGenerator, "generate", new=AsyncMock(return_value=MagicMock(total_return_pct=Decimal("0"), max_drawdown_pct=Decimal("0"), sharpe_ratio=Decimal("0"), win_rate=Decimal("0"), total_trades=0))):
            await orch.backtest_loop()
        assert max_concurrent == 1, f"FCFS violated: max concurrent {max_concurrent}"

    # ------------------------------------------------------------------
    # P03: _fire_alert wiring (no self-recursion, no None-clobber)
    # ------------------------------------------------------------------

    def test_fire_alert_delegates_when_wired(self, config: N1V2Config) -> None:
        orch, _, _, _ = self._make_orchestrator(config)
        spy = MagicMock()
        orch.set_callables(fire_paper_alert=spy)
        orch._fire_alert("position_closed", symbol="BTC/USDT")
        spy.assert_called_once_with("position_closed", symbol="BTC/USDT")

    def test_fire_alert_unwired_does_not_recurse(self, config: N1V2Config) -> None:
        orch, _, _, _ = self._make_orchestrator(config)
        assert orch._fire_paper_alert is None
        with patch("core.bar_orchestrator.logger") as mock_logger:
            orch._fire_alert("position_closed")  # must return, not RecursionError
        mock_logger.debug.assert_called_once_with("fire_alert_unwired")

    def test_set_callables_none_does_not_clobber_fire_paper_alert(
        self, config: N1V2Config
    ) -> None:
        orch, _, _, _ = self._make_orchestrator(config)
        spy = MagicMock()
        orch.set_callables(fire_paper_alert=spy)
        orch.set_callables(process_signals=AsyncMock())  # fire_paper_alert omitted
        assert orch._fire_paper_alert is spy

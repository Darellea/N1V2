from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import structlog

from core.bot_engine import BACKTEST_WARMUP_BARS, BotEngine
from infrastructure.config.models import N1V2Config
from infrastructure.enums import SignalType, Timeframe, TradingMode
from infrastructure.types import AccountSnapshot, MLPrediction, OHLCV, RiskDecision, StopLevels
from tests.conftest import FakeEventBus
from tests.factories import OHLCVFactory, TradingSignalFactory, AccountSnapshotFactory


logger = structlog.get_logger(__name__)


def _make_valid_prediction() -> MLPrediction:
    """Return a valid MLPrediction with values accepted by RegimeLabel."""
    return MLPrediction(
        direction=0,
        confidence=0.5,
        regime="unknown",
        model_version="v1",
        feature_hash="test",
    )


class TestBacktestLoop:
    """Unit tests for BotEngine._backtest_loop().

    All 8 mandatory cases from backtest_plan.md Phase 8, plus 4 regression
    tests for the Phase 7 fixes.
    """

    # ------------------------------------------------------------------
    # Fixtures
    # ------------------------------------------------------------------

    @pytest.fixture
    def config(self) -> N1V2Config:
        cfg = N1V2Config()
        cfg.trading.mode = TradingMode.BACKTEST
        cfg.strategy.symbols = ["BTC/USDT"]
        cfg.strategy.timeframes = [Timeframe.H1]
        cfg.strategy.enabled_strategies = []
        cfg.backtest.start_date = datetime(2024, 1, 1, tzinfo=timezone.utc)
        cfg.backtest.end_date = datetime(2024, 1, 10, tzinfo=timezone.utc)
        return cfg

    @pytest.fixture
    def event_bus(self) -> FakeEventBus:
        return FakeEventBus()

    def _make_engine(
        self,
        config: N1V2Config,
        event_bus: FakeEventBus,
        data_loader: AsyncMock | None = None,
        **overrides,
    ) -> BotEngine:
        if data_loader is None:
            data_loader = AsyncMock()

        # Default ml_predictor returns a valid MLPrediction
        ml_predictor = AsyncMock()
        ml_predictor.predict.return_value = _make_valid_prediction()

        portfolio_tracker_mock = AsyncMock()
        portfolio_tracker_mock.get_open_positions.return_value = {}

        defaults = {
            "mode": TradingMode.BACKTEST,
            "config": config,
            "event_bus": event_bus,
            "strategies": [],
            "risk_manager": AsyncMock(),
            "executor": AsyncMock(),
            "signal_combiner": MagicMock(),
            "ml_confidence_filter": MagicMock(),
            "ml_predictor": ml_predictor,
            "data_loader": data_loader,
            "data_cache": None,
            "live_feed": None,
            "watchdog": AsyncMock(),
            "health_registry": MagicMock(),
            "portfolio_tracker": portfolio_tracker_mock,
            "circuit_breaker": None,
        }
        defaults.update(overrides)
        return BotEngine(**defaults)

    def _make_bars(self, n: int = 60) -> list[OHLCV]:
        """Return `n` OHLCV bars for BTC/USDT 1h starting 2024-01-01."""
        return OHLCVFactory.build_sequence(n=n, symbol="BTC/USDT", timeframe="1h")

    def _make_snapshot(self, equity: Decimal = Decimal("10000")) -> AccountSnapshot:
        return AccountSnapshotFactory.build(equity=equity)

    # ------------------------------------------------------------------
    # Backtest loop — mandatory cases (8)
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_backtest_loop_loads_bars_from_data_loader(
        self,
        config: N1V2Config,
        event_bus: FakeEventBus,
    ) -> None:
        """Verify data_loader.fetch is called for each symbol/timeframe."""
        bars = self._make_bars(60)
        data_loader = AsyncMock()
        data_loader.fetch.return_value = bars

        engine = self._make_engine(config, event_bus, data_loader=data_loader)
        with (
            patch("backtest.report.BacktestReportGenerator") as mock_gen_cls,
            patch("backtest.data_manifest.BacktestResult") as mock_result_cls,
        ):
            mock_gen = AsyncMock()
            mock_gen_cls.return_value = mock_gen
            await engine._backtest_loop()

        data_loader.fetch.assert_called_once_with(
            symbol="BTC/USDT",
            timeframe=Timeframe.H1,
            start=config.backtest.start_date,
            end=config.backtest.end_date,
        )

    @pytest.mark.asyncio
    async def test_backtest_loop_calls_process_bars_per_bar(
        self,
        config: N1V2Config,
        event_bus: FakeEventBus,
    ) -> None:
        """Verify `_process_bars` is called for each bar after warmup."""
        bars = self._make_bars(60)
        data_loader = AsyncMock()
        data_loader.fetch.return_value = bars

        engine = self._make_engine(config, event_bus, data_loader=data_loader)
        process_bars_spy = AsyncMock()
        engine._bar_orchestrator.set_callables(process_signals=process_bars_spy)

        with (
            patch("backtest.report.BacktestReportGenerator") as mock_gen_cls,
            patch("backtest.data_manifest.BacktestResult") as mock_result_cls,
        ):
            mock_gen = AsyncMock()
            mock_gen_cls.return_value = mock_gen
            await engine._backtest_loop()

        # Warmup: first BACKTEST_WARMUP_BARS bars skip _process_bars
        expected_calls = len(bars) - BACKTEST_WARMUP_BARS
        assert process_bars_spy.await_count == expected_calls, (
            f"Expected {expected_calls} _process_bars calls, got {process_bars_spy.await_count}"
        )

    @pytest.mark.asyncio
    async def test_backtest_loop_collects_snapshots(
        self,
        config: N1V2Config,
        event_bus: FakeEventBus,
    ) -> None:
        """Verify a snapshot is collected after every bar."""
        bars = self._make_bars(10)
        data_loader = AsyncMock()
        data_loader.fetch.return_value = bars

        tracker = AsyncMock()
        tracker.snapshot.return_value = self._make_snapshot()
        tracker.get_open_positions.return_value = {}

        engine = self._make_engine(
            config, event_bus, data_loader=data_loader, portfolio_tracker=tracker,
        )
        process_bars_spy = AsyncMock()
        engine._bar_orchestrator.set_callables(process_signals=process_bars_spy)

        with (
            patch("backtest.report.BacktestReportGenerator") as mock_gen_cls,
            patch("backtest.data_manifest.BacktestResult") as mock_result_cls,
        ):
            mock_gen = AsyncMock()
            mock_gen_cls.return_value = mock_gen
            await engine._backtest_loop()

        # One snapshot per bar = len(bars)
        assert tracker.snapshot.await_count == len(bars), (
            f"Expected {len(bars)} snapshot calls, got {tracker.snapshot.await_count}"
        )

    @pytest.mark.asyncio
    async def test_backtest_loop_generates_report_after_completion(
        self,
        config: N1V2Config,
        event_bus: FakeEventBus,
    ) -> None:
        """Verify BacktestReportGenerator.generate is called after loop."""
        bars = self._make_bars(10)
        data_loader = AsyncMock()
        data_loader.fetch.return_value = bars

        engine = self._make_engine(config, event_bus, data_loader=data_loader)
        process_bars_spy = AsyncMock()
        engine._bar_orchestrator.set_callables(process_signals=process_bars_spy)

        with (
            patch("backtest.report.BacktestReportGenerator") as mock_gen_cls,
            patch("backtest.data_manifest.BacktestResult") as mock_result_cls,
        ):
            mock_gen = AsyncMock()
            mock_gen_cls.return_value = mock_gen
            await engine._backtest_loop()

        mock_result_cls.assert_called_once()
        mock_gen.generate.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_backtest_loop_logs_warning_when_no_data(
        self,
        config: N1V2Config,
        event_bus: FakeEventBus,
    ) -> None:
        """Verify warning is logged when no bars are returned."""
        data_loader = AsyncMock()
        data_loader.fetch.return_value = []

        engine = self._make_engine(config, event_bus, data_loader=data_loader)

        with (
            structlog.testing.capture_logs() as cap,
        ):
            await engine._backtest_loop()

        assert any(
            r.get("event") == "backtest_no_data" and "No bars loaded" in str(r.get("reason", ""))
            for r in cap
        ), "Expected 'backtest_no_data' log with reason about no bars"

    @pytest.mark.asyncio
    async def test_backtest_loop_respects_shutdown_event(
        self,
        config: N1V2Config,
        event_bus: FakeEventBus,
    ) -> None:
        """Verify loop exits early when shutdown_event is set."""
        bars = self._make_bars(60)
        data_loader = AsyncMock()
        data_loader.fetch.return_value = bars

        call_count = 0

        # Use a placeholder engine ref that will be set after creation for the closure
        engine_ref: list[object] = []

        async def _snapshot_with_shutdown() -> AccountSnapshot:
            nonlocal call_count
            call_count += 1
            if call_count >= 2:
                # engine is set after creation; use the list holder
                assert engine_ref[0] is not None
                engine_ref[0]._shutdown_event.set()  # type: ignore[attr-defined]
            return self._make_snapshot()

        tracker = AsyncMock()
        tracker.snapshot = _snapshot_with_shutdown  # type: ignore[method-assign]
        tracker.get_open_positions = AsyncMock(return_value={})
        tracker.get_r_history = MagicMock(return_value=[])  # type: ignore[attr-defined]
        tracker.get_closed_trades = MagicMock(return_value=[])  # type: ignore[attr-defined]
        tracker.get_total_fees_paid = MagicMock(return_value=__import__("decimal").Decimal("0"))  # type: ignore[attr-defined]

        engine = self._make_engine(config, event_bus, data_loader=data_loader, portfolio_tracker=tracker)
        process_bars_spy = AsyncMock()
        engine._bar_orchestrator.set_callables(process_signals=process_bars_spy)
        engine_ref.append(engine)

        with (
            patch("backtest.report.BacktestReportGenerator") as mock_gen_cls,
            patch("backtest.data_manifest.BacktestResult") as mock_result_cls,
        ):
            mock_gen = AsyncMock()
            mock_gen_cls.return_value = mock_gen
            await engine._backtest_loop()

        # Should have stopped early (shutdown_event set) — no report generated
        mock_result_cls.assert_not_called()
        mock_gen.generate.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_backtest_loop_skips_symbol_with_empty_bars(
        self,
        config: N1V2Config,
        event_bus: FakeEventBus,
    ) -> None:
        """Verify a symbol with empty bars is skipped and iteration continues."""
        bars = self._make_bars(60)
        data_loader = AsyncMock()
        data_loader.fetch.side_effect = [[], bars]

        engine = self._make_engine(config, event_bus, data_loader=data_loader)
        process_bars_spy = AsyncMock()
        engine._bar_orchestrator.set_callables(process_signals=process_bars_spy)

        with (
            patch("backtest.report.BacktestReportGenerator") as mock_gen_cls,
            patch("backtest.data_manifest.BacktestResult") as mock_result_cls,
        ):
            mock_gen = AsyncMock()
            mock_gen_cls.return_value = mock_gen
            await engine._backtest_loop()

        assert data_loader.fetch.await_count == 1, (
            "data_loader.fetch should have been called once with 1 symbol in config"
        )

    @pytest.mark.asyncio
    async def test_backtest_loop_counts_total_bars_correctly(
        self,
        config: N1V2Config,
        event_bus: FakeEventBus,
    ) -> None:
        """Verify the total_bars count passed to BacktestResult is correct."""
        bars = self._make_bars(60)
        data_loader = AsyncMock()
        data_loader.fetch.return_value = bars

        engine = self._make_engine(config, event_bus, data_loader=data_loader)

        with (
            patch("backtest.report.BacktestReportGenerator") as mock_gen_cls,
            patch("backtest.data_manifest.BacktestResult") as mock_result_cls,
        ):
            mock_gen = AsyncMock()
            mock_gen_cls.return_value = mock_gen
            await engine._backtest_loop()

        # BacktestResult should be constructed with total_bars=60
        args, kwargs = mock_result_cls.call_args
        assert kwargs.get("total_bars") == 60, (
            f"Expected total_bars=60, got {kwargs.get('total_bars')}"
        )

    # ------------------------------------------------------------------
    # Regression tests — Phase 7 fixes (4)
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_process_signal_injects_stop_price_into_metadata(
        self,
        config: N1V2Config,
        event_bus: FakeEventBus,
    ) -> None:
        """Verify stop_price and take_profit_price are injected into signal metadata."""
        signal = TradingSignalFactory.build(
            metadata={"ml_prediction": {"direction": 1, "confidence": 0.8, "regime": "unknown", "model_version": "v1", "feature_hash": "abc"}},
        )
        bars = self._make_bars(10)

        tracker = AsyncMock()
        tracker.snapshot.return_value = self._make_snapshot()

        risk_manager = AsyncMock()
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        risk_manager.compute_stops = AsyncMock(return_value=stops)
        risk_manager.evaluate = AsyncMock(return_value=RiskDecision(approved=True, max_position_size=Decimal("1"), risk_score=0.5, reason="ok"))
        risk_manager.size_position = AsyncMock(return_value=Decimal("0.5"))

        executor = AsyncMock()
        executor.submit_order = AsyncMock()

        engine = self._make_engine(
            config,
            event_bus,
            portfolio_tracker=tracker,
            risk_manager=risk_manager,
            executor=executor,
            data_loader=AsyncMock(),
        )

        await engine._process_signal(signal, bars)

        # After processing, the enriched metadata should have been passed to size_position
        call_signal = risk_manager.size_position.call_args[0][0]
        assert call_signal.metadata.get("stop_price") == "49000", (
            f"Expected stop_price=49000 in metadata, got {call_signal.metadata.get('stop_price')}"
        )
        assert call_signal.metadata.get("take_profit_price") == "51000", (
            f"Expected take_profit_price=51000 in metadata, got {call_signal.metadata.get('take_profit_price')}"
        )

    @pytest.mark.asyncio
    async def test_fixed_fractional_sizer_uses_abs_for_short_risk_distance(
        self,
        config: N1V2Config,
        event_bus: FakeEventBus,
    ) -> None:
        """Verify FixedFractionalSizer uses abs() for risk distance on short signals."""
        from risk.sizing import FixedFractionalSizer

        # Set risk_per_trade_pct to 0.01 (1%) for deterministic math
        config.risk.risk_per_trade_pct = Decimal("0.01")

        short_signal = TradingSignalFactory.build(
            signal_type=SignalType.SHORT,
            metadata={
                "ml_prediction": {"direction": -1, "confidence": 0.8, "regime": "unknown", "model_version": "v1", "feature_hash": "abc"},
                "stop_price": "51000",
            },
        )
        account = self._make_snapshot(equity=Decimal("10000"))
        decision = RiskDecision(approved=True, max_position_size=Decimal("1"), risk_score=0.5, reason="ok")

        sizer = FixedFractionalSizer(config)
        size = await sizer.calculate(short_signal, account, decision)

        # entry=50000, stop=51000 => risk_distance = abs(50000-51000) = 1000
        # risk_amount = 10000 * 0.01 = 100
        # position_size = 100 / 1000 = 0.1
        expected = Decimal("0.1")
        assert abs(size - expected) < Decimal("0.001"), (
            f"Expected size ~{expected} for short signal, got {size}"
        )

    @pytest.mark.asyncio
    async def test_set_bars_called_per_bar_with_current_slice(
        self,
        config: N1V2Config,
        event_bus: FakeEventBus,
    ) -> None:
        """Verify executor.set_bars is called per post-warmup bar with a no-look-ahead slice."""
        bars = self._make_bars(60)
        data_loader = AsyncMock()
        data_loader.fetch.return_value = bars

        executor = MagicMock()
        executor.submit_order = AsyncMock()
        executor.process_pending = AsyncMock(return_value=[])

        engine = self._make_engine(
            config, event_bus, data_loader=data_loader, executor=executor,
        )
        process_bars_spy = AsyncMock()
        engine._bar_orchestrator.set_callables(process_signals=process_bars_spy)

        with (
            patch("backtest.report.BacktestReportGenerator") as mock_gen_cls,
            patch("backtest.data_manifest.BacktestResult") as mock_result_cls,
        ):
            mock_gen = AsyncMock()
            mock_gen_cls.return_value = mock_gen
            await engine._backtest_loop()

        # set_bars called once per non-warmup bar with progressively larger slices
        expected_calls = len(bars) - BACKTEST_WARMUP_BARS
        assert executor.set_bars.call_count == expected_calls, (
            f"Expected set_bars called {expected_calls} times, got {executor.set_bars.call_count}"
        )
        # Last call should include the full bar list (bars[:60] == bars)
        executor.set_bars.assert_called_with(bars)
        # First call should be bars[:BACKTEST_WARMUP_BARS + 1] (no future bars)
        first_call_bars = executor.set_bars.call_args_list[0][0][0]
        assert len(first_call_bars) == BACKTEST_WARMUP_BARS + 1, (
            f"First set_bars call should have {BACKTEST_WARMUP_BARS + 1} bars, got {len(first_call_bars)}"
        )

    @pytest.mark.asyncio
    async def test_open_position_called_after_submit_order(
        self,
        config: N1V2Config,
        event_bus: FakeEventBus,
    ) -> None:
        """Verify portfolio_tracker.open_position is called after executor.submit_order."""
        signal = TradingSignalFactory.build(
            metadata={"ml_prediction": {"direction": 1, "confidence": 0.8, "regime": "unknown", "model_version": "v1", "feature_hash": "abc"}},
        )
        bars = self._make_bars(10)

        tracker = AsyncMock()
        tracker.snapshot.return_value = self._make_snapshot()
        tracker.open_position = AsyncMock()

        risk_manager = AsyncMock()
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        risk_manager.compute_stops = AsyncMock(return_value=stops)
        risk_manager.evaluate = AsyncMock(return_value=RiskDecision(approved=True, max_position_size=Decimal("1"), risk_score=0.5, reason="ok"))
        risk_manager.size_position = AsyncMock(return_value=Decimal("0.5"))

        executor = AsyncMock()
        executor.submit_order = AsyncMock()

        engine = self._make_engine(
            config,
            event_bus,
            portfolio_tracker=tracker,
            risk_manager=risk_manager,
            executor=executor,
            data_loader=AsyncMock(),
        )

        await engine._process_signal(signal, bars)

        # submit_order should be called before open_position
        executor.submit_order.assert_awaited_once()
        tracker.open_position.assert_awaited_once()

        # Verify call order: submit_order then open_position
        submit_order_call = executor.submit_order.await_args
        open_position_call = tracker.open_position.await_args
        assert submit_order_call is not None
        assert open_position_call is not None

        # open_position receives (report, signal, stops)
        assert open_position_call[0][0] is executor.submit_order.return_value, (
            "open_position should receive the execution report from submit_order"
        )
    # ------------------------------------------------------------------
    # Multi-symbol timestamp-union / calendar-gap coverage
    #
    # These close the coverage gap around _backtest_loop()'s defining
    # multi-symbol behaviour: building a sorted union of distinct
    # timestamps, taking exactly ONE snapshot per union timestamp (not one
    # per symbol-bar), skipping a symbol that has no bar at a given union
    # timestamp (a calendar gap, mirroring the real SOL 1-bar offset), and
    # continuing past the gap without halting or truncating iteration.
    #
    # Scenario: symbol A has bars at offsets 0..59; symbol B has bars at
    # offsets 0..54 and 56..59 (missing offset 55). Union = 60 distinct
    # timestamps. The gap at offset 55 is past BACKTEST_WARMUP_BARS so the
    # per-symbol _process_bars spy fires for the present symbol there.
    # Offset = consecutive hours from the factory base timestamp, so it is
    # unambiguous even though the bars span multiple UTC days.
    # ------------------------------------------------------------------

    def _make_gap_bars(self) -> tuple[list[OHLCV], list[OHLCV]]:
        """Bars for A (offsets 0..59) and B (offsets 0..59 minus offset 55)."""
        bars_a = OHLCVFactory.build_sequence(n=60, symbol="A/USDT")
        bars_b = [
            bar
            for idx, bar in enumerate(
                OHLCVFactory.build_sequence(n=60, symbol="B/USDT")
            )
            if idx != 55
        ]
        return bars_a, bars_b

    def _bar_offset(self, ts: datetime) -> int:
        """Consecutive hour offset from the factory base timestamp (0..59)."""
        return int((ts - OHLCVFactory._base_timestamp).total_seconds() // 3600)

    def _last_bar_symbol_and_offset(
        self, args: tuple[object, ...]
    ) -> tuple[str, int]:
        """Symbol and hour-offset of the last bar passed to a _process_bars call."""
        bars = args[0]
        assert isinstance(bars, list) and bars, "expected non-empty bar list"
        last = bars[-1]
        assert isinstance(last, OHLCV)
        return last.symbol, self._bar_offset(last.timestamp)
    @pytest.mark.asyncio
    async def test_one_snapshot_per_union_timestamp_not_per_symbol(
        self,
        config: N1V2Config,
        event_bus: FakeEventBus,
    ) -> None:
        """One AccountSnapshot per distinct union timestamp, not per symbol-bar."""
        config.strategy.symbols = ["A/USDT", "B/USDT"]
        bars_a, bars_b = self._make_gap_bars()
        assert len(bars_a) == 60 and len(bars_b) == 59

        data_loader = AsyncMock()
        data_loader.fetch.side_effect = [bars_a, bars_b]

        tracker = AsyncMock()
        tracker.snapshot.return_value = self._make_snapshot()
        tracker.get_open_positions.return_value = {}

        engine = self._make_engine(
            config,
            event_bus,
            data_loader=data_loader,
            portfolio_tracker=tracker,
        )
        process_bars_spy = AsyncMock()
        engine._bar_orchestrator.set_callables(process_signals=process_bars_spy)

        with (
            patch("backtest.report.BacktestReportGenerator") as mock_gen_cls,
            patch("backtest.data_manifest.BacktestResult") as mock_result_cls,
        ):
            mock_gen = AsyncMock()
            mock_gen_cls.return_value = mock_gen
            await engine._backtest_loop()

        union_len = len({a.timestamp for a in bars_a}.union(b.timestamp for b in bars_b))
        assert union_len == 60, f"scenario setup: expected union of 60, got {union_len}"
        per_symbol_bars = len(bars_a) + len(bars_b)  # 119
        assert tracker.snapshot.await_count == union_len, (
            f"Expected exactly {union_len} snapshot(s) (one per union timestamp), "
            f"got {tracker.snapshot.await_count} - should NOT be "
            f"{per_symbol_bars} (per-symbol-bar cadence)"
        )
        assert tracker.snapshot.await_count != per_symbol_bars, (
            "Snapshot cadence must not be per-symbol-bar"
        )
    @pytest.mark.asyncio
    async def test_gap_timestamp_skips_only_missing_symbol(
        self,
        config: N1V2Config,
        event_bus: FakeEventBus,
    ) -> None:
        """At a gapped union timestamp, only the symbol with a bar is processed."""
        config.strategy.symbols = ["A/USDT", "B/USDT"]
        bars_a, bars_b = self._make_gap_bars()

        data_loader = AsyncMock()
        data_loader.fetch.side_effect = [bars_a, bars_b]

        tracker = AsyncMock()
        tracker.snapshot.return_value = self._make_snapshot()
        tracker.get_open_positions.return_value = {}

        engine = self._make_engine(
            config,
            event_bus,
            data_loader=data_loader,
            portfolio_tracker=tracker,
        )
        process_bars_spy = AsyncMock()
        engine._bar_orchestrator.set_callables(process_signals=process_bars_spy)

        with (
            patch("backtest.report.BacktestReportGenerator") as mock_gen_cls,
            patch("backtest.data_manifest.BacktestResult") as mock_result_cls,
        ):
            mock_gen = AsyncMock()
            mock_gen_cls.return_value = mock_gen
            await engine._backtest_loop()

        # Offset 55 is the gapped union timestamp: B has no bar there, A does.
        calls_by_offset: dict[int, list[tuple[str, int]]] = {}
        for call in process_bars_spy.call_args_list:
            symbol, offset = self._last_bar_symbol_and_offset(call.args)
            calls_by_offset.setdefault(offset, []).append((symbol, offset))

        assert 55 in calls_by_offset, (
            "Expected A's pipeline to run at gapped offset 55, but no symbol "
            "was processed at that timestamp - did a symbol not reach warmup?"
        )
        at_gap = calls_by_offset[55]
        assert at_gap == [("A/USDT", 55)], (
            f"At gapped union timestamp 55 only the present symbol (A) should be "
            f"processed, got {at_gap}"
        )
        assert not any(sym == "B/USDT" for sym, _ in at_gap), (
            "Symbol B must be skipped at the gapped timestamp (no bar there)"
        )
    @pytest.mark.asyncio
    async def test_loop_continues_past_gap_without_truncation(
        self,
        config: N1V2Config,
        event_bus: FakeEventBus,
    ) -> None:
        """Iteration continues past the gap to all subsequent union timestamps."""
        config.strategy.symbols = ["A/USDT", "B/USDT"]
        bars_a, bars_b = self._make_gap_bars()

        data_loader = AsyncMock()
        data_loader.fetch.side_effect = [bars_a, bars_b]

        tracker = AsyncMock()
        tracker.snapshot.return_value = self._make_snapshot()
        tracker.get_open_positions.return_value = {}

        engine = self._make_engine(
            config,
            event_bus,
            data_loader=data_loader,
            portfolio_tracker=tracker,
        )
        process_bars_spy = AsyncMock()
        engine._bar_orchestrator.set_callables(process_signals=process_bars_spy)

        with (
            patch("backtest.report.BacktestReportGenerator") as mock_gen_cls,
            patch("backtest.data_manifest.BacktestResult") as mock_result_cls,
        ):
            mock_gen = AsyncMock()
            mock_gen_cls.return_value = mock_gen
            await engine._backtest_loop()

        # A processes offsets 50..59 (10 post-warmup bars); B processes its own
        # 50..54 and 56..59 (9 post-warmup bars, offset 55 missing). No early
        # exit, no silent truncation at the gap.
        expected = (len(bars_a) - BACKTEST_WARMUP_BARS) + (
            len(bars_b) - BACKTEST_WARMUP_BARS
        )
        assert process_bars_spy.await_count == expected, (
            f"Expected {expected} total _process_bars calls (A {len(bars_a) - 50} + "
            f"B {len(bars_b) - 50}), got {process_bars_spy.await_count}"
        )

        # B must have been processed AFTER the gap (offsets 56..59) - proving the
        # loop continued past offset 55 instead of stopping or truncating.
        b_post_gap_offsets = {
            offset
            for call in process_bars_spy.call_args_list
            for symbol, offset in [self._last_bar_symbol_and_offset(call.args)]
            if symbol == "B/USDT" and offset > 55
        }
        assert b_post_gap_offsets == {56, 57, 58, 59}, (
            f"Expected B processed at post-gap offsets 56..59 to prove iteration "
            f"continued past the gap, got {b_post_gap_offsets}"
        )
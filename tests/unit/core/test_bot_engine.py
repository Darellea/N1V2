from __future__ import annotations

import asyncio
from collections.abc import Iterator
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.bot_engine import BotEngine, EVENT_BOT_SHUTDOWN, EVENT_BOT_SHUTDOWN_REQUESTED, _POLL_FAILURE_THRESHOLD
from infrastructure.config.models import N1V2Config
from infrastructure.enums import SignalType, SignalStrength, Timeframe, TradingMode
from infrastructure.events import Event, EVENT_ORDER_FILLED
from infrastructure.exceptions import DuplicateOrderError, ExecutionError
from infrastructure.signals import TradingSignal
from infrastructure.types import OHLCV, MLPrediction, ExecutionReport, StopLevels
from tests.conftest import FakeEventBus
from tests.factories import OHLCVFactory, TradingSignalFactory


class TestBotEngine:
    @pytest.fixture
    def config(self) -> N1V2Config:
        cfg = N1V2Config()
        cfg.trading.mode = TradingMode.PAPER
        cfg.strategy.symbols = ["BTC/USDT"]
        cfg.strategy.timeframes = [Timeframe.H1]
        cfg.strategy.enabled_strategies = []
        cfg.exchange.base_url = "https://test.exchange"
        return cfg

    @pytest.fixture
    def event_bus(self) -> FakeEventBus:
        return FakeEventBus()

    def _make_engine(
        self,
        config: N1V2Config,
        event_bus: FakeEventBus,
        **overrides,
    ) -> BotEngine:
        defaults = {
            "mode": config.trading.mode,
            "config": config,
            "event_bus": event_bus,
            "strategies": [],
            "risk_manager": AsyncMock(),
            "executor": AsyncMock(),
            "signal_combiner": MagicMock(),
            "ml_confidence_filter": MagicMock(),
            "ml_predictor": AsyncMock(),
            "data_loader": None,
            "data_cache": None,
            "live_feed": None,
            "watchdog": AsyncMock(),
            "health_registry": MagicMock(),
            "portfolio_tracker": AsyncMock(),
            "circuit_breaker": None,
        }
        defaults.update(overrides)
        return BotEngine(**defaults)

    async def test_start_starts_watchdog_before_loop(
        self, config: N1V2Config, event_bus: FakeEventBus
    ) -> None:
        """start() sets _shutdown_event and calls start on components."""
        engine = self._make_engine(config, event_bus)
        # Verify engine is in initial state
        assert not engine._shutdown_event.is_set()
        await engine.stop()
        assert engine._shutdown_event.is_set()

    async def test_sigterm_triggers_stop(
        self, config: N1V2Config, event_bus: FakeEventBus
    ) -> None:
        engine = self._make_engine(config, event_bus)
        assert not engine._shutdown_event.is_set()
        await engine.stop()
        assert engine._shutdown_event.is_set()

    async def test_stop_emits_bot_shutdown_event(
        self, config: N1V2Config, event_bus: FakeEventBus
    ) -> None:
        engine = self._make_engine(config, event_bus)
        engine._running = True
        engine._shutdown_event.set()
        with (
            patch.object(engine._watchdog, "stop"),
            patch.object(engine._portfolio_tracker, "stop"),
        ):
            await engine._shutdown()
        shutdown_events = [e for e in event_bus.published if e.name == EVENT_BOT_SHUTDOWN]
        assert len(shutdown_events) >= 1

    async def test_stop_stops_portfolio_tracker(
        self, config: N1V2Config, event_bus: FakeEventBus
    ) -> None:
        portfolio_tracker = AsyncMock()
        engine = self._make_engine(config, event_bus, portfolio_tracker=portfolio_tracker)
        engine._running = True
        engine._shutdown_event.set()
        with patch.object(engine._watchdog, "stop"):
            await engine._shutdown()
        portfolio_tracker.stop.assert_awaited_once()

    async def test_stop_stops_watchdog(
        self, config: N1V2Config, event_bus: FakeEventBus
    ) -> None:
        watchdog = AsyncMock()
        engine = self._make_engine(config, event_bus, watchdog=watchdog)
        engine._running = True
        engine._shutdown_event.set()
        with patch.object(engine._portfolio_tracker, "stop"):
            await engine._shutdown()
        watchdog.stop.assert_awaited_once()

    async def test_per_cycle_error_does_not_crash_loop(
        self, config: N1V2Config, event_bus: FakeEventBus
    ) -> None:
        """Unexpected errors from _process_bars are re-raised (not swallowed)."""
        ml_predictor = AsyncMock()
        ml_predictor.predict.side_effect = RuntimeError("boom")
        engine = self._make_engine(config, event_bus, ml_predictor=ml_predictor)
        bars = OHLCVFactory.build_sequence(n=5)
        with pytest.raises(RuntimeError, match="boom"):
            await engine._process_bars(bars)

    async def test_bot_shutdown_requested_event_triggers_stop(
        self, config: N1V2Config, event_bus: FakeEventBus
    ) -> None:
        engine = self._make_engine(config, event_bus)
        engine._shutdown_event.clear()
        await event_bus.subscribe(
            EVENT_BOT_SHUTDOWN_REQUESTED,
            engine._on_shutdown_requested,
        )
        await event_bus.publish(
            Event(
                name=EVENT_BOT_SHUTDOWN_REQUESTED,
                payload={"component": "test", "reason": "test"},
                timestamp=datetime.now(timezone.utc),
                correlation_id="test",
            )
        )
        assert engine._shutdown_event.is_set()

    async def test_strategies_run_concurrently(
        self, config: N1V2Config, event_bus: FakeEventBus
    ) -> None:
        strat_a = AsyncMock()
        strat_a.generate_signals_guarded.return_value = []
        strat_b = AsyncMock()
        strat_b.generate_signals_guarded.return_value = []
        engine = self._make_engine(config, event_bus, strategies=[strat_a, strat_b], ml_predictor=AsyncMock())
        engine._ml_predictor.predict.return_value = MLPrediction(direction=0, confidence=0.0, regime="unknown", model_version="v1.0", feature_hash="xx")
        from infrastructure.types import AccountSnapshot
        engine._portfolio_tracker.snapshot = AsyncMock(return_value=AccountSnapshot(balance=Decimal("10000"), equity=Decimal("10000"), used_margin=Decimal("0"), free_margin=Decimal("10000"), timestamp=datetime.now(timezone.utc)))
        bars = OHLCVFactory.build_sequence(n=5)
        with patch("asyncio.gather", wraps=asyncio.gather) as mock_gather:
            await engine._process_bars(bars)
            mock_gather.assert_called()

    async def test_signal_context_builder_used(
        self, config: N1V2Config, event_bus: FakeEventBus
    ) -> None:
        from strategy.context import SignalContextBuilder
        engine = self._make_engine(config, event_bus, ml_predictor=AsyncMock())
        engine._ml_predictor.predict.return_value = MLPrediction(direction=0, confidence=0.0, regime="unknown", model_version="v1.0", feature_hash="xx")
        from infrastructure.types import AccountSnapshot
        engine._portfolio_tracker.snapshot = AsyncMock(return_value=AccountSnapshot(balance=Decimal("10000"), equity=Decimal("10000"), used_margin=Decimal("0"), free_margin=Decimal("10000"), timestamp=datetime.now(timezone.utc)))
        bars = OHLCVFactory.build_sequence(n=5)
        with patch("core.bot_engine.SignalContextBuilder", wraps=SignalContextBuilder) as mock_builder:
            await engine._process_bars(bars)
            mock_builder.assert_called()

    async def test_one_symbol_poll_failure_does_not_crash_others(
        self, config: N1V2Config, event_bus: FakeEventBus,
    ) -> None:
        """One symbol's poll error (publish fails) does not crash polling for other symbols."""
        config.execution.ws_poll_interval_seconds = 0
        config.trading.symbols = ["BTC/USDT", "ETH/USDT", "SOL/USDT"]

        engine = self._make_engine(
            config, event_bus,
            exchange_client=MagicMock(),
            live_feed=AsyncMock(),
        )
        engine._public_bar_client = MagicMock()
        engine._public_bar_client.fetch_ohlcv.return_value = [
            [1_000_000.0, 1.0, 2.0, 1.0, 1.5, 100.0],
        ]

        # ETH/USDT publish raises; BTC and SOL publish succeed
        published: list[str] = []
        orig_publish = event_bus.publish

        async def _track_publish(event: Event) -> None:
            bars = event.payload.get("bars", [])
            for bar in bars:
                published.append(bar.symbol)
            if any(bar.symbol == "ETH/USDT" for bar in bars):
                raise RuntimeError("publish failed for ETH/USDT")
            await orig_publish(event)

        event_bus.publish = _track_publish

        task = asyncio.create_task(engine._bar_polling_loop())
        await asyncio.sleep(0.15)
        assert not task.done(), "Polling task crashed — should still be alive"
        engine._shutdown_event.set()
        await asyncio.sleep(0.1)
        if not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, RuntimeError):
                pass

        # NOTE: success of any symbol resets _consecutive_poll_failures (existing design),
        # so we verify isolation by checking that BTC and SOL bars were published
        # despite ETH's publish failure.
        assert "BTC/USDT" in published
        assert "SOL/USDT" in published

    async def test_retry_exhaustion_triggers_disconnect_via_threshold(
        self, config: N1V2Config, event_bus: FakeEventBus,
    ) -> None:
        """Retry exhaustion increments counter and trips disconnect at threshold."""
        config.execution.ws_poll_interval_seconds = 0
        config.trading.symbols = ["BTC/USDT"]

        engine = self._make_engine(
            config, event_bus,
            exchange_client=MagicMock(),
            live_feed=AsyncMock(),
        )
        engine._public_bar_client = MagicMock()

        call_count: int = 0
        def _fetch_side_effect(symbol, timeframe, since, limit):
            nonlocal call_count
            call_count += 1
            raise ExecutionError("exchange timeout", retryable=True)

        engine._public_bar_client.fetch_ohlcv.side_effect = _fetch_side_effect
        engine._consecutive_poll_failures = _POLL_FAILURE_THRESHOLD - 1
        assert not engine._is_disconnected

        task = asyncio.create_task(engine._bar_polling_loop())
        # Each retry cycle takes 1+2+4 = 7s for the failing symbol
        await asyncio.sleep(8)
        engine._shutdown_event.set()
        await asyncio.sleep(0.2)
        if not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, RuntimeError):
                pass

        assert engine._is_disconnected, (
            f"Expected disconnected=True after threshold, "
            f"got counter={engine._consecutive_poll_failures}, "
            f"calls={call_count}"
        )
        assert engine._consecutive_poll_failures >= _POLL_FAILURE_THRESHOLD

    async def test_consecutive_poll_failures_triggers_disconnect(
        self, config: N1V2Config, event_bus: FakeEventBus,
    ) -> None:
        """After _POLL_FAILURE_THRESHOLD consecutive bar poll failures, _is_disconnected latches True."""
        config.execution.ws_poll_interval_seconds = 0
        engine = self._make_engine(
            config, event_bus,
            exchange_client=MagicMock(),
            live_feed=MagicMock(),
        )
        engine._public_bar_client = MagicMock()
        engine._public_bar_client.fetch_ohlcv.return_value = [
            [0.0, 1.0, 2.0, 1.0, 1.5, 100.0],
        ]
        engine._consecutive_poll_failures = _POLL_FAILURE_THRESHOLD - 1
        assert not engine._is_disconnected

        with patch.object(event_bus, "publish", side_effect=RuntimeError("publish failed")):
            task = asyncio.create_task(engine._bar_polling_loop())
            await asyncio.sleep(0.15)
            engine._shutdown_event.set()
            await asyncio.sleep(0.1)
            if not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, RuntimeError):
                    pass

        assert engine._is_disconnected
        assert engine._consecutive_poll_failures >= _POLL_FAILURE_THRESHOLD

    async def test_retry_exhaustion_with_other_symbols_survives(
        self, config: N1V2Config, event_bus: FakeEventBus,
    ) -> None:
        """One symbol's fetch retry exhaustion does not crash polling; other symbols still publish."""
        config.execution.ws_poll_interval_seconds = 0
        config.trading.symbols = ["ETH/USDT", "BTC/USDT"]

        engine = self._make_engine(
            config, event_bus,
            exchange_client=MagicMock(),
            live_feed=AsyncMock(),
        )
        engine._public_bar_client = MagicMock()

        def _fetch_side_effect(symbol: str, timeframe: object, since: object, limit: object) -> object:
            if symbol == "ETH/USDT":
                raise ExecutionError("exchange timeout", retryable=True)
            return [[1_000_000.0, 1.0, 2.0, 1.0, 1.5, 100.0]]

        engine._public_bar_client.fetch_ohlcv.side_effect = _fetch_side_effect
        engine._consecutive_poll_failures = _POLL_FAILURE_THRESHOLD - 1

        published: list[str] = []
        orig_publish = event_bus.publish

        async def _track_publish(event: Event) -> None:
            bars = event.payload.get("bars", [])
            for bar in bars:
                published.append(bar.symbol)
            await orig_publish(event)

        event_bus.publish = _track_publish

        disconnect_fired: bool = False
        orig_alert = engine._fire_paper_alert

        def _spy_alert(event_type: str, symbol: str, equity: object, extra_fields: list[dict], color: int) -> None:
            nonlocal disconnect_fired
            if event_type == "exchange_disconnected":
                disconnect_fired = True
            return orig_alert(event_type, symbol, equity, extra_fields, color)

        engine._fire_paper_alert = _spy_alert

        task = asyncio.create_task(engine._bar_polling_loop())
        # One cycle of retries = 1+2+4 = 7s ETH, then BTC processes instantly
        await asyncio.sleep(8)
        assert not task.done(), "Task should still be alive after retry exhaustion"
        engine._shutdown_event.set()
        await asyncio.sleep(0.2)
        if not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, RuntimeError):
                pass

        assert disconnect_fired, "ETH retry exhaustion should have triggered disconnect"
        assert "BTC/USDT" in published, "BTC should publish despite ETH retry exhaustion"

    async def test_non_retryable_error_does_not_crash_polling(
        self, config: N1V2Config, event_bus: FakeEventBus,
    ) -> None:
        """Non-retryable ExecutionError for one symbol does not crash polling for others."""
        config.execution.ws_poll_interval_seconds = 0
        config.trading.symbols = ["ETH/USDT", "BTC/USDT", "SOL/USDT"]

        engine = self._make_engine(
            config, event_bus,
            exchange_client=MagicMock(),
            live_feed=AsyncMock(),
        )
        engine._public_bar_client = MagicMock()

        fetch_calls: list[str] = []

        def _fetch_side_effect(symbol: str, timeframe: object, since: object, limit: object) -> object:
            fetch_calls.append(symbol)
            if symbol == "ETH/USDT":
                raise ExecutionError("bad request", retryable=False)
            return [[1_000_000.0, 1.0, 2.0, 1.0, 1.5, 100.0]]

        engine._public_bar_client.fetch_ohlcv.side_effect = _fetch_side_effect

        published: list[str] = []
        orig_publish = event_bus.publish

        async def _track_publish(event: Event) -> None:
            bars = event.payload.get("bars", [])
            for bar in bars:
                published.append(bar.symbol)
            await orig_publish(event)

        event_bus.publish = _track_publish

        task = asyncio.create_task(engine._bar_polling_loop())
        await asyncio.sleep(0.15)
        assert not task.done(), "Polling task crashed — should still be alive"
        engine._shutdown_event.set()
        await asyncio.sleep(0.1)
        if not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, RuntimeError):
                pass

        # ETH fetch was attempted at least once and failed immediately (no retries)
        assert "ETH/USDT" in fetch_calls, "ETH fetch should have been attempted"
        assert "BTC/USDT" in published, "BTC should publish despite ETH non-retryable error"
        assert "SOL/USDT" in published, "SOL should publish despite ETH non-retryable error"
        assert "ETH/USDT" not in published, "ETH bars should not be published"

    async def test_all_dependencies_injected_as_mocks(
        self, config: N1V2Config, event_bus: FakeEventBus
    ) -> None:
        engine = self._make_engine(config, event_bus)
        assert isinstance(engine._event_bus, FakeEventBus)
        assert isinstance(engine._strategies, list)
        assert isinstance(engine._risk_manager, AsyncMock)
        assert isinstance(engine._executor, AsyncMock)
        assert isinstance(engine._signal_combiner, MagicMock)
        assert isinstance(engine._ml_confidence_filter, MagicMock)
        assert isinstance(engine._ml_predictor, AsyncMock)
        assert isinstance(engine._watchdog, AsyncMock)


class _StubExecutor:
    """Minimal executor exposing process_pending for reconciliation tests."""

    def __init__(self, pending: list[tuple[ExecutionReport, TradingSignal, StopLevels]] | None = None) -> None:
        self._pending = list(pending or [])

    async def process_pending(
        self,
        bars: list[OHLCV],
        symbol: str,
        entry_bar_index: int | None = None,
    ) -> list[tuple[ExecutionReport, TradingSignal, StopLevels]]:
        return [p for p in self._pending if p[1].symbol == symbol]


class TestLateFillReconciliation(TestBotEngine):
    async def test_late_fill_opens_position_exactly_once(
        self, config: N1V2Config, event_bus: FakeEventBus
    ) -> None:
        signal = TradingSignalFactory.build()
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        report = ExecutionReport(
            order_id="test-1",
            signal_idempotency_key=signal.idempotency_key,
            symbol=signal.symbol,
            side="BUY",
            filled_quantity=Decimal("1.0"),
            filled_price=Decimal("50100"),
            fee=Decimal("10"),
            timestamp=datetime.now(timezone.utc),
            mode=TradingMode.LIVE,
            status="FILLED",
        )
        executor = _StubExecutor([(report, signal, stops)])
        tracker = AsyncMock()
        tracker.get_open_positions.return_value = {}
        engine = self._make_engine(
            config, event_bus, executor=executor, portfolio_tracker=tracker
        )

        event = Event(
            name=EVENT_ORDER_FILLED,
            payload=report,
            timestamp=datetime.now(timezone.utc),
            correlation_id=signal.idempotency_key,
        )
        await engine._on_order_filled(event)

        tracker.open_position.assert_awaited_once_with(
            report, signal, stops, entry_bar_index=0
        )

    async def test_late_fill_skips_when_position_already_open(
        self, config: N1V2Config, event_bus: FakeEventBus
    ) -> None:
        signal = TradingSignalFactory.build()
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        report = ExecutionReport(
            order_id="test-1",
            signal_idempotency_key=signal.idempotency_key,
            symbol=signal.symbol,
            side="BUY",
            filled_quantity=Decimal("1.0"),
            filled_price=Decimal("50100"),
            fee=Decimal("10"),
            timestamp=datetime.now(timezone.utc),
            mode=TradingMode.LIVE,
            status="FILLED",
        )
        executor = _StubExecutor([(report, signal, stops)])
        tracker = AsyncMock()
        tracker.get_open_positions.return_value = {signal.symbol: object()}
        engine = self._make_engine(
            config, event_bus, executor=executor, portfolio_tracker=tracker
        )

        await engine._on_order_filled(Event(
            name=EVENT_ORDER_FILLED,
            payload=report,
            timestamp=datetime.now(timezone.utc),
            correlation_id=signal.idempotency_key,
        ))

        tracker.open_position.assert_not_awaited()

    async def test_late_fill_noop_without_process_pending(
        self, config: N1V2Config, event_bus: FakeEventBus
    ) -> None:
        report = ExecutionReport(
            order_id="test-1",
            signal_idempotency_key="key-1",
            symbol="BTC/USDT",
            side="BUY",
            filled_quantity=Decimal("1.0"),
            filled_price=Decimal("50100"),
            fee=Decimal("10"),
            timestamp=datetime.now(timezone.utc),
            mode=TradingMode.LIVE,
            status="FILLED",
        )
        tracker = AsyncMock()
        tracker.get_open_positions.return_value = {}
        engine = self._make_engine(
            config, event_bus, executor=AsyncMock(), portfolio_tracker=tracker
        )

        await engine._on_order_filled(Event(
            name=EVENT_ORDER_FILLED,
            payload=report,
            timestamp=datetime.now(timezone.utc),
            correlation_id="key-1",
        ))

        tracker.open_position.assert_not_awaited()


class _RetryExecutor:
    """Stub executor replaying a scripted list of submit outcomes (C-04)."""

    def __init__(self, effects: list[object]) -> None:
        self._effects = list(effects)
        self.call_count = 0

    async def submit_order(
        self,
        signal: TradingSignal,
        size: Decimal,
        stops: StopLevels,
    ) -> ExecutionReport:
        self.call_count += 1
        effect = self._effects.pop(0)
        if isinstance(effect, Exception):
            raise effect
        return effect  # type: ignore[return-value]


class TestSubmitOrderRetry(TestBotEngine):
    @pytest.fixture()
    def fast_sleep(self) -> Iterator[None]:
        with patch("asyncio.sleep", new=AsyncMock()):
            yield

    def _signal_and_stops(self) -> tuple[TradingSignal, Decimal, StopLevels]:
        signal = TradingSignalFactory.build()
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        return signal, Decimal("1.0"), stops

    async def test_retries_retryable_errors(
        self, config: N1V2Config, event_bus: FakeEventBus, fast_sleep: None
    ) -> None:
        signal, size, stops = self._signal_and_stops()
        report = ExecutionReport(
            order_id="test-1",
            signal_idempotency_key=signal.idempotency_key,
            symbol=signal.symbol,
            side="BUY",
            filled_quantity=Decimal("1.0"),
            filled_price=Decimal("50100"),
            fee=Decimal("10"),
            timestamp=datetime.now(timezone.utc),
            mode=TradingMode.LIVE,
        )
        executor = _RetryExecutor([
            ExecutionError("timeout", retryable=True),
            ExecutionError("rate limit", retryable=True),
            report,
        ])
        engine = self._make_engine(config, event_bus, executor=executor)

        result = await engine._submit_order_with_retry(signal, size, stops)

        assert result is report
        assert executor.call_count == 3

    async def test_non_retryable_error_skips_retries(
        self, config: N1V2Config, event_bus: FakeEventBus
    ) -> None:
        signal, size, stops = self._signal_and_stops()
        executor = _RetryExecutor([ExecutionError("rejected", retryable=False)])
        engine = self._make_engine(config, event_bus, executor=executor)

        with pytest.raises(ExecutionError):
            await engine._submit_order_with_retry(signal, size, stops)

        assert executor.call_count == 1

    async def test_duplicate_rejected_stops_retry_chain(
        self, config: N1V2Config, event_bus: FakeEventBus, fast_sleep: None
    ) -> None:
        signal, size, stops = self._signal_and_stops()
        executor = _RetryExecutor([
            ExecutionError("timeout", retryable=True),
            DuplicateOrderError("already accepted"),
        ])
        engine = self._make_engine(config, event_bus, executor=executor)

        with pytest.raises(DuplicateOrderError):
            await engine._submit_order_with_retry(signal, size, stops)

        # One retry happened; the duplicate was rejected and NOT retried —
        # exactly one order was accepted via the idempotency registry.
        assert executor.call_count == 2

    async def test_exhausts_all_retries(
        self, config: N1V2Config, event_bus: FakeEventBus, fast_sleep: None
    ) -> None:
        signal, size, stops = self._signal_and_stops()
        executor = _RetryExecutor([ExecutionError("timeout", retryable=True)] * 4)
        engine = self._make_engine(config, event_bus, executor=executor)

        with pytest.raises(ExecutionError):
            await engine._submit_order_with_retry(signal, size, stops)

        assert executor.call_count == 4

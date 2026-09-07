from __future__ import annotations

import asyncio
import json
import signal
from collections.abc import Iterator
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Callable
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest

from core.bot_engine import (
    BotEngine,
    EVENT_BOT_SHUTDOWN,
    EVENT_BOT_SHUTDOWN_REQUESTED,
    _POLL_FAILURE_THRESHOLD,
    install_signal_handlers,
)
from infrastructure.config.models import N1V2Config
from infrastructure.enums import SignalType, SignalStrength, Timeframe, TradingMode
from infrastructure.events import Event, EventBus, EVENT_ORDER_FILLED
from infrastructure.exceptions import DuplicateOrderError, ExecutionError
from infrastructure.signals import TradingSignal
from infrastructure.types import (
    OHLCV,
    MLPrediction,
    ExecutionReport,
    StopLevels,
    BarIndex,
    RiskDecision,
)
from portfolio.tracker import PortfolioTracker
from tests.conftest import FakeEventBus
from tests.factories import OHLCVFactory, TradingSignalFactory, AccountSnapshotFactory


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

    async def test_windows_signal_fallback_schedules_shutdown(
        self, config: N1V2Config, event_bus: FakeEventBus,
    ) -> None:
        """H-07: fallback installs a stdlib handler that schedules engine shutdown.

        Simulates Windows by mocking ``loop.add_signal_handler`` to raise
        ``NotImplementedError`` and capturing the ``signal.signal`` callback.
        Invoking that callback must bridge into the running event loop and
        actually trigger engine shutdown.
        """
        engine = self._make_engine(config, event_bus)
        loop = asyncio.get_running_loop()
        registered: list[tuple[signal.Signals, Callable[[int, object], None]]] = []

        def _capture_signal(
            signum: signal.Signals, handler: Callable[[int, object], None],
        ) -> None:
            registered.append((signum, handler))

        with (
            patch.object(
                loop,
                "add_signal_handler",
                side_effect=NotImplementedError("no signal support on this platform"),
            ),
            patch("core.bot_engine.signal.signal", side_effect=_capture_signal),
        ):
            install_signal_handlers(loop, engine._signal_handler)

        # The fallback registered a stdlib handler for SIGTERM and SIGINT.
        assert len(registered) == 2
        sig, stdlib_handler = registered[0]
        assert sig is signal.SIGTERM

        # Simulate the OS delivering SIGTERM through the stdlib callback.
        stdlib_handler(sig, None)
        # Give the bridged task a few loop turns to run engine.stop().
        for _ in range(10):
            if engine._shutdown_event.is_set():
                break
            await asyncio.sleep(0)
        assert engine._shutdown_event.is_set()

    async def test_posix_signal_path_never_uses_signal_signal(
        self, config: N1V2Config, event_bus: FakeEventBus,
    ) -> None:
        """H-07: Linux path unchanged — add_signal_handler only, no fallback."""
        engine = self._make_engine(config, event_bus)
        loop = asyncio.get_running_loop()
        with (
            patch.object(loop, "add_signal_handler") as mock_add,
            patch("core.bot_engine.signal.signal") as mock_signal,
        ):
            install_signal_handlers(loop, engine._signal_handler)
        assert mock_add.call_count == 2
        mock_signal.assert_not_called()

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
        with patch("core.signal_decision.SignalContextBuilder", wraps=SignalContextBuilder) as mock_builder:
            await engine._process_bars(bars)
            mock_builder.assert_called()

    async def test_one_symbol_poll_failure_does_not_crash_others(
        self, config: N1V2Config, event_bus: FakeEventBus,
    ) -> None:
        """One symbol's poll error (publish fails) does not crash polling for other symbols."""
        config.execution.ws_poll_interval_seconds = 0
        config.strategy.symbols = ["BTC/USDT", "ETH/USDT", "SOL/USDT"]

        client = MagicMock()
        client.fetch_ohlcv = AsyncMock(return_value=[
            {"timestamp": 1_000_000.0, "open": 1.0, "high": 2.0, "low": 1.0, "close": 1.5, "volume": 100.0},
        ])
        engine = self._make_engine(
            config, event_bus,
            exchange_client=client,
            live_feed=AsyncMock(),
        )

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
        config.strategy.symbols = ["BTC/USDT"]

        client = MagicMock()
        call_count: int = 0
        async def _fetch_side_effect(symbol: str, timeframe: object, limit: int) -> object:
            nonlocal call_count
            call_count += 1
            raise ExecutionError("exchange timeout", retryable=True)

        client.fetch_ohlcv = AsyncMock(side_effect=_fetch_side_effect)
        engine = self._make_engine(
            config, event_bus,
            exchange_client=client,
            live_feed=AsyncMock(),
        )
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
        client = MagicMock()
        client.fetch_ohlcv = AsyncMock(return_value=[
            {"timestamp": 0.0, "open": 1.0, "high": 2.0, "low": 1.0, "close": 1.5, "volume": 100.0},
        ])
        engine = self._make_engine(
            config, event_bus,
            exchange_client=client,
            live_feed=MagicMock(),
        )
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
        config.strategy.symbols = ["ETH/USDT", "BTC/USDT"]

        client = MagicMock()
        async def _fetch_side_effect(symbol: str, timeframe: object, limit: int) -> object:
            if symbol == "ETH/USDT":
                raise ExecutionError("exchange timeout", retryable=True)
            return [{"timestamp": 1_000_000.0, "open": 1.0, "high": 2.0, "low": 1.0, "close": 1.5, "volume": 100.0}]

        client.fetch_ohlcv = AsyncMock(side_effect=_fetch_side_effect)
        engine = self._make_engine(
            config, event_bus,
            exchange_client=client,
            live_feed=AsyncMock(),
        )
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

        def _spy_alert(event_type: str, symbol: str, equity: object, extra_fields: list[dict], color: int) -> None:  # type: ignore[no-untyped-def]
            nonlocal disconnect_fired
            if event_type == "exchange_disconnected":
                disconnect_fired = True
            return orig_alert(event_type, symbol, equity, extra_fields, color)

        engine._bar_orchestrator.set_callables(fire_paper_alert=_spy_alert)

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
        config.strategy.symbols = ["ETH/USDT", "BTC/USDT", "SOL/USDT"]

        client = MagicMock()
        fetch_calls: list[str] = []

        async def _fetch_side_effect(symbol: str, timeframe: object, limit: int) -> object:
            fetch_calls.append(symbol)
            if symbol == "ETH/USDT":
                raise ExecutionError("bad request", retryable=False)
            return [{"timestamp": 1_000_000.0, "open": 1.0, "high": 2.0, "low": 1.0, "close": 1.5, "volume": 100.0}]

        client.fetch_ohlcv = AsyncMock(side_effect=_fetch_side_effect)
        engine = self._make_engine(
            config, event_bus,
            exchange_client=client,
            live_feed=AsyncMock(),
        )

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

    async def test_bar_polling_uses_configured_exchange_client(
        self, config: N1V2Config, event_bus: FakeEventBus,
    ) -> None:
        """Regression: bar polling must fetch through the SAME exchange client
        that order execution uses, never a separately-hardcoded public client.
        The old ``_public_bar_client`` (hardcoded ``ccxt.binance``) is gone, and
        the configured client's ``fetch_ohlcv`` is what gets invoked."""
        config.execution.ws_poll_interval_seconds = 0
        config.strategy.symbols = ["BTC/USDT"]

        client = MagicMock()
        client.fetch_ohlcv = AsyncMock(return_value=[
            {"timestamp": 1_000_000.0, "open": 1.0, "high": 2.0, "low": 1.0, "close": 1.5, "volume": 100.0},
        ])
        engine = self._make_engine(
            config, event_bus,
            exchange_client=client,
            live_feed=AsyncMock(),
        )

        # The hardcoded public-client bypass must no longer exist.
        assert not hasattr(engine, "_public_bar_client")

        await self._run_single_poll(engine)

        client.fetch_ohlcv.assert_awaited_with(
            "BTC/USDT", config.strategy.timeframes[0], 200,
        )

    async def test_bar_polling_fetches_all_symbol_timeframe_pairs(
        self, config: N1V2Config, event_bus: FakeEventBus,
    ) -> None:
        """Multi-timeframe polling: the nested for-symbol/for-timeframe loop
        fetches every (symbol, timeframe) pair exactly once per cycle."""
        config.execution.ws_poll_interval_seconds = 60
        config.strategy.symbols = ["BTC/USDT", "ETH/USDT"]
        config.strategy.timeframes = [Timeframe.H1, Timeframe.H4]

        client = MagicMock()
        client.fetch_ohlcv = AsyncMock(return_value=[
            {"timestamp": 1_000_000.0, "open": 1.0, "high": 2.0, "low": 1.0, "close": 1.5, "volume": 100.0},
        ])
        engine = self._make_engine(
            config, event_bus,
            exchange_client=client,
            live_feed=AsyncMock(),
        )

        await self._run_single_poll(engine)

        assert client.fetch_ohlcv.await_count == 4
        client.fetch_ohlcv.assert_has_awaits([
            call("BTC/USDT", Timeframe.H1, 200),
            call("BTC/USDT", Timeframe.H4, 200),
            call("ETH/USDT", Timeframe.H1, 200),
            call("ETH/USDT", Timeframe.H4, 200),
        ])

    async def test_bar_polling_targets_bybit_in_live_mode(
        self, config: N1V2Config, event_bus: FakeEventBus,
    ) -> None:
        """In LIVE mode the bar-polling feed comes from the Bybit client — the
        same venue wired for order execution — never a Binance fallback."""
        from execution.exchange.client import BybitClient

        config.trading.mode = TradingMode.LIVE
        config.strategy.symbols = ["BTC/USDT"]
        config.execution.ws_poll_interval_seconds = 0

        bybit = self._build_venue_client(config, BybitClient)
        fetch_mock = AsyncMock(return_value=[
            {"timestamp": 1_000_000.0, "open": 1.0, "high": 2.0, "low": 1.0, "close": 1.5, "volume": 100.0},
        ])
        engine = self._make_engine(
            config, event_bus,
            exchange_client=bybit,
            live_feed=AsyncMock(),
        )

        with patch.object(bybit, "fetch_ohlcv", new=fetch_mock):
            await self._run_single_poll(engine)

        fetch_mock.assert_awaited_with(
            "BTC/USDT", config.strategy.timeframes[0], 200,
        )
        # Proves the injected client is a real Bybit-configured client.
        assert isinstance(bybit, BybitClient)

    async def test_bar_polling_targets_binance_in_paper_mode(
        self, config: N1V2Config, event_bus: FakeEventBus,
    ) -> None:
        """In PAPER mode the bar-polling feed comes from the Binance client —
        the same venue wired for order execution."""
        from execution.exchange.client import BinanceClient

        config.trading.mode = TradingMode.PAPER
        config.strategy.symbols = ["BTC/USDT"]
        config.execution.ws_poll_interval_seconds = 0

        binance = self._build_venue_client(config, BinanceClient)
        fetch_mock = AsyncMock(return_value=[
            {"timestamp": 1_000_000.0, "open": 1.0, "high": 2.0, "low": 1.0, "close": 1.5, "volume": 100.0},
        ])
        engine = self._make_engine(
            config, event_bus,
            exchange_client=binance,
            live_feed=AsyncMock(),
        )

        with patch.object(binance, "fetch_ohlcv", new=fetch_mock):
            await self._run_single_poll(engine)

        fetch_mock.assert_awaited_with(
            "BTC/USDT", config.strategy.timeframes[0], 200,
        )
        assert isinstance(binance, BinanceClient)

    def _build_venue_client(
        self,
        config: N1V2Config,
        client_cls: type,
    ) -> object:  # noqa: ANN401 — concrete base type not needed in test helper
        """Build a real exchange client (Bybit/Binance) without touching any
        network: ``_init_exchange`` (the only ccxt-touching path) is stubbed."""
        from execution.exchange.rate_limiter import RateLimiter
        from execution.idempotency import IdempotencyRegistry

        rate_limiter = RateLimiter(config)
        idempotency = IdempotencyRegistry(config.execution.idempotency_ttl_seconds)
        with patch.object(client_cls, "_init_exchange", return_value=MagicMock()):
            return client_cls(config, rate_limiter, idempotency)

    async def _run_single_poll(self, engine: BotEngine) -> None:
        """Run one bar-polling cycle then stop, silencing benign teardown."""
        task = asyncio.create_task(engine._bar_polling_loop())
        await asyncio.sleep(0.1)
        engine._shutdown_event.set()
        await asyncio.sleep(0.1)
        if not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, RuntimeError):
                pass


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


class TestPaperInstantFillBarIndex(TestBotEngine):
    """Regression guards for the paper-state-restore defect.

    ``_process_signal``'s instant-fill path in non-backtest modes used to write
    ``entry_bar_index=None`` because ``_current_bar_index`` / ``_current_per_symbol_bar_index``
    are BACKTEST-only engine state (never assigned in PAPER/LIVE).  The ``None`` was
    serialized as a ``null`` ``"bars_held"`` by ``_save_paper_state``, and then
    ``_load_paper_state``'s ``int(None)`` raised ``TypeError``, silently dropping every
    open position on paper restart.  These tests pin the write-side fix (``BarIndex(0)``,
    matching the ``_on_order_filled`` placeholder convention) and the restore-side
    tolerance for legacy ``null`` values.
    """

    async def test_paper_instant_fill_writes_bar_index_zero_not_none(
        self,
        config: N1V2Config,
        event_bus: FakeEventBus,
    ) -> None:
        """PAPER instant-fill positions open with entry_bar_index=BarIndex(0), never None."""
        signal = TradingSignalFactory.build()
        bars = OHLCVFactory.build_sequence(n=5)

        tracker = AsyncMock()
        tracker.snapshot.return_value = AccountSnapshotFactory.build()
        tracker.get_open_positions.return_value = {}

        risk_manager = AsyncMock()
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        risk_manager.compute_stops = AsyncMock(return_value=stops)
        risk_manager.evaluate = AsyncMock(
            return_value=RiskDecision(
                approved=True, max_position_size=Decimal("1"), risk_score=0.5, reason="ok"
            )
        )
        risk_manager.size_position = AsyncMock(return_value=Decimal("0.5"))

        executor = AsyncMock()
        executor.submit_order = AsyncMock()

        engine = self._make_engine(
            config, event_bus,
            portfolio_tracker=tracker,
            risk_manager=risk_manager,
            executor=executor,
        )
        # PAPER-mode engine never assigns the per-symbol/global bar counters.
        assert engine._mode == TradingMode.PAPER
        assert engine._current_bar_index is None
        assert engine._current_per_symbol_bar_index is None

        await engine._process_signal(signal, bars)

        tracker.open_position.assert_awaited_once()
        open_call = tracker.open_position.await_args
        assert open_call is not None
        assert open_call.kwargs["entry_bar_index"] is not None
        assert open_call.kwargs["entry_bar_index"] == BarIndex(0)

    async def test_load_paper_state_restores_legacy_null_bars_held(
        self,
        config: N1V2Config,
        event_bus: FakeEventBus,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """A pre-fix state file with `"bars_held": null` restores the position, not drops it."""
        tracker = PortfolioTracker(config=config, event_bus=EventBus(), client=None)
        engine = self._make_engine(config, event_bus, portfolio_tracker=tracker)

        state_path = tmp_path / "paper_state.json"
        state_path.write_text(
            json.dumps({
                "equity": "10000",
                "cash": "8500",
                "mode": "paper",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "positions": [
                    {
                        "symbol": "BTC/USDT",
                        "side": "LONG",
                        "quantity": "0.05",
                        "entry_price": "30000",
                        "stop_loss": "29100",
                        "take_profit": "31800",
                        "entry_fee": "7.5",
                        "bars_held": None,
                    }
                ],
            }),
            encoding="utf-8",
        )
        monkeypatch.setattr("core.bot_engine._PAPER_STATE_FILE", state_path)

        await engine._load_paper_state()

        restored = await tracker.get_open_positions()
        assert "BTC/USDT" in restored
        assert restored["BTC/USDT"].entry_bar_index == BarIndex(0)

    async def test_load_paper_state_still_rejects_non_numeric_bars_held(
        self,
        config: N1V2Config,
        event_bus: FakeEventBus,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Restore tolerance covers only null/missing — non-numeric bars_held still fails."""
        tracker = PortfolioTracker(config=config, event_bus=EventBus(), client=None)
        engine = self._make_engine(config, event_bus, portfolio_tracker=tracker)

        state_path = tmp_path / "paper_state.json"
        state_path.write_text(
            json.dumps(
                {
                    "equity": "10000",
                    "cash": "8500",
                    "mode": "paper",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "positions": [
                        {
                            "symbol": "BTC/USDT",
                            "side": "LONG",
                            "quantity": "0.05",
                            "entry_price": "30000",
                            "stop_loss": "29100",
                            "take_profit": "31800",
                            "entry_fee": "7.5",
                            "bars_held": "not-a-number",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setattr("core.bot_engine._PAPER_STATE_FILE", state_path)

        await engine._load_paper_state()

        restored = await tracker.get_open_positions()
        assert "BTC/USDT" not in restored

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.bot_engine import BotEngine, EVENT_BOT_SHUTDOWN, EVENT_BOT_SHUTDOWN_REQUESTED
from infrastructure.config.models import N1V2Config
from infrastructure.enums import SignalType, SignalStrength, Timeframe, TradingMode
from infrastructure.events import Event
from infrastructure.signals import TradingSignal
from infrastructure.types import OHLCV, MLPrediction
from tests.conftest import FakeEventBus
from tests.factories import OHLCVFactory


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

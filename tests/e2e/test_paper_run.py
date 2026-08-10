"""E2E test: full paper trading run via BotFactory → BotEngine with live bar simulation."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from core.factory import BotFactory
from infrastructure.config.models import N1V2Config
from infrastructure.enums import SignalType, Timeframe, TradingMode
from infrastructure.events import EVENT_NEW_BAR, Event, NewBarEvent
from infrastructure.types import OHLCV
from tests.factories import OHLCVFactory


@pytest.mark.e2e
class TestPaperRun:
    """Full paper pipeline: BotFactory.create() -> emit 5 bars -> snapshot -> stop."""

    async def test_paper_run_completes_cleanly(
        self,
        fixture_model_stub,
        mocker,
    ) -> None:
        # Mock external dependencies
        mocker.patch("ccxt.bybit")
        mocker.patch("aiohttp.ClientSession")
        mocker.patch.dict(
            os.environ,
            {
                "N1V2_EXCHANGE_API_KEY": "test_api_key",
                "N1V2_EXCHANGE_API_SECRET": "test_api_secret",
            },
        )

        config = N1V2Config(  # type: ignore[no-untyped-call]
            exchange={"api_key": "test", "api_secret": "test", "base_url": "https://test.exchange"},
            trading={
                "mode": TradingMode.PAPER,
                "symbols": ["BTC/USDT"],
                "timeframe": "1h",
            },
            strategy={
                "enabled_strategies": [],
                "max_signals_per_cycle": 5,
            },
            ml={
                "data_path": "/tmp",
                "model_dir": "/tmp/models",
            },
            risk={
                "min_ml_confidence": "0.0",
                "max_drawdown_pct": "10.0",
                "circuit_breaker_loss_streak": 10,
                "max_daily_loss_usdt": "10000",
            },
            api={"api_key": "test-api-key"},
        )

        factory = BotFactory()
        bot_engine = await factory.create(TradingMode.PAPER, config)

        # Build 5 in-memory bars
        bars = OHLCVFactory.build_sequence(n=5)

        # Manually emit NewBarEvent for each bar
        for bar in bars:
            payload = NewBarEvent(symbol="BTC/USDT", timeframe=Timeframe.H1, bar=bar)
            event = Event(
                name=EVENT_NEW_BAR,
                payload=payload,
                timestamp=bar.timestamp,
                correlation_id="e2e-paper-test",
            )
            await bot_engine._event_bus.publish(event)  # noqa: SLF001

        # Get snapshot from portfolio tracker
        snap = await bot_engine._portfolio_tracker.snapshot()  # noqa: SLF001
        assert isinstance(snap.equity, Decimal)

        # Stop the engine
        await bot_engine.stop()
        assert bot_engine._shutdown_event.is_set()  # noqa: SLF001
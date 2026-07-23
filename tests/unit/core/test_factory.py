from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.factory import BotFactory
from core.bot_engine import BotEngine
from infrastructure.config.models import N1V2Config
from infrastructure.enums import TradingMode
from infrastructure.exceptions import ConfigurationError


BASE_PATCHES = [
    "core.factory.BybitClient",
    "core.factory.RateLimiter",
    "core.factory.FeatureEngineer",
    "core.factory.PredictionCache",
    "core.factory.RegimeClassifier",
    "core.factory.SignalFilterModel",
    "core.factory.MLPredictor",
    "core.factory.CircuitBreaker",
    "core.factory.RiskManager",
    "core.factory.KellySizer",
    "core.factory.ATRStopCalculator",
    "core.factory.ParquetDataLoader",
    "core.factory.OHLCVCache",
    "core.factory.LiveDataFeed",
    "core.factory.SignalCombiner",
    "core.factory.MLConfidenceFilter",
    "core.factory.PortfolioTracker",
    "core.factory.ComponentWatchdog",
    "core.factory.Container",
]


class TestBotFactory:
    @pytest.fixture
    def config(self) -> N1V2Config:
        cfg = N1V2Config()
        cfg.trading.mode = TradingMode.PAPER
        cfg.strategy.enabled_strategies = []
        cfg.ml.model_dir = Path("/fake/models")
        cfg.risk.sizing_algorithm = "kelly"
        cfg.risk.stop_calculator = "atr"
        cfg.exchange.base_url = "https://test.exchange"
        cfg.api.api_key = "test-api-key"
        return cfg

    @pytest.fixture
    def factory(self) -> BotFactory:
        return BotFactory()

    @pytest.fixture(autouse=True)
    def _patches(self):
        patches = []
        for target in BASE_PATCHES:
            p = patch(target)
            p.start()
            patches.append(p)
        p_path = patch.object(Path, "exists", return_value=False)
        p_path.start()
        patches.append(p_path)
        p_env = patch.dict(
            os.environ,
            {
                "N1V2_EXCHANGE_API_KEY": "test_api_key",
                "N1V2_EXCHANGE_API_SECRET": "test_api_secret",
            },
        )
        p_env.start()
        patches.append(p_env)
        yield
        for p in patches:
            p.stop()

    async def test_create_paper_returns_bot_engine(
        self, factory: BotFactory, config: N1V2Config
    ) -> None:
        engine = await factory.create(TradingMode.PAPER, config)
        assert isinstance(engine, BotEngine)

    async def test_create_backtest_returns_bot_engine(
        self, factory: BotFactory, config: N1V2Config
    ) -> None:
        config.trading.mode = TradingMode.BACKTEST
        config.backtest.start_date = datetime(2024, 1, 1, tzinfo=timezone.utc)
        config.backtest.end_date = datetime(2024, 1, 31, tzinfo=timezone.utc)
        engine = await factory.create(TradingMode.BACKTEST, config)
        assert isinstance(engine, BotEngine)

    async def test_create_live_returns_bot_engine_with_exchange_client(
        self, factory: BotFactory, config: N1V2Config
    ) -> None:
        config.trading.mode = TradingMode.LIVE
        config.exchange.api_key = "real-key"
        config.exchange.api_secret = "real-secret"
        config.risk.circuit_breaker_loss_streak = 3
        engine = await factory.create(TradingMode.LIVE, config)
        assert isinstance(engine, BotEngine)

    async def test_invalid_strategy_class_raises_configuration_error(
        self, factory: BotFactory, config: N1V2Config
    ) -> None:
        config.strategy.enabled_strategies = ["nonexistent.module.FakeStrategy"]
        with pytest.raises(ConfigurationError):
            await factory.create(TradingMode.PAPER, config)

    async def test_config_validate_for_mode_failure_raises_configuration_error(
        self, factory: BotFactory, config: N1V2Config
    ) -> None:
        config.trading.mode = TradingMode.LIVE
        config.exchange.api_key = ""
        config.exchange.api_secret = ""
        with pytest.raises(ConfigurationError):
            await factory.create(TradingMode.LIVE, config)

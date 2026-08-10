"""E2E test: full backtest run via BotFactory → BotEngine → BacktestEngine."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from backtest.engine import BacktestEngine
from backtest.report import BacktestReport, BacktestReportGenerator
from backtest.simulator import BacktestSimulator
from core.factory import BotFactory
from infrastructure.config.models import N1V2Config
from infrastructure.enums import TradingMode
from infrastructure.events import EventBus
from data.loader import ParquetDataLoader
from portfolio.tracker import PortfolioTracker


@pytest.mark.e2e
class TestBacktestRun:
    """Full backtest pipeline: BotFactory.create() → BacktestEngine.run() → BacktestReport."""

    @pytest.mark.skip(reason="BacktestEngine pathway retired under Option A — will be replaced in Phase 8")
    async def test_backtest_completes_cleanly(
        self,
        fixture_parquet_path: Path,
        fixture_model_stub,
        tmp_path: Path,
        mocker,
    ) -> None:
        # Mock external dependencies
        mocker.patch("ccxt.bybit")
        mocker.patch("aiohttp.ClientSession")

        config = N1V2Config(  # type: ignore[no-untyped-call]
            exchange={"api_key": "test", "api_secret": "test", "base_url": "https://test.exchange"},
            trading={
                "mode": TradingMode.BACKTEST,
                "symbols": ["BTC/USDT"],
                "timeframe": "1h",
                "max_signals_per_cycle": 5,
            },
            ml={
                "data_path": str(tmp_path),
                "model_dir": str(tmp_path / "models"),
            },
            backtest={
                "start_date": "2024-01-01T00:00:00Z",
                "end_date": "2024-01-02T00:00:00Z",
                "initial_capital": "100000",
                "reports_dir": str(tmp_path),
            },
            risk={
                "min_ml_confidence": "0.0",
                "max_drawdown_pct": "10.0",
                "circuit_breaker_loss_streak": 10,
                "max_daily_loss": "10000",
            },
            strategy={
                "enabled_strategies": [],
            },
        )

        factory = BotFactory()
        bot_engine = await factory.create(TradingMode.BACKTEST, config)

        # Resolve components from the factory container
        data_loader = factory._container.resolve("data_loader")  # noqa: SLF001
        portfolio_tracker = factory._container.resolve("portfolio_tracker")  # noqa: SLF001
        event_bus = factory._container.resolve("event_bus")  # noqa: SLF001

        simulator = BacktestSimulator(
            data_loader=data_loader,
            portfolio_tracker=portfolio_tracker,
            event_bus=event_bus,
            config=config,
        )
        report_generator = BacktestReportGenerator(config=config)
        backtest_engine = BacktestEngine(
            bot_engine=bot_engine,
            simulator=simulator,
            report_generator=report_generator,
            config=config,
        )

        start = datetime(2024, 1, 1, tzinfo=timezone.utc)
        end = datetime(2024, 1, 2, tzinfo=timezone.utc)

        report = await backtest_engine.run(start, end)

        assert isinstance(report, BacktestReport)
        assert isinstance(report.total_return_pct, Decimal)
        assert isinstance(report.equity_curve, list)
        assert len(report.equity_curve) > 0
        assert report.created_at.tzinfo is not None

        # Verify report files written
        csv_files = list(tmp_path.glob("backtest_*.csv"))
        json_files = list(tmp_path.glob("backtest_*.json"))
        html_files = list(tmp_path.glob("backtest_*.html"))
        assert len(csv_files) >= 1
        assert len(json_files) >= 1
        assert len(html_files) >= 1
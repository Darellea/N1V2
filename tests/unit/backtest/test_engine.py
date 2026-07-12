from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backtest.engine import BacktestEngine
from backtest.report import BacktestReport
from backtest.simulator import BacktestResult
from infrastructure.enums import TradingMode
from infrastructure.exceptions import BacktestError
from infrastructure.types import AccountSnapshot


@pytest.fixture
def engine(event_bus, config):
    bot_engine = MagicMock()
    bot_engine._mode = TradingMode.BACKTEST
    # Set timeframes as list of Timeframe enums so [tf.value for tf ...] works
    import copy
    from datetime import UTC, datetime
    engine_cfg = copy.deepcopy(config)
    from infrastructure.enums import Timeframe
    engine_cfg.strategy.timeframes = [Timeframe.H1]
    engine_cfg.backtest.start_date = datetime(2024, 1, 1, tzinfo=UTC)
    engine_cfg.backtest.end_date = datetime(2024, 1, 5, tzinfo=UTC)
    bot_engine._config = engine_cfg
    bot_engine._shutdown_event = AsyncMock()
    bot_engine._running = False
    bot_engine._watchdog = AsyncMock()
    bot_engine._event_bus = event_bus
    bot_engine._event_bus.subscribe = AsyncMock()
    bot_engine._live_paper_loop = AsyncMock()
    bot_engine.stop = AsyncMock()
    bot_engine._on_shutdown_requested = AsyncMock()

    simulator = AsyncMock()
    report_generator = AsyncMock()

    eng = BacktestEngine(
        bot_engine=bot_engine,
        simulator=simulator,
        report_generator=report_generator,
        config=engine_cfg,
    )
    return eng, bot_engine, simulator, report_generator


class TestBacktestEngine:
    async def test_run_raises_backtest_error_if_not_backtest_mode(self, engine):
        eng, bot_engine, simulator, report_generator = engine
        bot_engine._mode = TradingMode.LIVE

        start = datetime(2024, 1, 1, tzinfo=UTC)
        end = datetime(2024, 1, 5, tzinfo=UTC)

        with pytest.raises(BacktestError) as exc:
            await eng.run(start=start, end=end)
        assert exc.value.retryable is False

    async def test_run_follows_correct_flow_order(self, engine):
        eng, bot_engine, simulator, report_generator = engine
        snap = AccountSnapshot(
            balance=Decimal("10000"),
            equity=Decimal("10000"),
            used_margin=Decimal("0"),
            free_margin=Decimal("10000"),
            timestamp=datetime.now(UTC),
        )
        result = BacktestResult(
            snapshots=[snap],
            start=datetime(2024, 1, 1, tzinfo=UTC),
            end=datetime(2024, 1, 5, tzinfo=UTC),
            symbols=["BTC/USDT"],
            timeframes=["1h"],
            total_bars=1,
        )
        simulator.run.return_value = result
        report = BacktestReport(
            total_return_pct=Decimal("0"),
            max_drawdown_pct=Decimal("0"),
            sharpe_ratio=Decimal("0"),
            sortino_ratio=Decimal("0"),
            total_trades=0,
            win_rate=Decimal("0"),
            avg_win_r=Decimal("0"),
            avg_loss_r=Decimal("0"),
            profit_factor=Decimal("0"),
            expectancy=Decimal("0"),
            total_fees_paid=Decimal("0"),
            equity_curve=[Decimal("10000")],
        )
        report_generator.generate.return_value = report

        start = datetime(2024, 1, 1, tzinfo=UTC)
        end = datetime(2024, 1, 5, tzinfo=UTC)
        output = await eng.run(start=start, end=end)

        assert bot_engine._watchdog.start.called
        assert simulator.run.called
        assert bot_engine.stop.called
        assert report_generator.generate.called
        assert output is report

    async def test_bot_engine_stop_called_even_on_simulator_error(self, engine):
        eng, bot_engine, simulator, report_generator = engine
        simulator.run.side_effect = BacktestError("sim failure", retryable=False)

        start = datetime(2024, 1, 1, tzinfo=UTC)
        end = datetime(2024, 1, 5, tzinfo=UTC)

        with pytest.raises(BacktestError):
            await eng.run(start=start, end=end)

        assert bot_engine.stop.called

    async def test_returns_backtest_report_from_generator(self, engine):
        eng, bot_engine, simulator, report_generator = engine
        snap = AccountSnapshot(
            balance=Decimal("10000"),
            equity=Decimal("10000"),
            used_margin=Decimal("0"),
            free_margin=Decimal("10000"),
            timestamp=datetime.now(UTC),
        )
        result = BacktestResult(
            snapshots=[snap],
            start=datetime(2024, 1, 1, tzinfo=UTC),
            end=datetime(2024, 1, 5, tzinfo=UTC),
            symbols=["BTC/USDT"],
            timeframes=["1h"],
            total_bars=1,
        )
        simulator.run.return_value = result
        expected_report = BacktestReport(
            total_return_pct=Decimal("5.0"),
            max_drawdown_pct=Decimal("1.0"),
            sharpe_ratio=Decimal("1.5"),
            sortino_ratio=Decimal("2.0"),
            total_trades=10,
            win_rate=Decimal("0.6"),
            avg_win_r=Decimal("100"),
            avg_loss_r=Decimal("50"),
            profit_factor=Decimal("2.0"),
            expectancy=Decimal("0"),
            total_fees_paid=Decimal("0"),
            equity_curve=[Decimal("10000"), Decimal("10500")],
        )
        report_generator.generate.return_value = expected_report

        start = datetime(2024, 1, 1, tzinfo=UTC)
        end = datetime(2024, 1, 5, tzinfo=UTC)
        output = await eng.run(start=start, end=end)

        assert output.total_return_pct == Decimal("5.0")
        assert output.total_trades == 10
from __future__ import annotations

import json
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pandas as pd
import pytest

from core.bot_engine import BotEngine
from infrastructure.config.models import N1V2Config
from infrastructure.enums import SignalType, SignalStrength, Timeframe, TradingMode
from infrastructure.types import AccountSnapshot, MLPrediction, OHLCV, StopLevels, RiskDecision
from tests.conftest import FakeEventBus
from tests.factories import OHLCVFactory, AccountSnapshotFactory


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_bars(n: int = 60) -> list[OHLCV]:
    """Return `n` OHLCV bars for BTC/USDT 1h starting 2024-01-01."""
    return OHLCVFactory.build_sequence(n=n, symbol="BTC/USDT", timeframe="1h")


def _make_snapshot(equity: Decimal = Decimal("10000")) -> AccountSnapshot:
    return AccountSnapshotFactory.build(equity=equity)


def _make_valid_prediction() -> MLPrediction:
    """Return a valid MLPrediction with values accepted by RegimeLabel."""
    return MLPrediction(
        direction=0,
        confidence=0.5,
        regime="unknown",
        model_version="v1",
        feature_hash="test",
    )


class TestBacktestPipeline:
    """Integration tests for the backtest pipeline end-to-end."""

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
        **overrides,
    ) -> BotEngine:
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
            "data_loader": AsyncMock(),
            "data_cache": None,
            "live_feed": None,
            "watchdog": AsyncMock(),
            "health_registry": MagicMock(),
            "portfolio_tracker": portfolio_tracker_mock,
            "circuit_breaker": None,
        }
        defaults.update(overrides)
        return BotEngine(**defaults)

    # ------------------------------------------------------------------
    # Integration tests (3 mandatory)
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_backtest_runs_end_to_end_with_mock_data(
        self,
        config: N1V2Config,
        event_bus: FakeEventBus,
    ) -> None:
        """Full end-to-end backtest pipeline with mocked dependencies.

        Verifies that loading bars -> processing them -> collecting
        snapshots -> generating a report all work in sequence.
        """
        bars = _make_bars(60)
        data_loader = AsyncMock()
        data_loader.fetch.return_value = bars

        # Configure a portfolio tracker that returns realistic snapshots
        tracker = AsyncMock()
        tracker.snapshot.return_value = _make_snapshot()
        tracker.open_position = AsyncMock()
        tracker.get_open_positions.return_value = {}

        # Configure a strategy that produces signals
        strategy = AsyncMock()
        strategy.generate_signals_guarded = AsyncMock(return_value=[])
        strategies = [strategy]

        # Configure risk manager to approve and size
        risk_manager = AsyncMock()
        stops = StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))
        risk_manager.compute_stops = AsyncMock(return_value=stops)
        risk_manager.evaluate = AsyncMock(
return_value=RiskDecision(approved=True, max_position_size=Decimal("1"), risk_score=0.5, reason="ok"),
        )
        risk_manager.size_position = AsyncMock(return_value=Decimal("0.5"))

        # Configure executor
        executor = AsyncMock()
        executor.submit_order = AsyncMock()

        engine = self._make_engine(
            config,
            event_bus,
            data_loader=data_loader,
            portfolio_tracker=tracker,
            strategies=strategies,
            risk_manager=risk_manager,
            executor=executor,
        )

        # Capture the BacktestResult/ReportGenerator construction to verify
        # it was called correctly
        with (
            patch("backtest.report.BacktestReportGenerator") as mock_gen_cls,
            patch("backtest.data_manifest.BacktestResult") as mock_result_cls,
        ):
            mock_gen = AsyncMock()
            mock_gen_cls.return_value = mock_gen
            await engine._backtest_loop()

        # Assertions for end-to-end correctness
        data_loader.fetch.assert_called_once()
        assert engine._portfolio_tracker.snapshot.await_count >= len(bars), (
            f"Snapshot should be captured for at least every bar (got {engine._portfolio_tracker.snapshot.await_count} >= {len(bars)})"
        )

        # Verify BacktestResult was constructed with correct parameters
        mock_result_cls.assert_called_once()
        _, result_kwargs = mock_result_cls.call_args
        assert result_kwargs.get("total_bars") == 60
        assert "BTC/USDT" in result_kwargs.get("symbols", [])
        assert "1h" in result_kwargs.get("timeframes", [])

        # Verify report generator was called
        mock_gen.generate.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_backtest_report_written_to_reports_dir(
        self,
        config: N1V2Config,
        event_bus: FakeEventBus,
        tmp_path: Path,
    ) -> None:
        """Verify BacktestReportGenerator writes output files to reports dir."""
        from backtest.report import BacktestReportGenerator
        from backtest.data_manifest import BacktestResult

        # Create a result with realistic snapshots
        snapshots = [_make_snapshot(equity=Decimal(f"{v}000"))
                     for v in [10, 10.05, 10.01, 10.08, 10.03]]
        result = BacktestResult(
            snapshots=snapshots,
            start=datetime(2024, 1, 1, tzinfo=timezone.utc),
            end=datetime(2024, 1, 5, tzinfo=timezone.utc),
            symbols=["BTC/USDT"],
            timeframes=["1h"],
            total_bars=len(snapshots),
        )

        # Point report dir to tmp_path
        config.backtest.reports_dir = str(tmp_path)

        tracker = AsyncMock(spec=["get_r_history", "get_total_fees_paid", "get_closed_trades"])
        tracker.get_r_history.return_value = [
            Decimal("1.0"),  # win
            Decimal("-0.5"), # loss
            Decimal("0.8"),  # win
            Decimal("-0.3"), # loss
        ]
        tracker.get_total_fees_paid.return_value = Decimal("0")
        tracker.get_closed_trades.return_value = [
            {"symbol": "BTC/USDT", "side": "LONG", "entry_price": "100.0", "exit_price": "110.0",
             "quantity": "0.1", "r_multiple": "1.0", "pnl": "1.0", "total_fee": "0.01",
             "close_time": "2024-01-02T00:00:00", "strategy_id": "test_strategy"},
        ]

        generator = BacktestReportGenerator(config=config, tracker=tracker)
        report = await generator.generate(result)

        # Check output files exist
        files = list(tmp_path.iterdir())
        csv_files = [f for f in files if f.suffix == ".csv"]
        json_files = [f for f in files if f.suffix == ".json"]
        html_files = [f for f in files if f.suffix == ".html"]

        assert len(csv_files) >= 1, "Expected at least one CSV report file"
        assert len(json_files) >= 1, "Expected at least one JSON report file"
        assert len(html_files) >= 1, "Expected at least one HTML report file"

        # Verify JSON content has expected structure
        for jf in json_files:
            with open(jf) as f:
                data = json.load(f)
            assert "result" in data
            assert "report" in data
            assert "total_return_pct" in data["report"]
            break

        # Verify report metrics are coherent
        assert report.total_trades > 0, "Should detect trades from equity changes"
        assert isinstance(report.total_return_pct, Decimal)
        assert isinstance(report.max_drawdown_pct, Decimal)

    @pytest.mark.asyncio
    async def test_backtest_produces_nonzero_metrics_with_sufficient_bars(
        self,
        config: N1V2Config,
        event_bus: FakeEventBus,
    ) -> None:
        """With enough bars and varying equity, the report should produce
        non-zero total_return_pct, max_drawdown_pct, and sharpe_ratio."""
        from backtest.report import BacktestReportGenerator
        from backtest.data_manifest import BacktestResult

        # Build snapshots with a trend (rising then falling) to exercise
        # all metric computations
        equity_values = [
            Decimal("10000"),  # start
            Decimal("10100"),  # +1%
            Decimal("10250"),  # +2.5%
            Decimal("10150"),  # -1%
            Decimal("10300"),  # +3%
            Decimal("10400"),  # +4%
            Decimal("10200"),  # -2% (drawdown starts here)
            Decimal("10100"),  # -3% from peak
            Decimal("10350"),  # recovery
            Decimal("10500"),  # new peak
        ]
        snapshots = [_make_snapshot(equity=e) for e in equity_values]

        result = BacktestResult(
            snapshots=snapshots,
            start=datetime(2024, 1, 1, tzinfo=timezone.utc),
            end=datetime(2024, 1, 10, tzinfo=timezone.utc),
            symbols=["BTC/USDT"],
            timeframes=["1h"],
            total_bars=len(snapshots),
        )

        # Point report dir to tmp_path
        from pathlib import Path as P
        report_dir = P(__file__).parent / "_test_reports"
        config.backtest.reports_dir = str(report_dir)

        tracker = AsyncMock(spec=["get_r_history", "get_total_fees_paid", "get_closed_trades"])
        tracker.get_r_history.return_value = [
            Decimal("1.2"),  # win
            Decimal("-0.8"), # loss
            Decimal("0.5"),  # win
            Decimal("-1.1"), # loss
            Decimal("2.0"),  # win
        ]
        tracker.get_total_fees_paid.return_value = Decimal("0")
        tracker.get_closed_trades.return_value = [
            {"symbol": "BTC/USDT", "side": "LONG", "entry_price": "100.0", "exit_price": "110.0",
             "quantity": "0.1", "r_multiple": "1.0", "pnl": "1.0", "total_fee": "0.01",
             "close_time": "2024-01-02T00:00:00", "strategy_id": "test_strategy"},
        ]

        generator = BacktestReportGenerator(config=config, tracker=tracker)
        report = await generator.generate(result)

        # Verify all metrics are computed and non-zero
        assert report.total_trades > 0, f"Expected trades > 0, got {report.total_trades}"
        assert report.total_return_pct > Decimal("0"), (
            f"Expected positive return with rising equity, got {report.total_return_pct}"
        )
        assert report.max_drawdown_pct > Decimal("0"), (
            f"Expected non-zero drawdown with falling equity, got {report.max_drawdown_pct}"
        )
        assert report.sharpe_ratio != Decimal("0"), (
            f"Expected non-zero Sharpe, got {report.sharpe_ratio}"
        )
        assert report.sortino_ratio != Decimal("0"), (
            f"Expected non-zero Sortino, got {report.sortino_ratio}"
        )
        assert report.win_rate > Decimal("0"), (
            f"Expected positive win rate, got {report.win_rate}"
        )
        assert report.profit_factor > Decimal("0"), (
            f"Expected positive profit factor, got {report.profit_factor}"
        )

        # Clean up temp directory
        import shutil
        if report_dir.exists():
            shutil.rmtree(report_dir)
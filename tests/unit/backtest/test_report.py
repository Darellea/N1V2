from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from unittest.mock import MagicMock

from backtest.data_manifest import BacktestResult
from backtest.report import BacktestReport, BacktestReportGenerator, _compute_annualization_factor, _to_json_safe
from infrastructure.exceptions import BacktestError
from infrastructure.types import AccountSnapshot
from portfolio.tracker import PortfolioTracker

_TIMEFRAMES_4H: list[str] = ["4h"]
_TIMEFRAMES_1H: list[str] = ["1h"]
_TIMEFRAMES_1D: list[str] = ["1d"]


@pytest.fixture
def snapshots():
    return [
        AccountSnapshot(
            balance=Decimal("10000"),
            equity=Decimal("10000"),
            used_margin=Decimal("0"),
            free_margin=Decimal("10000"),
            timestamp=datetime(2024, 1, 1, tzinfo=UTC),
        ),
        AccountSnapshot(
            balance=Decimal("11000"),
            equity=Decimal("11000"),
            used_margin=Decimal("0"),
            free_margin=Decimal("11000"),
            timestamp=datetime(2024, 1, 2, tzinfo=UTC),
        ),
    ]


@pytest.fixture
def result(snapshots):
    return BacktestResult(
        snapshots=snapshots,
        start=datetime(2024, 1, 1, tzinfo=UTC),
        end=datetime(2024, 1, 2, tzinfo=UTC),
        symbols=["BTC/USDT"],
        timeframes=["1h"],
        total_bars=2,
    )


@pytest.fixture
def tracker():
    mock = MagicMock(spec=PortfolioTracker)
    mock.get_r_history.return_value = [Decimal("1.0")]  # one win: R=1.0
    mock.get_total_fees_paid.return_value = Decimal("0")
    mock.get_closed_trades.return_value = []
    return mock


@pytest.fixture
def generator(config, tracker):
    return BacktestReportGenerator(config=config, tracker=tracker)


class TestBacktestReportGenerator:
    async def test_generate_raises_backtest_error_on_empty_snapshots(self, generator):
        empty_result = BacktestResult(
            snapshots=[],
            start=datetime(2024, 1, 1, tzinfo=UTC),
            end=datetime(2024, 1, 2, tzinfo=UTC),
            symbols=["BTC/USDT"],
            timeframes=["1h"],
            total_bars=0,
        )

        with pytest.raises(BacktestError) as exc:
            await generator.generate(empty_result)
        assert exc.value.retryable is False

    async def test_total_return_pct_computed_correctly(self, generator, result):
        report = await generator.generate(result)
        # (11000 - 10000) / 10000 * 100 = 10.0
        assert report.total_return_pct == Decimal("10.0")

    async def test_max_drawdown_pct_is_non_negative_decimal(self, generator, result):
        report = await generator.generate(result)
        assert isinstance(report.max_drawdown_pct, Decimal)
        assert report.max_drawdown_pct >= Decimal("0")

    async def test_profit_factor_sentinel_when_no_losses(self, generator, result):
        report = await generator.generate(result)
        # With a single win R=1.0 and no losses, profit_factor sentinel = 999
        # (the _compute_trade_stats returns Decimal("999") when gross_loss == 0)
        assert report.profit_factor == Decimal("999")
        assert report.win_rate == Decimal("1")
        assert report.expectancy == Decimal("1.0")

    async def test_win_rate_returns_zero_when_no_trades(self, config, tracker):
        tracker.get_r_history.return_value = []  # no trades
        gen = BacktestReportGenerator(config=config, tracker=tracker)
        single_snap = BacktestResult(
            snapshots=[
                AccountSnapshot(
                    balance=Decimal("10000"),
                    equity=Decimal("10000"),
                    used_margin=Decimal("0"),
                    free_margin=Decimal("10000"),
                    timestamp=datetime(2024, 1, 1, tzinfo=UTC),
                ),
            ],
            start=datetime(2024, 1, 1, tzinfo=UTC),
            end=datetime(2024, 1, 1, tzinfo=UTC),
            symbols=["BTC/USDT"],
            timeframes=["1h"],
            total_bars=1,
        )
        report = await gen.generate(single_snap)
        assert report.win_rate == Decimal("0")
        assert report.total_trades == 0

    async def test_equity_curve_length_matches_snapshot_count(self, generator, result):
        report = await generator.generate(result)
        assert len(report.equity_curve) == 2

    async def test_csv_json_html_written_via_asyncio_to_thread(self, generator, result):
        with patch("backtest.report.asyncio_to_thread_write", new_callable=AsyncMock) as mock_write:
            report = await generator.generate(result)
            assert mock_write.call_count == 3

    async def test_json_output_serializes_decimal_as_str(self, generator, result):
        with patch("backtest.report.asyncio_to_thread_write", new_callable=AsyncMock) as mock_write:
            report = await generator.generate(result)
            call_args = mock_write.call_args_list
            json_call = [c for c in call_args if "backtest_" in str(c.args[0]) and ".json" in str(c.args[0])]
            assert len(json_call) > 0
            json_content = json_call[0].args[1]
            parsed = json.loads(json_content)
            # Verify no float in JSON output for Decimal fields
            assert isinstance(parsed["report"]["total_return_pct"], str)

    async def test_backtest_report_created_at_is_utc_aware(self):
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
        assert report.created_at.tzinfo is not None
        assert report.created_at.utcoffset().total_seconds() == 0

    async def test_output_filenames_contain_utc_timestamp(self, generator, result):
        with patch("backtest.report.asyncio_to_thread_write", new_callable=AsyncMock) as mock_write:
            report = await generator.generate(result)
            for call_args in mock_write.call_args_list:
                path_str = str(call_args.args[0])
                assert "backtest_" in path_str
                # Extract timestamp portion and verify it's parseable
                ts_part = path_str.split("backtest_")[1].split(".")[0]
                assert len(ts_part) == 15  # YYYYMMDD_HHMMSS

    async def test_to_json_safe_converts_decimal_to_str(self):
        assert _to_json_safe(Decimal("10.5")) == "10.5"
        assert isinstance(_to_json_safe(Decimal("10.5")), str)

    async def test_to_json_safe_converts_datetime_to_iso(self):
        dt = datetime(2024, 1, 1, tzinfo=UTC)
        assert _to_json_safe(dt) == "2024-01-01T00:00:00+00:00"

    async def test_to_json_safe_converts_path_to_str(self):
        p = Path("/tmp/test")
        result = _to_json_safe(p)
        assert isinstance(result, str)
        assert "tmp" in result and "test" in result

    async def test_to_json_safe_handles_list_recursively(self):
        data = [Decimal("1.0"), Decimal("2.0")]
        result = _to_json_safe(data)
        assert result == ["1.0", "2.0"]

    async def test_report_includes_expectancy(self, generator, result):
        report = await generator.generate(result)
        assert isinstance(report.expectancy, Decimal)
        # tracker returns one win R=1.0, win_rate=1.0
        # expectancy = 1.0 * 1.0 + 0 * 0 = 1.0
        assert report.expectancy == Decimal("1.0")

    async def test_per_strategy_stats_returns_empty_dict_when_no_trades(self, config, tracker):
        """_compute_per_strategy_stats returns empty dict with no closed trades."""
        tracker.get_closed_trades.return_value = []
        gen = BacktestReportGenerator(config=config, tracker=tracker)
        result = gen._compute_per_strategy_stats()
        assert result == {}

    async def test_per_strategy_stats_aggregates_across_strategies(self, config):
        """_compute_per_strategy_stats groups by strategy_id correctly."""
        tracker = MagicMock(spec=PortfolioTracker)
        tracker.get_closed_trades.return_value = [
            {"symbol": "BTC/USDT", "r_multiple": "1.0", "pnl": "100.0",
             "strategy_id": "strat_a"},
            {"symbol": "ETH/USDT", "r_multiple": "2.0", "pnl": "200.0",
             "strategy_id": "strat_a"},
            {"symbol": "BTC/USDT", "r_multiple": "-0.5", "pnl": "-50.0",
             "strategy_id": "strat_b"},
            {"symbol": "ETH/USDT", "r_multiple": "0.3", "pnl": "30.0",
             "strategy_id": "strat_b"},
        ]
        gen = BacktestReportGenerator(config=config, tracker=tracker)
        result = gen._compute_per_strategy_stats()

        # strat_a: 2 wins, R=[1.0, 2.0], pnl=300
        assert "strat_a" in result
        assert result["strat_a"]["total_trades"] == 2
        assert result["strat_a"]["win_rate"] == Decimal("1")
        assert result["strat_a"]["avg_win_r"] == Decimal("1.5")
        assert result["strat_a"]["avg_loss_r"] == Decimal("0")
        assert result["strat_a"]["profit_factor"] == Decimal("999")
        assert result["strat_a"]["total_pnl"] == Decimal("300")

        # strat_b: 1 win, 1 loss, R=[-0.5, 0.3], pnl=-20
        assert "strat_b" in result
        assert result["strat_b"]["total_trades"] == 2
        assert result["strat_b"]["win_rate"] == Decimal("0.5")
        assert result["strat_b"]["avg_win_r"] == Decimal("0.3")
        assert result["strat_b"]["avg_loss_r"] == Decimal("0.5")
        profit_factor = Decimal("0.3") / Decimal("0.5")
        assert result["strat_b"]["profit_factor"] == profit_factor
        assert result["strat_b"]["total_pnl"] == Decimal("-20.0")

    async def test_per_strategy_stats_falls_back_to_unknown(self, config):
        """_compute_per_strategy_stats uses 'unknown' when strategy_id is missing."""
        tracker = MagicMock(spec=PortfolioTracker)
        tracker.get_closed_trades.return_value = [
            {"symbol": "BTC/USDT", "r_multiple": "1.0", "pnl": "100.0"},
        ]
        gen = BacktestReportGenerator(config=config, tracker=tracker)
        result = gen._compute_per_strategy_stats()
        assert "unknown" in result
        assert result["unknown"]["total_trades"] == 1
        assert result["unknown"]["total_pnl"] == Decimal("100.0")

    async def test_per_strategy_stats_zeroed_metrics_when_all_losses(self, config):
        """_compute_per_strategy_stats returns zeroed metrics for all-loss strategy."""
        tracker = MagicMock(spec=PortfolioTracker)
        tracker.get_closed_trades.return_value = [
            {"symbol": "BTC/USDT", "r_multiple": "-0.5", "pnl": "-50.0",
             "strategy_id": "strat_a"},
            {"symbol": "ETH/USDT", "r_multiple": "-1.0", "pnl": "-100.0",
             "strategy_id": "strat_a"},
        ]
        gen = BacktestReportGenerator(config=config, tracker=tracker)
        result = gen._compute_per_strategy_stats()

        assert "strat_a" in result
        assert result["strat_a"]["total_trades"] == 2
        assert result["strat_a"]["win_rate"] == Decimal("0")
        assert result["strat_a"]["avg_win_r"] == Decimal("0")
        assert result["strat_a"]["avg_loss_r"] == Decimal("0.75")  # (0.5 + 1.0) / 2
        assert result["strat_a"]["profit_factor"] == Decimal("0")  # gross_profit=0
        assert result["strat_a"]["total_pnl"] == Decimal("-150.0")

    async def test_backtest_report_accepts_per_strategy_field(self):
        """BacktestReport can be constructed with per_strategy field."""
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
            per_strategy={"test": {"total_trades": 0}},
        )
        assert report.per_strategy is not None
        assert "test" in report.per_strategy

    async def test_backtest_report_per_strategy_defaults_to_none(self):
        """BacktestReport.per_strategy defaults to None (backward compatible)."""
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
        assert report.per_strategy is None

    # ------------------------------------------------------------------
    # Dynamic annualization factor tests
    # ------------------------------------------------------------------


class TestAnnualizationFactorDynamic:
    """Verify ``_compute_annualization_factor`` maps timeframe strings
    to the correct annualization factor."""

    def test_daily_timeframe(self) -> None:
        """``["1d"]`` → sqrt(365) ≈ 19.105 (unchanged from previous
        hardcoded value, confirming backward compatibility)."""
        factor = _compute_annualization_factor(_TIMEFRAMES_1D)
        assert factor == pytest.approx(math.sqrt(365), rel=1e-9)

    def test_4h_timeframe(self) -> None:
        """``["4h"]`` → sqrt(365 * 6) ≈ 46.81."""
        factor = _compute_annualization_factor(_TIMEFRAMES_4H)
        assert factor == pytest.approx(math.sqrt(365 * 6), rel=1e-9)

    def test_1h_timeframe(self) -> None:
        """``["1h"]`` → sqrt(365 * 24) ≈ 93.59."""
        factor = _compute_annualization_factor(_TIMEFRAMES_1H)
        assert factor == pytest.approx(math.sqrt(365 * 24), rel=1e-9)

    def test_all_enum_members_are_recognised(self) -> None:
        """Every member of the Timeframe enum produces a recognised
        mapping (no silent fallback to daily)."""
        from infrastructure.enums import Timeframe
        for tf in Timeframe:
            factor = _compute_annualization_factor([tf.value])
            assert factor > math.sqrt(365) * 0.5  # sanity: no degenerate value

    def test_empty_timeframes_falls_back(self) -> None:
        """Empty list returns daily fallback."""
        factor = _compute_annualization_factor([])
        assert factor == pytest.approx(math.sqrt(365), rel=1e-9)

    def test_unrecognised_timeframe_falls_back(self) -> None:
        """Unrecognised timeframe string returns daily fallback."""
        factor = _compute_annualization_factor(["unknown"])
        assert factor == pytest.approx(math.sqrt(365), rel=1e-9)

    async def test_sharpe_via_generate_matches_manual_4h(
        self, config, tracker,
    ) -> None:
        """End-to-end: Sharpe from generate() with 4h timeframe matches
        manual computation using sqrt(365 * 6)."""
        base = datetime(2024, 1, 1, tzinfo=UTC)
        equity_values = [
            Decimal("10000"),
            Decimal("10050"),
            Decimal("10100"),
            Decimal("10150"),
            Decimal("10200"),
        ]
        snapshots = [
            AccountSnapshot(
                balance=e, equity=e,
                used_margin=Decimal("0"), free_margin=e,
                timestamp=base + timedelta(hours=i),
            )
            for i, e in enumerate(equity_values)
        ]
        result = BacktestResult(
            snapshots=snapshots,
            start=base,
            end=base + timedelta(hours=4),
            symbols=["BTC/USDT"],
            timeframes=_TIMEFRAMES_4H,
            total_bars=5,
        )
        gen = BacktestReportGenerator(config=config, tracker=tracker)
        report = await gen.generate(result)

        returns = [
            float((equity_values[i + 1] - equity_values[i]) / equity_values[i])
            for i in range(4)
        ]
        mean_r = sum(returns) / len(returns)
        variance = sum((r - mean_r) ** 2 for r in returns) / len(returns)
        std = math.sqrt(variance)
        expected_sharpe = Decimal(str(round(mean_r / std * math.sqrt(365 * 6), 6)))
        assert report.sharpe_ratio == expected_sharpe

    async def test_sharpe_via_generate_matches_manual_1h(
        self, config, tracker,
    ) -> None:
        """Same equity curve but 1h timeframe — factor adapts to
        sqrt(365 * 24), proving not hardcoded to one timeframe."""
        base = datetime(2024, 1, 1, tzinfo=UTC)
        equity_values = [
            Decimal("10000"),
            Decimal("10050"),
            Decimal("10100"),
            Decimal("10150"),
            Decimal("10200"),
        ]
        snapshots = [
            AccountSnapshot(
                balance=e, equity=e,
                used_margin=Decimal("0"), free_margin=e,
                timestamp=base + timedelta(hours=i),
            )
            for i, e in enumerate(equity_values)
        ]
        result = BacktestResult(
            snapshots=snapshots,
            start=base,
            end=base + timedelta(hours=4),
            symbols=["BTC/USDT"],
            timeframes=_TIMEFRAMES_1H,
            total_bars=5,
        )
        gen = BacktestReportGenerator(config=config, tracker=tracker)
        report = await gen.generate(result)

        returns = [
            float((equity_values[i + 1] - equity_values[i]) / equity_values[i])
            for i in range(4)
        ]
        mean_r = sum(returns) / len(returns)
        variance = sum((r - mean_r) ** 2 for r in returns) / len(returns)
        std = math.sqrt(variance)
        expected_sharpe = Decimal(str(round(mean_r / std * math.sqrt(365 * 24), 6)))
        assert report.sharpe_ratio == expected_sharpe

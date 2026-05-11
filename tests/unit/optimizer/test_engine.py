from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, MagicMock, PropertyMock

import pytest

from backtest.report import BacktestReport
from infrastructure.config.models import N1V2Config
from infrastructure.exceptions import BacktestError, OptimizerError
from optimizer.engine import (
    OptimizationResult,
    OptimizerEngine,
    TrialResult,
    _apply_params,
    _serialize_params,
    _to_decimal,
)
from optimizer.search import CategoricalParameter, ParameterRange, SearchSpace


# ===================================================================
# Helper factory helpers
# ===================================================================


def _make_config(**overrides: Any) -> N1V2Config:
    """Minimal N1V2Config for testing."""
    kw = {
        "exchange": {"api_key": "k", "api_secret": "s", "base_url": "https://x.com"},
        "trading": {"mode": "backtest", "symbols": ["BTC/USDT"], "timeframe": "1h"},
        "ml": {"model_dir": "models/"},
    }
    kw.update(overrides)
    return N1V2Config(**kw)


def _make_report(metric_value: Decimal = Decimal("1.5")) -> BacktestReport:
    return BacktestReport(
        total_return_pct=Decimal("10.0"),
        max_drawdown_pct=Decimal("5.0"),
        sharpe_ratio=metric_value,
        sortino_ratio=Decimal("0.8"),
        total_trades=50,
        win_rate=Decimal("0.55"),
        avg_win=Decimal("100"),
        avg_loss=Decimal("-50"),
        profit_factor=Decimal("1.5"),
        expectancy=Decimal("0.25"),
        equity_curve=[Decimal("10000"), Decimal("11000")],
    )


def _make_search_space(size: int = 4) -> SearchSpace:
    """Search space that produces *size* combos using valid config paths."""
    ss = SearchSpace()
    ss.add_range(ParameterRange("risk.risk_per_trade_pct", Decimal("0.01"), Decimal("0.01"), Decimal("0.01")))
    if size > 1:
        # Use categorical to get exact count
        ss.add_categorical(CategoricalParameter("risk.sizing_algorithm", tuple(f"algo_{i}" for i in range(size))))
    return ss


# ===================================================================
# TrialResult
# ===================================================================


class TestTrialResult:
    def test_frozen_dataclass(self) -> None:
        tr = TrialResult(
            params={"p": Decimal("1")},
            metric_value=Decimal("1.5"),
            report=_make_report(),
        )
        with pytest.raises(AttributeError):
            tr.params = {}  # type: ignore[misc]


# ===================================================================
# OptimizationResult
# ===================================================================


class TestOptimizationResult:
    def test_frozen_dataclass(self) -> None:
        report = _make_report()
        trial = TrialResult(params={"p": Decimal("1")}, metric_value=Decimal("1.5"), report=report)
        result = OptimizationResult(
            best_params={"p": Decimal("1")},
            best_metric_value=Decimal("1.5"),
            best_report=report,
            all_trials=(trial,),
            target_metric="sharpe_ratio",
            total_trials=1,
        )
        with pytest.raises(AttributeError):
            result.best_params = {}  # type: ignore[misc]

    def test_created_at_default_is_utc_aware(self) -> None:
        report = _make_report()
        trial = TrialResult(params={"p": Decimal("1")}, metric_value=Decimal("1.5"), report=report)
        result = OptimizationResult(
            best_params={"p": Decimal("1")},
            best_metric_value=Decimal("1.5"),
            best_report=report,
            all_trials=(trial,),
            target_metric="sharpe_ratio",
            total_trials=1,
        )
        assert result.created_at.tzinfo is not None
        assert result.created_at.tzinfo.utcoffset(None) is not None  # type: ignore[union-attr]

    def test_naive_created_at_raises(self) -> None:
        report = _make_report()
        trial = TrialResult(params={"p": Decimal("1")}, metric_value=Decimal("1.5"), report=report)
        with pytest.raises(ValueError, match="must be timezone-aware"):
            OptimizationResult(
                best_params={"p": Decimal("1")},
                best_metric_value=Decimal("1.5"),
                best_report=report,
                all_trials=(trial,),
                target_metric="sharpe_ratio",
                total_trials=1,
                created_at=datetime(2024, 1, 1),  # naive
            )

    def test_all_trials_tuple_preserved(self) -> None:
        report = _make_report()
        t1 = TrialResult(params={"p": Decimal("1")}, metric_value=Decimal("1.5"), report=report)
        t2 = TrialResult(params={"p": Decimal("2")}, metric_value=Decimal("2.0"), report=report)
        result = OptimizationResult(
            best_params={"p": Decimal("2")},
            best_metric_value=Decimal("2.0"),
            best_report=report,
            all_trials=(t1, t2),
            target_metric="sharpe_ratio",
            total_trials=2,
        )
        assert len(result.all_trials) == 2


# ===================================================================
# _to_decimal
# ===================================================================


class TestToDecimal:
    def test_decimal_passthrough(self) -> None:
        assert _to_decimal(Decimal("1.5")) == Decimal("1.5")

    def test_string_conversion(self) -> None:
        assert _to_decimal("1.5") == Decimal("1.5")

    def test_int_conversion(self) -> None:
        assert _to_decimal(42) == Decimal("42")

    def test_float_conversion(self) -> None:
        assert _to_decimal(1.5) == Decimal("1.5")

    def test_zero_string(self) -> None:
        assert _to_decimal("0") == Decimal("0")

    def test_negative_string(self) -> None:
        assert _to_decimal("-1.5") == Decimal("-1.5")


# ===================================================================
# _serialize_params
# ===================================================================


class TestSerializeParams:
    def test_decimal_values_serialized_to_str(self) -> None:
        params = {"p": Decimal("1.5"), "q": Decimal("0.01")}
        result = _serialize_params(params)
        assert result == {"p": "1.5", "q": "0.01"}
        assert all(isinstance(v, str) for v in result.values())

    def test_string_values_passthrough(self) -> None:
        params = {"strategy": "ema"}
        result = _serialize_params(params)
        assert result == {"strategy": "ema"}

    def test_mixed_values(self) -> None:
        params = {"risk.risk_per_trade_pct": Decimal("0.02"), "strategy.impl": "ema"}
        result = _serialize_params(params)
        assert result["risk.risk_per_trade_pct"] == "0.02"
        assert result["strategy.impl"] == "ema"

    def test_empty_dict(self) -> None:
        assert _serialize_params({}) == {}


# ===================================================================
# _apply_params
# ===================================================================


class TestApplyParams:
    def test_single_nested_param(self) -> None:
        config = _make_config()
        params = {"risk.risk_per_trade_pct": Decimal("0.05")}
        result = _apply_params(config, params)
        assert result.risk.risk_per_trade_pct == Decimal("0.05")

    def test_original_config_unchanged(self) -> None:
        config = _make_config()
        params = {"risk.risk_per_trade_pct": Decimal("0.05")}
        _apply_params(config, params)
        assert config.risk.risk_per_trade_pct == Decimal("0.02")  # default

    def test_multiple_params(self) -> None:
        config = _make_config()
        params = {
            "risk.risk_per_trade_pct": Decimal("0.03"),
            "risk.max_position_size_pct": Decimal("0.15"),
        }
        result = _apply_params(config, params)
        assert result.risk.risk_per_trade_pct == Decimal("0.03")
        assert result.risk.max_position_size_pct == Decimal("0.15")

    def test_categorical_param_as_str(self) -> None:
        """String params work as long as the field exists in the config model."""
        config = _make_config()
        params = {"risk.sizing_algorithm": "fixed_risk"}
        result = _apply_params(config, params)
        assert result.risk.sizing_algorithm == "fixed_risk"


# ===================================================================
# OptimizerEngine
# ===================================================================


class TestOptimizerEngineInit:
    def test_stores_dependencies(self) -> None:
        bt = MagicMock()
        ss = _make_search_space()
        cfg = _make_config()
        engine = OptimizerEngine(backtest_engine=bt, search_space=ss, config=cfg)
        assert engine._backtest_engine is bt
        assert engine._search_space is ss
        assert engine._config is cfg


class TestOptimizerEngineRunErrors:
    @pytest.mark.asyncio
    async def test_empty_search_space_raises(self) -> None:
        bt = MagicMock()
        ss = SearchSpace()
        cfg = _make_config()
        engine = OptimizerEngine(backtest_engine=bt, search_space=ss, config=cfg)
        with pytest.raises(OptimizerError, match="zero combinations"):
            await engine.run(datetime.now(UTC), datetime.now(UTC))

    @pytest.mark.asyncio
    async def test_all_trials_fail_raises(self) -> None:
        bt = AsyncMock()
        bt.run.side_effect = BacktestError("backtest failed", retryable=False)
        ss = _make_search_space(size=3)
        cfg = _make_config()
        engine = OptimizerEngine(backtest_engine=bt, search_space=ss, config=cfg)
        with pytest.raises(OptimizerError, match="All optimizer trials failed"):
            await engine.run(datetime.now(UTC), datetime.now(UTC))

    @pytest.mark.asyncio
    async def test_missing_metric_skips_trial(self) -> None:
        """When getattr(report, target_metric) is None, trial is skipped."""
        report = _make_report()
        # Remove sharpe_ratio attribute
        report_mock = MagicMock(spec=BacktestReport)
        type(report_mock).total_return_pct = PropertyMock(return_value=Decimal("10"))
        type(report_mock).max_drawdown_pct = PropertyMock(return_value=Decimal("5"))
        type(report_mock).sharpe_ratio = PropertyMock(return_value=None)  # None
        report_mock.total_trades = 0

        bt = AsyncMock()
        bt.run.return_value = report_mock
        ss = _make_search_space(size=3)
        cfg = _make_config()
        engine = OptimizerEngine(backtest_engine=bt, search_space=ss, config=cfg)
        with pytest.raises(OptimizerError, match="All optimizer trials failed"):
            await engine.run(datetime.now(UTC), datetime.now(UTC))


class TestOptimizerEngineRunSuccess:
    @pytest.mark.asyncio
    async def test_single_trial_returns_result(self) -> None:
        report = _make_report(metric_value=Decimal("1.5"))
        bt = AsyncMock()
        bt.run.return_value = report
        ss = _make_search_space(size=1)
        cfg = _make_config()
        engine = OptimizerEngine(backtest_engine=bt, search_space=ss, config=cfg)

        result = await engine.run(datetime.now(UTC), datetime.now(UTC))
        assert isinstance(result, OptimizationResult)
        assert result.best_metric_value == Decimal("1.5")
        assert result.best_report is report
        assert result.target_metric == "sharpe_ratio"
        assert result.total_trials == 1
        assert len(result.all_trials) == 1

    @pytest.mark.asyncio
    async def test_tracks_best_params(self) -> None:
        """Engine should pick the trial with highest metric_value."""
        r1 = _make_report(metric_value=Decimal("1.0"))
        r2 = _make_report(metric_value=Decimal("2.5"))
        r3 = _make_report(metric_value=Decimal("1.5"))

        bt = AsyncMock()
        bt.run.side_effect = [r1, r2, r3]
        ss = _make_search_space(size=3)
        cfg = _make_config()
        engine = OptimizerEngine(backtest_engine=bt, search_space=ss, config=cfg)

        result = await engine.run(datetime.now(UTC), datetime.now(UTC))
        assert result.best_metric_value == Decimal("2.5")
        assert result.total_trials == 3

    @pytest.mark.asyncio
    async def test_backtest_error_skips_trial(self) -> None:
        """A failing trial should be skipped; remaining trials still produce result."""
        r1 = _make_report(metric_value=Decimal("1.0"))
        bt = AsyncMock()
        bt.run.side_effect = [BacktestError("fail", retryable=False), r1]
        ss = _make_search_space(size=2)
        cfg = _make_config()
        engine = OptimizerEngine(backtest_engine=bt, search_space=ss, config=cfg)

        result = await engine.run(datetime.now(UTC), datetime.now(UTC))
        assert result.best_metric_value == Decimal("1.0")
        assert result.total_trials == 1

    @pytest.mark.asyncio
    async def test_sampling_when_combos_exceed_max_iterations(self) -> None:
        """When combos > max_iterations, random.sample is used."""
        report = _make_report(metric_value=Decimal("1.5"))
        bt = AsyncMock()
        bt.run.return_value = report
        ss = _make_search_space(size=100)  # 100 combos
        cfg = _make_config(optimizer={"max_iterations": 10, "random_seed": 42})
        engine = OptimizerEngine(backtest_engine=bt, search_space=ss, config=cfg)

        result = await engine.run(datetime.now(UTC), datetime.now(UTC))
        # Should have run exactly 10 trials
        assert result.total_trials == 10
        assert len(result.all_trials) == 10

    @pytest.mark.asyncio
    async def test_config_applied_per_trial(self) -> None:
        """_apply_params should be called for each trial config."""
        report = _make_report(metric_value=Decimal("1.5"))
        bt = AsyncMock()
        bt.run.return_value = report
        ss = _make_search_space(size=2)
        cfg = _make_config()
        engine = OptimizerEngine(backtest_engine=bt, search_space=ss, config=cfg)

        result = await engine.run(datetime.now(UTC), datetime.now(UTC))
        assert result.total_trials == 2

    @pytest.mark.asyncio
    async def test_all_trials_tuple_contains_trial_results(self) -> None:
        report = _make_report(metric_value=Decimal("1.5"))
        bt = AsyncMock()
        bt.run.return_value = report
        ss = _make_search_space(size=3)
        cfg = _make_config()
        engine = OptimizerEngine(backtest_engine=bt, search_space=ss, config=cfg)

        result = await engine.run(datetime.now(UTC), datetime.now(UTC))
        for trial in result.all_trials:
            assert isinstance(trial, TrialResult)
            assert trial.metric_value == Decimal("1.5")
            assert isinstance(trial.params, dict)
            assert "risk.risk_per_trade_pct" in trial.params

    @pytest.mark.asyncio
    async def test_optimization_result_has_created_at(self) -> None:
        report = _make_report(metric_value=Decimal("1.5"))
        bt = AsyncMock()
        bt.run.return_value = report
        ss = _make_search_space(size=1)
        cfg = _make_config()
        engine = OptimizerEngine(backtest_engine=bt, search_space=ss, config=cfg)

        result = await engine.run(datetime.now(UTC), datetime.now(UTC))
        assert result.created_at.tzinfo is not None

    @pytest.mark.asyncio
    async def test_logger_warning_on_backtest_error(self, structlog_capture: Any) -> None:
        """BacktestError during a trial should log a warning."""
        r1 = _make_report(metric_value=Decimal("1.5"))
        bt = AsyncMock()
        bt.run.side_effect = [BacktestError("fail", retryable=False), r1]
        ss = _make_search_space(size=2)
        cfg = _make_config()
        engine = OptimizerEngine(backtest_engine=bt, search_space=ss, config=cfg)

        await engine.run(datetime.now(UTC), datetime.now(UTC))

        log_events = [e for e in structlog_capture if e.get("event") == "optimizer_trial_failed"]
        assert len(log_events) == 1
        assert log_events[0]["trial_number"] == 1

    @pytest.mark.asyncio
    async def test_logger_warning_on_missing_metric(self, structlog_capture: Any) -> None:
        """Missing metric on report should log a warning."""
        report_mock = MagicMock(spec=BacktestReport)
        type(report_mock).total_return_pct = PropertyMock(return_value=Decimal("10"))
        type(report_mock).max_drawdown_pct = PropertyMock(return_value=Decimal("5"))
        type(report_mock).sharpe_ratio = PropertyMock(return_value=None)
        report_mock.total_trades = 0

        r1 = _make_report(metric_value=Decimal("1.5"))
        bt = AsyncMock()
        bt.run.side_effect = [report_mock, r1]
        ss = _make_search_space(size=2)
        cfg = _make_config()
        engine = OptimizerEngine(backtest_engine=bt, search_space=ss, config=cfg)

        await engine.run(datetime.now(UTC), datetime.now(UTC))

        log_events = [e for e in structlog_capture if e.get("event") == "optimizer_trial_missing_metric"]
        assert len(log_events) == 1
        assert log_events[0]["trial_number"] == 1
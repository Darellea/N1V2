from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import structlog

from backtest.engine import BacktestEngine
from backtest.report import BacktestReport
from infrastructure.config.models import N1V2Config
from infrastructure.exceptions import BacktestError, OptimizerError

from optimizer.search import SearchSpace

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class TrialResult:
    params: dict[str, Decimal | str]
    metric_value: Decimal
    report: BacktestReport


@dataclass(frozen=True)
class OptimizationResult:
    best_params: dict[str, Decimal | str]
    best_metric_value: Decimal
    best_report: BacktestReport
    all_trials: tuple[TrialResult, ...]
    target_metric: str
    total_trials: int
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self) -> None:
        if self.created_at.tzinfo is None:
            raise ValueError("OptimizationResult.created_at must be timezone-aware (UTC)")


class OptimizerEngine:
    def __init__(
        self,
        backtest_engine: BacktestEngine,
        search_space: SearchSpace,
        config: N1V2Config,
    ) -> None:
        self._backtest_engine = backtest_engine
        self._search_space = search_space
        self._config = config

    async def run(self, start: datetime, end: datetime) -> OptimizationResult:
        if self._search_space.size() == 0:
            raise OptimizerError(
                "SearchSpace has zero combinations — nothing to optimize",
                retryable=False,
            )

        all_params = await asyncio.to_thread(self._search_space.combinations)
        max_iterations = self._config.optimizer.max_iterations
        seed = self._config.optimizer.random_seed
        target_metric = self._config.optimizer.target_metric

        if len(all_params) <= max_iterations:
            sampled = all_params
        else:
            random.seed(seed)
            sampled = random.sample(all_params, max_iterations)

        trials: list[TrialResult] = []
        best_params: dict[str, Decimal | str] = {}
        best_metric_value = Decimal("-Inf")
        best_report: BacktestReport | None = None

        for idx, params in enumerate(sampled):
            trial_config = _apply_params(self._config, params)

            try:
                report = await self._backtest_engine.run(start, end)
            except BacktestError:
                logger.warning(
                    "optimizer_trial_failed",
                    trial_number=idx + 1,
                    params=_serialize_params(params),
                )
                continue

            metric_raw = getattr(report, target_metric, None)
            if metric_raw is None:
                logger.warning(
                    "optimizer_trial_missing_metric",
                    trial_number=idx + 1,
                    target_metric=target_metric,
                )
                continue

            metric_value = _to_decimal(metric_raw)

            logger.info(
                "optimizer_trial_complete",
                trial_number=idx + 1,
                params=_serialize_params(params),
                metric_value=str(metric_value),
            )

            trial = TrialResult(
                params=dict(params),
                metric_value=metric_value,
                report=report,
            )
            trials.append(trial)

            if metric_value > best_metric_value:
                best_metric_value = metric_value
                best_params = dict(params)
                best_report = report

        if best_report is None:
            raise OptimizerError(
                "All optimizer trials failed — no valid result",
                retryable=False,
            )

        logger.info(
            "optimizer_complete",
            best_params=_serialize_params(best_params),
            best_metric_value=str(best_metric_value),
            total_trials=len(trials),
        )

        return OptimizationResult(
            best_params=best_params,
            best_metric_value=best_metric_value,
            best_report=best_report,
            all_trials=tuple(trials),
            target_metric=target_metric,
            total_trials=len(trials),
        )


def _apply_params(config: N1V2Config, params: dict[str, Decimal | str]) -> N1V2Config:
    """Apply ``params`` to a deep copy of *config* using dot-notation overrides.

    Parameter names use dot notation to target nested sub-models:
        ``"risk.risk_per_trade_pct"`` → ``config.risk.risk_per_trade_pct``
    """
    trial_config = config.model_copy(deep=True)
    for param_name, param_value in params.items():
        parts = param_name.split(".")
        obj: Any = trial_config
        for part in parts[:-1]:
            obj = getattr(obj, part)
        setattr(obj, parts[-1], param_value)
    return trial_config


def _to_decimal(value: object) -> Decimal:
    if isinstance(value, Decimal):
        return value
    if isinstance(value, str):
        return Decimal(value)
    return Decimal(str(value))


def _serialize_params(params: dict[str, Decimal | str]) -> dict[str, str]:
    return {k: str(v) if isinstance(v, Decimal) else v for k, v in params.items()}
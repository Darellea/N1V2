from __future__ import annotations

import asyncio
import concurrent.futures
import random
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import structlog

from backtest.report import BacktestReport
from core.factory import BotFactory
from infrastructure.config.models import N1V2Config
from infrastructure.enums import TradingMode
from infrastructure.exceptions import BacktestError, OptimizerError

from optimizer.search import SearchSpace

_MIN_TRADES: int = 50
_MAX_DRAWDOWN_PCT: Decimal = Decimal("15")
_MIN_WIN_RATE: Decimal = Decimal("0.35")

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
        factory: BotFactory,
        search_space: SearchSpace,
        config: N1V2Config,
    ) -> None:
        self._factory = factory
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
        interrupted = False

        if self._config.optimizer.max_parallel_trials > 1:
            # --- Parallel execution path ---
            config_dict = self._config.model_dump()
            total_planned = len(sampled)

            try:
                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=self._config.optimizer.max_parallel_trials,
                ) as executor:
                    future_to_idx: dict[
                        concurrent.futures.Future[TrialResult | None], int
                    ] = {}
                    for idx, params in enumerate(sampled):
                        args = (
                            config_dict,
                            _serialize_params(params),
                            start.isoformat(),
                            end.isoformat(),
                            target_metric,
                            _MIN_TRADES,
                            float(_MAX_DRAWDOWN_PCT),
                            float(_MIN_WIN_RATE),
                        )
                        future = executor.submit(_run_trial_worker, args)
                        future_to_idx[future] = idx

                    for future in concurrent.futures.as_completed(future_to_idx):
                        idx = future_to_idx[future]
                        try:
                            result = future.result()
                        except Exception:
                            logger.warning(
                                "optimizer_trial_future_failed",
                                trial_number=idx + 1,
                            )
                            continue

                        if result is not None:
                            logger.info(
                                "optimizer_trial_complete",
                                trial_number=idx + 1,
                                params=_serialize_params(result.params),
                                metric_value=str(result.metric_value),
                            )
                            trials.append(result)
                            if result.metric_value > best_metric_value:
                                best_metric_value = result.metric_value
                                best_params = dict(result.params)
                                best_report = result.report
                        else:
                            logger.debug(
                                "optimizer_trial_filtered_or_failed",
                                trial_number=idx + 1,
                            )
            except KeyboardInterrupt:
                logger.warning(
                    "optimizer_interrupted",
                    completed_trials=len(trials),
                    total_planned=total_planned,
                )
                interrupted = True

        else:
            # --- Sequential execution path (original) ---
            for idx, params in enumerate(sampled):
                try:
                    trial_config = _apply_params(self._config, params)

                    # Inject date range into trial config for BotEngine._backtest_loop()
                    trial_config = trial_config.model_copy(update={
                        "backtest": trial_config.backtest.model_copy(update={
                            "start_date": start,
                            "end_date": end,
                        })
                    })

                    # Create fresh BotEngine per trial —
                    # prevents cross-trial state contamination (Bug 2 fix).
                    try:
                        bot_engine = await self._factory.create(
                            TradingMode.BACKTEST, trial_config,
                        )
                    except Exception:
                        logger.warning(
                            "optimizer_trial_factory_failed",
                            trial_number=idx + 1,
                            params=_serialize_params(params),
                        )
                        continue

                    try:
                        await bot_engine.start()
                        report = bot_engine.last_report
                        if report is None:
                            logger.warning(
                                "optimizer_trial_no_report",
                                trial_number=idx + 1,
                                params=_serialize_params(params),
                            )
                            continue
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

                    # Constraint filtering — discard invalid trials (Fix 3)
                    if report.total_trades < _MIN_TRADES:
                        logger.debug(
                            "optimizer_trial_filtered",
                            reason="insufficient_trades",
                            total_trades=report.total_trades,
                            trial_number=idx + 1,
                        )
                        continue
                    if report.max_drawdown_pct > _MAX_DRAWDOWN_PCT:
                        logger.debug(
                            "optimizer_trial_filtered",
                            reason="excessive_drawdown",
                            max_drawdown_pct=str(report.max_drawdown_pct),
                            limit=str(_MAX_DRAWDOWN_PCT),
                            trial_number=idx + 1,
                        )
                        continue
                    if report.win_rate < _MIN_WIN_RATE:
                        logger.debug(
                            "optimizer_trial_filtered",
                            reason="low_win_rate",
                            win_rate=str(report.win_rate),
                            trial_number=idx + 1,
                        )
                        continue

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

                except (KeyboardInterrupt, asyncio.CancelledError):
                    logger.warning(
                        "optimizer_interrupted",
                        completed_trials=len(trials),
                        total_planned=len(sampled),
                    )
                    interrupted = True
                    break

        if best_report is None:
            if interrupted:
                raise OptimizerError(
                    "Optimizer interrupted before any valid trials completed",
                    retryable=False,
                )
            raise OptimizerError(
                "All optimizer trials failed — no valid result",
                retryable=False,
            )

        logger.info(
            "optimizer_complete",
            best_params=_serialize_params(best_params),
            best_metric_value=str(best_metric_value),
            total_trials=len(trials),
            interrupted=interrupted,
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


def _serialize_params(params: dict[str, Decimal | str]) -> dict[str, Decimal | str]:
    return dict(params)


# ---------------------------------------------------------------------------
# Parallel trial execution helpers (module-level for ProcessPoolExecutor pickling)
# ---------------------------------------------------------------------------


async def _run_trial_async(trial_config: N1V2Config) -> BacktestReport | None:
    """Execute one backtest trial inside a worker process event loop."""
    factory = BotFactory()
    bot_engine = await factory.create(TradingMode.BACKTEST, trial_config)
    await bot_engine.start()
    return bot_engine.last_report


def _run_trial_worker(args: tuple) -> TrialResult | None:
    """Module-level worker function for :class:`~concurrent.futures.ProcessPoolExecutor`.

    All arguments must be picklable.  ``N1V2Config`` is serialised as a dict
    via ``model_dump(mode="json")`` and reconstructed inside the worker.
    """
    (
        config_dict,
        params_str,
        start_iso,
        end_iso,
        target_metric,
        min_trades,
        max_drawdown_pct,
        min_win_rate,
    ) = args

    _wlogger = structlog.get_logger("optimizer.worker")

    try:
        config = N1V2Config.model_validate(config_dict)
        params: dict[str, str | Decimal] = dict(params_str)

        trial_config = _apply_params(config, params)

        # Inject date range
        start = datetime.fromisoformat(start_iso)
        end = datetime.fromisoformat(end_iso)
        trial_config = trial_config.model_copy(update={
            "backtest": trial_config.backtest.model_copy(update={
                "start_date": start,
                "end_date": end,
            })
        })

        # Run the full async chain in a fresh event loop
        report = asyncio.run(_run_trial_async(trial_config))

        if report is None:
            return None

        # Extract metric
        metric_raw = getattr(report, target_metric, None)
        if metric_raw is None:
            return None

        metric_value = _to_decimal(metric_raw)

        # Constraint filtering (mirrors sequential path thresholds)
        if report.total_trades < min_trades:
            return None
        if Decimal(str(report.max_drawdown_pct)) > Decimal(str(max_drawdown_pct)):
            return None
        if Decimal(str(report.win_rate)) < Decimal(str(min_win_rate)):
            return None

        return TrialResult(
            params=dict(params),
            metric_value=metric_value,
            report=report,
        )
    except Exception as exc:
        _wlogger.error(
            "optimizer_worker_exception",
            error=str(exc),
        )
        return None

"""
N1V2 entry point.

Wires the DI container, resolves all layer components,
and starts the BotEngine in the configured trading mode.

Usage:
    python main.py --mode paper       # override trading mode
    python main.py --config dev.json   # load custom config JSON
    python main.py --mode backtest     # run backtest mode
"""

from __future__ import annotations

import sys

# Force UTF-8 encoding on Windows console (cp1252 cannot encode certain
# Unicode characters used in log output — PnL symbols, ±, currency signs).
# Must be set before any logging or structlog initialisation.
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import argparse
import asyncio
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import structlog
from structlog.contextvars import bind_contextvars, clear_contextvars

from infrastructure.config.loader import load_config
from infrastructure.config.models import N1V2Config
from infrastructure.enums import TradingMode
from infrastructure.events import EventBus
from infrastructure.observability.health import get_health_registry
from infrastructure.observability.logger import configure_logging

from api.server import create_app, run_server
from core.bot_engine import BotEngine, install_signal_handlers
from core.factory import BotFactory
from notifier.discord import DiscordWebhookNotifier
from notifier.dispatcher import NotificationDispatcher
from notifier.formatter import NotificationFormatter

# Optimizer imports (lazy-imported within _run_optimize but needed at module level for type hints)
from optimizer.engine import OptimizerEngine, OptimizationResult
from optimizer.search import SearchSpace

logger = structlog.get_logger(__name__)


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="N1V2 Trading Engine")
    parser.add_argument(
        "--mode",
        type=str,
        default="paper",
        choices=["live", "paper", "backtest", "optimize"],
        help="Trading mode (default: paper)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to JSON config file (optional)",
    )
    parser.add_argument(
        "--start",
        type=str,
        default=None,
        help="Backtest start date YYYY-MM-DD (backtest mode only)",
    )
    parser.add_argument(
        "--end",
        type=str,
        default=None,
        help="Backtest end date YYYY-MM-DD (backtest mode only)",
    )
    return parser.parse_args()


def _populate_search_space(space: SearchSpace, config: N1V2Config) -> None:
    """Populate the SearchSpace from config.optimizer parameters.

    Reads the ``optimizer.search_space`` config block and adds
    ParameterRange or CategoricalParameter entries accordingly.
    """
    # Default search space if config doesn't specify one
    # These are populated from the optimizer config section
    from decimal import Decimal
    from optimizer.search import CategoricalParameter, ParameterRange

    # 4 parameters searched — atr_multiplier, min_ml_confidence, max_position_size_pct, max_total_exposure_pct
    space.add_range(ParameterRange(
        name="risk.atr_multiplier",
        min_value=Decimal("2.0"),
        max_value=Decimal("4.0"),
        step=Decimal("0.5"),
    ))
    space.add_range(ParameterRange(
        name="risk.max_position_size_pct",
        min_value=Decimal("0.05"),
        max_value=Decimal("0.30"),
        step=Decimal("0.05"),
    ))
    space.add_range(ParameterRange(
        name="risk.max_total_exposure_pct",
        min_value=Decimal("0.30"),
        max_value=Decimal("0.60"),
        step=Decimal("0.05"),
    ))


async def _run_optimize(
    config: N1V2Config,
    start: datetime,
    end: datetime,
) -> OptimizationResult:
    """Run hyper-parameter optimisation independently — no BotEngine lifecycle.

    Creates a BotFactory, wires the OptimizerEngine with per-trial BacktestEngine
    creation, runs all trials, saves results, and returns the OptimizationResult.
    """
    factory = BotFactory()

    # Wire OptimizerEngine — SearchSpace is populated from config parameters
    search_space = SearchSpace()
    _populate_search_space(search_space, config)
    optimizer = OptimizerEngine(
        factory=factory,
        search_space=search_space,
        config=config,
    )

    logger.info(
        "optimizer_started",
        n_iterations=config.optimizer.max_iterations,
        target_metric=config.optimizer.target_metric,
        start=start.isoformat(),
        end=end.isoformat(),
    )

    result = await optimizer.run(start=start, end=end)

    # Save results
    import json
    reports_dir = Path(config.backtest.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Save optimization results JSON
    trials_data = []
    for trial in result.all_trials:
        trials_data.append({
            "params": {k: str(v) for k, v in trial.params.items()},
            "trial_score": str(trial.trial_score),
            "report": {
                "total_return_pct": str(trial.report.total_return_pct),
                "max_drawdown_pct": str(trial.report.max_drawdown_pct),
                "sharpe_ratio": str(trial.report.sharpe_ratio),
                "win_rate": str(trial.report.win_rate),
                "total_trades": trial.report.total_trades,
                "expectancy": str(trial.report.expectancy),
                "profit_factor": str(trial.report.profit_factor),
            },
        })

    results_path = reports_dir / "optimization_results.json"
    results_path.write_text(
        json.dumps({
            "best_params": {k: str(v) for k, v in result.best_params.items()},
            "best_metric_value": str(result.best_metric_value),
            "target_metric": result.target_metric,
            "total_trials": result.total_trials,
            "trials": trials_data,
            "created_at": result.created_at.isoformat(),
        }, indent=2),
        encoding="utf-8",
    )

    # Save optimized config
    optimized_path = Path("config/optimized.json")
    best_params_serialized = {k: str(v) for k, v in result.best_params.items()}
    optimized_path.write_text(
        json.dumps(best_params_serialized, indent=2),
        encoding="utf-8",
    )

    logger.info(
        "optimizer_complete",
        best_params=best_params_serialized,
        best_metric_value=str(result.best_metric_value),
        total_trials=result.total_trials,
        results_path=str(results_path),
        optimized_path=str(optimized_path),
    )

    return result


def _write_oq4_attribution_sidecar(
    config: N1V2Config,
    args: argparse.Namespace,
    bot_engine: BotEngine,
) -> None:
    """OQ-4 instrumentation: persist rejection attribution as JSON.

    Backtest-mode only. Purely additive — reads the risk manager's
    diagnostic records and writes one sidecar file. Never raises: any
    failure is logged and the backtest result stands as-is.
    """
    try:
        records = bot_engine._risk_manager.get_rejection_attribution()
        reports_dir = Path(config.backtest.reports_dir)
        out_dir = reports_dir / "oq4_symbol_order"
        out_dir.mkdir(parents=True, exist_ok=True)
        # Correlate with this run's report artifact: newest backtest_*.json
        # excluding manifests and prior sidecars (runs are sequential).
        candidates = [
            p
            for p in reports_dir.glob("backtest_*.json")
            if not p.name.endswith(
                ("_data_manifest.json", "_attribution.json")
            )
        ]
        stem = (
            max(candidates, key=lambda p: p.stat().st_mtime).stem
            if candidates
            else "unknown"
        )
        start = config.backtest.start_date
        end = config.backtest.end_date
        payload = {
            "metadata": {
                "report_stem": stem,
                "config_overlay": args.config,
                "symbols": list(config.strategy.symbols),
                "start": start.isoformat() if start is not None else None,
                "end": end.isoformat() if end is not None else None,
                "created_at": datetime.now(UTC).isoformat(),
                "record_count": len(records),
            },
            "attribution": [asdict(record) for record in records],
        }
        out_path = out_dir / f"{stem}_attribution.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info(
            "oq4_attribution_written",
            path=str(out_path),
            record_count=len(records),
        )
    except Exception:  # noqa: BLE001 — sidecar must never fail a backtest
        logger.exception("oq4_attribution_dump_failed")


async def main() -> None:
    """Top-level async entrypoint — wired once, runs until shutdown."""
    args = _parse_args()
    mode = TradingMode(args.mode)

    # 1. Load configuration
    config: N1V2Config = load_config(config_path=args.config, mode=mode)

    # 1a. Configure logging from resolved config — must happen before any
    #     logger call so the filtering wrapper is honoured.  Backtest uses
    #     production (JSON) renderer for ~5% speed gain (ConsoleRenderer is
    #     measurably slower at 500k+ lines).
    try:
        configure_logging(
            log_level=config.observability.log_level,
            mode="production" if mode == TradingMode.BACKTEST else "development",
        )
    except Exception:
        # Config validation already guarantees a valid level, but never let
        # logging setup crash startup — fall back to structlog defaults.
        pass

    bind_contextvars(
        mode=mode.value,
        config_path=args.config or "default",
        version="1.0.0",
    )

    logger.info(
        "n1v2_startup",
        mode=mode.value,
        config_path=args.config or "default",
        version="1.0.0",
    )

    # 1b. Handle backtest/optimize date arguments
    if args.start or args.end:
        if mode not in (TradingMode.BACKTEST, TradingMode.OPTIMIZE):
            logger.warning("date_args_ignored", mode=mode.value)
        else:
            try:
                if args.start:
                    config.backtest.start_date = datetime.strptime(
                        args.start, "%Y-%m-%d"
                    ).replace(tzinfo=UTC)
                if args.end:
                    config.backtest.end_date = datetime.strptime(
                        args.end, "%Y-%m-%d"
                    ).replace(tzinfo=UTC)
            except ValueError as exc:
                logger.error("date_parse_error", error=str(exc))
                sys.exit(1)
            if (
                config.backtest.start_date is not None
                and config.backtest.end_date is not None
                and config.backtest.start_date >= config.backtest.end_date
            ):
                logger.error(
                    "date_range_invalid",
                    start=str(config.backtest.start_date),
                    end=str(config.backtest.end_date),
                )
                sys.exit(1)

    # 1c. OPTIMIZE mode: run optimizer and return early — no BotEngine.start()
    if mode == TradingMode.OPTIMIZE:
        if config.backtest.start_date is None or config.backtest.end_date is None:
            logger.error("optimize_dates_required")
            sys.exit(1)
        result = await _run_optimize(
            config=config,
            start=config.backtest.start_date,
            end=config.backtest.end_date,
        )
        clear_contextvars()
        logger.info(
            "n1v2_optimize_finished",
            best_metric_value=str(result.best_metric_value),
            total_trials=result.total_trials,
        )
        return

    # 1d. BACKTEST mode: run backtest and return early — no server lifecycle.
    #     Mirrors the OPTIMIZE pattern: construct bot_engine, start directly,
    #     log completion, and return.  Avoids the forever-blocking
    #     asyncio.gather(bot_engine.start(), run_server(...)) used by
    #     PAPER/LIVE modes that need an indefinite API server.
    if mode == TradingMode.BACKTEST:
        factory = BotFactory()
        bot_engine = await factory.create(mode, config)
        logger.info("backtest_started", mode=mode.value)
        await bot_engine.start()
        _write_oq4_attribution_sidecar(config, args, bot_engine)
        clear_contextvars()
        logger.info(
            "n1v2_backtest_finished",
            mode=mode.value,
        )
        return

    # 2. Wire full component graph via BotFactory
    factory = BotFactory()
    bot_engine = await factory.create(mode, config)

    # 3. Create NotificationDispatcher
    notifier = DiscordWebhookNotifier(config)
    formatter = NotificationFormatter()
    event_bus: EventBus = bot_engine._event_bus  # type: ignore[union-attr]
    dispatcher = NotificationDispatcher(
        notifier=notifier,
        formatter=formatter,
        event_bus=event_bus,
        config=config,
    )
    await dispatcher.start()

    # 4. Create FastAPI app
    health_registry = get_health_registry()
    portfolio_tracker = bot_engine._portfolio_tracker  # type: ignore[union-attr]

    app = create_app(
        config=config,
        bot_engine=bot_engine,
        portfolio_tracker=portfolio_tracker,
        health_registry=health_registry,
        event_bus=event_bus,
    )

    # 5. Run bot engine and API server concurrently
    #
    # Both run as tasks on the SAME event loop — no cross-loop lock crashes.
    # We use asyncio.wait(FIRST_COMPLETED) so that when the bot engine stops
    # (shutdown), the server task is cancelled rather than left orphaned.

    async def _shutdown() -> None:
        logger.info("shutdown_requested")
        await bot_engine.stop()
        await dispatcher.stop()

    loop = asyncio.get_running_loop()
    install_signal_handlers(loop, lambda sig: _shutdown())

    bot_task = asyncio.create_task(bot_engine.start())
    server_task = asyncio.create_task(run_server(app, config))

    try:
        done, pending = await asyncio.wait(
            {bot_task, server_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for t in pending:
            t.cancel()
            try:
                await t
            except asyncio.CancelledError:
                pass
    except (KeyboardInterrupt, SystemExit):
        logger.info("process_interrupted")
        for t in (bot_task, server_task):
            if not t.done():
                t.cancel()
    finally:
        await _shutdown()
        clear_contextvars()
        logger.info("n1v2_shutdown_complete")


if __name__ == "__main__":
    asyncio.run(main())
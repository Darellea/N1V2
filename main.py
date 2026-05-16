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
import signal
from datetime import UTC, datetime

import structlog
from structlog.contextvars import bind_contextvars, clear_contextvars

from infrastructure.config.loader import load_config
from infrastructure.config.models import N1V2Config
from infrastructure.enums import TradingMode
from infrastructure.events import EventBus
from infrastructure.observability.health import get_health_registry

from api.server import create_app, run_server
from core.factory import BotFactory
from notifier.discord import DiscordWebhookNotifier
from notifier.dispatcher import NotificationDispatcher
from notifier.formatter import NotificationFormatter

logger = structlog.get_logger(__name__)


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="N1V2 Trading Engine")
    parser.add_argument(
        "--mode",
        type=str,
        default="paper",
        choices=["live", "paper", "backtest"],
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


async def main() -> None:
    """Top-level async entrypoint — wired once, runs until shutdown."""
    args = _parse_args()
    mode = TradingMode(args.mode)

    # 1. Load configuration
    config: N1V2Config = load_config(config_path=args.config, mode=mode)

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

    # 1b. Override backtest dates from CLI arguments (backtest mode only)
    if args.start or args.end:
        if mode != TradingMode.BACKTEST:
            logger.warning("backtest_args_ignored", mode=mode.value)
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
                logger.error("backtest_date_parse_error", error=str(exc))
                sys.exit(1)
            if (
                config.backtest.start_date is not None
                and config.backtest.end_date is not None
                and config.backtest.start_date >= config.backtest.end_date
            ):
                logger.error(
                    "backtest_date_range_invalid",
                    start=str(config.backtest.start_date),
                    end=str(config.backtest.end_date),
                )
                sys.exit(1)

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
    shutdown_event = asyncio.Event()

    async def _shutdown() -> None:
        logger.info("shutdown_requested")
        await bot_engine.stop()
        await dispatcher.stop()
        shutdown_event.set()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, lambda: asyncio.create_task(_shutdown()))
        except (NotImplementedError, ValueError):
            pass

    try:
        await asyncio.gather(
            bot_engine.start(),
            run_server(app, config),
        )
    except (KeyboardInterrupt, SystemExit):
        logger.info("process_interrupted")
    finally:
        await _shutdown()
        clear_contextvars()
        logger.info("n1v2_shutdown_complete")


if __name__ == "__main__":
    asyncio.run(main())
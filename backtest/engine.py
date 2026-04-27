from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime

import structlog

from infrastructure.config.models import N1V2Config
from infrastructure.enums import TradingMode
from infrastructure.events import EVENT_BOT_SHUTDOWN_REQUESTED
from infrastructure.exceptions import BacktestError

from core.bot_engine import BotEngine

from backtest.simulator import BacktestSimulator
from backtest.report import BacktestReport, BacktestReportGenerator

logger = structlog.get_logger(__name__)


class BacktestEngine:
    """Thin orchestration layer for the backtest sub-system.

    No business logic — coordinates the lifecycle of the full BotEngine
    pipeline, the bar-replay simulator, and the report generator.
    """

    def __init__(
        self,
        bot_engine: BotEngine,
        simulator: BacktestSimulator,
        report_generator: BacktestReportGenerator,
        config: N1V2Config,
    ) -> None:
        self._bot_engine = bot_engine
        self._simulator = simulator
        self._report_generator = report_generator
        self._config = config

    async def run(
        self,
        start: datetime,
        end: datetime,
    ) -> BacktestReport:
        """Run a full backtest cycle.

        Flow:
            1. Start the BotEngine in BACKTEST mode.
            2. Run the bar-replay simulator.
            3. Stop the BotEngine.
            4. Generate and return the final report.

        Args:
            start: Inclusive backtest start datetime (UTC).
            end: Inclusive backtest end datetime (UTC).

        Returns:
            A ``BacktestReport`` with computed metrics.

        Raises:
            BacktestError: If ``bot_engine`` is not in BACKTEST mode.
        """
        if self._bot_engine._mode != TradingMode.BACKTEST:  # noqa: SLF001
            raise BacktestError(
                f"BacktestEngine requires BACKTEST mode, "
                f"got {self._bot_engine._mode.value}",  # noqa: SLF001
                retryable=False,
            )

        t0 = time.monotonic()
        symbols = self._config.strategy.symbols
        timeframes = [tf.value for tf in self._config.strategy.timeframes]

        logger.info(
            "backtest_start",
            symbols=symbols,
            timeframes=timeframes,
            start=start.isoformat(),
            end=end.isoformat(),
        )

        # 1. Activate BotEngine for event listening (bypass internal _backtest_loop)
        self._bot_engine._config.validate_for_mode(self._bot_engine._mode)  # noqa: SLF001
        self._bot_engine._shutdown_event.clear()  # noqa: SLF001
        self._bot_engine._running = True  # noqa: SLF001
        await self._bot_engine._watchdog.start()  # noqa: SLF001

        # Subscribe shutdown handler on the event bus
        await self._bot_engine._event_bus.subscribe(  # noqa: SLF001
            EVENT_BOT_SHUTDOWN_REQUESTED,
            self._bot_engine._on_shutdown_requested,  # noqa: SLF001
        )

        # Run the live/paper processing loop concurrently — it subscribes to
        # NewBarEvent on the shared event bus and processes bars through the
        # full BotEngine pipeline (strategies, risk, ML, execution).
        bar_processor_task = asyncio.create_task(
            self._bot_engine._live_paper_loop(),  # noqa: SLF001
        )

        try:
            # 2. Drive bar replay via simulator (emits NewBarEvent -> pipeline)
            result = await self._simulator.run(
                symbols=symbols,
                timeframes=timeframes,
                start=start,
                end=end,
            )
        finally:
            # 3. Always signal shutdown and stop the processing loop
            await self._bot_engine.stop()
            bar_processor_task.cancel()
            try:
                await bar_processor_task
            except asyncio.CancelledError:
                pass
            await self._bot_engine._watchdog.stop()  # noqa: SLF001
            self._bot_engine._running = False  # noqa: SLF001

        # 4. Generate report
        report = await self._report_generator.generate(result)

        elapsed = time.monotonic() - t0
        logger.info(
            "backtest_complete",
            total_return_pct=str(report.total_return_pct),
            sharpe_ratio=str(report.sharpe_ratio),
            total_trades=report.total_trades,
            duration_seconds=round(elapsed, 3),
        )

        return report
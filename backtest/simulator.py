from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import List, Protocol, runtime_checkable

import structlog

from infrastructure.config.models import N1V2Config
from infrastructure.enums import Timeframe
from infrastructure.events import (
    EVENT_NEW_BAR,
    Event,
    EventBus,
)
from infrastructure.exceptions import BacktestError
from infrastructure.types import AccountSnapshot, OHLCV

from data.interfaces import IHistoricalDataProvider

logger = structlog.get_logger(__name__)


@runtime_checkable
class IPortfolioTracker(Protocol):
    """Protocol for portfolio tracking during backtest replay."""

    async def snapshot(self) -> AccountSnapshot:
        """Capture current account state as a point-in-time snapshot."""
        ...


@dataclass(frozen=True)
class BacktestResult:
    """Immutable result container produced by a single backtest run."""

    snapshots: list[AccountSnapshot]
    start: datetime
    end: datetime
    symbols: list[str]
    timeframes: list[str]
    total_bars: int
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self) -> None:
        if self.created_at.tzinfo is None:
            raise ValueError("BacktestResult.created_at must be timezone-aware (UTC)")


class BacktestSimulator:
    """Bar replay engine that drives the full BotEngine pipeline.

    Iterates historical bars in ascending time order, emits ``NewBarEvent``
    on the event bus (identical to LIVE bar ingestion), and captures an
    ``AccountSnapshot`` after every bar via the ``IPortfolioTracker``.
    """

    def __init__(
        self,
        data_loader: IHistoricalDataProvider,
        portfolio_tracker: IPortfolioTracker,
        event_bus: EventBus,
        config: N1V2Config,
    ) -> None:
        self._data_loader = data_loader
        self._portfolio_tracker = portfolio_tracker
        self._event_bus = event_bus
        self._config = config

    async def run(
        self,
        symbols: list[str],
        timeframes: list[str],
        start: datetime,
        end: datetime,
    ) -> BacktestResult:
        """Execute the backtest bar replay.

        Args:
            symbols: Trading pairs to replay, e.g. ``["BTC/USDT"]``.
            timeframes: Candle granularities, e.g. ``["1h"]``.
            start: Inclusive start of the replay window.
            end: Inclusive end of the replay window.

        Returns:
            A ``BacktestResult`` containing one ``AccountSnapshot`` per bar.

        Raises:
            BacktestError: If no bars are found for any symbol/timeframe
                combination.
        """
        _validate_datetime(start, "start")
        _validate_datetime(end, "end")

        t0 = time.monotonic()
        snapshots: list[AccountSnapshot] = []
        total_bars = 0

        for symbol in symbols:
            for tf_str in timeframes:
                timeframe = Timeframe(tf_str)
                bars = await self._data_loader.fetch(
                    symbol, timeframe, start, end,
                )
                if not bars:
                    raise BacktestError(
                        f"No bars found for {symbol} ({timeframe}) "
                        f"in [{start.isoformat()}, {end.isoformat()}]",
                        retryable=False,
                    )

                for bar in bars:
                    event = Event(
                        name=EVENT_NEW_BAR,
                        payload=[bar],
                        timestamp=bar.timestamp,
                        correlation_id=f"backtest_{symbol}_{timeframe}",
                    )
                    await self._event_bus.publish(event)
                    snapshot = await self._portfolio_tracker.snapshot()
                    snapshots.append(snapshot)
                    total_bars += 1

        elapsed = time.monotonic() - t0
        logger.info(
            "backtest_replay_complete",
            total_bars=total_bars,
            symbols=symbols,
            timeframes=timeframes,
            elapsed_seconds=round(elapsed, 3),
        )

        return BacktestResult(
            snapshots=snapshots,
            start=start,
            end=end,
            symbols=symbols,
            timeframes=timeframes,
            total_bars=total_bars,
        )


def _validate_datetime(dt: datetime, label: str) -> None:
    """Ensure *dt* is UTC-aware."""
    if dt.tzinfo is None:
        raise BacktestError(
            f"{label} must be timezone-aware (UTC)",
            retryable=False,
        )
    offset = dt.utcoffset()
    if offset is None or offset.total_seconds() != 0:
        raise BacktestError(
            f"{label} must be in UTC, got offset {offset}",
            retryable=False,
        )
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

import pytest

from backtest.simulator import BacktestSimulator, BacktestResult
from infrastructure.enums import Timeframe
from infrastructure.events import EVENT_NEW_BAR
from infrastructure.exceptions import BacktestError
from infrastructure.types import AccountSnapshot, OHLCV
from tests.factories import OHLCVFactory


@pytest.fixture
def simulator(event_bus, config):
    data_loader = AsyncMock()
    portfolio_tracker = AsyncMock()
    sim = BacktestSimulator(
        data_loader=data_loader,
        portfolio_tracker=portfolio_tracker,
        event_bus=event_bus,
        config=config,
    )
    return sim, data_loader, portfolio_tracker, event_bus


class TestBacktestSimulator:
    async def test_run_emits_new_bar_event_for_each_bar(self, simulator):
        sim, data_loader, portfolio_tracker, event_bus = simulator
        bars = OHLCVFactory.build_sequence(n=3)
        data_loader.fetch.return_value = bars
        portfolio_tracker.snapshot.return_value = AccountSnapshot(
            balance=Decimal("10000"),
            equity=Decimal("10000"),
            used_margin=Decimal("0"),
            free_margin=Decimal("10000"),
            timestamp=datetime.now(UTC),
        )

        start = datetime(2024, 1, 1, tzinfo=UTC)
        end = datetime(2024, 1, 3, tzinfo=UTC)
        result = await sim.run(symbols=["BTC/USDT"], timeframes=["1h"], start=start, end=end)

        new_bar_events = [e for e in event_bus.published if e.name == EVENT_NEW_BAR]
        assert len(new_bar_events) == 3
        for i, event in enumerate(new_bar_events):
            assert event.payload[0].timestamp == bars[i].timestamp

    async def test_run_calls_snapshot_after_each_bar(self, simulator):
        sim, data_loader, portfolio_tracker, event_bus = simulator
        bars = OHLCVFactory.build_sequence(n=5)
        data_loader.fetch.return_value = bars
        snap = AccountSnapshot(
            balance=Decimal("10000"),
            equity=Decimal("10000"),
            used_margin=Decimal("0"),
            free_margin=Decimal("10000"),
            timestamp=datetime.now(UTC),
        )
        portfolio_tracker.snapshot.return_value = snap

        start = datetime(2024, 1, 1, tzinfo=UTC)
        end = datetime(2024, 1, 5, tzinfo=UTC)
        await sim.run(symbols=["BTC/USDT"], timeframes=["1h"], start=start, end=end)

        assert portfolio_tracker.snapshot.call_count == 5

    async def test_run_raises_backtest_error_when_no_bars(self, simulator):
        sim, data_loader, portfolio_tracker, event_bus = simulator
        data_loader.fetch.return_value = []

        start = datetime(2024, 1, 1, tzinfo=UTC)
        end = datetime(2024, 1, 5, tzinfo=UTC)

        with pytest.raises(BacktestError) as exc:
            await sim.run(symbols=["BTC/USDT"], timeframes=["1h"], start=start, end=end)
        assert exc.value.retryable is False

    async def test_backtest_result_total_bars_matches_bar_count(self, simulator):
        sim, data_loader, portfolio_tracker, event_bus = simulator
        bars = OHLCVFactory.build_sequence(n=7)
        data_loader.fetch.return_value = bars
        portfolio_tracker.snapshot.return_value = AccountSnapshot(
            balance=Decimal("10000"),
            equity=Decimal("10000"),
            used_margin=Decimal("0"),
            free_margin=Decimal("10000"),
            timestamp=datetime.now(UTC),
        )

        start = datetime(2024, 1, 1, tzinfo=UTC)
        end = datetime(2024, 1, 7, tzinfo=UTC)
        result = await sim.run(symbols=["BTC/USDT"], timeframes=["1h"], start=start, end=end)

        assert result.total_bars == 7

    async def test_backtest_result_created_at_is_utc_aware(self, simulator):
        sim, data_loader, portfolio_tracker, event_bus = simulator
        bars = OHLCVFactory.build_sequence(n=2)
        data_loader.fetch.return_value = bars
        portfolio_tracker.snapshot.return_value = AccountSnapshot(
            balance=Decimal("10000"),
            equity=Decimal("10000"),
            used_margin=Decimal("0"),
            free_margin=Decimal("10000"),
            timestamp=datetime.now(UTC),
        )

        start = datetime(2024, 1, 1, tzinfo=UTC)
        end = datetime(2024, 1, 2, tzinfo=UTC)
        result = await sim.run(symbols=["BTC/USDT"], timeframes=["1h"], start=start, end=end)

        assert result.created_at.tzinfo is not None
        assert result.created_at.utcoffset().total_seconds() == 0

    async def test_bars_emitted_in_ascending_timestamp_order(self, simulator):
        sim, data_loader, portfolio_tracker, event_bus = simulator
        bars = OHLCVFactory.build_sequence(n=4)
        data_loader.fetch.return_value = bars
        portfolio_tracker.snapshot.return_value = AccountSnapshot(
            balance=Decimal("10000"),
            equity=Decimal("10000"),
            used_margin=Decimal("0"),
            free_margin=Decimal("10000"),
            timestamp=datetime.now(UTC),
        )

        start = datetime(2024, 1, 1, tzinfo=UTC)
        end = datetime(2024, 1, 4, tzinfo=UTC)
        await sim.run(symbols=["BTC/USDT"], timeframes=["1h"], start=start, end=end)

        new_bar_events = [e for e in event_bus.published if e.name == EVENT_NEW_BAR]
        timestamps = [e.payload[0].timestamp for e in new_bar_events]
        assert timestamps == sorted(timestamps)

    async def test_run_raises_backtest_error_for_naive_datetime(self, simulator):
        sim, data_loader, portfolio_tracker, event_bus = simulator
        data_loader.fetch.return_value = []

        start = datetime(2024, 1, 1)
        end = datetime(2024, 1, 5, tzinfo=UTC)

        with pytest.raises(BacktestError):
            await sim.run(symbols=["BTC/USDT"], timeframes=["1h"], start=start, end=end)

    async def test_data_loader_fetch_called_with_correct_args(self, simulator):
        sim, data_loader, portfolio_tracker, event_bus = simulator
        bars = OHLCVFactory.build_sequence(n=2)
        data_loader.fetch.return_value = bars
        portfolio_tracker.snapshot.return_value = AccountSnapshot(
            balance=Decimal("10000"),
            equity=Decimal("10000"),
            used_margin=Decimal("0"),
            free_margin=Decimal("10000"),
            timestamp=datetime.now(UTC),
        )

        start = datetime(2024, 1, 1, tzinfo=UTC)
        end = datetime(2024, 1, 2, tzinfo=UTC)
        await sim.run(symbols=["BTC/USDT"], timeframes=["1h"], start=start, end=end)

        data_loader.fetch.assert_called_once_with("BTC/USDT", Timeframe("1h"), start, end)

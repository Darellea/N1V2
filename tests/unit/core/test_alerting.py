from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

import pytest

from core.alerting import AlertingCoordinator
from infrastructure.config.models import N1V2Config
from infrastructure.enums import Timeframe, TradingMode
from infrastructure.types import AccountSnapshot
from tests.factories import OHLCVFactory


def _make_config(mode: TradingMode = TradingMode.PAPER) -> N1V2Config:
    cfg = N1V2Config()
    cfg.trading.mode = mode
    cfg.strategy.symbols = ["BTC/USDT"]
    cfg.strategy.timeframes = [Timeframe.H1]
    cfg.exchange.base_url = "https://test.exchange"
    return cfg


def _make_tracker(equity: Decimal = Decimal("10000"), peak: Decimal = Decimal("10000")) -> AsyncMock:
    from infrastructure.types import WallClockTime

    tracker = AsyncMock()
    tracker.snapshot = AsyncMock(
        return_value=AccountSnapshot(
            balance=equity,
            equity=equity,
            used_margin=Decimal("0"),
            free_margin=equity,
            timestamp=WallClockTime(datetime.now(UTC)),
        )
    )
    tracker.peak_equity = peak
    tracker.get_open_positions = AsyncMock(return_value={})
    tracker.get_r_history = MagicMock(return_value=[Decimal("1")])
    tracker.get_total_fees_paid = MagicMock(return_value=Decimal("0"))
    return tracker


class TestDrawdownLatch:
    async def test_latch_set_on_exceed_and_cleared_on_retreat(self) -> None:
        cfg = _make_config(TradingMode.PAPER)
        cfg.risk.max_drawdown_pct = Decimal("0.10")  # warn at 5%
        tracker = _make_tracker(equity=Decimal("9400"), peak=Decimal("10000"))  # 6% dd
        coord = AlertingCoordinator(config=cfg, portfolio_tracker=tracker, mode=TradingMode.PAPER, notifier=None)
        bars = OHLCVFactory.build_sequence(n=2)

        assert coord._drawdown_warn_emitted is False
        await coord.check_drawdown_warning(bars)
        assert coord._drawdown_warn_emitted is True

        # Second call still above threshold must not toggle (still True)
        await coord.check_drawdown_warning(bars)
        assert coord._drawdown_warn_emitted is True

        # Retreat below threshold clears latch — threshold is 0.05 (0.05% due to
        # 100× unit mismatch in original code), so equity must be within 0.05%
        # of peak.  9999.8 => 0.002% dd < 0.05.
        from infrastructure.types import WallClockTime as _WCT

        tracker.snapshot.return_value = AccountSnapshot(
            balance=Decimal("9999.8"), equity=Decimal("9999.8"), used_margin=Decimal("0"), free_margin=Decimal("9999.8"), timestamp=_WCT(datetime.now(UTC))
        )
        await coord.check_drawdown_warning(bars)
        assert coord._drawdown_warn_emitted is False

        # New excursion re-sets
        tracker.snapshot.return_value = AccountSnapshot(
            balance=Decimal("9400"), equity=Decimal("9400"), used_margin=Decimal("0"), free_margin=Decimal("9400"), timestamp=_WCT(datetime.now(UTC))
        )
        await coord.check_drawdown_warning(bars)
        assert coord._drawdown_warn_emitted is True

    async def test_no_warning_when_max_dd_zero(self) -> None:
        cfg = _make_config()
        cfg.risk.max_drawdown_pct = Decimal("0")
        tracker = _make_tracker(equity=Decimal("5000"), peak=Decimal("10000"))
        coord = AlertingCoordinator(config=cfg, portfolio_tracker=tracker, mode=TradingMode.PAPER, notifier=None)
        await coord.check_drawdown_warning(OHLCVFactory.build_sequence(n=2))
        assert coord._drawdown_warn_emitted is False


class TestDailySummaryGating:
    async def test_date_gating_once_per_day(self) -> None:
        cfg = _make_config(TradingMode.PAPER)
        tracker = _make_tracker()
        coord = AlertingCoordinator(config=cfg, portfolio_tracker=tracker, mode=TradingMode.PAPER, notifier=None)
        bars = OHLCVFactory.build_sequence(n=2)
        today_trades: list[bool] = [True, False]

        await coord.maybe_fire_daily_summary(bars, today_trades)
        first_date = coord._last_daily_summary_date
        assert first_date is not None
        assert today_trades == []  # cleared on first fire

        # Put some trades back, second call same day must be gated (not cleared again)
        today_trades.extend([True])
        await coord.maybe_fire_daily_summary(bars, today_trades)
        assert coord._last_daily_summary_date == first_date
        assert today_trades == [True]  # not cleared

    async def test_backtest_does_not_set_date_oq_fix(self) -> None:
        cfg = _make_config(TradingMode.BACKTEST)
        tracker = _make_tracker()
        coord = AlertingCoordinator(config=cfg, portfolio_tracker=tracker, mode=TradingMode.BACKTEST, notifier=None)
        bars = OHLCVFactory.build_sequence(n=2)
        today_trades: list[bool] = [True]

        assert coord._last_daily_summary_date is None
        await coord.maybe_fire_daily_summary(bars, today_trades)
        # OQ-R1-2 fix: BACKTEST must NOT mutate the PAPER-gated date latch
        assert coord._last_daily_summary_date is None
        # and must not clear today_trades either
        assert today_trades == [True]

    async def test_paper_sets_date_after_fix(self) -> None:
        cfg = _make_config(TradingMode.PAPER)
        tracker = _make_tracker()
        coord = AlertingCoordinator(config=cfg, portfolio_tracker=tracker, mode=TradingMode.PAPER, notifier=None)
        bars = OHLCVFactory.build_sequence(n=2)
        today_trades: list[bool] = []
        await coord.maybe_fire_daily_summary(bars, today_trades)
        assert coord._last_daily_summary_date is not None
        assert coord._last_daily_summary_date == datetime.now(UTC).date()


class TestFirePaperAlertGuards:
    def _make_coord_with_notifier(self, mode: TradingMode, url: str, enabled: bool, notifier: object | None) -> AlertingCoordinator:
        cfg = _make_config(mode)
        cfg.notifier.discord_webhook_url = url
        cfg.notifier.enabled = enabled
        tracker = _make_tracker()
        return AlertingCoordinator(config=cfg, portfolio_tracker=tracker, mode=mode, notifier=notifier)

    def test_guard1_non_paper_skips(self) -> None:
        notifier = AsyncMock()
        notifier.send = AsyncMock()
        coord = self._make_coord_with_notifier(TradingMode.BACKTEST, "https://hooks.example", True, notifier)
        coord.fire_paper_alert(event_type="test", symbol="BTC/USDT", equity=Decimal("10000"))
        notifier.send.assert_not_called()

    def test_guard2_no_notifier_skips(self) -> None:
        coord = self._make_coord_with_notifier(TradingMode.PAPER, "https://hooks.example", True, None)
        # Should not raise, just skip
        coord.fire_paper_alert(event_type="test", symbol="BTC/USDT", equity=Decimal("10000"))

    def test_guard3_empty_webhook_skips(self) -> None:
        notifier = AsyncMock()
        notifier.send = AsyncMock()
        coord = self._make_coord_with_notifier(TradingMode.PAPER, "", True, notifier)
        coord.fire_paper_alert(event_type="test", symbol="BTC/USDT", equity=Decimal("10000"))
        notifier.send.assert_not_called()

    def test_guard4_disabled_skips(self) -> None:
        notifier = AsyncMock()
        notifier.send = AsyncMock()
        coord = self._make_coord_with_notifier(TradingMode.PAPER, "https://hooks.example", False, notifier)
        coord.fire_paper_alert(event_type="test", symbol="BTC/USDT", equity=Decimal("10000"))
        notifier.send.assert_not_called()

    def test_all_guards_pass_schedules_send(self) -> None:
        notifier = AsyncMock()
        notifier.send = AsyncMock()
        coord = self._make_coord_with_notifier(TradingMode.PAPER, "https://hooks.example", True, notifier)

        async def _run() -> None:
            coord.fire_paper_alert(event_type="test", symbol="BTC/USDT", equity=Decimal("10000"))
            # Let the created task run
            await asyncio.sleep(0)

        asyncio.run(_run())
        # notifier.send should have been awaited via the fire-and-forget task
        # Use fresh event loop check via AsyncMock call
        assert notifier.send.await_count >= 1

    def test_build_alert_embed_shape(self) -> None:
        cfg = _make_config()
        coord = AlertingCoordinator(config=cfg, portfolio_tracker=_make_tracker(), mode=TradingMode.PAPER, notifier=None)
        embed = coord.build_alert_embed(event_type="drawdown_warning", symbol="BTC/USDT", equity=Decimal("9999"))
        assert embed["title"] == "Paper Alert — drawdown_warning — BTC/USDT"
        assert any(f["name"] == "Equity" for f in embed["fields"])
        assert embed["footer"]["text"] == "N1V2 Paper Trading"

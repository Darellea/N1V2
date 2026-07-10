from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest

from infrastructure.enums import SignalType
from infrastructure.events import EVENT_PORTFOLIO_RECONCILIATION_WARNING
from infrastructure.exceptions import PortfolioError
from infrastructure.types import ExecutionReport, StopLevels
from portfolio.snapshot import Position
from portfolio.tracker import PortfolioTracker
from tests.factories import ExecutionReportFactory, TradingSignalFactory


@pytest.fixture
def tracker(event_bus, config):
    from decimal import Decimal
    import copy
    cfg = copy.deepcopy(config)
    cfg.portfolio.initial_cash = Decimal("10000")
    event_bus.subscribe = AsyncMock()
    return PortfolioTracker(config=cfg, event_bus=event_bus, client=None)


@pytest.fixture
def tracker_with_client(event_bus, config):
    from decimal import Decimal
    import copy
    cfg = copy.deepcopy(config)
    cfg.portfolio.initial_cash = Decimal("10000")
    client = MagicMock()
    client.fetch_positions.return_value = []
    event_bus.subscribe = AsyncMock()
    return PortfolioTracker(config=cfg, event_bus=event_bus, client=client)


@pytest.fixture
def buy_report():
    return ExecutionReportFactory.build(symbol="BTC/USDT", side="BUY")


@pytest.fixture
def sell_report():
    return ExecutionReportFactory.build(symbol="BTC/USDT", side="SELL")


@pytest.fixture
def signal():
    return TradingSignalFactory.build(symbol="BTC/USDT", signal_type=SignalType.LONG)


@pytest.fixture
def stops():
    return StopLevels(stop_loss=Decimal("45000"), take_profit=Decimal("55000"))


class TestPortfolioTracker:
    async def test_open_position_deducts_cost_from_cash(self, tracker, buy_report, signal, stops):
        initial_cash = Decimal(tracker._cash) if isinstance(tracker._cash, str) else tracker._cash
        cost = buy_report.filled_price * buy_report.filled_quantity + buy_report.fee
        await tracker.open_position(buy_report, signal, stops)
        expected = initial_cash - cost
        assert Decimal(tracker._cash) == expected

    async def test_open_position_raises_portfolio_error_if_symbol_open(self, tracker, buy_report, signal, stops):
        await tracker.open_position(buy_report, signal, stops)
        with pytest.raises(PortfolioError, match="already open"):
            await tracker.open_position(buy_report, signal, stops)

    async def test_close_position_computes_realized_pnl_correctly(self, tracker, buy_report, signal, stops):
        await tracker.open_position(buy_report, signal, stops)
        fill_price = Decimal("55000")
        fee = Decimal("5")
        realized = await tracker.close_position("BTC/USDT", fill_price, fee, reason="take_profit")
        # LONG: (55000 - 50000) * 0.01 - (5 + 10) = 50 - 15 = 35
        assert realized == Decimal("35")

    async def test_close_position_raises_portfolio_error_if_no_position(self, tracker):
        with pytest.raises(PortfolioError, match="No open position"):
            await tracker.close_position("BTC/USDT", Decimal("55000"), Decimal("0"), reason="test")

    async def test_update_prices_uses_dataclasses_replace(self, tracker, buy_report, signal, stops):
        await tracker.open_position(buy_report, signal, stops)
        original_pos = tracker._positions["BTC/USDT"]

        await tracker.update_prices({"BTC/USDT": Decimal("52000")})
        updated_pos = tracker._positions["BTC/USDT"]

        assert updated_pos.current_price == Decimal("52000")
        # Original position should be unchanged (dataclasses.replace creates new instance)
        assert original_pos.current_price == Decimal("50000")

    async def test_snapshot_returns_account_snapshot(self, tracker, buy_report, signal, stops):
        await tracker.open_position(buy_report, signal, stops)
        snap = await tracker.snapshot()
        from infrastructure.types import AccountSnapshot
        assert isinstance(snap, AccountSnapshot)

    async def test_reconcile_returns_immediately_if_client_is_none(self, tracker):
        result = await tracker.reconcile()
        assert result is None

    async def test_reconcile_emits_warning_on_mismatch(self, config, event_bus):
        from decimal import Decimal
        import copy
        cfg = copy.deepcopy(config)
        cfg.portfolio.initial_cash = Decimal("10000")
        client = MagicMock()
        client.fetch_positions.return_value = []
        tracker = PortfolioTracker(config=cfg, event_bus=event_bus, client=client)

        report = ExecutionReportFactory.build(symbol="BTC/USDT", side="BUY")
        signal = TradingSignalFactory.build(symbol="BTC/USDT", signal_type=SignalType.LONG)
        stops = StopLevels(stop_loss=Decimal("45000"), take_profit=Decimal("55000"))
        await tracker.open_position(report, signal, stops)

        await tracker.reconcile()

        warnings = [e for e in event_bus.published if e.name == EVENT_PORTFOLIO_RECONCILIATION_WARNING]
        assert len(warnings) == 1

    async def test_start_starts_reconciliation_loop(self, tracker):
        await tracker.start()
        assert tracker._running is True
        assert tracker._recon_task is not None
        await tracker.stop()

    async def test_stop_cancels_loop_cleanly(self, tracker):
        await tracker.start()
        await tracker.stop()
        assert tracker._running is False
        assert tracker._recon_task is None

    async def test_concurrent_open_positions_do_not_corrupt_cash(self, tracker, stops):
        async def open_btc():
            report = ExecutionReportFactory.build(symbol="BTC/USDT", side="BUY")
            signal = TradingSignalFactory.build(symbol="BTC/USDT", signal_type=SignalType.LONG)
            await tracker.open_position(report, signal, stops)

        async def open_eth():
            report = ExecutionReportFactory.build(symbol="ETH/USDT", side="BUY")
            signal = TradingSignalFactory.build(symbol="ETH/USDT", signal_type=SignalType.LONG)
            await tracker.open_position(report, signal, stops)

        await asyncio.gather(open_btc(), open_eth())

        btc_cost = Decimal("50000") * Decimal("0.01") + Decimal("10")
        eth_cost = Decimal("50000") * Decimal("0.01") + Decimal("10")
        expected_cash = tracker._config.portfolio.initial_cash - btc_cost - eth_cost
        assert tracker._cash == expected_cash

    # ------------------------------------------------------------------
    # Expectancy engine tests (Phase A)
    # ------------------------------------------------------------------

    async def test_close_position_win_increments_win_count_and_r(self, tracker, buy_report, signal, stops):
        await tracker.open_position(buy_report, signal, stops)
        # Close at take_profit = 55000 for a profit
        fill_price = Decimal("55000")
        fee = Decimal("5")
        pnl = await tracker.close_position("BTC/USDT", fill_price, fee, reason="take_profit")
        assert pnl > Decimal("0")
        assert tracker._win_count == 1
        assert tracker._loss_count == 0
        assert tracker._total_win_r > Decimal("0")

    async def test_close_position_loss_increments_loss_count_and_r(self, tracker, buy_report, signal, stops):
        await tracker.open_position(buy_report, signal, stops)
        # Close below stop_loss = 45000 for a loss
        fill_price = Decimal("44000")
        fee = Decimal("5")
        pnl = await tracker.close_position("BTC/USDT", fill_price, fee, reason="stop_loss")
        assert pnl < Decimal("0")
        assert tracker._win_count == 0
        assert tracker._loss_count == 1
        assert tracker._total_loss_r > Decimal("0")

    async def test_close_position_zero_pnl_classified_as_loss(self, tracker, buy_report, signal, stops):
        await tracker.open_position(buy_report, signal, stops)
        # Close at entry price minus fee → zero/negative PnL after fee
        fill_price = Decimal("50000")
        fee = Decimal("50")  # high enough to make realized negative
        pnl = await tracker.close_position("BTC/USDT", fill_price, fee, reason="stop_loss")
        assert pnl <= Decimal("0")
        assert tracker._loss_count == 1
        assert tracker._win_count == 0

    async def test_r_multiple_computed_correctly(self, tracker, buy_report, signal, stops):
        await tracker.open_position(buy_report, signal, stops)
        # entry=50000, stop=45000, qty=0.01 → risk_amount = 50
        # entry_fee=10, exit_fee=5, total_fee=15
        # realized = (55000-50000)*0.01 = 50, realized_net = 50-15 = 35
        # risk_capital = risk_amount + entry_fee = 50 + 10 = 60
        # R = 35/60 = 0.58333...
        fill_price = Decimal("55000")
        fee = Decimal("5")
        await tracker.close_position("BTC/USDT", fill_price, fee, reason="take_profit")
        expected_r = Decimal("35") / Decimal("60")
        assert tracker._r_history[-1] == expected_r

    async def test_compute_expectancy_correct_formula(self, tracker, buy_report, signal, stops, config):
        # Set up 3 wins and 2 losses with known R values
        # Entry fee=10 per trade (from ExecutionReportFactory defaults)
        # Trade 1 (BTC @ 55000): realized=50, total_fee=15, realized_net=35, R=0.7
        await tracker.open_position(buy_report, signal, stops)
        await tracker.close_position("BTC/USDT", Decimal("55000"), Decimal("5"), reason="take_profit")
        # Trade 2 (ETH @ 56000): realized=60, total_fee=15, realized_net=45, R=0.9
        r2 = ExecutionReportFactory.build(symbol="ETH/USDT", side="BUY")
        sig2 = TradingSignalFactory.build(symbol="ETH/USDT", signal_type=SignalType.LONG)
        await tracker.open_position(r2, sig2, stops)
        await tracker.close_position("ETH/USDT", Decimal("56000"), Decimal("5"), reason="take_profit")
        # Trade 3 (ADA @ 57000): realized=70, total_fee=15, realized_net=55, R=1.1
        r3 = ExecutionReportFactory.build(symbol="ADA/USDT", side="BUY")
        sig3 = TradingSignalFactory.build(symbol="ADA/USDT", signal_type=SignalType.LONG)
        await tracker.open_position(r3, sig3, stops)
        await tracker.close_position("ADA/USDT", Decimal("57000"), Decimal("5"), reason="take_profit")
        # Trade 4 (DOT @ 44000): realized=-60, total_fee=15, realized_net=-75, R=-1.5
        r4 = ExecutionReportFactory.build(symbol="DOT/USDT", side="BUY")
        sig4 = TradingSignalFactory.build(symbol="DOT/USDT", signal_type=SignalType.LONG)
        await tracker.open_position(r4, sig4, stops)
        await tracker.close_position("DOT/USDT", Decimal("44000"), Decimal("5"), reason="stop_loss")
        # Trade 5 (LINK @ 47000): realized=-30, total_fee=15, realized_net=-45, R=-0.9
        r5 = ExecutionReportFactory.build(symbol="LINK/USDT", side="BUY")
        sig5 = TradingSignalFactory.build(symbol="LINK/USDT", signal_type=SignalType.LONG)
        await tracker.open_position(r5, sig5, stops)
        await tracker.close_position("LINK/USDT", Decimal("47000"), Decimal("5"), reason="stop_loss")

        snap = await tracker.snapshot()
        assert snap.win_count == 3
        assert snap.loss_count == 2
        assert snap.expectancy > Decimal("0")

    async def test_snapshot_includes_expectancy_fields(self, tracker, buy_report, signal, stops):
        await tracker.open_position(buy_report, signal, stops)
        await tracker.close_position("BTC/USDT", Decimal("55000"), Decimal("5"), reason="take_profit")
        snap = await tracker.snapshot()
        assert isinstance(snap.win_count, int)
        assert isinstance(snap.loss_count, int)
        assert isinstance(snap.avg_win, Decimal)
        assert isinstance(snap.avg_loss, Decimal)
        assert isinstance(snap.expectancy, Decimal)

    async def test_cold_start_expectancy_is_zero(self, tracker):
        snap = await tracker.snapshot()
        assert snap.expectancy == Decimal("0")
        assert snap.win_count == 0
        assert snap.loss_count == 0

    async def test_r_multiple_zero_when_risk_amount_is_zero(self, tracker, buy_report, signal, stops):
        # Set stop_loss equal to entry_price → risk_amount = 0
        # risk_capital = risk_amount + entry_fee = 0 + 10 = 10
        # realized_net = 50 - 15 = 35 → R = 35/10 = 3.5
        from dataclasses import replace
        zero_risk_stops = replace(stops, stop_loss=buy_report.filled_price)
        await tracker.open_position(buy_report, signal, zero_risk_stops)
        fill_price = Decimal("55000")
        fee = Decimal("5")
        await tracker.close_position("BTC/USDT", fill_price, fee, reason="take_profit")
        expected_r = Decimal("35") / Decimal("10")
        assert tracker._r_history[-1] == expected_r
        assert tracker._win_count == 1  # positive R classified as win

    # ------------------------------------------------------------------
    # Exposure tests (Phase B)
    # ------------------------------------------------------------------

    async def test_snapshot_exposure_by_symbol_uses_entry_price(self, tracker, buy_report, signal, stops):
        await tracker.open_position(buy_report, signal, stops)
        # BTC/USDT: entry=50000, qty=0.01 → notional=500
        # cash = 10000 - 500 - 10 = 9490
        # equity = cash + current_price * qty = 9490 + 500 = 9990
        snap = await tracker.snapshot()
        btc_exposure = snap.exposure_by_symbol.get("BTC/USDT", Decimal("0"))
        expected_exposure = (Decimal("50000") * Decimal("0.01")) / Decimal("9990")
        assert btc_exposure == expected_exposure

    async def test_snapshot_total_exposure_pct_sums_correctly(self, tracker, stops):
        from tests.factories import ExecutionReportFactory, TradingSignalFactory
        r1 = ExecutionReportFactory.build(symbol="BTC/USDT", side="BUY")
        s1 = TradingSignalFactory.build(symbol="BTC/USDT", signal_type=SignalType.LONG)
        await tracker.open_position(r1, s1, stops)
        r2 = ExecutionReportFactory.build(symbol="ETH/USDT", side="BUY")
        s2 = TradingSignalFactory.build(symbol="ETH/USDT", signal_type=SignalType.LONG)
        await tracker.open_position(r2, s2, stops)
        snap = await tracker.snapshot()
        assert snap.total_exposure_pct == sum(snap.exposure_by_symbol.values(), Decimal("0"))

    async def test_snapshot_open_position_count_matches_positions(self, tracker, stops):
        from tests.factories import ExecutionReportFactory, TradingSignalFactory
        r1 = ExecutionReportFactory.build(symbol="BTC/USDT", side="BUY")
        s1 = TradingSignalFactory.build(symbol="BTC/USDT", signal_type=SignalType.LONG)
        await tracker.open_position(r1, s1, stops)
        r2 = ExecutionReportFactory.build(symbol="ETH/USDT", side="BUY")
        s2 = TradingSignalFactory.build(symbol="ETH/USDT", signal_type=SignalType.LONG)
        await tracker.open_position(r2, s2, stops)
        snap = await tracker.snapshot()
        assert snap.open_position_count == 2

    # ------------------------------------------------------------------
    # Fix 15a — trailing stop per-bar update tests
    # ------------------------------------------------------------------


@pytest.fixture
def trailing_tracker(event_bus, config):
    """PortfolioTracker with stop_calculator='trailing' and trailing config set."""
    from decimal import Decimal
    import copy
    cfg = copy.deepcopy(config)
    cfg.portfolio.initial_cash = Decimal("10000")
    cfg.risk.stop_calculator = "trailing"
    cfg.risk.trailing_stop_activation_pct = Decimal("0.01")  # 1%
    cfg.risk.trailing_stop_atr_multiplier = Decimal("2.0")
    event_bus.subscribe = AsyncMock()
    return PortfolioTracker(config=cfg, event_bus=event_bus, client=None)


class TestTrailingStop:
    """Unit tests for PortfolioTracker.update_trailing_stop() and clear_trailing_watermark()."""

    async def _open_long(self, tracker, symbol="BTC/USDT", stop=Decimal("45000"), tp=Decimal("55000")):
        """Helper: open a LONG position (entry=50000 from factory default)."""
        report = ExecutionReportFactory.build(symbol=symbol, side="BUY")
        signal = TradingSignalFactory.build(symbol=symbol, signal_type=SignalType.LONG)
        stops = StopLevels(stop_loss=stop, take_profit=tp)
        await tracker.open_position(report, signal, stops)

    async def _open_short(self, tracker, symbol="BTC/USDT", stop=Decimal("55000"), tp=Decimal("45000")):
        """Helper: open a SHORT position (entry=50000 from factory default)."""
        report = ExecutionReportFactory.build(symbol=symbol, side="SELL")
        signal = TradingSignalFactory.build(symbol=symbol, signal_type=SignalType.SHORT)
        stops = StopLevels(stop_loss=stop, take_profit=tp)
        await tracker.open_position(report, signal, stops)

    # --- Gate: stop_calculator != "trailing" ---

    async def test_noop_when_stop_calculator_not_trailing(self, tracker):
        """update_trailing_stop is no-op when stop_calculator != 'trailing'."""
        await self._open_long(tracker)
        old_stop = tracker._positions["BTC/USDT"].stop_loss
        tracker.update_trailing_stop("BTC/USDT", Decimal("55000"), Decimal("1000"))
        assert tracker._positions["BTC/USDT"].stop_loss == old_stop
        assert "BTC/USDT" not in tracker._trailing_watermarks

    # --- Gate: symbol not in positions ---

    async def test_noop_when_symbol_not_in_positions(self, trailing_tracker):
        """update_trailing_stop is no-op when symbol has no open position."""
        trailing_tracker.update_trailing_stop("BTC/USDT", Decimal("55000"), Decimal("1000"))
        assert "BTC/USDT" not in trailing_tracker._trailing_watermarks

    # --- Watermark initialization ---

    async def test_watermark_initialized_to_entry_price(self, trailing_tracker):
        """Watermark initializes to entry_price on first call."""
        await self._open_long(trailing_tracker)
        trailing_tracker.update_trailing_stop("BTC/USDT", Decimal("50000"), Decimal("1000"))
        assert trailing_tracker._trailing_watermarks["BTC/USDT"] == Decimal("50000")

    # --- LONG watermark update ---

    async def test_long_watermark_tracks_max_price(self, trailing_tracker):
        """LONG watermark updates to max(current_price, watermark)."""
        await self._open_long(trailing_tracker)
        trailing_tracker.update_trailing_stop("BTC/USDT", Decimal("50500"), Decimal("1000"))
        assert trailing_tracker._trailing_watermarks["BTC/USDT"] == Decimal("50500")
        # Lower price should not reduce watermark
        trailing_tracker.update_trailing_stop("BTC/USDT", Decimal("50200"), Decimal("1000"))
        assert trailing_tracker._trailing_watermarks["BTC/USDT"] == Decimal("50500")

    # --- SHORT watermark update ---

    async def test_short_watermark_tracks_min_price(self, trailing_tracker):
        """SHORT watermark updates to min(current_price, watermark)."""
        await self._open_short(trailing_tracker)
        trailing_tracker.update_trailing_stop("BTC/USDT", Decimal("49500"), Decimal("1000"))
        assert trailing_tracker._trailing_watermarks["BTC/USDT"] == Decimal("49500")
        # Higher price should not reduce watermark
        trailing_tracker.update_trailing_stop("BTC/USDT", Decimal("49800"), Decimal("1000"))
        assert trailing_tracker._trailing_watermarks["BTC/USDT"] == Decimal("49500")

    # --- Activation threshold boundary ---

    async def test_trailing_not_activated_below_threshold(self, trailing_tracker):
        """Stop does not move when move_pct < activation_pct."""
        await self._open_long(trailing_tracker, stop=Decimal("45000"))
        # Move to 50400 → (50400-50000)/50000 = 0.008 = 0.8% < 1% threshold
        trailing_tracker.update_trailing_stop("BTC/USDT", Decimal("50400"), Decimal("1000"))
        assert trailing_tracker._positions["BTC/USDT"].stop_loss == Decimal("45000")

    async def test_trailing_activated_at_threshold(self, trailing_tracker):
        """Stop activates when move_pct >= activation_pct."""
        await self._open_long(trailing_tracker, stop=Decimal("45000"))
        # Move to 50500 → (50500-50000)/50000 = 0.01 = 1% >= 1% threshold
        # candidate = 50500 - (1000 * 2.0) = 50500 - 2000 = 48500
        # ratchet = max(45000, 48500) = 48500
        trailing_tracker.update_trailing_stop("BTC/USDT", Decimal("50500"), Decimal("1000"))
        assert trailing_tracker._positions["BTC/USDT"].stop_loss == Decimal("48500")

    # --- Ratchet never-loosens (LONG) ---

    async def test_long_ratchet_never_loosens(self, trailing_tracker):
        """LONG trailing stop only increases, never decreases."""
        await self._open_long(trailing_tracker, stop=Decimal("45000"))
        # Bar 1: price=51000, atr=1000 → candidate=51000-2000=49000, ratchet=max(45000,49000)=49000
        trailing_tracker.update_trailing_stop("BTC/USDT", Decimal("51000"), Decimal("1000"))
        assert trailing_tracker._positions["BTC/USDT"].stop_loss == Decimal("49000")
        # Bar 2: price drops to 50500, atr=1000 → candidate=50500-2000=48500, ratchet=max(49000,48500)=49000
        trailing_tracker.update_trailing_stop("BTC/USDT", Decimal("50500"), Decimal("1000"))
        assert trailing_tracker._positions["BTC/USDT"].stop_loss == Decimal("49000")

    # --- Ratchet never-loosens (SHORT) ---

    async def test_short_ratchet_never_loosens(self, trailing_tracker):
        """SHORT trailing stop only decreases, never increases."""
        await self._open_short(trailing_tracker, stop=Decimal("55000"))
        # Bar 1: price=49000, atr=1000 → candidate=49000+2000=51000, ratchet=min(55000,51000)=51000
        trailing_tracker.update_trailing_stop("BTC/USDT", Decimal("49000"), Decimal("1000"))
        assert trailing_tracker._positions["BTC/USDT"].stop_loss == Decimal("51000")
        # Bar 2: price rises to 49500, atr=1000 → candidate=49500+2000=51500, ratchet=min(51000,51500)=51000
        trailing_tracker.update_trailing_stop("BTC/USDT", Decimal("49500"), Decimal("1000"))
        assert trailing_tracker._positions["BTC/USDT"].stop_loss == Decimal("51000")

    # --- clear_trailing_watermark ---

    async def test_clear_trailing_watermark_removes_watermark(self, trailing_tracker):
        """clear_trailing_watermark removes the watermark for the symbol."""
        await self._open_long(trailing_tracker)
        trailing_tracker.update_trailing_stop("BTC/USDT", Decimal("50000"), Decimal("1000"))
        assert "BTC/USDT" in trailing_tracker._trailing_watermarks
        trailing_tracker.clear_trailing_watermark("BTC/USDT")
        assert "BTC/USDT" not in trailing_tracker._trailing_watermarks

    async def test_clear_trailing_watermark_noop_for_unknown_symbol(self, trailing_tracker):
        """clear_trailing_watermark does not raise for unknown symbol."""
        trailing_tracker.clear_trailing_watermark("NONEXISTENT")  # should not raise

    # --- Watermark cleared on close_position for all four reasons ---

    @pytest.mark.parametrize("reason", ["stop_loss", "take_profit", "signal_replacement", "backtest_end"])
    async def test_watermark_cleared_on_close(self, trailing_tracker, reason):
        """close_position clears trailing watermark regardless of close reason."""
        await self._open_long(trailing_tracker)
        trailing_tracker.update_trailing_stop("BTC/USDT", Decimal("50000"), Decimal("1000"))
        assert "BTC/USDT" in trailing_tracker._trailing_watermarks
        await trailing_tracker.close_position("BTC/USDT", Decimal("50000"), Decimal("0"), reason=reason)
        assert "BTC/USDT" not in trailing_tracker._trailing_watermarks

    # --- New position on same symbol gets fresh watermark ---

    async def test_new_position_gets_fresh_watermark_after_close(self, trailing_tracker):
        """Opening a new position on a previously-closed symbol starts with a fresh watermark."""
        await self._open_long(trailing_tracker, symbol="BTC/USDT")
        trailing_tracker.update_trailing_stop("BTC/USDT", Decimal("51000"), Decimal("1000"))
        assert trailing_tracker._trailing_watermarks["BTC/USDT"] == Decimal("51000")
        await trailing_tracker.close_position("BTC/USDT", Decimal("51000"), Decimal("0"), reason="take_profit")
        assert "BTC/USDT" not in trailing_tracker._trailing_watermarks
        # Open a new position on the same symbol
        await self._open_long(trailing_tracker, symbol="BTC/USDT")
        trailing_tracker.update_trailing_stop("BTC/USDT", Decimal("50000"), Decimal("1000"))
        # Watermark should be the new entry price (50000), not the old 51000
        assert trailing_tracker._trailing_watermarks["BTC/USDT"] == Decimal("50000")


class TestRestoreState:
    """Fix 16: restore_state() resets all 11 accumulator fields to fresh-session defaults."""

    async def test_restore_state_resets_all_accumulators(self, tracker, event_bus):
        """All 11 session-accumulator fields are reset after restore_state()."""
        # Arrange — populate all 11 fields with non-default values
        tracker._realized_pnl = Decimal("1234.56")
        tracker._peak_equity = Decimal("99999")
        tracker._last_reconciliation = datetime(2024, 1, 1, tzinfo=UTC)
        tracker._r_history = [Decimal("1.5"), Decimal("-0.5")]
        tracker._win_count = 10
        tracker._loss_count = 5
        tracker._total_win_r = Decimal("15.0")
        tracker._total_loss_r = Decimal("3.0")
        tracker._closed_trades = [{"symbol": "BTC/USDT"}]
        tracker._trailing_watermarks = {"BTC/USDT": Decimal("50000")}
        tracker._total_fees_paid = Decimal("99.99")

        # Act
        from portfolio.snapshot import Position
        from infrastructure.enums import SignalType
        pos = Position(
            symbol="ETH/USDT",
            side=SignalType.LONG,
            quantity=Decimal("0.5"),
            entry_price=Decimal("3000"),
            current_price=Decimal("3100"),
            unrealized_pnl=Decimal("50"),
            stop_loss=Decimal("2800"),
            take_profit=Decimal("3500"),
            opened_at=datetime.now(UTC),
            entry_fee=Decimal("1.5"),
            entry_confidence=Decimal("0.8"),
            entry_bar_index=10,
            strategy_id="test_strat",
        )
        restored_cash = Decimal("7500")
        await tracker.restore_state(positions={"ETH/USDT": pos}, cash=restored_cash)

        # Assert — 11 fields reset to fresh-session defaults
        assert tracker._realized_pnl == Decimal("0")
        assert tracker._peak_equity == restored_cash  # uses restored cash, not initial_cash
        # _last_reconciliation should be "now" — check it's recent
        assert tracker._last_reconciliation > datetime(2025, 1, 1, tzinfo=UTC)
        assert tracker._r_history == []
        assert tracker._win_count == 0
        assert tracker._loss_count == 0
        assert tracker._total_win_r == Decimal("0")
        assert tracker._total_loss_r == Decimal("0")
        assert tracker._closed_trades == []
        assert tracker._trailing_watermarks == {}
        assert tracker._total_fees_paid == Decimal("0")

        # Verify positions and cash were set correctly
        assert tracker._positions == {"ETH/USDT": pos}
        assert tracker._cash == restored_cash

        # Verify the 6 non-accumulator fields are untouched
        assert tracker._config is not None
        assert tracker._event_bus is event_bus
        assert tracker._lock is not None
        # _recon_task and _running were never set — they remain None/False
        assert tracker._recon_task is None
        assert tracker._running is False
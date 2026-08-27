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
    event_bus.unsubscribe = MagicMock()
    return PortfolioTracker(config=cfg, event_bus=event_bus, client=None)


@pytest.fixture
def tracker_with_client(event_bus, config):
    from decimal import Decimal
    import copy
    cfg = copy.deepcopy(config)
    cfg.portfolio.initial_cash = Decimal("10000")
    client = MagicMock()
    client.fetch_positions = AsyncMock(return_value=[])
    event_bus.subscribe = AsyncMock()
    event_bus.unsubscribe = MagicMock()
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
        client.fetch_positions = AsyncMock(return_value=[])
        tracker = PortfolioTracker(config=cfg, event_bus=event_bus, client=client)

        report = ExecutionReportFactory.build(symbol="BTC/USDT", side="BUY")
        signal = TradingSignalFactory.build(symbol="BTC/USDT", signal_type=SignalType.LONG)
        stops = StopLevels(stop_loss=Decimal("45000"), take_profit=Decimal("55000"))
        await tracker.open_position(report, signal, stops)

        await tracker.reconcile()

        warnings = [e for e in event_bus.published if e.name == EVENT_PORTFOLIO_RECONCILIATION_WARNING]
        assert len(warnings) == 1
        assert warnings[0].payload.symbol == "BTC/USDT"
        assert warnings[0].payload.expected_qty == Decimal("0.01")
        assert warnings[0].payload.actual_qty == Decimal("0")

    async def test_reconcile_emits_warning_on_exchange_quantity_mismatch(self, config, event_bus):
        """H-06: exchange reports a different size than the tracker — warning emitted."""
        from decimal import Decimal
        import copy
        cfg = copy.deepcopy(config)
        cfg.portfolio.initial_cash = Decimal("10000")
        client = MagicMock()
        client.fetch_positions = AsyncMock(return_value=[
            {"symbol": "BTC/USDT", "size": "0.005"},
        ])
        tracker = PortfolioTracker(config=cfg, event_bus=event_bus, client=client)

        report = ExecutionReportFactory.build(symbol="BTC/USDT", side="BUY")
        signal = TradingSignalFactory.build(symbol="BTC/USDT", signal_type=SignalType.LONG)
        stops = StopLevels(stop_loss=Decimal("45000"), take_profit=Decimal("55000"))
        await tracker.open_position(report, signal, stops)

        await tracker.reconcile()

        warnings = [e for e in event_bus.published if e.name == EVENT_PORTFOLIO_RECONCILIATION_WARNING]
        assert len(warnings) == 1
        assert warnings[0].payload.symbol == "BTC/USDT"
        assert warnings[0].payload.expected_qty == Decimal("0.01")
        assert warnings[0].payload.actual_qty == Decimal("0.005")

    async def test_reconcile_no_warning_when_exchange_matches(self, config, event_bus):
        """H-06: tracker and exchange agree — no false-positive warning."""
        from decimal import Decimal
        import copy
        cfg = copy.deepcopy(config)
        cfg.portfolio.initial_cash = Decimal("10000")
        client = MagicMock()
        client.fetch_positions = AsyncMock(return_value=[
            {"symbol": "BTC/USDT", "size": "0.01"},
        ])
        tracker = PortfolioTracker(config=cfg, event_bus=event_bus, client=client)

        report = ExecutionReportFactory.build(symbol="BTC/USDT", side="BUY")
        signal = TradingSignalFactory.build(symbol="BTC/USDT", signal_type=SignalType.LONG)
        stops = StopLevels(stop_loss=Decimal("45000"), take_profit=Decimal("55000"))
        await tracker.open_position(report, signal, stops)

        await tracker.reconcile()

        warnings = [e for e in event_bus.published if e.name == EVENT_PORTFOLIO_RECONCILIATION_WARNING]
        assert len(warnings) == 0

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

    async def test_get_r_history_returns_copy(self, tracker, buy_report, signal, stops):
        """get_r_history returns a mutable copy of internal _r_history."""
        await tracker.open_position(buy_report, signal, stops)
        await tracker.close_position("BTC/USDT", Decimal("55000"), Decimal("5"), reason="take_profit")
        hist = tracker.get_r_history()
        assert len(hist) == 1
        # Mutating the returned list must not affect internal state
        hist.append(Decimal("999"))
        assert len(tracker._r_history) == 1

    async def test_get_total_fees_paid_accumulates(self, tracker, buy_report, signal, stops):
        """get_total_fees_paid returns sum of entry + exit fees."""
        await tracker.open_position(buy_report, signal, stops)
        await tracker.close_position("BTC/USDT", Decimal("55000"), Decimal("5"), reason="take_profit")
        assert tracker.get_total_fees_paid() == Decimal("15")  # 10 entry + 5 exit

    async def test_get_closed_trades_returns_copy(self, tracker, buy_report, signal, stops):
        """get_closed_trades returns a mutable copy of internal _closed_trades."""
        await tracker.open_position(buy_report, signal, stops)
        await tracker.close_position("BTC/USDT", Decimal("55000"), Decimal("5"), reason="take_profit")
        trades = tracker.get_closed_trades()
        assert len(trades) == 1
        trades.append({"test": True})
        assert len(tracker._closed_trades) == 1

    async def test_open_position_raises_when_insufficient_cash(self, tracker, stops):
        """Opening a LONG with cost exceeding available cash raises PortfolioError."""
        from datetime import UTC, datetime
        from unittest.mock import MagicMock
        from infrastructure.types import ExecutionReport
        # Tracker has $10000 cash — use a huge price to exceed it
        report = MagicMock(
            symbol="BTC/USDT", side="BUY",
            filled_price=Decimal("9999999"), filled_quantity=Decimal("1"),
            fee=Decimal("0"), timestamp=datetime(2024, 1, 1, tzinfo=UTC),
        )
        # Also need idempotency_key for close/event emission — ignore for open test
        signal = TradingSignalFactory.build(symbol="BTC/USDT", signal_type=SignalType.LONG)
        with pytest.raises(PortfolioError, match="Insufficient cash"):
            await tracker.open_position(report, signal, stops)

    async def test_open_position_invalid_side_raises(self, tracker, stops):
        """open_position raises PortfolioError for NEUTRAL/HOLD signal."""
        from tests.factories import TradingSignalFactory
        from infrastructure.enums import SignalType
        report = ExecutionReportFactory.build(symbol="BTC/USDT", side="BUY")
        signal = TradingSignalFactory.build(symbol="BTC/USDT", signal_type=SignalType.NEUTRAL)
        with pytest.raises(PortfolioError, match="Cannot open position"):
            await tracker.open_position(report, signal, stops)

    # ------------------------------------------------------------------
    # Fix 17 — partial take-profit tests
    # ------------------------------------------------------------------


class TestPartialTakeProfit:
    """Fix 17: portfolio_tracker.reduce_position() and close_position() updates."""

    @pytest.fixture
    def partial_tracker(self, event_bus, config):
        """PortfolioTracker with partial_take_profit_enabled=True."""
        from decimal import Decimal
        import copy
        cfg = copy.deepcopy(config)
        cfg.portfolio.initial_cash = Decimal("10000")
        cfg.risk.partial_take_profit_enabled = True
        cfg.risk.partial_take_profit_fraction = Decimal("0.5")
        event_bus.subscribe = AsyncMock()
        return PortfolioTracker(config=cfg, event_bus=event_bus, client=None)

    async def _open_long(
        self,
        tracker,
        symbol="BTC/USDT",
        entry=Decimal("50000"),
        qty=Decimal("0.01"),
        stop=Decimal("45000"),
        tp=Decimal("55000"),
        partial_tp=Decimal("52500"),
    ):
        """Helper: open a LONG position with partial TP level."""
        report = ExecutionReportFactory.build(symbol=symbol, side="BUY")
        report = MagicMock(
            symbol=symbol,
            side="BUY",
            filled_price=entry,
            filled_quantity=qty,
            fee=Decimal("10"),
            timestamp=datetime(2024, 1, 1, tzinfo=UTC),
        )
        signal = TradingSignalFactory.build(symbol=symbol, signal_type=SignalType.LONG)
        stops = StopLevels(stop_loss=stop, take_profit=tp, partial_take_profit=partial_tp)
        await tracker.open_position(report, signal, stops)

    async def _open_short(
        self,
        tracker,
        symbol="BTC/USDT",
        entry=Decimal("50000"),
        qty=Decimal("0.01"),
        stop=Decimal("55000"),
        tp=Decimal("45000"),
        partial_tp=Decimal("47500"),
    ):
        """Helper: open a SHORT position with partial TP level."""
        report = MagicMock(
            symbol=symbol,
            side="SELL",
            filled_price=entry,
            filled_quantity=qty,
            fee=Decimal("10"),
            timestamp=datetime(2024, 1, 1, tzinfo=UTC),
        )
        signal = TradingSignalFactory.build(symbol=symbol, signal_type=SignalType.SHORT)
        stops = StopLevels(stop_loss=stop, take_profit=tp, partial_take_profit=partial_tp)
        await tracker.open_position(report, signal, stops)

    # --- Test 1: Partial fires and reduces quantity correctly ---

    async def test_partial_reduces_quantity_correctly(self, partial_tracker):
        """reduce_position halves quantity when fraction=0.5."""
        await self._open_long(partial_tracker)
        pos = partial_tracker._positions["BTC/USDT"]
        assert pos.original_quantity == Decimal("0.01")
        assert pos.quantity == Decimal("0.01")
        assert pos.partial_tp_taken is False

        await partial_tracker.reduce_position("BTC/USDT", fill_price=Decimal("52500"), fee=Decimal("5"))

        updated = partial_tracker._positions["BTC/USDT"]
        # closed_qty = 0.01 * 0.5 = 0.005, remaining_qty = 0.01 - 0.005 = 0.005
        assert updated.quantity == Decimal("0.005")
        assert updated.partial_tp_taken is True
        # original_quantity stays unchanged
        assert updated.original_quantity == Decimal("0.01")

    # --- Test 2: Stop moves to breakeven (LONG and SHORT) ---

    async def test_partial_stop_moves_to_breakeven_long(self, partial_tracker):
        """LONG: stop moves to max(old_stop, entry_price) after partial."""
        await self._open_long(partial_tracker, stop=Decimal("45000"))
        pos = partial_tracker._positions["BTC/USDT"]
        assert pos.stop_loss == Decimal("45000")

        await partial_tracker.reduce_position("BTC/USDT", fill_price=Decimal("52500"), fee=Decimal("5"))

        updated = partial_tracker._positions["BTC/USDT"]
        # max(45000, 50000) = 50000
        assert updated.stop_loss == Decimal("50000")

    async def test_partial_stop_moves_to_breakeven_short(self, partial_tracker):
        """SHORT: stop moves to min(old_stop, entry_price) after partial."""
        await self._open_short(partial_tracker, stop=Decimal("55000"))
        pos = partial_tracker._positions["BTC/USDT"]
        assert pos.stop_loss == Decimal("55000")

        await partial_tracker.reduce_position("BTC/USDT", fill_price=Decimal("47500"), fee=Decimal("5"))

        updated = partial_tracker._positions["BTC/USDT"]
        # min(55000, 50000) = 50000
        assert updated.stop_loss == Decimal("50000")

    # --- Test 3: _r_history gets exactly ONE entry for partial+final lifecycle ---

    async def test_r_history_one_entry_per_lifecycle(self, partial_tracker):
        """After partial reduce then final close, _r_history has exactly 1 entry."""
        await self._open_long(partial_tracker)

        await partial_tracker.reduce_position("BTC/USDT", fill_price=Decimal("52500"), fee=Decimal("5"))
        # _r_history should still be empty (partial does NOT record R)
        assert partial_tracker._r_history == []

        # Now close the remaining position
        await partial_tracker.close_position("BTC/USDT", fill_price=Decimal("55000"), fee=Decimal("5"), reason="take_profit")
        assert len(partial_tracker._r_history) == 1

    # --- Test 4: R-multiple uses original_quantity/original_stop_loss ---

    async def test_r_multiple_uses_original_values(self, partial_tracker):
        """R-multiple must use original_quantity/original_stop_loss, not reduced values.

        After partial reduce, remaining quantity is 0.005 and stop is at breakeven
        (50000).  If the R formula mistakenly used reduced values, risk_amount would
        be 0 and R would be very large.  The correct formula uses original_quantity=0.01
        and original_stop_loss=45000, yielding risk_amount=50.
        """
        entry = Decimal("50000")
        stop = Decimal("45000")
        qty = Decimal("0.01")
        await self._open_long(partial_tracker, entry=entry, qty=qty, stop=stop)
        pos = partial_tracker._positions["BTC/USDT"]

        # Partial at 52500: closed_qty=0.005, partial_realized=(52500-50000)*0.005=12.5
        partial_fill = Decimal("52500")
        partial_fee = Decimal("5")
        await partial_tracker.reduce_position("BTC/USDT", fill_price=partial_fill, fee=partial_fee)

        updated = partial_tracker._positions["BTC/USDT"]
        assert updated.quantity == Decimal("0.005")  # reduced
        assert updated.stop_loss == Decimal("50000")  # breakeven

        # Close remaining position at 53000
        close_fill = Decimal("53000")
        close_fee = Decimal("5")
        await partial_tracker.close_position("BTC/USDT", fill_price=close_fill, fee=close_fee, reason="take_profit")

        # Compute expected R using original values:
        # partial_realized = (52500-50000)*0.005 = 12.5, partial_net = 12.5 - 5 = 7.5
        # realized (final) = (53000-50000)*0.005 = 15
        # total_fee = 5 + 10 = 15, realized_after_fee = 15 - 15 = 0
        # combined_net = 7.5 + 0 = 7.5
        # risk_amount = abs(50000-45000)*0.01 = 50, risk_capital = 50 + 10 = 60
        # R = 7.5 / 60 = 0.125
        combined_net = Decimal("7.5")
        expected_r = combined_net / Decimal("60")
        assert partial_tracker._r_history[-1] == expected_r

        # Sanity: if formula used reduced stop/quantity, R would be different
        wrong_risk_amount = abs(entry - updated.stop_loss) * updated.quantity  # 0
        wrong_risk_capital = wrong_risk_amount + pos.entry_fee  # 0 + 10 = 10
        wrong_r = combined_net / wrong_risk_capital if wrong_risk_capital > 0 else Decimal("0")
        assert wrong_r != expected_r  # would be 0.75 vs 0.125

    # --- Test 5: Disabled flag is a true no-op ---

    async def test_partial_disabled_is_noop(self, tracker):
        """When partial_take_profit_enabled=False, reduce_position returns immediately."""
        # tracker fixture has partial_take_profit_enabled=False (default config)
        report = ExecutionReportFactory.build(symbol="BTC/USDT", side="BUY")
        signal = TradingSignalFactory.build(symbol="BTC/USDT", signal_type=SignalType.LONG)
        stops = StopLevels(stop_loss=Decimal("45000"), take_profit=Decimal("55000"), partial_take_profit=Decimal("52500"))
        await tracker.open_position(report, signal, stops)

        original_qty = tracker._positions["BTC/USDT"].quantity
        original_stop = tracker._positions["BTC/USDT"].stop_loss
        original_banked = tracker._positions["BTC/USDT"].banked_realized_pnl

        await tracker.reduce_position("BTC/USDT", fill_price=Decimal("52500"), fee=Decimal("5"))

        # Everything unchanged
        assert tracker._positions["BTC/USDT"].quantity == original_qty
        assert tracker._positions["BTC/USDT"].stop_loss == original_stop
        assert tracker._positions["BTC/USDT"].banked_realized_pnl == original_banked
        assert tracker._positions["BTC/USDT"].partial_tp_taken is False

    # --- Test 6: Double-partial-fire prevented ---

    async def test_double_partial_fire_prevented(self, partial_tracker):
        """Calling reduce_position twice on the same position only reduces once."""
        await self._open_long(partial_tracker)

        # First partial
        await partial_tracker.reduce_position("BTC/USDT", fill_price=Decimal("52500"), fee=Decimal("5"))
        after_first = partial_tracker._positions["BTC/USDT"]
        assert after_first.quantity == Decimal("0.005")
        assert after_first.partial_tp_taken is True

        # Second partial — should be no-op
        await partial_tracker.reduce_position("BTC/USDT", fill_price=Decimal("53000"), fee=Decimal("3"))
        after_second = partial_tracker._positions["BTC/USDT"]
        assert after_second.quantity == Decimal("0.005")  # unchanged
        assert after_second.partial_tp_taken is True

    # --- Test 8: SHORT partial close cash flow (Fix C-01: side-aware debit) ---

    async def test_partial_cash_flow_short(self, partial_tracker):
        """SHORT partial close must debit cash (buy-to-cover cost), not credit."""
        # Documented example: SHORT 100@$50 entry, partial buy-back 50@$45, fee $1
        entry = Decimal("50")
        qty = Decimal("100")
        entry_fee = Decimal("10")
        await self._open_short(
            partial_tracker,
            entry=entry,
            qty=qty,
            stop=entry * Decimal("1.1"),  # $55
            tp=entry * Decimal("0.9"),    # $45
            partial_tp=entry * Decimal("0.94"),  # $47
        )
        # After open: proceeds = 50*100 - 10 = 4990, cash = 10000 + 4990 = 14990
        assert partial_tracker._cash == Decimal("14990")

        fill = Decimal("45")
        fee = Decimal("1")
        await partial_tracker.reduce_position("BTC/USDT", fill_price=fill, fee=fee)

        # correct: cash -= 45*50 + 1 = 2251, so cash = 14990 - 2251 = 12739
        # buggy (no side check): cash += 45*50 - 1 = +2249, giving 17239 (inflated by 4500)
        expected_cash = Decimal("14990") - (fill * qty * Decimal("0.5") + fee)
        assert partial_tracker._cash == expected_cash

    # --- Test 9: LONG partial close cash flow (regression: existing behavior unchanged) ---

    async def test_partial_cash_flow_long(self, partial_tracker):
        """LONG partial close still credits cash (sale proceeds) — no regression."""
        entry = Decimal("50")
        qty = Decimal("100")
        entry_fee = Decimal("10")
        await self._open_long(
            partial_tracker,
            entry=entry,
            qty=qty,
            stop=entry * Decimal("0.9"),   # $45
            tp=entry * Decimal("1.1"),     # $55
            partial_tp=entry * Decimal("1.06"),  # $53
        )
        # After open: cost = 50*100 + 10 = 5010, cash = 10000 - 5010 = 4990
        assert partial_tracker._cash == Decimal("4990")

        fill = Decimal("55")
        fee = Decimal("1")
        await partial_tracker.reduce_position("BTC/USDT", fill_price=fill, fee=fee)

        # LONG partial: cash += 55*50 - 1 = 2749, so cash = 4990 + 2749 = 7739
        expected_cash = Decimal("4990") + (fill * qty * Decimal("0.5") - fee)
        assert partial_tracker._cash == expected_cash

    # --- Test 7: Partial does NOT publish EVENT_POSITION_CLOSED ---

    async def test_partial_does_not_publish_position_closed(self, partial_tracker, event_bus):
        """reduce_position must not publish EVENT_POSITION_CLOSED."""
        await self._open_long(partial_tracker)
        # Clear any events from open_position (entry cost is deducted but no events published at open)
        event_bus.clear()

        await partial_tracker.reduce_position("BTC/USDT", fill_price=Decimal("52500"), fee=Decimal("5"))

        # No EVENT_POSITION_CLOSED should have been published
        closed_events = [e for e in event_bus.published if e.name == "position.closed"]
        assert len(closed_events) == 0

        # But after final close, EVENT_POSITION_CLOSED should fire
        await partial_tracker.close_position("BTC/USDT", fill_price=Decimal("55000"), fee=Decimal("5"), reason="take_profit")
        closed_events_after = [e for e in event_bus.published if e.name == "position.closed"]
        assert len(closed_events_after) == 1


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


class TestFix25SideAwareCashAndEquity:
    """Fix 25: side-aware cash flow (open/close) + side-aware equity valuation (snapshot).

    Verified formula: equity = cash + Σ(sign × current_price × quantity)
    where sign = +1 for LONG, -1 for SHORT.  All three sites (25a, 25b, 25c)
    must be applied together — fixing any subset produces incorrect results.
    """

    # ------------------------------------------------------------------
    # Test 1: Hand-worked example from the bug report
    # $10,000 cash, short 10 @ $100, price rises to $110, fee $1 → equity $9,899
    # ------------------------------------------------------------------

    async def test_hand_worked_short_example(self, event_bus, config):
        """$10k cash, short 10 @ $100, price to $110, fee $1 → equity $9,899."""
        import copy
        cfg = copy.deepcopy(config)
        cfg.portfolio.initial_cash = Decimal("10000")
        event_bus.subscribe = AsyncMock()
        event_bus.unsubscribe = MagicMock()
        tracker = PortfolioTracker(config=cfg, event_bus=event_bus, client=None)

        # Open SHORT: 10 units @ $100, fee $1
        # SHORT open credits proceeds = 100*10 - 1 = $999 → cash = 10000 + 999 = 10999
        report = MagicMock(
            symbol="BTC/USDT", side="SELL",
            filled_price=Decimal("100"), filled_quantity=Decimal("10"),
            fee=Decimal("1"), timestamp=datetime(2024, 1, 1, tzinfo=UTC),
        )
        signal = TradingSignalFactory.build(symbol="BTC/USDT", signal_type=SignalType.SHORT)
        stops = StopLevels(stop_loss=Decimal("110"), take_profit=Decimal("90"))
        await tracker.open_position(report, signal, stops)

        # Mid-trade: price rises to $110
        # equity = cash + Σ(sign × price × qty) = 10999 + (-1 × 110 × 10) = 10999 - 1100 = 9899
        await tracker.update_prices({"BTC/USDT": Decimal("110")})
        snap = await tracker.snapshot()
        assert snap.equity == Decimal("9899"), f"Expected 9899, got {snap.equity}"

    # ------------------------------------------------------------------
    # Test 2: SHORT round-trip — known profit
    # ------------------------------------------------------------------

    async def test_short_round_trip_profit(self, event_bus, config):
        """SHORT open/close: short 10 @ $100, close @ $90, fee $1 each way → profit."""
        import copy
        cfg = copy.deepcopy(config)
        cfg.portfolio.initial_cash = Decimal("10000")
        event_bus.subscribe = AsyncMock()
        event_bus.unsubscribe = MagicMock()
        tracker = PortfolioTracker(config=cfg, event_bus=event_bus, client=None)

        # Open SHORT: 10 @ $100, fee $1 → proceeds = 1000 - 1 = 999 → cash = 10999
        report = MagicMock(
            symbol="BTC/USDT", side="SELL",
            filled_price=Decimal("100"), filled_quantity=Decimal("10"),
            fee=Decimal("1"), timestamp=datetime(2024, 1, 1, tzinfo=UTC),
        )
        signal = TradingSignalFactory.build(symbol="BTC/USDT", signal_type=SignalType.SHORT)
        stops = StopLevels(stop_loss=Decimal("110"), take_profit=Decimal("90"))
        await tracker.open_position(report, signal, stops)
        assert tracker._cash == Decimal("10999")

        # Close SHORT: buy back @ $90, fee $1 → cost = 90*10 + 1 = 901 → cash = 10999 - 901 = 10098
        realized = await tracker.close_position("BTC/USDT", Decimal("90"), Decimal("1"), reason="take_profit")
        assert tracker._cash == Decimal("10098")
        # Realized PnL = (100 - 90) * 10 - (1 + 1) = 100 - 2 = 98
        assert realized == Decimal("98")

    # ------------------------------------------------------------------
    # Test 3: SHORT round-trip — known loss
    # ------------------------------------------------------------------

    async def test_short_round_trip_loss(self, event_bus, config):
        """SHORT open/close: short 10 @ $100, close @ $110, fee $1 each way → loss."""
        import copy
        cfg = copy.deepcopy(config)
        cfg.portfolio.initial_cash = Decimal("10000")
        event_bus.subscribe = AsyncMock()
        event_bus.unsubscribe = MagicMock()
        tracker = PortfolioTracker(config=cfg, event_bus=event_bus, client=None)

        # Open SHORT: 10 @ $100, fee $1 → proceeds = 999 → cash = 10999
        report = MagicMock(
            symbol="BTC/USDT", side="SELL",
            filled_price=Decimal("100"), filled_quantity=Decimal("10"),
            fee=Decimal("1"), timestamp=datetime(2024, 1, 1, tzinfo=UTC),
        )
        signal = TradingSignalFactory.build(symbol="BTC/USDT", signal_type=SignalType.SHORT)
        stops = StopLevels(stop_loss=Decimal("110"), take_profit=Decimal("90"))
        await tracker.open_position(report, signal, stops)
        assert tracker._cash == Decimal("10999")

        # Close SHORT: buy back @ $110, fee $1 → cost = 110*10 + 1 = 1101 → cash = 10999 - 1101 = 9898
        realized = await tracker.close_position("BTC/USDT", Decimal("110"), Decimal("1"), reason="stop_loss")
        assert tracker._cash == Decimal("9898")
        # Realized PnL = (100 - 110) * 10 - (1 + 1) = -100 - 2 = -102
        assert realized == Decimal("-102")

    # ------------------------------------------------------------------
    # Test 4: LONG-only regression — byte-identical to pre-fix behavior
    # ------------------------------------------------------------------

    async def test_long_only_regression(self, tracker, buy_report, signal, stops):
        """LONG-only must produce identical cash/equity to pre-fix behavior."""
        initial_cash = tracker._cash
        await tracker.open_position(buy_report, signal, stops)
        # LONG open: cost = 50000*0.01 + 10 = 510 → cash = 10000 - 510 = 9490
        assert tracker._cash == initial_cash - Decimal("510")

        snap = await tracker.snapshot()
        # equity = cash + current_price * qty = 9490 + 50000*0.01 = 9490 + 500 = 9990
        assert snap.equity == Decimal("9990")

        # Close LONG at 55000, fee 5
        realized = await tracker.close_position("BTC/USDT", Decimal("55000"), Decimal("5"), reason="take_profit")
        # cash += 55000*0.01 - 5 = 550 - 5 = 545 → cash = 9490 + 545 = 10035
        assert tracker._cash == Decimal("10035")
        # realized = (55000-50000)*0.01 - (5+10) = 50 - 15 = 35
        assert realized == Decimal("35")

    # ------------------------------------------------------------------
    # Test 5: Mixed LONG+SHORT portfolio snapshot
    # ------------------------------------------------------------------

    async def test_mixed_long_short_snapshot(self, event_bus, config):
        """Mixed LONG+SHORT portfolio: equity = cash + Σ(sign × price × qty)."""
        import copy
        cfg = copy.deepcopy(config)
        cfg.portfolio.initial_cash = Decimal("20000")
        event_bus.subscribe = AsyncMock()
        event_bus.unsubscribe = MagicMock()
        tracker = PortfolioTracker(config=cfg, event_bus=event_bus, client=None)

        # LONG 0.5 ETH @ 3000, fee 10 → cost = 1500 + 10 = 1510 → cash = 20000 - 1510 = 18490
        eth_report = MagicMock(
            symbol="ETH/USDT", side="BUY",
            filled_price=Decimal("3000"), filled_quantity=Decimal("0.5"),
            fee=Decimal("10"), timestamp=datetime(2024, 1, 1, tzinfo=UTC),
        )
        eth_signal = TradingSignalFactory.build(symbol="ETH/USDT", signal_type=SignalType.LONG)
        eth_stops = StopLevels(stop_loss=Decimal("2800"), take_profit=Decimal("3500"))
        await tracker.open_position(eth_report, eth_signal, eth_stops)

        # SHORT 10 BTC @ 100, fee 1 → proceeds = 1000 - 1 = 999 → cash = 18490 + 999 = 19489
        btc_report = MagicMock(
            symbol="BTC/USDT", side="SELL",
            filled_price=Decimal("100"), filled_quantity=Decimal("10"),
            fee=Decimal("1"), timestamp=datetime(2024, 1, 1, tzinfo=UTC),
        )
        btc_signal = TradingSignalFactory.build(symbol="BTC/USDT", signal_type=SignalType.SHORT)
        btc_stops = StopLevels(stop_loss=Decimal("110"), take_profit=Decimal("90"))
        await tracker.open_position(btc_report, btc_signal, btc_stops)

        # Update prices: ETH → 3200, BTC → 105
        await tracker.update_prices({"ETH/USDT": Decimal("3200"), "BTC/USDT": Decimal("105")})

        snap = await tracker.snapshot()
        # equity = 19489 + (3200*0.5) + (-1 * 105 * 10) = 19489 + 1600 - 1050 = 20039
        assert snap.equity == Decimal("20039"), f"Expected 20039, got {snap.equity}"

        # Verify balance (cash) is unchanged by snapshot
        assert snap.balance == Decimal("19489")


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
        assert tracker._r_history_by_symbol == {}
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


class TestPerSymbolRHistory:
    """Per-symbol R-history isolation for Kelly fraction (H-13)."""

    async def test_r_history_by_symbol_tracks_per_symbol(self, tracker, stops):
        """Closing trades on different symbols populates separate buckets."""
        # BTC win
        r1 = ExecutionReportFactory.build(symbol="BTC/USDT", side="BUY")
        s1 = TradingSignalFactory.build(symbol="BTC/USDT", signal_type=SignalType.LONG)
        await tracker.open_position(r1, s1, stops)
        await tracker.close_position("BTC/USDT", Decimal("55000"), Decimal("5"), reason="take_profit")

        # ETH loss
        r2 = ExecutionReportFactory.build(symbol="ETH/USDT", side="BUY")
        s2 = TradingSignalFactory.build(symbol="ETH/USDT", signal_type=SignalType.LONG)
        await tracker.open_position(r2, s2, stops)
        await tracker.close_position("ETH/USDT", Decimal("44000"), Decimal("5"), reason="stop_loss")

        assert len(tracker._r_history_by_symbol["BTC/USDT"]) == 1
        assert len(tracker._r_history_by_symbol["ETH/USDT"]) == 1
        assert tracker._r_history_by_symbol["BTC/USDT"][0] > Decimal("0")
        assert tracker._r_history_by_symbol["ETH/USDT"][0] < Decimal("0")

    async def test_snapshot_with_symbol_filters_stats(self, tracker, stops):
        """snapshot(symbol=X) returns stats computed only from X's trades."""
        # BTC win
        r1 = ExecutionReportFactory.build(symbol="BTC/USDT", side="BUY")
        s1 = TradingSignalFactory.build(symbol="BTC/USDT", signal_type=SignalType.LONG)
        await tracker.open_position(r1, s1, stops)
        await tracker.close_position("BTC/USDT", Decimal("55000"), Decimal("5"), reason="take_profit")

        # ETH loss
        r2 = ExecutionReportFactory.build(symbol="ETH/USDT", side="BUY")
        s2 = TradingSignalFactory.build(symbol="ETH/USDT", signal_type=SignalType.LONG)
        await tracker.open_position(r2, s2, stops)
        await tracker.close_position("ETH/USDT", Decimal("44000"), Decimal("5"), reason="stop_loss")

        # Pooled snapshot has both trades
        pooled = await tracker.snapshot()
        assert pooled.win_count == 1
        assert pooled.loss_count == 1

        # Per-symbol BTC snapshot has only the win
        btc_snap = await tracker.snapshot(symbol="BTC/USDT")
        assert btc_snap.win_count == 1
        assert btc_snap.loss_count == 0
        assert btc_snap.expectancy > Decimal("0")

        # Per-symbol ETH snapshot has only the loss — expectancy negative
        eth_snap = await tracker.snapshot(symbol="ETH/USDT")
        assert eth_snap.win_count == 0
        assert eth_snap.loss_count == 1
        assert eth_snap.expectancy < Decimal("0")

    async def test_unknown_symbol_returns_zero_stats(self, tracker):
        """snapshot(symbol=unknown) returns zero win/loss counts."""
        snap = await tracker.snapshot(symbol="NONEXISTENT")
        assert snap.win_count == 0
        assert snap.loss_count == 0
        assert snap.expectancy == Decimal("0")

    async def test_isolation_no_leakage_between_symbols(self, tracker, stops):
        """One symbol's trades must not affect another symbol's Kelly stats."""
        # Two symbols, same number of trades but different outcomes
        for _ in range(3):
            r = ExecutionReportFactory.build(symbol="BTC/USDT", side="BUY")
            s = TradingSignalFactory.build(symbol="BTC/USDT", signal_type=SignalType.LONG)
            await tracker.open_position(r, s, stops)
            await tracker.close_position("BTC/USDT", Decimal("55000"), Decimal("5"), reason="take_profit")

        for _ in range(3):
            r = ExecutionReportFactory.build(symbol="ETH/USDT", side="BUY")
            s = TradingSignalFactory.build(symbol="ETH/USDT", signal_type=SignalType.LONG)
            await tracker.open_position(r, s, stops)
            await tracker.close_position("ETH/USDT", Decimal("44000"), Decimal("5"), reason="stop_loss")

        btc = await tracker.snapshot(symbol="BTC/USDT")
        eth = await tracker.snapshot(symbol="ETH/USDT")

        assert btc.win_count == 3
        assert btc.loss_count == 0
        assert eth.win_count == 0
        assert eth.loss_count == 3
        # BTC expectancy must be positive, ETH expectancy negative (all losses)
        assert btc.expectancy > Decimal("0")
        assert eth.expectancy < Decimal("0")

class TestR3DecisionStateSurface:
    """R3 PortfolioDecisionState contract surface (build-only; no coordinator
    consumes these yet)."""

    async def test_get_open_positions_returns_defensive_copy(
        self, tracker, buy_report, signal, stops,
    ) -> None:
        await tracker.open_position(buy_report, signal, stops)
        view = await tracker.get_open_positions()
        view.clear()
        remaining = await tracker.get_open_positions()
        assert "BTC/USDT" in remaining

    async def test_sizing_stats_pooled_and_per_symbol(
        self, tracker, buy_report, signal, stops,
    ) -> None:
        await tracker.open_position(buy_report, signal, stops)
        await tracker.close_position(
            symbol="BTC/USDT",
            fill_price=buy_report.filled_price * Decimal("1.10"),
            fee=Decimal("0"),
            reason="take_profit",
        )
        per_symbol = await tracker.sizing_stats("BTC/USDT")
        pooled = await tracker.sizing_stats()
        assert per_symbol.scope == "per_symbol"
        assert per_symbol.symbol == "BTC/USDT"
        assert per_symbol.win_count == 1
        assert pooled.scope == "pooled"
        assert pooled.symbol is None
        assert pooled.win_count == 1
        # matches the stats snapshot() embeds in the AccountSnapshot
        account = await tracker.snapshot("BTC/USDT")
        assert account.win_count == per_symbol.win_count
        assert account.avg_win == per_symbol.avg_win

    async def test_sizing_stats_unknown_symbol_is_zeroed_per_symbol_view(
        self, tracker,
    ) -> None:
        stats = await tracker.sizing_stats("DOGE/USDT")
        assert stats.scope == "per_symbol"
        assert stats.win_count == 0
        assert stats.loss_count == 0
        assert stats.expectancy == Decimal("0")

    async def test_decision_state_composes_fields(
        self, tracker, buy_report, signal, stops,
    ) -> None:
        from dataclasses import FrozenInstanceError
        from infrastructure.types import CircuitBreakerProjection

        await tracker.open_position(buy_report, signal, stops)
        breaker_proj = CircuitBreakerProjection(
            peak_equity=Decimal("1"),
            consecutive_losses=2,
            daily_loss_usdt=Decimal("3"),
            last_reset_date=None,
        )
        as_of = datetime.now(UTC)
        pds = await tracker.decision_state(breaker=breaker_proj, as_of=as_of)
        assert pds.as_of is as_of
        assert pds.breaker is breaker_proj
        assert pds.total_fees_paid == tracker.get_total_fees_paid()
        assert pds.peak_equity == tracker.peak_equity
        assert pds.sizing_pooled.scope == "pooled"
        assert pds.account.equity > Decimal("0")
        with pytest.raises(FrozenInstanceError):
            pds.as_of = as_of  # type: ignore[misc]

    async def test_decision_state_defaults_are_utc_aware_with_empty_breaker(
        self, tracker,
    ) -> None:
        pds = await tracker.decision_state()
        assert pds.as_of.tzinfo is not None
        assert pds.breaker.peak_equity is None
        assert pds.breaker.consecutive_losses == 0
        assert pds.breaker.daily_loss_usdt == Decimal("0")
        assert pds.breaker.last_reset_date is None

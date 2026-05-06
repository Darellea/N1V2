from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from infrastructure.enums import SignalType
from infrastructure.exceptions import PortfolioError
from portfolio.snapshot import (
    AccountSnapshotBuilder,
    PortfolioSnapshot,
    Position,
)


class TestPosition:
    def test_compute_unrealized_pnl_long(self):
        result = Position.compute_unrealized_pnl(
            side=SignalType.LONG,
            entry_price=Decimal("100"),
            current_price=Decimal("110"),
            quantity=Decimal("2"),
        )
        assert result == Decimal("20")  # (110 - 100) * 2

    def test_compute_unrealized_pnl_short(self):
        result = Position.compute_unrealized_pnl(
            side=SignalType.SHORT,
            entry_price=Decimal("100"),
            current_price=Decimal("90"),
            quantity=Decimal("2"),
        )
        assert result == Decimal("20")  # (100 - 90) * 2

    def test_position_is_frozen(self):
        pos = Position(
            symbol="BTC/USDT",
            side=SignalType.LONG,
            quantity=Decimal("1"),
            entry_price=Decimal("100"),
            current_price=Decimal("110"),
            unrealized_pnl=Decimal("10"),
            stop_loss=Decimal("90"),
            take_profit=Decimal("120"),
            opened_at=datetime(2024, 1, 1, tzinfo=UTC),
        )
        with pytest.raises(Exception):
            pos.symbol = "ETH/USDT"  # type: ignore[misc]

    def test_position_rejects_neutral_side(self):
        with pytest.raises(PortfolioError, match="must be LONG or SHORT"):
            Position(
                symbol="BTC/USDT",
                side=SignalType.NEUTRAL,
                quantity=Decimal("1"),
                entry_price=Decimal("100"),
                current_price=Decimal("110"),
                unrealized_pnl=Decimal("10"),
                stop_loss=Decimal("90"),
                take_profit=Decimal("120"),
                opened_at=datetime(2024, 1, 1, tzinfo=UTC),
            )

    def test_position_rejects_naive_datetime(self):
        with pytest.raises(PortfolioError, match="timezone-aware"):
            Position(
                symbol="BTC/USDT",
                side=SignalType.LONG,
                quantity=Decimal("1"),
                entry_price=Decimal("100"),
                current_price=Decimal("110"),
                unrealized_pnl=Decimal("10"),
                stop_loss=Decimal("90"),
                take_profit=Decimal("120"),
                opened_at=datetime(2024, 1, 1),
            )


class TestPortfolioSnapshot:
    def test_positions_is_tuple(self):
        pos = Position(
            symbol="BTC/USDT",
            side=SignalType.LONG,
            quantity=Decimal("1"),
            entry_price=Decimal("100"),
            current_price=Decimal("110"),
            unrealized_pnl=Decimal("10"),
            stop_loss=Decimal("90"),
            take_profit=Decimal("120"),
            opened_at=datetime(2024, 1, 1, tzinfo=UTC),
        )
        snap = PortfolioSnapshot(
            positions=(pos,),
            equity=Decimal("11000"),
            cash=Decimal("10000"),
            total_unrealized_pnl=Decimal("10"),
            total_realized_pnl=Decimal("0"),
            open_position_count=1,
            timestamp=datetime(2024, 1, 1, tzinfo=UTC),
        )
        assert isinstance(snap.positions, tuple)

    def test_rejects_naive_timestamp(self):
        with pytest.raises(PortfolioError, match="timezone-aware"):
            PortfolioSnapshot(
                positions=(),
                equity=Decimal("10000"),
                cash=Decimal("10000"),
                total_unrealized_pnl=Decimal("0"),
                total_realized_pnl=Decimal("0"),
                open_position_count=0,
                timestamp=datetime(2024, 1, 1),
            )


class TestAccountSnapshotBuilder:
    def test_build_never_raises(self):
        snap = PortfolioSnapshot(
            positions=(),
            equity=Decimal("10000"),
            cash=Decimal("10000"),
            total_unrealized_pnl=Decimal("0"),
            total_realized_pnl=Decimal("0"),
            open_position_count=0,
            timestamp=datetime(2024, 1, 1, tzinfo=UTC),
        )
        result = AccountSnapshotBuilder.build(snap)
        assert result.equity == Decimal("10000")
        assert result.balance == Decimal("10000")

    def test_build_maps_equity_and_cash_correctly(self):
        pos = Position(
            symbol="BTC/USDT",
            side=SignalType.LONG,
            quantity=Decimal("2"),
            entry_price=Decimal("100"),
            current_price=Decimal("110"),
            unrealized_pnl=Decimal("20"),
            stop_loss=Decimal("90"),
            take_profit=Decimal("120"),
            opened_at=datetime(2024, 1, 1, tzinfo=UTC),
        )
        snap = PortfolioSnapshot(
            positions=(pos,),
            equity=Decimal("11000"),
            cash=Decimal("10000"),
            total_unrealized_pnl=Decimal("20"),
            total_realized_pnl=Decimal("0"),
            open_position_count=1,
            timestamp=datetime(2024, 1, 1, tzinfo=UTC),
        )
        result = AccountSnapshotBuilder.build(snap)
        assert result.equity == Decimal("11000")
        assert result.balance == Decimal("10000")
        # used_margin = current_price * quantity = 110 * 2 = 220
        assert result.used_margin == Decimal("220")

    def test_build_returns_zero_snapshot_on_failure(self):
        # Passing None as positions should trigger exception -> zero snapshot
        snap = PortfolioSnapshot(
            positions=None,  # type: ignore[arg-type]
            equity=Decimal("10000"),
            cash=Decimal("10000"),
            total_unrealized_pnl=Decimal("0"),
            total_realized_pnl=Decimal("0"),
            open_position_count=0,
            timestamp=datetime(2024, 1, 1, tzinfo=UTC),
        )
        result = AccountSnapshotBuilder.build(snap)
        assert result.equity == Decimal("0")
        assert result.balance == Decimal("0")

    def test_portfolio_snapshot_expectancy_defaults_to_zero(self):
        snap = PortfolioSnapshot(
            positions=(),
            equity=Decimal("10000"),
            cash=Decimal("10000"),
            total_unrealized_pnl=Decimal("0"),
            total_realized_pnl=Decimal("0"),
            open_position_count=0,
            timestamp=datetime(2024, 1, 1, tzinfo=UTC),
        )
        assert snap.win_count == 0
        assert snap.loss_count == 0
        assert snap.avg_win == Decimal("0")
        assert snap.avg_loss == Decimal("0")
        assert snap.expectancy == Decimal("0")

    def test_account_snapshot_builder_maps_expectancy_fields(self):
        snap = PortfolioSnapshot(
            positions=(),
            equity=Decimal("10000"),
            cash=Decimal("10000"),
            total_unrealized_pnl=Decimal("0"),
            total_realized_pnl=Decimal("0"),
            open_position_count=0,
            win_count=5,
            loss_count=3,
            avg_win=Decimal("2.0"),
            avg_loss=Decimal("1.0"),
            expectancy=Decimal("0.5"),
            timestamp=datetime(2024, 1, 1, tzinfo=UTC),
        )
        result = AccountSnapshotBuilder.build(snap)
        assert result.win_count == 5
        assert result.loss_count == 3
        assert result.avg_win == Decimal("2.0")
        assert result.avg_loss == Decimal("1.0")
        assert result.expectancy == Decimal("0.5")

    def test_portfolio_snapshot_exposure_defaults_to_zero(self):
        snap = PortfolioSnapshot(
            positions=(),
            equity=Decimal("10000"),
            cash=Decimal("10000"),
            total_unrealized_pnl=Decimal("0"),
            total_realized_pnl=Decimal("0"),
            open_position_count=0,
            timestamp=datetime(2024, 1, 1, tzinfo=UTC),
        )
        assert snap.exposure_by_symbol == {}
        assert snap.total_exposure_pct == Decimal("0")

    def test_account_snapshot_builder_maps_exposure_fields(self):
        snap = PortfolioSnapshot(
            positions=(),
            equity=Decimal("10000"),
            cash=Decimal("10000"),
            total_unrealized_pnl=Decimal("0"),
            total_realized_pnl=Decimal("0"),
            open_position_count=1,
            exposure_by_symbol={"BTC/USDT": Decimal("0.25")},
            total_exposure_pct=Decimal("0.25"),
            timestamp=datetime(2024, 1, 1, tzinfo=UTC),
        )
        result = AccountSnapshotBuilder.build(snap)
        assert result.open_position_count == 1
        assert result.exposure_by_symbol == {"BTC/USDT": Decimal("0.25")}
        assert result.total_exposure_pct == Decimal("0.25")

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from infrastructure.enums import SignalType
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
        with pytest.raises(ValueError, match="must be LONG or SHORT"):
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
        with pytest.raises(ValueError, match="timezone-aware"):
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
        with pytest.raises(ValueError, match="timezone-aware"):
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